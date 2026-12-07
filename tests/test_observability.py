"""Regression tests for grouped metrics, alert lifecycle, runbooks, and routing."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from pydantic import ValidationError
import pytest

from fde_05_4.observability import (
    AlertLifecycle,
    build_incident_response_plan,
    build_runbook_template,
    evaluate_alerts,
    nearest_rank_p95,
    parse_otlp_json,
    RoutingController,
    summarize_spans,
)
from fde_05_4.schemas import AlertThresholdRule, TraceSpan

START = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
END = START + timedelta(minutes=5)


def span(
    i,
    *,
    parent=None,
    operation="triage",
    model="model-a",
    region="eu",
    status="ok",
    fallback=False,
    latency=100.0,
    citation=None,
    minute=1,
):
    return TraceSpan(
        span_id=f"sp-{i}",
        trace_id=f"tr-{i if parent is None else 1}",
        parent_span_id=parent,
        service_name="northwind",
        environment="prod",
        deployment_version="v1",
        operation_name=operation,
        model_id=model,
        region=region,
        timestamp=START + timedelta(minutes=minute),
        latency_ms=latency,
        input_tokens=10,
        output_tokens=5,
        fallback_used=fallback,
        status=status,
        error_type="upstream_5xx" if status != "ok" else None,
        citation_valid=citation,
    )


def test_realistic_otlp_json_export_fixture_parses_and_summarizes():
    fixture = Path(__file__).parent / "fixtures" / "otlp_trace_export.json"
    payload = json.loads(fixture.read_text())
    spans = parse_otlp_json(payload)
    assert len(spans) == 2
    root = next(item for item in spans if item.parent_span_id is None)
    child = next(item for item in spans if item.parent_span_id is not None)
    assert root.trace_id == child.trace_id
    assert child.parent_span_id == root.span_id
    assert root.model_id == "provider-a/model-x"
    assert child.model_id == "provider-b/model-y"
    assert child.fallback_used is True
    assert root.retry_count == 1
    assert root.input_tokens == 120 and root.output_tokens == 45
    assert child.citation_valid is False
    summary = summarize_spans(spans, window_start=START, window_end=END)
    fallback = next(row for row in summary if row["model_id"] == "provider-b/model-y")
    assert fallback["request_count"] == 1
    assert fallback["fallback_rate"] == 1.0
    assert fallback["trace_count_without_root_in_window"] == 0


def test_child_span_name_is_grouped_under_root_request_operation():
    root = span(1, operation="POST /triage", model="provider-a/model-x")
    child = TraceSpan(
        **{
            **span(
                2,
                parent="sp-1",
                operation="llm.generate",
                model="provider-b/model-y",
                fallback=True,
            ).model_dump(),
            "trace_id": root.trace_id,
        }
    )
    rows = summarize_spans([root, child], window_start=START, window_end=END)
    fallback = next(row for row in rows if row["model_id"] == "provider-b/model-y")
    assert fallback["operation_name"] == "POST /triage"
    assert fallback["request_count"] == 1


def test_otlp_parser_rejects_payload_without_resource_spans():
    with pytest.raises(ValueError, match="resourceSpans"):
        parse_otlp_json({"spans": []})


def test_p95_nearest_rank_and_bad_values():
    assert nearest_rank_p95([1, 2, 3, 4, 100]) == 100
    with pytest.raises(ValueError):
        nearest_rank_p95([])
    with pytest.raises(ValueError):
        nearest_rank_p95([True])


def test_strict_schema_and_timezone():
    with pytest.raises(ValidationError):
        TraceSpan(
            span_id="s",
            trace_id="t",
            service_name="svc",
            environment="prod",
            deployment_version="v1",
            operation_name="op",
            model_id="m",
            region="r",
            timestamp=START,
            latency_ms=1.0,
            unexpected=True,
        )
    with pytest.raises(ValidationError):
        TraceSpan(
            span_id="s",
            trace_id="t",
            service_name="s",
            environment="p",
            deployment_version="v",
            operation_name="o",
            model_id="m",
            region="r",
            timestamp=datetime(2026, 1, 1),
            latency_ms=1,
        )


def test_error_span_requires_error_type():
    with pytest.raises(ValidationError):
        TraceSpan(
            span_id="s",
            trace_id="t",
            service_name="svc",
            environment="prod",
            deployment_version="v1",
            operation_name="op",
            model_id="m",
            region="r",
            timestamp=START,
            latency_ms=1.0,
            status="error",
        )


def test_grouped_summary_separates_models_and_operations():
    rows = [span(i) for i in range(1, 4)] + [span(4, model="model-b")]
    summaries = summarize_spans(rows, window_start=START, window_end=END)
    assert len(summaries) == 2
    assert {row["model_id"] for row in summaries} == {"model-a", "model-b"}
    assert summaries[0]["request_count"] == 3


def test_request_metrics_use_root_spans_not_child_spans():
    rows = [span(1, status="error"), span(2, parent="sp-1", status="ok")]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    assert summary["request_count"] == 1
    assert summary["error_rate"] == 1.0
    assert summary["span_count"] == 2


def test_fallback_model_group_inherits_root_request_context():
    root_span = span(1, model="primary")
    child = span(2, parent="sp-1", model="fallback", fallback=True)
    summaries = summarize_spans([root_span, child], window_start=START, window_end=END)
    fallback_summary = next(row for row in summaries if row["model_id"] == "fallback")
    assert fallback_summary["request_count"] == 1
    assert fallback_summary["fallback_rate"] == 1.0
    assert fallback_summary["p95_latency_ms"] == root_span.latency_ms


def test_retry_metrics_are_request_level_and_use_root_span_counts():
    root_a = span(1)
    root_b = span(2)
    root_b = TraceSpan(**{**root_b.model_dump(), "retry_count": 2})
    child_retry = TraceSpan(
        **{
            **span(3, parent="sp-2").model_dump(),
            "trace_id": root_b.trace_id,
            "retry_count": 1,
        }
    )
    summary = summarize_spans(
        [root_a, root_b, child_retry], window_start=START, window_end=END
    )[0]
    assert summary["request_count"] == 2
    assert summary["total_retries"] == 2
    assert summary["retrying_request_rate"] == 0.5


def test_partial_trace_fragment_is_visible_in_completeness_count():
    complete_root = span(1)
    partial_child = TraceSpan(
        **{
            **span(2, parent="missing-parent").model_dump(),
            "trace_id": "sampled-fragment",
        }
    )
    summary = summarize_spans(
        [complete_root, partial_child], window_start=START, window_end=END
    )[0]
    assert summary["request_count"] == 1
    assert summary["trace_count"] == 2
    assert summary["trace_count_without_root_in_window"] == 1


def test_multi_model_request_keeps_model_groups_and_root_request_context():
    primary = span(1, model="provider-a/model-x", latency=800)
    fallback = TraceSpan(
        **{
            **span(
                2,
                parent="sp-1",
                model="provider-b/model-y",
                fallback=True,
                latency=300,
            ).model_dump(),
            "trace_id": primary.trace_id,
        }
    )
    summaries = summarize_spans([primary, fallback], window_start=START, window_end=END)
    assert {row["model_id"] for row in summaries} == {
        "provider-a/model-x",
        "provider-b/model-y",
    }
    fallback_row = next(row for row in summaries if row["model_id"] == "provider-b/model-y")
    assert fallback_row["request_count"] == 1
    assert fallback_row["p95_latency_ms"] == 800.0
    assert fallback_row["fallback_rate"] == 1.0


def test_window_excludes_out_of_window_spans():
    rows = [span(1, minute=1), span(2, minute=9)]
    summary = summarize_spans(rows, window_start=START, window_end=END)
    assert summary[0]["request_count"] == 1


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        summarize_spans([span(1)], window_start=END, window_end=START)


def test_minimum_sample_count_suppresses_alerts():
    rows = [span(i, status="error") for i in range(1, 4)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    assert evaluate_alerts(summary, AlertThresholdRule(min_request_count=20)) == []


def test_error_fallback_latency_and_citation_alerts():
    rows = [
        span(i, status="error", fallback=True, latency=5000, citation=False)
        for i in range(1, 22)
    ]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    assert {a.alert_code for a in alerts} == {
        "HIGH_ERROR_RATE",
        "HIGH_FALLBACK_RATE",
        "HIGH_P95_LATENCY",
        "INVALID_CITATION_RATE",
    }


def test_alert_lifecycle_deduplicates_and_resolves():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    scope = summary["scope_key"]
    first = lifecycle.update(alerts, scope_key=scope)
    second = lifecycle.update(alerts, scope_key=scope)
    assert len(first) == len(alerts)
    assert second == []
    acknowledged = lifecycle.acknowledge(alerts[0].fingerprint)
    assert acknowledged.state == "acknowledged"
    resolved = lifecycle.update(
        [], scope_key=scope, evaluation_complete=True, window_start=START, window_end=END
    )
    assert all(a.state == "resolved" for a in resolved)


def test_resolved_alert_can_fire_again():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    scope = summary["scope_key"]
    lifecycle.update(alerts, scope_key=scope)
    lifecycle.update(
        [], scope_key=scope, evaluation_complete=True, window_start=START, window_end=END
    )
    reopened = lifecycle.update(alerts, scope_key=scope)
    assert len(reopened) == len(alerts)
    assert all(event.state == "firing" for event in reopened)


def test_acknowledged_alert_stays_acknowledged_on_repeat():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    scope = summary["scope_key"]
    lifecycle.update(alerts, scope_key=scope)
    lifecycle.acknowledge(alerts[0].fingerprint)
    lifecycle.update(alerts, scope_key=scope)
    assert lifecycle._active[alerts[0].fingerprint].state == "acknowledged"


def test_alert_lifecycle_does_not_resolve_other_scopes_or_partial_evaluations():
    rows_a = [span(i, status="error") for i in range(1, 22)]
    rows_b = [span(i, status="error", model="model-b") for i in range(30, 51)]
    summary_a = summarize_spans(rows_a, window_start=START, window_end=END)[0]
    summary_b = summarize_spans(rows_b, window_start=START, window_end=END)[0]
    alerts_a = evaluate_alerts(summary_a, AlertThresholdRule(min_request_count=20))
    alerts_b = evaluate_alerts(summary_b, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    lifecycle.update(alerts_a, scope_key=summary_a["scope_key"])
    lifecycle.update(alerts_b, scope_key=summary_b["scope_key"])
    lifecycle.update([], scope_key=summary_a["scope_key"], evaluation_complete=False)
    assert all(lifecycle._active[a.fingerprint].state == "firing" for a in alerts_a)
    resolved = lifecycle.update(
        [],
        scope_key=summary_a["scope_key"],
        evaluation_complete=True,
        window_start=START,
        window_end=END,
    )
    assert all(event.state == "resolved" for event in resolved)
    assert all(lifecycle._active[a.fingerprint].state == "firing" for a in alerts_b)


def test_citation_alert_requires_minimum_citation_sample():
    rows = [span(i, citation=False) if i == 1 else span(i) for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    assert "INVALID_CITATION_RATE" not in {a.alert_code for a in alerts}


@pytest.mark.parametrize(
    "category",
    [
        "provider_outage",
        "latency_spike",
        "fallback_surge",
        "output_quality",
        "citation_integrity",
    ],
)
def test_runbook_templates_cover_categories(category):
    template = build_runbook_template(category, "On-call FDE")
    assert template.category == category
    assert template.triage_steps and template.containment_steps and template.recovery_steps


def test_active_incident_requires_firing_alert():
    with pytest.raises(ValueError, match="firing alert"):
        build_incident_response_plan(
            service_name="northwind",
            incident_id="INC-1",
            alerts=[],
            category="provider_outage",
            owner_role="On-call",
            created_at=START,
        )


def test_active_incident_plan_created_from_firing_alert():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    plan = build_incident_response_plan(
        service_name="northwind",
        incident_id="INC-2",
        alerts=alerts,
        category="provider_outage",
        owner_role="On-call FDE",
        created_at=END,
    )
    assert plan.incident_id == "INC-2"
    assert plan.alerts


def test_routing_requires_approval_and_health():
    controller = RoutingController("primary-eu", "fallback-eu")
    with pytest.raises(PermissionError):
        controller.switch_to_fallback(fallback_healthy=True, approved=False)
    with pytest.raises(RuntimeError):
        controller.switch_to_fallback(fallback_healthy=False, approved=True)
    assert controller.switch_to_fallback(fallback_healthy=True, approved=True) == "fallback-eu"
    assert controller.recover_primary(primary_healthy=True, approved=True) == "primary-eu"


def test_routing_rejects_same_route():
    with pytest.raises(ValueError):
        RoutingController("same", "same")


def test_incomplete_empty_evaluation_does_not_resolve_alerts_by_default():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    lifecycle.update(alerts, scope_key=summary["scope_key"])
    lifecycle.update([], scope_key=summary["scope_key"])
    assert all(lifecycle._active[a.fingerprint].state == "firing" for a in alerts)


def test_environment_is_a_separate_metric_and_alert_scope():
    prod = span(1)
    staging = TraceSpan(
        **{
            **prod.model_dump(),
            "span_id": "sp-staging",
            "trace_id": "tr-staging",
            "environment": "staging",
        }
    )
    summaries = summarize_spans([prod, staging], window_start=START, window_end=END)
    assert {row["environment"] for row in summaries} == {"prod", "staging"}
    assert len({row["scope_key"] for row in summaries}) == 2


def test_duplicate_span_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        summarize_spans([span(1), span(1)], window_start=START, window_end=END)


def test_same_span_id_is_allowed_in_different_traces():
    first = span(1)
    second = TraceSpan(**{**first.model_dump(), "trace_id": "tr-independent"})
    summaries = summarize_spans([first, second], window_start=START, window_end=END)
    assert len(summaries) == 1
    assert summaries[0]["request_count"] == 2


def test_incident_plan_excludes_acknowledged_and_resolved_alerts():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    mixed = [
        alerts[0].model_copy(update={"state": "acknowledged"}),
        alerts[0].model_copy(update={"fingerprint": "still-firing", "alert_code": "HIGH_LATENCY"}),
    ]
    plan = build_incident_response_plan(
        service_name="northwind",
        incident_id="INC-3",
        alerts=mixed,
        category="provider_outage",
        owner_role="On-call",
        created_at=END,
    )
    assert all(alert.state == "firing" for alert in plan.alerts)


def test_p95_rejects_mixed_invalid_values_with_clear_error():
    with pytest.raises(ValueError, match="finite and non-negative"):
        nearest_rank_p95([1.0, "bad"])


def test_threshold_validation():
    with pytest.raises(ValidationError):
        AlertThresholdRule(max_error_rate=1.1)
    with pytest.raises(ValidationError):
        AlertThresholdRule(min_request_count=0)


def test_multiple_roots_for_same_request_context_are_rejected():
    first = span(1)
    second = TraceSpan(**{**first.model_dump(), "span_id": "sp-second"})
    with pytest.raises(ValueError, match="exactly one root"):
        summarize_spans([first, second], window_start=START, window_end=END)


def test_parent_id_collision_in_another_trace_is_not_misclassified_as_parent():
    unrelated_parent = span(1)
    partial_child = TraceSpan(
        **{**span(2, parent="sp-1").model_dump(), "trace_id": "partial-trace"}
    )
    summaries = summarize_spans(
        [unrelated_parent, partial_child], window_start=START, window_end=END
    )
    assert len(summaries) == 1
    assert summaries[0]["request_count"] == 1
    assert summaries[0]["trace_count"] == 2
    assert summaries[0]["trace_count_without_root_in_window"] == 1


def test_alert_lifecycle_rejects_duplicate_fingerprints():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    with pytest.raises(ValueError, match="duplicate alert fingerprints"):
        lifecycle.update([alerts[0], alerts[0]], scope_key=summary["scope_key"])


def test_alert_lifecycle_rejects_non_firing_evaluation_input():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alert = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))[0]
    lifecycle = AlertLifecycle()
    with pytest.raises(ValueError, match="firing state"):
        lifecycle.update(
            [alert.model_copy(update={"state": "resolved"})],
            scope_key=summary["scope_key"],
        )


def test_incident_plan_schema_rejects_non_firing_alerts():
    from fde_05_4.schemas import IncidentResponsePlan

    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alert = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))[0]
    with pytest.raises(ValidationError, match="firing alerts only"):
        IncidentResponsePlan(
            incident_id="INC-4",
            service_name="northwind",
            created_at=END,
            alerts=[alert.model_copy(update={"state": "acknowledged"})],
            runbook=build_runbook_template("provider_outage", "On-call"),
        )


def test_missing_parent_in_partial_trace_is_reported_not_inferred_from_other_trace():
    unrelated_parent = span(1, minute=1)
    partial_child = TraceSpan(
        **{**span(2, parent="sp-1").model_dump(), "trace_id": "partial-trace"}
    )
    summaries = summarize_spans(
        [unrelated_parent, partial_child], window_start=START, window_end=END
    )
    assert summaries[0]["trace_count_without_root_in_window"] == 1


def test_parent_cycles_are_rejected():
    first = span(1, parent="sp-2")
    second = TraceSpan(
        **{**span(2, parent="sp-1").model_dump(), "trace_id": first.trace_id}
    )
    with pytest.raises(ValueError, match="cycles"):
        summarize_spans([first, second], window_start=START, window_end=END)


def test_one_trace_cannot_have_roots_in_different_request_contexts():
    first = span(1, operation="operation-a")
    second = TraceSpan(
        **{**span(2, operation="operation-b").model_dump(), "trace_id": first.trace_id}
    )
    with pytest.raises(ValueError, match="exactly one root"):
        summarize_spans([first, second], window_start=START, window_end=END)


def test_unknown_runbook_category_returns_clear_value_error():
    with pytest.raises(ValueError, match="unsupported incident category"):
        build_runbook_template("unknown", "On-call")


def test_scope_keys_do_not_collide_when_dimensions_contain_delimiters():
    base = span(1)
    first = TraceSpan(
        **{**base.model_dump(), "service_name": "north|wind", "environment": "prod"}
    )
    second = TraceSpan(
        **{
            **base.model_dump(),
            "span_id": "sp-2",
            "trace_id": "tr-2",
            "service_name": "north",
            "environment": "wind|prod",
        }
    )
    summaries = summarize_spans([first, second], window_start=START, window_end=END)
    assert len(summaries) == 2
    assert len({row["scope_key"] for row in summaries}) == 2


def test_alert_fingerprints_do_not_collide_when_dimensions_contain_delimiters():
    base = span(1, status="error")
    first = TraceSpan(
        **{**base.model_dump(), "service_name": "north|wind", "environment": "prod"}
    )
    second = TraceSpan(
        **{
            **base.model_dump(),
            "span_id": "sp-2",
            "trace_id": "tr-2",
            "service_name": "north",
            "environment": "wind|prod",
        }
    )
    rows = [span(i, status="error") for i in range(10, 31)]
    rows.extend([first, second])
    summaries = summarize_spans(rows, window_start=START, window_end=END)
    by_service = {
        row["service_name"]: row
        for row in summaries
        if row["service_name"] in {"north", "north|wind"}
    }
    alerts = [
        evaluate_alerts(by_service[name], AlertThresholdRule(min_request_count=1))
        for name in ("north", "north|wind")
    ]
    fingerprints = {events[0].fingerprint for events in alerts if events}
    assert len(fingerprints) == 2


def test_duplicate_trace_roots_are_rejected_even_when_one_is_outside_window():
    inside = span(1, minute=2)
    outside = TraceSpan(**{**span(2, minute=-1).model_dump(), "trace_id": inside.trace_id})
    with pytest.raises(ValueError, match="exactly one root"):
        summarize_spans([inside, outside], window_start=START, window_end=END)


def test_alert_lifecycle_rejects_mixed_windows_in_one_evaluation():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alert = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))[0]
    later = alert.model_copy(
        update={
            "fingerprint": alert.fingerprint + "-later",
            "window_start": START + timedelta(minutes=1),
            "window_end": END + timedelta(minutes=1),
        }
    )
    lifecycle = AlertLifecycle()
    with pytest.raises(ValueError, match="share one time window"):
        lifecycle.update([alert, later], scope_key=summary["scope_key"])


def test_alert_lifecycle_rejects_out_of_order_evaluation_windows():
    rows = [span(i, status="error") for i in range(1, 22)]
    summary = summarize_spans(rows, window_start=START, window_end=END)[0]
    alerts = evaluate_alerts(summary, AlertThresholdRule(min_request_count=20))
    lifecycle = AlertLifecycle()
    lifecycle.update(alerts, scope_key=summary["scope_key"])
    stale_start = START - timedelta(minutes=1)
    stale_end = END - timedelta(minutes=1)
    stale = [
        event.model_copy(update={"window_start": stale_start, "window_end": stale_end})
        for event in alerts
    ]
    with pytest.raises(ValueError, match="out-of-order"):
        lifecycle.update(stale, scope_key=summary["scope_key"])


def test_complete_empty_evaluation_requires_explicit_window():
    lifecycle = AlertLifecycle()
    with pytest.raises(ValueError, match="explicit window_start and window_end"):
        lifecycle.update([], scope_key="scope-a", evaluation_complete=True)


def test_routing_identifiers_are_trimmed_before_comparison():
    with pytest.raises(ValueError, match="distinct non-blank"):
        RoutingController(" route-a ", "route-a")
    controller = RoutingController(" primary ", " fallback ")
    assert controller.primary == "primary"
    assert controller.fallback == "fallback"
