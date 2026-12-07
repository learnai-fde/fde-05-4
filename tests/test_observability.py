"""Tests for trace span aggregation, threshold alerts, and incident runbook plans."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fde_05_4.observability import (
    build_incident_response_plan,
    evaluate_alerts,
    nearest_rank_p95,
    summarize_spans,
)
from fde_05_4.schemas import AlertThresholdRule, TraceSpan


def _sample_spans() -> list[TraceSpan]:
    return [
        TraceSpan(
            span_id="sp-1",
            trace_id="tr-1",
            operation_name="triage_draft",
            model_id="gpt-triage-v1",
            region="eu-central",
            latency_ms=420.0,
            input_tokens=800,
            output_tokens=200,
            fallback_used=False,
            status="ok",
        ),
        TraceSpan(
            span_id="sp-2",
            trace_id="tr-2",
            operation_name="triage_draft",
            model_id="gpt-triage-v1",
            region="eu-central",
            latency_ms=3200.0,
            input_tokens=900,
            output_tokens=250,
            fallback_used=True,
            status="error",
        ),
        TraceSpan(
            span_id="sp-3",
            trace_id="tr-3",
            operation_name="triage_draft",
            model_id="gpt-triage-v1",
            region="eu-central",
            latency_ms=610.0,
            input_tokens=750,
            output_tokens=180,
            fallback_used=False,
            status="ok",
        ),
    ]


def test_summarize_spans_and_trigger_alerts() -> None:
    spans = _sample_spans()
    summary = summarize_spans(spans)
    assert summary["span_count"] == 3
    assert summary["total_tokens"] == 3080
    assert pytest.approx(float(summary["error_rate"])) == 1 / 3
    assert pytest.approx(float(summary["fallback_rate"])) == 1 / 3
    assert summary["p95_latency_ms"] == 3200.0

    rule = AlertThresholdRule(
        max_error_rate=0.10,
        max_fallback_rate=0.20,
        max_p95_latency_ms=2000.0,
        severity="critical",
    )
    alerts = evaluate_alerts(summary, rule)
    codes = {alert.alert_code for alert in alerts}
    assert codes == {"HIGH_ERROR_RATE", "HIGH_FALLBACK_RATE", "HIGH_P95_LATENCY"}


def test_incident_response_plan_builds_runbook_and_healthy_no_alerts() -> None:
    healthy_spans = [
        TraceSpan(
            span_id="sp-ok-1",
            trace_id="tr-ok-1",
            operation_name="triage_draft",
            model_id="gpt-triage-v1",
            region="eu-central",
            latency_ms=500.0,
            input_tokens=400,
            output_tokens=120,
            fallback_used=False,
            status="ok",
        )
    ]
    plan = build_incident_response_plan(
        service_name="northwind-triage-copilot",
        incident_id="INC-2026-054",
        category="provider_outage",
        owner_role="On-Call Forward Deployed Engineer",
        spans=healthy_spans,
        rule=AlertThresholdRule(),
    )
    assert plan.alerts == []
    assert plan.runbook.incident_id == "INC-2026-054"
    assert len(plan.runbook.rollback_steps) >= 2


def test_nearest_rank_p95_rejects_empty_or_boolean_values() -> None:
    with pytest.raises(ValueError, match="empty"):
        nearest_rank_p95([])
    with pytest.raises(ValueError, match="not bool"):
        nearest_rank_p95([True])  # type: ignore[list-item]


def test_trace_span_rejects_extra_fields_and_negative_latency() -> None:
    with pytest.raises(ValidationError):
        TraceSpan(
            span_id="sp-bad",
            trace_id="tr-bad",
            operation_name="op",
            model_id="m",
            region="eu-central",
            latency_ms=-5.0,
        )
    with pytest.raises(ValidationError):
        TraceSpan(
            span_id="sp-extra",
            trace_id="tr-extra",
            operation_name="op",
            model_id="m",
            region="eu-central",
            latency_ms=10.0,
            unexpected_key="nope",  # type: ignore[call-arg]
        )
