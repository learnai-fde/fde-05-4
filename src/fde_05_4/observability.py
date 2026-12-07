"""Windowed, grouped telemetry, alert lifecycle, runbooks, and safe routing."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math

from fde_05_4.schemas import (
    AlertEvent,
    AlertThresholdRule,
    IncidentCategory,
    IncidentResponsePlan,
    IncidentRunbook,
    TraceSpan,
)


def _otlp_attribute_value(attribute: dict):
    """Decode the value union used by OTLP JSON AnyValue attributes."""
    value = attribute.get("value", {})
    for key in ("stringValue", "boolValue", "intValue", "doubleValue"):
        if key in value:
            raw = value[key]
            if key == "intValue":
                return int(raw)
            if key == "doubleValue":
                return float(raw)
            return raw
    return None


def parse_otlp_json(payload: dict) -> list[TraceSpan]:
    """Convert an OTLP JSON ExportTraceServiceRequest into normalized spans.

    Supports the standard resourceSpans/scopeSpans/spans envelope and common
    GenAI/custom attributes used by this lesson. Unknown optional attributes
    are ignored; required dimensions fall back to explicit ``unknown`` values.
    The input must be OTLP JSON (camelCase field names), not arbitrary app JSON.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("resourceSpans"), list):
        raise ValueError("payload must contain an OTLP resourceSpans array")

    def attrs_to_dict(attributes):
        if not isinstance(attributes, list):
            raise ValueError("OTLP attributes must be arrays")
        result = {}
        for item in attributes:
            if not isinstance(item, dict) or not isinstance(item.get("key"), str):
                raise ValueError("each OTLP attribute requires a string key")
            result[item["key"]] = _otlp_attribute_value(item)
        return result

    def timestamp_from_nanos(raw, field):
        try:
            nanos = int(raw)
            if nanos < 0:
                raise ValueError
            return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
                microseconds=nanos // 1000
            )
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"{field} must be a non-negative Unix-nanosecond timestamp"
            ) from None

    result: list[TraceSpan] = []
    for resource_group in payload["resourceSpans"]:
        resource = attrs_to_dict(resource_group.get("resource", {}).get("attributes", []))
        service = resource.get("service.name") or "unknown-service"
        environment = (
            resource.get("deployment.environment.name")
            or resource.get("deployment.environment")
            or "unknown"
        )
        deployment = (
            resource.get("service.version")
            or resource.get("deployment.version")
            or "unknown"
        )
        region = (
            resource.get("cloud.region")
            or resource.get("cloud.availability_zone")
            or "unknown"
        )
        for scope_group in resource_group.get("scopeSpans", []):
            for raw_span in scope_group.get("spans", []):
                if not isinstance(raw_span, dict):
                    raise ValueError("OTLP spans entries must be objects")
                attrs = attrs_to_dict(raw_span.get("attributes", []))
                trace_id, span_id = raw_span.get("traceId"), raw_span.get("spanId")
                if not trace_id or not span_id:
                    raise ValueError("OTLP spans require traceId and spanId")
                parent_id = raw_span.get("parentSpanId") or None
                if parent_id and set(parent_id) == {"0"}:
                    parent_id = None
                start_ns = raw_span.get("startTimeUnixNano")
                end_ns = raw_span.get("endTimeUnixNano")
                start_time = timestamp_from_nanos(start_ns, "startTimeUnixNano")
                end_time = timestamp_from_nanos(end_ns, "endTimeUnixNano")
                if end_time < start_time:
                    raise ValueError("OTLP span end time cannot precede start time")
                status_code = raw_span.get("status", {}).get("code", 0)
                is_error = status_code == 2 or status_code == "STATUS_CODE_ERROR"
                status = "error" if is_error else "ok"
                error_type = (
                    (
                        attrs.get("exception.type")
                        or attrs.get("error.type")
                        or raw_span.get("status", {}).get("message")
                    )
                    if is_error
                    else None
                )
                model = (
                    attrs.get("gen_ai.response.model")
                    or attrs.get("gen_ai.request.model")
                    or attrs.get("llm.model_name")
                    or "unknown-model"
                )
                retry_count = attrs.get("app.retry_count", attrs.get("retry.count", 0))
                fallback = attrs.get(
                    "app.fallback_used", attrs.get("gen_ai.fallback_used", False)
                )
                citation = attrs.get("app.citation_valid")
                result.append(
                    TraceSpan(
                        span_id=span_id,
                        trace_id=trace_id,
                        parent_span_id=parent_id,
                        service_name=service,
                        environment=environment,
                        deployment_version=deployment,
                        operation_name=raw_span.get("name") or "unknown-operation",
                        model_id=str(model),
                        region=region,
                        timestamp=start_time,
                        latency_ms=(end_time - start_time).total_seconds() * 1000,
                        input_tokens=int(attrs.get("gen_ai.usage.input_tokens", 0) or 0),
                        output_tokens=int(attrs.get("gen_ai.usage.output_tokens", 0) or 0),
                        retry_count=int(retry_count or 0),
                        fallback_used=bool(fallback),
                        status=status,
                        error_type=str(error_type) if error_type else None,
                        citation_valid=citation if isinstance(citation, bool) else None,
                    )
                )
    if not result:
        raise ValueError("OTLP payload contains no spans")
    return result


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        raise ValueError("values must not be empty")
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v < 0
        for v in values
    ):
        raise ValueError("latency values must be finite and non-negative")
    ordered = sorted(values)
    return float(ordered[max(1, math.ceil(0.95 * len(ordered))) - 1])


def summarize_spans(
    spans: list[TraceSpan], *, window_start: datetime, window_end: datetime
) -> list[dict]:
    """Return one summary per service/operation/model/region/deployment group.

    Request-level rates and latency use root spans only. Fallback and citation
    rates use model/quality spans in the same group. Low-volume groups are
    retained; evaluate_alerts applies the configured minimum sample threshold.
    """
    if not spans:
        raise ValueError("At least one TraceSpan is required")
    if window_start.tzinfo is None or window_end.tzinfo is None:
        raise ValueError("window boundaries must be timezone-aware")
    start, end = window_start.astimezone(timezone.utc), window_end.astimezone(timezone.utc)
    if end <= start:
        raise ValueError("window_end must be after window_start")
    by_trace_span = {(span.trace_id, span.span_id): span for span in spans}
    if len(by_trace_span) != len(spans):
        raise ValueError("span_id values must be unique within each trace_id")
    selected = [s for s in spans if start <= s.timestamp < end]
    if not selected:
        raise ValueError("No spans fall within the requested window")

    for span in spans:
        seen: set[tuple[str, str]] = set()
        current = span
        while current.parent_span_id:
            current_key = (current.trace_id, current.span_id)
            parent_key = (current.trace_id, current.parent_span_id)
            if parent_key not in by_trace_span:
                break
            if current_key in seen:
                raise ValueError("span parent relationships must not contain cycles")
            seen.add(current_key)
            current = by_trace_span[parent_key]

    roots_by_trace: dict[str, set[str]] = defaultdict(set)
    for span in spans:
        if span.parent_span_id is None:
            roots_by_trace[span.trace_id].add(span.span_id)
    if any(len(root_ids) > 1 for root_ids in roots_by_trace.values()):
        raise ValueError("each trace_id must have exactly one root span")

    root_by_trace = {s.trace_id: s for s in spans if s.parent_span_id is None}
    groups: dict[tuple, list[TraceSpan]] = defaultdict(list)
    for span in selected:
        root = root_by_trace.get(span.trace_id)
        request_operation = root.operation_name if root is not None else span.operation_name
        key = (
            span.service_name,
            span.environment,
            request_operation,
            span.model_id,
            span.region,
            span.deployment_version,
        )
        groups[key].append(span)

    results = []
    for key, items in sorted(groups.items()):
        trace_ids = {s.trace_id for s in items}
        roots = [
            s
            for s in selected
            if s.parent_span_id is None
            and s.trace_id in trace_ids
            and (s.service_name, s.environment, s.operation_name, s.region, s.deployment_version)
            == (key[0], key[1], key[2], key[4], key[5])
        ]
        if not roots:
            continue
        citation_spans = [s for s in items if s.citation_valid is not None]
        results.append(
            {
                "service_name": key[0],
                "environment": key[1],
                "operation_name": key[2],
                "model_id": key[3],
                "region": key[4],
                "deployment_version": key[5],
                "window_start": start,
                "window_end": end,
                "scope_key": hashlib.sha256(
                    json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "span_count": len(items),
                "request_count": len(roots),
                "trace_count": len(trace_ids),
                "trace_count_without_root_in_window": len(
                    trace_ids - {s.trace_id for s in roots}
                ),
                "error_rate": sum(s.status != "ok" for s in roots) / len(roots),
                "total_retries": sum(s.retry_count for s in roots),
                "retrying_request_rate": sum(s.retry_count > 0 for s in roots) / len(roots),
                "fallback_rate": sum(s.fallback_used for s in items) / len(items),
                "p95_latency_ms": nearest_rank_p95([s.latency_ms for s in roots]),
                "total_tokens": sum(s.input_tokens + s.output_tokens for s in items),
                "citation_sample_count": len(citation_spans),
                "invalid_citation_rate": (
                    sum(s.citation_valid is False for s in citation_spans) / len(citation_spans)
                    if citation_spans
                    else None
                ),
            }
        )
    if not results:
        raise ValueError("No root request spans found in the requested window")
    return results


def evaluate_alerts(summary: dict, rule: AlertThresholdRule) -> list[AlertEvent]:
    """Evaluate one grouped window; suppress alerts below minimum request volume."""
    if summary["request_count"] < rule.min_request_count:
        return []
    start, end = summary["window_start"], summary["window_end"]
    specs = [
        (
            "HIGH_ERROR_RATE",
            summary["error_rate"],
            rule.max_error_rate,
            "Inspect root request failures and provider error codes",
        ),
        (
            "HIGH_FALLBACK_RATE",
            summary["fallback_rate"],
            rule.max_fallback_rate,
            "Inspect primary deployment health, rate limits, and fallback parity",
        ),
        (
            "HIGH_P95_LATENCY",
            summary["p95_latency_ms"],
            rule.max_p95_latency_ms,
            "Compare operation/model latency and apply an approved mitigation",
        ),
    ]
    if (
        summary["invalid_citation_rate"] is not None
        and summary["citation_sample_count"] >= rule.min_request_count
    ):
        specs.append(
            (
                "INVALID_CITATION_RATE",
                summary["invalid_citation_rate"],
                rule.max_invalid_citation_rate,
                "Contain affected output path and inspect retrieval/citation validation",
            )
        )
    alerts = []
    for code, observed, threshold, action in specs:
        if observed is not None and observed > threshold:
            fingerprint_payload = json.dumps(
                [
                    code,
                    [
                        summary[k]
                        for k in (
                            "service_name",
                            "environment",
                            "operation_name",
                            "model_id",
                            "region",
                            "deployment_version",
                        )
                    ],
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
            alerts.append(
                AlertEvent(
                    scope_key=summary["scope_key"],
                    fingerprint=fingerprint,
                    alert_code=code,
                    severity=rule.severity,
                    observed_value=float(observed),
                    threshold_value=float(threshold),
                    window_start=start,
                    window_end=end,
                    sample_count=int(summary["request_count"]),
                    recommended_action=action,
                )
            )
    return alerts


class AlertLifecycle:
    """In-memory teaching state machine; scope updates to one fully evaluated group/window."""

    def __init__(self):
        self._active: dict[str, AlertEvent] = {}
        self._latest_window: dict[str, tuple[datetime, datetime]] = {}

    def update(
        self,
        evaluated: Iterable[AlertEvent],
        *,
        scope_key: str,
        evaluation_complete: bool = False,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
    ) -> list[AlertEvent]:
        scope_key = scope_key.strip()
        if not scope_key:
            raise ValueError("scope_key must not be blank")
        evaluated_events = list(evaluated)
        fingerprints = [event.fingerprint for event in evaluated_events]
        if len(fingerprints) != len(set(fingerprints)):
            raise ValueError("duplicate alert fingerprints in one evaluation")
        if any(event.state != "firing" for event in evaluated_events):
            raise ValueError("evaluated alert events must be in firing state")
        current = {event.fingerprint: event for event in evaluated_events}
        if any(event.scope_key != scope_key for event in current.values()):
            raise ValueError("all alert events must belong to the evaluated scope")

        event_windows = {(event.window_start, event.window_end) for event in evaluated_events}
        if len(event_windows) > 1:
            raise ValueError("all alert events in one evaluation must share one time window")
        if event_windows:
            event_start, event_end = next(iter(event_windows))
            if window_start is not None and window_start != event_start:
                raise ValueError("window_start does not match evaluated alert events")
            if window_end is not None and window_end != event_end:
                raise ValueError("window_end does not match evaluated alert events")
            window_start, window_end = event_start, event_end
        elif evaluation_complete and (window_start is None or window_end is None):
            raise ValueError(
                "a complete empty evaluation requires explicit window_start and window_end"
            )

        if (window_start is None) != (window_end is None):
            raise ValueError("window_start and window_end must be supplied together")
        if window_start is not None:
            if (
                window_start.tzinfo is None
                or window_start.utcoffset() is None
                or window_end.tzinfo is None
                or window_end.utcoffset() is None
            ):
                raise ValueError("evaluation window timestamps must be timezone-aware")
            window_start = window_start.astimezone(timezone.utc)
            window_end = window_end.astimezone(timezone.utc)
            if window_end <= window_start:
                raise ValueError("window_end must be after window_start")
            previous_window = self._latest_window.get(scope_key)
            if previous_window and (
                window_start < previous_window[0] or window_end < previous_window[1]
            ):
                raise ValueError("out-of-order evaluation window rejected for this scope")
            self._latest_window[scope_key] = (window_start, window_end)

        emitted: list[AlertEvent] = []
        for fingerprint, event in current.items():
            prior = self._active.get(fingerprint)
            if prior is None or prior.state == "resolved":
                self._active[fingerprint] = event
                emitted.append(event)
            elif prior.state == "acknowledged":
                self._active[fingerprint] = event.model_copy(update={"state": "acknowledged"})
            else:
                self._active[fingerprint] = event
        if evaluation_complete:
            for fingerprint, prior in list(self._active.items()):
                if (
                    prior.scope_key == scope_key
                    and fingerprint not in current
                    and prior.state != "resolved"
                ):
                    resolved = prior.model_copy(update={"state": "resolved"})
                    self._active[fingerprint] = resolved
                    emitted.append(resolved)
        return emitted

    def acknowledge(self, fingerprint: str) -> AlertEvent:
        if fingerprint not in self._active or self._active[fingerprint].state == "resolved":
            raise KeyError("active alert fingerprint not found")
        updated = self._active[fingerprint].model_copy(update={"state": "acknowledged"})
        self._active[fingerprint] = updated
        return updated


def build_runbook_template(category: IncidentCategory, owner_role: str) -> IncidentRunbook:
    templates = {
        "provider_outage": (
            ["Check provider status, regional error codes, and recent deployment changes"],
            ["Pause affected route and move traffic only to a health-checked approved deployment"],
            ["Restore primary traffic gradually after provider recovery and validation"],
        ),
        "latency_spike": (
            ["Compare latency by operation, model, region, and deployment"],
            ["Apply approved token/context caps or route to a tested low-latency deployment"],
            ["Ramp traffic back after latency remains within SLO for the recovery window"],
        ),
        "fallback_surge": (
            ["Inspect primary failures, rate limits, retries, and fallback schema parity"],
            ["Cap retries and pause unhealthy experimental routes"],
            ["Restore primary route after health checks and canary validation"],
        ),
        "output_quality": (
            ["Sample affected outputs and identify model, prompt, and retrieval versions"],
            ["Disable affected output path and require human review for consequential actions"],
            ["Re-enable only after offline evaluation and canary quality checks pass"],
        ),
        "citation_integrity": (
            ["Inspect citation coverage, source IDs, retrieval traces, and grounding checks"],
            ["Suppress unsupported answers and route affected cases to human review"],
            ["Restore after citation validation passes on representative test sets"],
        ),
    }
    if category not in templates:
        raise ValueError(f"unsupported incident category: {category}")
    triage, contain, recover = templates[category]
    return IncidentRunbook(
        category=category,
        owner_role=owner_role,
        triage_steps=triage,
        containment_steps=contain,
        recovery_steps=recover,
    )


def build_incident_response_plan(
    *,
    service_name: str,
    incident_id: str,
    alerts: list[AlertEvent],
    category: IncidentCategory,
    owner_role: str,
    created_at: datetime,
) -> IncidentResponsePlan:
    firing_alerts = [alert for alert in alerts if alert.state == "firing"]
    if not firing_alerts:
        raise ValueError("An active incident plan requires at least one firing alert")
    return IncidentResponsePlan(
        incident_id=incident_id,
        service_name=service_name,
        created_at=created_at,
        alerts=firing_alerts,
        runbook=build_runbook_template(category, owner_role),
    )


class RoutingController:
    """Safe deterministic routing abstraction; real adapters must enforce auth and approvals."""

    def __init__(self, primary: str, fallback: str):
        primary = primary.strip()
        fallback = fallback.strip()
        if not primary or not fallback or primary == fallback:
            raise ValueError("distinct non-blank primary and fallback routes are required")
        self.primary, self.fallback, self.active = primary, fallback, primary

    def switch_to_fallback(self, *, fallback_healthy: bool, approved: bool) -> str:
        if not approved:
            raise PermissionError("route change requires explicit approval")
        if not fallback_healthy:
            raise RuntimeError("fallback deployment is not healthy")
        self.active = self.fallback
        return self.active

    def recover_primary(self, *, primary_healthy: bool, approved: bool) -> str:
        if not approved:
            raise PermissionError("route recovery requires explicit approval")
        if not primary_healthy:
            raise RuntimeError("primary deployment is not healthy")
        self.active = self.primary
        return self.active
