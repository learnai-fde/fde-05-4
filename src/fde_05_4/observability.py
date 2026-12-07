"""Production tracing summaries, threshold alert evaluation, and incident runbook builder."""

from __future__ import annotations

import math
from fde_05_4.schemas import (
    AlertEvent,
    AlertThresholdRule,
    IncidentCategory,
    IncidentResponsePlan,
    IncidentRunbook,
    TraceSpan,
)


def nearest_rank_p95(values: list[float]) -> float:
    """Compute nearest-rank P95 over non-empty finite non-negative floats."""
    if not values:
        raise ValueError("values must not be empty")
    cleaned: list[float] = []
    for raw in values:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError("latency values must be finite numbers, not bool")
        num = float(raw)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError("latency values must be non-negative finite numbers")
        cleaned.append(num)
    ordered = sorted(cleaned)
    rank = max(1, math.ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def summarize_spans(spans: list[TraceSpan]) -> dict[str, float | int]:
    """Aggregate span counts, error rate, fallback rate, P95 latency, and token totals."""
    if not spans:
        raise ValueError("At least one TraceSpan is required")

    count = len(spans)
    failed = sum(1 for span in spans if span.status != "ok")
    fallbacks = sum(1 for span in spans if span.fallback_used)
    total_tokens = sum(span.input_tokens + span.output_tokens for span in spans)
    p95_ms = nearest_rank_p95([span.latency_ms for span in spans])

    return {
        "span_count": count,
        "error_rate": failed / count,
        "fallback_rate": fallbacks / count,
        "p95_latency_ms": p95_ms,
        "total_tokens": total_tokens,
    }


def evaluate_alerts(
    summary: dict[str, float | int],
    rule: AlertThresholdRule,
) -> list[AlertEvent]:
    """Evaluate error rate, fallback rate, and P95 latency against threshold rules."""
    error_rate = float(summary["error_rate"])
    fallback_rate = float(summary["fallback_rate"])
    p95_latency_ms = float(summary["p95_latency_ms"])

    alerts: list[AlertEvent] = []
    if error_rate > rule.max_error_rate:
        alerts.append(
            AlertEvent(
                alert_code="HIGH_ERROR_RATE",
                severity=rule.severity,
                observed_value=error_rate,
                threshold_value=rule.max_error_rate,
                recommended_action="Switch to healthy fallback model deployment and inspect error traces",
            )
        )
    if fallback_rate > rule.max_fallback_rate:
        alerts.append(
            AlertEvent(
                alert_code="HIGH_FALLBACK_RATE",
                severity=rule.severity,
                observed_value=fallback_rate,
                threshold_value=rule.max_fallback_rate,
                recommended_action="Check primary provider availability and rate limits",
            )
        )
    if p95_latency_ms > rule.max_p95_latency_ms:
        alerts.append(
            AlertEvent(
                alert_code="HIGH_P95_LATENCY",
                severity=rule.severity,
                observed_value=p95_latency_ms,
                threshold_value=rule.max_p95_latency_ms,
                recommended_action="Route to faster model tier and enforce stricter output token caps",
            )
        )
    return alerts


def build_incident_response_plan(
    service_name: str,
    incident_id: str,
    category: IncidentCategory,
    owner_role: str,
    spans: list[TraceSpan],
    rule: AlertThresholdRule,
) -> IncidentResponsePlan:
    """Build a complete incident response plan with telemetry summary, alerts, and runbook."""
    summary = summarize_spans(spans)
    alerts = evaluate_alerts(summary, rule)

    if category == "provider_outage":
        triage_steps = [
            "Filter recent spans by model_id and region to confirm upstream error/timeout clustering",
            "Verify provider status and error codes without logging raw customer payloads",
        ]
        rollback_steps = [
            "Shift traffic to approved secondary region/model deployment",
            "Keep human approval mandatory on external write or ledger actions",
        ]
    elif category == "latency_spike":
        triage_steps = [
            "Compare P95 and median latency across prompt sizes and retrieval steps",
            "Check whether slow spans correlate with large context payloads or retries",
        ]
        rollback_steps = [
            "Enable fast-tier model routing and cap max output tokens",
            "Temporarily lower top-k retrieval chunk count until P95 recovers",
        ]
    else:
        triage_steps = [
            "Inspect fallback_used spans to identify why primary model calls failed or timed out",
            "Confirm fallback model schema strictness and token budget guardrails",
        ]
        rollback_steps = [
            "Pin deterministic/safe fallback configuration and pause risky experimental routing",
            "Confirm error and fallback rates drop below threshold across two consecutive windows",
        ]

    runbook = IncidentRunbook(
        incident_id=incident_id,
        category=category,
        owner_role=owner_role,
        triage_steps=triage_steps,
        rollback_steps=rollback_steps,
    )

    return IncidentResponsePlan(
        service_name=service_name,
        span_count=int(summary["span_count"]),
        error_rate=float(summary["error_rate"]),
        fallback_rate=float(summary["fallback_rate"]),
        p95_latency_ms=float(summary["p95_latency_ms"]),
        total_tokens=int(summary["total_tokens"]),
        alerts=alerts,
        runbook=runbook,
    )
