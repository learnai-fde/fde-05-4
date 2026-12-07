"""Strict Pydantic v2 schemas for trace spans, alert rules, and incident runbooks."""

from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SpanStatus = Literal["ok", "error", "timeout"]
AlertSeverity = Literal["warning", "critical"]
IncidentCategory = Literal["provider_outage", "latency_spike", "fallback_surge"]


def _require_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    return cleaned


def _require_non_negative_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_finite_non_negative(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, not bool")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return numeric


class TraceSpan(BaseModel):
    """Single observed execution span across model or workflow steps."""

    model_config = ConfigDict(extra="forbid", strict=True)

    span_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    operation_name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    fallback_used: bool = False
    status: SpanStatus = "ok"

    @field_validator("span_id", "trace_id", "operation_name", "model_id", "region")
    @classmethod
    def _validate_strings(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("latency_ms")
    @classmethod
    def _validate_latency(cls, value: float) -> float:
        return _require_finite_non_negative(value, "latency_ms")

    @field_validator("input_tokens", "output_tokens")
    @classmethod
    def _validate_tokens(cls, value: int, info) -> int:
        return _require_non_negative_int(value, info.field_name)


class AlertThresholdRule(BaseModel):
    """Threshold policy for error rate, fallback rate, and P95 latency."""

    model_config = ConfigDict(extra="forbid", strict=True)

    max_error_rate: float = 0.05
    max_fallback_rate: float = 0.15
    max_p95_latency_ms: float = 2500.0
    severity: AlertSeverity = "critical"

    @field_validator("max_error_rate", "max_fallback_rate")
    @classmethod
    def _validate_rates(cls, value: float, info) -> float:
        numeric = _require_finite_non_negative(value, info.field_name)
        if numeric > 1.0:
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0")
        return numeric

    @field_validator("max_p95_latency_ms")
    @classmethod
    def _validate_latency_cap(cls, value: float) -> float:
        numeric = _require_finite_non_negative(value, "max_p95_latency_ms")
        if numeric <= 0.0:
            raise ValueError("max_p95_latency_ms must be greater than 0")
        return numeric


class AlertEvent(BaseModel):
    """Triggered operational alert with observed vs. threshold context."""

    model_config = ConfigDict(extra="forbid", strict=True)

    alert_code: str = Field(min_length=1)
    severity: AlertSeverity
    observed_value: float
    threshold_value: float
    recommended_action: str = Field(min_length=1)

    @field_validator("alert_code", "recommended_action")
    @classmethod
    def _validate_alert_strings(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("observed_value", "threshold_value")
    @classmethod
    def _validate_alert_values(cls, value: float, info) -> float:
        return _require_finite_non_negative(value, info.field_name)


class IncidentRunbook(BaseModel):
    """Step-by-step response procedure for a specific incident class."""

    model_config = ConfigDict(extra="forbid", strict=True)

    incident_id: str = Field(min_length=1)
    category: IncidentCategory
    owner_role: str = Field(min_length=1)
    triage_steps: list[str] = Field(min_length=1)
    rollback_steps: list[str] = Field(min_length=1)

    @field_validator("incident_id", "owner_role")
    @classmethod
    def _validate_header_fields(cls, value: str, info) -> str:
        return _require_non_blank(value, info.field_name)

    @field_validator("triage_steps", "rollback_steps")
    @classmethod
    def _validate_step_lists(cls, values: list[str], info) -> list[str]:
        return [_require_non_blank(step, info.field_name) for step in values]


class IncidentResponsePlan(BaseModel):
    """Combined telemetry summary, active alerts, and runbook for incident response."""

    model_config = ConfigDict(extra="forbid", strict=True)

    service_name: str = Field(min_length=1)
    span_count: int = Field(ge=0)
    error_rate: float = Field(ge=0.0, le=1.0)
    fallback_rate: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    alerts: list[AlertEvent] = Field(default_factory=list)
    runbook: IncidentRunbook

    @field_validator("service_name")
    @classmethod
    def _validate_service(cls, value: str) -> str:
        return _require_non_blank(value, "service_name")

    @model_validator(mode="after")
    def _validate_metrics_finite(self):
        for field_name in ("error_rate", "fallback_rate", "p95_latency_ms"):
            val = getattr(self, field_name)
            if not math.isfinite(val):
                raise ValueError(f"{field_name} must be finite")
        return self
