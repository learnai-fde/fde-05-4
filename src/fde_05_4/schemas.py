"""Strict schemas for production-oriented tracing and incident response."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SpanStatus = Literal["ok", "error", "timeout"]
AlertSeverity = Literal["warning", "critical"]
IncidentCategory = Literal[
    "provider_outage",
    "latency_spike",
    "fallback_surge",
    "output_quality",
    "citation_integrity",
]
AlertState = Literal["firing", "acknowledged", "resolved"]


def _non_blank(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be blank")
    return cleaned


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TraceSpan(StrictModel):
    """One span; parent_span_id=None identifies a root/request span."""

    span_id: str = Field(min_length=1)
    trace_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    service_name: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    deployment_version: str = Field(min_length=1)
    operation_name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    region: str = Field(min_length=1)
    timestamp: datetime
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    retry_count: int = 0
    fallback_used: bool = False
    status: SpanStatus = "ok"
    error_type: str | None = None
    citation_valid: bool | None = None

    @field_validator(
        "span_id",
        "trace_id",
        "service_name",
        "environment",
        "deployment_version",
        "operation_name",
        "model_id",
        "region",
    )
    @classmethod
    def validate_strings(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)

    @field_validator("parent_span_id", "error_type")
    @classmethod
    def validate_optional_strings(cls, value: str | None) -> str | None:
        return None if value is None else _non_blank(value, "optional field")

    @field_validator("timestamp")
    @classmethod
    def require_aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(timezone.utc)

    @field_validator("latency_ms")
    @classmethod
    def validate_latency(cls, value: float) -> float:
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        return value

    @field_validator("input_tokens", "output_tokens", "retry_count")
    @classmethod
    def validate_counts(cls, value: int, info) -> int:
        if isinstance(value, bool) or value < 0:
            raise ValueError(f"{info.field_name} must be a non-negative integer")
        return value

    @model_validator(mode="after")
    def validate_error_context(self):
        if self.status != "ok" and not self.error_type:
            raise ValueError("error_type is required for error/timeout spans")
        if self.parent_span_id == self.span_id:
            raise ValueError("a span cannot be its own parent")
        return self


class AlertThresholdRule(StrictModel):
    max_error_rate: float = 0.05
    max_fallback_rate: float = 0.15
    max_p95_latency_ms: float = 2500.0
    max_invalid_citation_rate: float = 0.01
    min_request_count: int = 20
    severity: AlertSeverity = "critical"

    @field_validator("max_error_rate", "max_fallback_rate", "max_invalid_citation_rate")
    @classmethod
    def validate_rates(cls, value: float, info) -> float:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{info.field_name} must be between 0 and 1")
        return value

    @field_validator("max_p95_latency_ms")
    @classmethod
    def validate_latency_cap(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("max_p95_latency_ms must be finite and greater than zero")
        return value

    @field_validator("min_request_count")
    @classmethod
    def validate_min_requests(cls, value: int) -> int:
        if isinstance(value, bool) or value < 1:
            raise ValueError("min_request_count must be a positive integer")
        return value


class AlertEvent(StrictModel):
    scope_key: str = Field(min_length=1)
    fingerprint: str = Field(min_length=1)
    alert_code: str = Field(min_length=1)
    severity: AlertSeverity
    observed_value: float
    threshold_value: float
    window_start: datetime
    window_end: datetime
    sample_count: int = Field(ge=1)
    recommended_action: str = Field(min_length=1)
    state: AlertState = "firing"

    @field_validator("fingerprint", "alert_code", "recommended_action")
    @classmethod
    def validate_text(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)

    @field_validator("observed_value", "threshold_value")
    @classmethod
    def validate_values(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("alert values must be finite and non-negative")
        return value

    @field_validator("scope_key")
    @classmethod
    def validate_scope_key(cls, value: str) -> str:
        return _non_blank(value, "scope_key")

    @field_validator("window_start", "window_end")
    @classmethod
    def normalize_window_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("alert window timestamps must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_window(self):
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        return self


class IncidentRunbook(StrictModel):
    """Reusable response template, not evidence that an incident is active."""

    category: IncidentCategory
    owner_role: str = Field(min_length=1)
    triage_steps: list[str] = Field(min_length=1)
    containment_steps: list[str] = Field(min_length=1)
    recovery_steps: list[str] = Field(min_length=1)

    @field_validator("owner_role")
    @classmethod
    def validate_owner(cls, value: str) -> str:
        return _non_blank(value, "owner_role")

    @field_validator("triage_steps", "containment_steps", "recovery_steps")
    @classmethod
    def validate_steps(cls, values: list[str]) -> list[str]:
        cleaned = [_non_blank(step, "runbook step") for step in values]
        if not cleaned:
            raise ValueError("runbook steps must not be empty")
        return cleaned


class IncidentResponsePlan(StrictModel):
    """An active plan is created only when at least one alert is firing."""

    incident_id: str = Field(min_length=1)
    service_name: str = Field(min_length=1)
    created_at: datetime
    alerts: list[AlertEvent] = Field(min_length=1)
    runbook: IncidentRunbook

    @field_validator("incident_id", "service_name")
    @classmethod
    def validate_header(cls, value: str, info) -> str:
        return _non_blank(value, info.field_name)

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def require_firing_alerts(self):
        if any(alert.state != "firing" for alert in self.alerts):
            raise ValueError("incident response plans may contain firing alerts only")
        return self
