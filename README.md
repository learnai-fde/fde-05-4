# fde-05-4: Production Tracing, Alerts & Incident Runbooks

Reference implementation for **FDE Module 05.4 (Production Tracing, Alerts & Incident Runbooks)**.

## What This Covers

- **Trace span summaries & P95 latency (`summarize_spans`, `nearest_rank_p95`):** Aggregates span counts, token usage, error rate, fallback rate, and nearest-rank P95 latency.
- **Threshold alert evaluation (`evaluate_alerts`):** Flags error-rate, fallback-rate, and P95 latency breaches against `AlertThresholdRule`.
- **Incident response runbook assembly (`build_incident_response_plan`):** Pairs live telemetry and alerts with structured triage and rollback steps.

## Setup & Running Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
