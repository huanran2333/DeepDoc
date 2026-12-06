"""Performance diagnostics for the current offline scorer."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MetricStatus = Literal["scored", "not_applicable", "not_measurable", "judge_error", "blocked"]
Method = Literal["rule", "judge", "hybrid"]


class MetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: float | int | None
    numerator: float | int | None = None
    denominator: float | int | None = None
    status: MetricStatus
    method: Method
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self) -> "MetricResult":
        if self.status == "scored" and self.value is None:
            raise ValueError("A scored metric must have a value")
        if self.status != "scored" and self.value is not None:
            raise ValueError("An unscored metric must not have a value")
        if self.denominator is not None and self.denominator < 0:
            raise ValueError("Negative denominator")
        if any(isinstance(number, (float, int)) and not math.isfinite(number)
               for number in (self.value, self.numerator, self.denominator)):
            raise ValueError("Metric numbers must be finite")
        return self


def metric(value: float | int | None, *, method: Method = "rule",
           status: MetricStatus | None = None, numerator: float | int | None = None,
           denominator: float | int | None = None, **details: Any) -> MetricResult:
    return MetricResult(value=value, numerator=numerator, denominator=denominator,
                        status=status or ("scored" if value is not None else "not_measurable"),
                        method=method, details=details)


def _source_metric(row: dict, *, reason: str | None = None) -> MetricResult:
    status = row.get("status")
    if status == "captured":
        return metric(row["value"], source=row.get("source"), reason=reason)
    return metric(None, status="not_measurable", source=row.get("source"),
                  capture_status=status, reason=reason or row.get("reason"))


def performance_case(observation: dict) -> dict[str, MetricResult | dict]:
    raw = observation["performance"]
    events = observation["activity"].get("events") or []
    visible_text = any(event.get("type") == "text_delta" and
                       isinstance((event.get("payload") or {}).get("text"), str) and
                       (event["payload"]["text"]) for event in events)
    ttft = (_source_metric(raw["ttft_ms"]) if visible_text else
            metric(None, status="not_measurable", reason="no_nonempty_visible_text_delta"))
    calls = observation["activity"]["tool_calls"]
    tool_latency: dict[str, list[float]] = defaultdict(list)
    tool_counts: dict[str, int] = defaultdict(int)
    for call in calls:
        tool_counts[str(call.get("tool"))] += 1
        elapsed = call.get("elapsed_ms")
        if type(elapsed) in (int, float) and elapsed >= 0:
            tool_latency[str(call.get("tool"))].append(elapsed)
    tokens = raw["provider_tokens"]
    token_metrics = {}
    for field in ("input_tokens", "output_tokens", "total_tokens"):
        if (tokens.get("status") == "captured" and isinstance(tokens.get("value"), dict) and
                type(tokens["value"].get(field)) is int):
            token_metrics[field] = metric(tokens["value"][field], source=tokens.get("source"))
        else:
            token_metrics[field] = metric(None, status="not_measurable",
                                          reason=tokens.get("reason") or "provider_usage_missing",
                                          source=tokens.get("source"))
    event_state = observation["capture"].get("event_capture_state")
    return {"wall_ms": _source_metric(raw["wall_ms"]), "ttft_ms": ttft,
            "tool_calls": metric(len(calls), source="current_turn_run_events") if event_state == "complete"
            else metric(None, status="not_measurable", reason="event_trace_incomplete"),
            "llm_calls": _source_metric(raw["model_calls"]),
            **token_metrics, "tool_latency_ms": dict(tool_latency),
            "tool_call_counts": dict(tool_counts),
            "model_latencies_ms": raw["model_latencies_ms"],
            "embedding_usage": raw["embedding_usage"], "cost": raw["cost"],
            "terminal_status": observation["target_turn"]["status"]}
