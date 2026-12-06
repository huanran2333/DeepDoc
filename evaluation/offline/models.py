"""Strict score contract for current offline evaluation results."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["scored", "not_applicable", "not_measurable", "judge_error", "blocked"]
Method = Literal["rule", "judge", "hybrid"]
CORE_METRICS = (
    "key_fact_score", "citation_precision", "citation_recall",
    "abstention_accuracy", "fabrication_rate",
    "tool_selection_accuracy",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MetricResult(StrictModel):
    value: float | int | None
    numerator: float | int | None = None
    denominator: float | int | None = None
    status: Status
    method: Method
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check(self) -> "MetricResult":
        if (self.status == "scored") != (self.value is not None):
            raise ValueError("Metric value and status disagree")
        if self.denominator is not None and self.denominator < 0:
            raise ValueError("Negative denominator")
        if self.value is not None and not 0 <= self.value <= 1 and not self.details.get("unbounded"):
            raise ValueError("Quality metric outside [0,1]")
        return self


class PassResult(StrictModel):
    status: Literal["pass", "fail", "undetermined"]
    failed_gates: list[str] = Field(default_factory=list)
    undetermined_gates: list[str] = Field(default_factory=list)


class CaseScore(StrictModel):
    schema_version: Literal["e3-score-v1.3"] = "e3-score-v1.3"
    score_id: str
    case_id: str
    category: str | None = None
    run_id: str
    identity: dict[str, Any]
    status: Status
    metrics: dict[str, MetricResult]
    fact_results: list[dict[str, Any]]
    answer_claims: list[dict[str, Any]]
    citation_relations: list[dict[str, Any]]
    boundary_checks: list[dict[str, Any]]
    process_metrics: dict[str, Any]
    performance_metrics: dict[str, Any]
    retrieval_metrics: dict[str, Any]
    judge: dict[str, Any]
    pass_policy: Literal["strict_v13", "task_success_v1", "task_success_v2"] = "strict_v13"
    strict_pass: PassResult | None = None
    pass_result: PassResult = Field(alias="pass")

    @model_validator(mode="after")
    def complete_metrics(self) -> "CaseScore":
        if set(self.metrics) != set(CORE_METRICS):
            raise ValueError("CaseScore metric set does not match its schema version")
        if self.pass_policy in {"task_success_v1", "task_success_v2"} and self.strict_pass is None:
            raise ValueError("Task Success scores must preserve the Strict v1.3 decision")
        return self


def metric(value: float | int | None, *, status: Status | None = None,
           method: Method = "rule", numerator: float | int | None = None,
           denominator: float | int | None = None, **details: Any) -> MetricResult:
    return MetricResult(value=value, status=status or ("scored" if value is not None else "not_measurable"),
                        method=method, numerator=numerator, denominator=denominator, details=details)
