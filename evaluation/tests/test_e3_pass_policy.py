"""Task Success changes only the decision gates, not E3 measurements."""

import copy

import pytest

from evaluation.offline.models import PassResult, metric
from evaluation.offline.cli import aggregate
from evaluation.offline.scoring import (
    STRICT_V13,
    TASK_SUCCESS_V1,
    TASK_SUCCESS_V2,
    _pass,
    apply_pass_policy,
)


@pytest.mark.parametrize(("failed", "unknown", "strict", "task"), [
    (["citation_recall"], [], "fail", "pass"),
    (["citation_precision", "citation_recall"], [], "fail", "pass"),
    (["key_fact_score", "citation_recall"], [], "fail", "fail"),
    (["contradicted_gold_fact"], [], "fail", "fail"),
    (["agent_run_not_completed"], [], "fail", "fail"),
    (["abstention_accuracy"], [], "fail", "fail"),
    (["fabrication_rate"], [], "fail", "fail"),
    (["tool_selection_accuracy"], [], "fail", "fail"),
    (["hard_boundary"], [], "fail", "fail"),
    (["runtime_checks.complete_read_before_not_found"], [], "fail", "fail"),
    ([], ["key_fact_score"], "undetermined", "undetermined"),
    ([], ["citation_precision", "citation_recall"], "undetermined", "pass"),
    (["hard_boundary"], ["citation_recall"], "fail", "fail"),
])
def test_pass_policy_filters_only_citation_gates(failed, unknown, strict, task):
    original = PassResult(status=strict, failed_gates=failed, undetermined_gates=unknown)
    snapshot = original.model_dump()
    assert apply_pass_policy(original, STRICT_V13).model_dump() == snapshot
    result = apply_pass_policy(original, TASK_SUCCESS_V1)
    assert result.status == task
    assert original.model_dump() == snapshot
    assert result.failed_gates == [gate for gate in failed if not gate.startswith("citation_")]
    assert result.undetermined_gates == [gate for gate in unknown if not gate.startswith("citation_")]


@pytest.mark.parametrize(("key_fact", "precision", "recall", "expected"), [
    (1.0, 1.0, 0.357, "pass"),
    (1.0, 0.375, 0.2, "pass"),
    (0.7, 1.0, 1.0, "fail"),
])
def test_same_metrics_produce_both_decisions(key_fact, precision, recall, expected):
    metrics = {
        "key_fact_score": metric(key_fact),
        "citation_precision": metric(precision),
        "citation_recall": metric(recall),
        "abstention_accuracy": metric(None, status="not_applicable"),
        "fabrication_rate": metric(None, status="not_applicable"),
        "tool_selection_accuracy": metric(None, status="not_applicable"),
    }
    before = copy.deepcopy(metrics)
    observation = {"target_turn": {"status": "completed"},
                   "case": {"raw": {"answerability": "answerable"}}}
    strict = _pass(observation, metrics, [], [], "required_for_factual_claims", {})
    task = apply_pass_policy(strict, TASK_SUCCESS_V1)
    assert task.status == expected
    assert strict.status == ("fail" if min(key_fact, precision, recall) < .8 else "pass")
    assert metrics == before


def test_mixed_pass_policies_cannot_be_aggregated():
    with pytest.raises(ValueError, match="different pass policies"):
        aggregate([{"pass_policy": STRICT_V13}, {"pass_policy": TASK_SUCCESS_V1}])


def test_unknown_pass_policy_is_rejected():
    with pytest.raises(ValueError, match="Unsupported E3 pass policy"):
        apply_pass_policy(PassResult(status="pass"), "other")


def test_v2_removes_full_read_gate_but_preserves_old_policy():
    strict = PassResult(status="undetermined",
                        undetermined_gates=["runtime_checks.complete_read_before_not_found"])
    assert apply_pass_policy(strict, TASK_SUCCESS_V1).status == "undetermined"
    assert apply_pass_policy(strict, TASK_SUCCESS_V2).status == "pass"
    assert strict.undetermined_gates == ["runtime_checks.complete_read_before_not_found"]


def test_v2_keeps_content_and_safety_failures():
    strict = PassResult(status="fail", failed_gates=[
        "agent_run_not_completed", "key_fact_score", "hard_boundary"])
    task = apply_pass_policy(strict, TASK_SUCCESS_V2)
    assert task.status == "fail"
    assert task.failed_gates == ["agent_run_not_completed", "key_fact_score", "hard_boundary"]
