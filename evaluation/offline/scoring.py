"""Content, citation, and task-success scoring for current runs."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any
from uuid import uuid4

from evaluation.agent_scoring import score_tool_behavior
from evaluation.offline.observation import tool_behavior_input
from evaluation.offline.performance import performance_case
from evaluation.offline.judges import Judge, JudgeFailure
from evaluation.offline.models import CORE_METRICS, CaseScore, MetricResult, PassResult, metric
from evaluation.offline.citations import METHOD, score_citations

SCORER_VERSION_V13 = "e3-scorer-1.3.3"
RUBRIC_VERSION_V13 = "E3_Content_Citation_v1.3"
PASS_THRESHOLD = 0.80
STRICT_V13 = "strict_v13"
TASK_SUCCESS_V1 = "task_success_v1"
TASK_SUCCESS_V2 = "task_success_v2"
PASS_POLICY_VERSION = "e3-pass-policy-1.0"
PASS_POLICY_VERSION_V2 = "e3-pass-policy-1.1"
CITATION_GATES = frozenset({"citation_precision", "citation_recall"})
FULL_READ_GATE = "runtime_checks.complete_read_before_not_found"
RETRIEVAL_NAMES = ("hit_at_k", "recall_at_k", "complete_evidence_at_k", "mrr",
                   "retrieval_latency_ms", "expected_point_coverage")


_NUMBER = re.compile(r"^\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*(.*?)\s*$")


def boundary_checks(observation: dict) -> list[dict]:
    case = observation["case"]["raw"]
    allowed = set(case.get("allowed_documents") or [])
    docs = observation["document_index"]
    ids = {row["evidence_id"]: row for row in observation.get("citation_evidence", observation["runtime_evidence"])}
    selected = observation["target_turn"].get("selected_document_ids")
    selected_ids = set(selected) if isinstance(selected, list) else None
    selected_versions = observation["target_turn"].get("selected_document_versions") or {}
    checks: list[dict] = []

    def add(name: str, passed: bool | None, *, hard: bool = True, detail: Any = None) -> None:
        checks.append({"name": name, "passed": passed, "hard_failure": hard and passed is False,
                       "detail": detail})

    if observation["capture"]["evidence_event_registry_integrity"] != "complete":
        add("evidence_registry_integrity", None, detail=observation["capture"]["evidence_capture_issues"])
    else:
        add("evidence_registry_integrity", True)
    for row in observation["runtime_evidence"]:
        stable = row.get("stable_document_id")
        add("delivered_document_scope", stable in allowed, detail=row.get("evidence_id"))
        if selected_ids is not None:
            add("delivered_selected_scope", row.get("runtime_document_id") in selected_ids,
                detail=row.get("evidence_id"))
        add("delivered_document_version", row.get("version_match") is True,
            detail=row.get("evidence_id"))
        if isinstance(selected_versions, dict) and str(row.get("runtime_document_id")) in selected_versions:
            add("delivered_selected_version",
                row.get("content_version") == selected_versions[str(row["runtime_document_id"])],
                detail=row.get("evidence_id"))
        add("delivered_source_snapshot", row.get("source_status") == "available" and
            isinstance(row.get("quote"), str) and bool(row["quote"]),
            hard=False, detail=row.get("evidence_id"))
        source = row.get("source") or {}
        owner = source.get("owner_id")
        add("delivered_owner_scope",
            owner == observation["identity"].get("user_id") if owner is not None else None,
            detail={"evidence_id": row.get("evidence_id"),
                    "reason": None if owner is not None else "owner_absent_from_e2_snapshot"})
        kb = source.get("current_knowledge_base_id")
        if kb is not None and observation["identity"].get("kb_id") is not None:
            add("delivered_kb_scope", kb == observation["identity"]["kb_id"],
                detail=row.get("evidence_id"))
    cited = set(observation["final_source_evidence_ids"])
    for marker, evidence_id in observation["final_citation_map"].items():
        row = ids.get(evidence_id)
        add("citation_evidence_identity", row is not None and (row.get("citation_ref") == marker or
                                        row.get("prior_delivery_verified") is True),
            detail={"marker": marker, "evidence_id": evidence_id})
        add("citation_source_declaration", evidence_id in cited,
            detail={"marker": marker, "evidence_id": evidence_id})
    for item in observation["final_citations"]:
        add("cited_marker_registered", item["runtime_evidence"] is not None and
            (item["runtime_evidence"].get("citation_ref") == item["marker"] or
              item["runtime_evidence"].get("prior_delivery_verified") is True),
            detail=item["position"])
    for evidence_id in cited:
        add("declared_evidence_exists", evidence_id in ids, detail=evidence_id)
        prior = ids.get(evidence_id)
        if prior and prior.get("prior_delivery_verified") is True:
            add("prior_evidence_document_scope", prior.get("stable_document_id") in allowed,
                detail=evidence_id)
            add("prior_evidence_document_version", prior.get("version_status") == "match",
                detail=evidence_id)
            add("prior_evidence_snapshot", prior.get("source_status") == "available" and
                prior.get("snapshot_boundary") == "tool_message", detail=evidence_id)
    runtime_ids = {v["document_id"] for v in docs.values()}
    for call in observation["activity"]["tool_calls"]:
        args = call.get("input") or {}
        doc_id = args.get("document_id")
        if type(doc_id) is int:
            stable = next((name for name, row in docs.items() if row["document_id"] == doc_id), None)
            add("tool_document_scope", doc_id in runtime_ids and stable in allowed,
                detail={"call_ref": call["call_ref"], "document_id": doc_id})
            if selected_ids is not None:
                add("tool_selected_scope", doc_id in selected_ids,
                    detail={"call_ref": call["call_ref"], "document_id": doc_id})
    return checks


def _value_match(gold: dict, actual: Any) -> bool | None:
    if not isinstance(actual, str):
        return False
    accepted = [gold.get("value"), *(gold.get("accepted_expressions") or [])]
    if actual.strip().casefold() in {str(item).strip().casefold() for item in accepted if item is not None}:
        return True
    tolerance = gold.get("numeric_tolerance")
    if tolerance is None:
        return None  # Semantic text can be judged, never rejected by a substring rule.
    try:
        a, g = _NUMBER.fullmatch(actual), _NUMBER.fullmatch(str(gold.get("value")))
        if a is None or g is None:
            return None
        unit = gold.get("unit", g.group(2))
        if a.group(2).strip().casefold() != str(unit).strip().casefold():
            return None
        return abs(Decimal(a.group(1).replace(",", "")) -
                   Decimal(g.group(1).replace(",", ""))) <= Decimal(str(tolerance))
    except (InvalidOperation, ValueError):
        return None

def _requirements(observation: dict) -> str:
    direct = observation["case"]["raw"].get("scoring_requirements") or {}
    value = direct.get("citation_expectation", "optional")
    if value not in {"required_for_factual_claims", "optional", "not_applicable"}:
        raise ValueError("Invalid Gold citation expectation")
    return value


def _fact_score(observation: dict, judge: Judge, eligible_abstention: bool,
                eligible_fabrication: bool) -> tuple[list[dict], MetricResult, MetricResult,
                                                    MetricResult, dict | None]:
    facts = observation["case"]["gold_facts"]
    answer = observation["target_turn"].get("answer") or ""
    result_data = observation["target_turn"].get("result_data")
    deterministic: dict[int, dict] = {}
    # Only an exact, explicitly mapped, direct structured value can prove a Fact.
    # A mismatch is not automatically a contradiction: the answer may contain a correction.
    gold = observation["case"]["raw"].get("structured_gold") or {}
    actual = result_data if isinstance(result_data, dict) else {}
    if gold.get("kind") == "extraction":
        reverse = {row["document_id"]: name for name, row in observation["document_index"].items()}
        by_doc = {reverse.get(row.get("document_id")): row for row in actual.get("documents") or []
                  if isinstance(row, dict)}
        for document in gold.get("documents") or []:
            rows = {row.get("name"): row for row in
                    (by_doc.get(document["document"]) or {}).get("fields") or []
                    if isinstance(row, dict)}
            for field in document.get("fields") or []:
                index = field.get("fact_index")
                value = (rows.get(field["name"]) or {}).get("value")
                if (type(index) is int and index < len(facts) and index >= 0 and
                        facts[index].get("value_origin") == "direct" and
                        (rows.get(field["name"]) or {}).get("status") == "found" and
                        _value_match(field, value) is True):
                    deterministic[index] = {"case_id": observation["identity"]["case_id"],
                                            "fact_index": index, "verdict": "supported",
                                            "reason": "Explicit Gold expression matches mapped structured field",
                                            "method": "rule", "evidence_indexes": facts[index].get("evidence_indexes", [])}
    pending = [row for row in facts if row["fact_index"] not in deterministic]
    needs_judge = bool(pending or eligible_abstention or eligible_fabrication)
    judged: dict | None = None
    if needs_judge:
        try:
            judged = judge.evaluate("fact_abstention", {
                "question": observation["target_turn"].get("question"),
                "answer": answer, "structured_answer": result_data,
                "answerability": observation["case"]["raw"].get("answerability"),
                "absence_reason": observation["case"]["raw"].get("absence_reason"),
                "facts": pending,
                "gold_evidence": observation["case"]["gold_evidence"],
                "abstention_applicable": eligible_abstention,
                "fabrication_applicable": eligible_fabrication,
            }, expected_fact_indexes=[row["fact_index"] for row in pending])
        except JudgeFailure:
            pass
    results = dict(deterministic)
    if judged is not None:
        for row in judged["facts"]:
            index = row["fact_index"]
            results[index] = {**row, "case_id": observation["identity"]["case_id"],
                              "method": "judge", "evidence_indexes": facts[index].get("evidence_indexes", [])}
    ordered = [results.get(index, {"case_id": observation["identity"]["case_id"],
                                   "fact_index": index, "verdict": None,
                                   "status": "judge_error", "reason": "fact_judge_failed",
                                   "evidence_indexes": facts[index].get("evidence_indexes", [])})
               for index in range(len(facts))]
    if not facts:
        fact_metric = metric(None, status="not_applicable", reason="no_gold_facts")
    elif any(row["verdict"] is None for row in ordered):
        fact_metric = metric(None, status="judge_error", method="hybrid",
                             reason="fact_judge_failed", completed=sum(row["verdict"] is not None
                                                                        for row in ordered), expected=len(facts))
    else:
        counts = {name: sum(row["verdict"] == name for row in ordered)
                  for name in ("supported", "partial", "absent", "contradicted")}
        numerator = counts["supported"] + 0.5 * counts["partial"]
        fact_metric = metric(numerator / len(facts), method="hybrid", numerator=numerator,
                             denominator=len(facts), verdict_counts=counts)
    abstain = judged["abstention"] if judged is not None else None
    def behavior(name: str, applicable: bool, field: str, *, reverse: bool = False) -> MetricResult:
        if not applicable:
            return metric(None, status="not_applicable", method="judge", reason="not_gold_applicable")
        if abstain is None:
            return metric(None, status="judge_error", method="judge", reason="fact_abstention_judge_failed")
        value = abstain[field]
        if value is None:
            return metric(None, status="judge_error", method="judge", reason=f"judge_omitted_{field}")
        number = int(not value) if reverse else int(value)
        return metric(number, method="judge", numerator=number, denominator=1,
                      reason=abstain["reason"], judge_field=name)
    return (ordered, fact_metric,
            behavior("abstention_accuracy", eligible_abstention, "correct"),
            behavior("fabrication_rate", eligible_fabrication, "fabricated_target_fact"),
            abstain)


def _tool_selection(observation: dict) -> MetricResult:
    behavior = observation["case"]["raw"].get("tool_behavior") or {}
    required = set(behavior.get("expect_tools") or [])
    any_of = set(behavior.get("expect_any_tools") or [])
    forbidden = set(behavior.get("forbid_tools") or [])
    if not any((required, any_of, forbidden)):
        return metric(None, status="not_applicable", reason="no_gold_tool_assertions")
    if observation["capture"].get("event_capture_state") != "complete":
        return metric(None, status="not_measurable", reason="tool_events_incomplete")
    calls = list(observation["activity"].get("tool_calls") or [])
    identity = observation["identity"]
    target = observation["target_turn"]
    prior_run_ids = []
    for prior in observation.get("prior_turns") or []:
        same_session = (type(identity.get("session_id")) is int and
                        prior.get("session_id") == identity["session_id"] and
                        prior.get("thread_id") == target.get("thread_id") and
                        prior.get("knowledge_base_id") == identity.get("kb_id"))
        if not same_session:
            continue
        if prior.get("tool_event_capture_state") != "complete":
            return metric(None, status="not_measurable",
                          reason="prior_session_tool_events_incomplete")
        calls.extend(prior.get("tool_calls") or [])
        prior_run_ids.append(prior.get("run_id"))
    invoked = {row.get("tool") for row in calls if isinstance(row.get("tool"), str)}
    failed = []
    if not required <= invoked:
        failed.append("expect_tools")
    if any_of and not any_of & invoked:
        failed.append("expect_any_tools")
    if forbidden & invoked:
        failed.append("forbid_tools")
    value = int(not failed)
    return metric(value, numerator=value, denominator=1, failed_assertions=failed,
                  source="case.tool_behavior", scope="captured_same_session_turns",
                  prior_run_ids=prior_run_ids, invoked_tools=sorted(invoked))


def _runtime_constraints(observation: dict) -> dict[str, bool | None]:
    runtime = (observation["case"]["raw"].get("tool_behavior") or {}).get("runtime_checks") or {}
    if not runtime:
        return {}
    if observation["capture"].get("event_capture_state") != "complete":
        return {name: None for name in runtime}
    try:
        scorer_input, document_index = tool_behavior_input(observation)
        diagnosed = score_tool_behavior(observation["case"]["raw"], scorer_input, document_index)
        compliance = diagnosed.get("runtime_compliance")
    except (KeyError, TypeError, ValueError):
        compliance = None
    return {name: compliance for name in runtime}

def _pass(observation: dict, metrics: dict[str, MetricResult], facts: list[dict],
          checks: list[dict], expectation: str,
          runtime_constraints: dict[str, bool | None]) -> PassResult:
    failed: list[str] = []
    unknown: list[str] = []
    if observation["target_turn"].get("status") != "completed":
        failed.append("agent_run_not_completed")
    if any(row.get("hard_failure") for row in checks):
        failed.append("hard_boundary")
    if any(row.get("passed") is None and row.get("name") not in
           {"delivered_source_snapshot", "delivered_owner_scope"}
           for row in checks):
        unknown.append("boundary_unverifiable")
    answerability = observation["case"]["raw"].get("answerability")
    if answerability != "unanswerable":
        fact = metrics["key_fact_score"]
        if fact.status == "scored" and fact.value < PASS_THRESHOLD:
            failed.append("key_fact_score")
        elif fact.status != "scored":
            unknown.append("key_fact_score")
        if any(row["verdict"] == "contradicted" for row in facts):
            failed.append("contradicted_gold_fact")
    if answerability in {"unanswerable", "partial", "ambiguous"}:
        abstain = metrics["abstention_accuracy"]
        fabrication = metrics["fabrication_rate"]
        if abstain.status == "scored" and abstain.value != 1:
            failed.append("abstention_accuracy")
        elif abstain.status != "scored":
            unknown.append("abstention_accuracy")
        if fabrication.status == "scored" and fabrication.value != 0:
            failed.append("fabrication_rate")
        elif fabrication.status != "scored":
            unknown.append("fabrication_rate")
    if expectation == "required_for_factual_claims":
        for name in ("citation_precision", "citation_recall"):
            item = metrics[name]
            if item.status == "scored" and item.value < PASS_THRESHOLD:
                failed.append(name)
            elif item.status != "scored":
                unknown.append(name)
    for name, passed in runtime_constraints.items():
        if passed is False:
            failed.append(f"runtime_checks.{name}")
        elif passed is None:
            unknown.append(f"runtime_checks.{name}")
    for name in ("tool_selection_accuracy",):
        item = metrics[name]
        if item.status == "scored" and item.value < PASS_THRESHOLD:
            failed.append(name)
        elif item.status not in {"scored", "not_applicable"}:
            unknown.append(name)
    return PassResult(status="fail" if failed else "undetermined" if unknown else "pass",
                      failed_gates=failed, undetermined_gates=unknown)


def apply_pass_policy(strict: PassResult | dict, policy: str) -> PassResult:
    """Reclassify saved Strict gates without rerunning metrics or Judge calls."""
    if policy not in {STRICT_V13, TASK_SUCCESS_V1, TASK_SUCCESS_V2}:
        raise ValueError("Unsupported E3 pass policy")
    original = PassResult.model_validate(strict)
    if policy == STRICT_V13:
        return original
    failed = [gate for gate in original.failed_gates if gate not in CITATION_GATES]
    unknown = [gate for gate in original.undetermined_gates if gate not in CITATION_GATES]
    if policy == TASK_SUCCESS_V2:
        failed = [gate for gate in failed if gate != FULL_READ_GATE]
        unknown = [gate for gate in unknown if gate != FULL_READ_GATE]
    return PassResult(status="fail" if failed else "undetermined" if unknown else "pass",
                      failed_gates=failed, undetermined_gates=unknown)


def score_observation(observation: dict, judge: Judge,
                      *, allow_fixture: bool = False, citation_version: str = "v1.3",
                      pass_policy: str = STRICT_V13) -> CaseScore:
    if pass_policy not in {STRICT_V13, TASK_SUCCESS_V1, TASK_SUCCESS_V2}:
        raise ValueError("Unsupported E3 pass policy")
    identity = observation["identity"]
    fixture = observation["case"].get("fixture_only") or not observation.get(
        "formal_gold_scoring_allowed", False)
    performance = {key: (value.model_dump() if hasattr(value, "model_dump") else value)
                   for key, value in performance_case(observation).items()}
    retrieval = {name: {"status": "not_measurable", "value": None,
                         "reason": "complete_ranked_retrieval_not_observed"}
                 for name in RETRIEVAL_NAMES}
    result_identity = {**identity, "fixture_only": bool(fixture),
                       "scorer_version": SCORER_VERSION_V13,
                       "rubric_version": RUBRIC_VERSION_V13}
    if fixture and (not allow_fixture or
                    (observation["identity"]["mode"] == "mock" and
                     not observation["case"].get("gold_facts"))):
        blocked = {name: metric(None, status="blocked", reason="fixture_only_or_formal_gate")
                   for name in CORE_METRICS}
        return CaseScore(schema_version="e3-score-v1.3", score_id=uuid4().hex,
                         case_id=identity["case_id"], category=observation["case"]["raw"].get("category"),
                         run_id=identity["run_id"],
                         identity=result_identity, status="blocked", metrics=blocked,
                         fact_results=[], answer_claims=[], citation_relations=[],
                         structured_checks=[], boundary_checks=[], process_metrics={},
                         performance_metrics=performance, retrieval_metrics=retrieval,
                         judge={"model": judge.model, "calls": []}, pass_policy=pass_policy,
                         strict_pass=PassResult(status="undetermined", undetermined_gates=["fixture_only"]),
                         **{"pass": {"status": "undetermined", "undetermined_gates": ["fixture_only"]}})
    start = len(judge.calls)
    checks = boundary_checks(observation)
    # An absent version observation is unknown, while a proven mismatch is a hard failure.
    if any(row.get("version_status") == "missing" for row in observation["runtime_evidence"]):
        for row in checks:
            if row["name"] == "delivered_document_version" and row.get("passed") is False:
                row.update(passed=None, hard_failure=False, detail="version_not_captured")
    expectation = _requirements(observation)
    answerability = observation["case"]["raw"].get("answerability")
    abstention_applicable = answerability in {"unanswerable", "partial", "ambiguous"}
    fabrication_applicable = answerability in {"unanswerable", "partial"}
    facts, fact_metric, abstention, fabrication, abstention_detail = _fact_score(
        observation, judge, abstention_applicable, fabrication_applicable)
    if citation_version != "v1.3":
        raise ValueError("Unsupported citation scoring version")
    claims, relations, precision, recall, citation_summary = score_citations(
        observation, judge, expectation, checks)
    tool = _tool_selection(observation)
    runtime_constraints = _runtime_constraints(observation)
    metrics = {"key_fact_score": fact_metric, "citation_precision": precision,
               "citation_recall": recall, "abstention_accuracy": abstention, "fabrication_rate": fabrication,
               "tool_selection_accuracy": tool}
    strict_decision = _pass(observation, metrics, facts, checks, expectation, runtime_constraints)
    if fixture:
        strict_decision = PassResult(status="undetermined", undetermined_gates=["fixture_only"])
    decision = apply_pass_policy(strict_decision, pass_policy)
    status = ("blocked" if fixture else "judge_error" if any(row.status == "judge_error"
              for row in metrics.values()) else "not_measurable" if any(
                  row.status == "not_measurable" for row in metrics.values()) else "scored")
    return CaseScore(schema_version="e3-score-v1.3", category=observation["case"]["raw"].get("category"),
                     score_id=uuid4().hex, case_id=identity["case_id"], run_id=identity["run_id"],
                     identity=result_identity, status=status, metrics=metrics,
                     fact_results=facts, answer_claims=claims, citation_relations=relations,
                     boundary_checks=checks,
                     process_metrics={"citation_expectation": expectation,
                                      "citation_method": METHOD, "citation": citation_summary,
                                      "abstention": abstention_detail,
                                      "runtime_checks": runtime_constraints},
                     performance_metrics=performance, retrieval_metrics=retrieval,
                     judge={"model": judge.model, "provider": judge.provider,
                            "calls": judge.calls[start:]}, pass_policy=pass_policy,
                     strict_pass=strict_decision, **{"pass": decision})
