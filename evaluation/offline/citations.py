"""E3 v1.2 sentence-level citation scoring over the scored turn only."""
from __future__ import annotations

from collections import Counter

from evaluation.offline.judges import Judge, JudgeFailure
from evaluation.offline.models import MetricResult, metric
from evaluation.offline.statements import split_statements

METHOD = "sentence_level_ai4sec_inspired"


def score_citations(observation: dict, judge: Judge, expectation: str,
                    checks: list[dict]) -> tuple[list[dict], list[dict], MetricResult, MetricResult, dict]:
    statements = split_statements(observation["target_turn"].get("answer") or "")
    details = [{"index": row.index, "text": row.text, "citations": [],
                "support": None, "judge_status": "not_applicable"} for row in statements]
    summary = {"citation_method": METHOD, "statement_count": len(statements),
               "cited_statement_count": 0, "uncited_claim_count": None,
               "citation_count": 0, "supporting_citation_count": 0,
               "fully_supported_statement_count": 0, "failed_statement_count": 0,
               "claims_judge_status": "not_applicable"}

    def na(reason: str) -> MetricResult:
        return metric(None, status="not_applicable", method="judge", reason=reason)

    if expectation == "not_applicable":
        return details, [], na("gold_citations_not_applicable"), na("gold_citations_not_applicable"), summary

    registry = {row["evidence_id"]: row for row in observation.get("citation_evidence", observation["runtime_evidence"])}
    markers: dict[str, str | None] = {}
    for row in observation["final_citations"]:
        marker = row.get("marker")
        evidence_id = row.get("evidence_id") if row.get("declared_final_source") is not False else None
        if isinstance(marker, str):
            if marker in markers and markers[marker] != evidence_id:
                markers[marker] = None
            else:
                markers[marker] = evidence_id
    cited = []
    uncited = []
    relations = []
    missing_snapshot = False
    for position, statement in enumerate(statements):
        detail = details[position]
        if not statement.citations:
            uncited.append(position)
            continue
        cited.append(position)
        summary["cited_statement_count"] += 1
        passages = []
        occurrences = statement.citation_occurrences or statement.citations
        occurrence_counts = Counter(occurrences)
        summary["citation_count"] += len(occurrences)
        for marker in occurrences:
            evidence_id = markers.get(marker)
            evidence = registry.get(evidence_id) if evidence_id else None
            source = (evidence or {}).get("source") or {}
            quote = (evidence or {}).get("quote")
            original = (evidence or {}).get("raw_record")
            identity = observation["identity"]
            origin_valid = (original is None or
                            (original.get("attempt_id") == identity.get("attempt_id") and
                             original.get("user_id") == identity.get("user_id") and
                             original.get("knowledge_base_id") == identity.get("kb_id") and
                             (original.get("run_id") == identity.get("run_id") or
                              evidence.get("prior_delivery_verified") is True)))
            alias_conflict = (marker.startswith("[") and marker[1:2].isdigit() and
                              any(row.get("citation_ref") == marker and row.get("evidence_id") != evidence_id
                                  for row in registry.values()))
            if evidence and (evidence.get("snapshot_boundary") != "tool_message" or
                             evidence.get("source_status") != "available" or not quote):
                missing_snapshot = True
            valid = bool(evidence and origin_valid and not alias_conflict and
                         evidence.get("delivery_state") == "tool_message" and
                         evidence.get("snapshot_boundary") == "tool_message" and
                         evidence.get("source_status") == "available" and quote and
                         evidence.get("version_status", "match") == "match" and
                         evidence.get("stable_document_id") in
                         (observation["case"]["raw"].get("allowed_documents") or []) and
                         source.get("owner_id") in (None, observation["identity"].get("user_id")) and
                         source.get("current_knowledge_base_id") in
                         (None, observation["identity"].get("kb_id")))
            detail["citations"].append({"display_id": marker, "evidence_id": evidence_id,
                                        "resolved": valid, "supports": False if not valid else None,
                                        "status": "resolved" if valid else "unresolved_citation"})
            if valid and marker not in {row["display_id"] for row in passages}:
                passages.append({"passage_id": f"P{len(passages) + 1:02d}",
                                 "quote": quote, "evidence_id": evidence_id,
                                 "display_id": marker})
        if not passages:
            detail.update(support="none", judge_status="not_applicable")
            continue
        try:
            judge.context = {**judge.context, "statement_index": position,
                             "passage_identity": [{"passage_id": row["passage_id"],
                                                   "evidence_id": row["evidence_id"],
                                                   "display_id": row["display_id"]}
                                                  for row in passages]}
            verdict = judge.evaluate("citation_statement", {
                "question": observation["target_turn"].get("question"),
                "previous_statement": statements[position - 1].text if position else "",
                "statement": statement.text,
                "passages": [{"passage_id": row["passage_id"],
                              "source": registry[row["evidence_id"]].get("stable_document_id"),
                              "content": row["quote"]} for row in passages],
            })
        except JudgeFailure:
            detail["judge_status"] = "judge_error"
            summary["failed_statement_count"] += 1
            continue
        detail.update(support=verdict["support"] if all(row["resolved"] for row in detail["citations"])
                      else "partial" if verdict["support"] == "full" else verdict["support"],
                      judge_status="success")
        for passage, decision in zip(passages, verdict["passages"]):
            for citation in detail["citations"]:
                if citation["display_id"] == passage["display_id"]:
                    citation["supports"] = decision["supports"]
            summary["supporting_citation_count"] += int(decision["supports"]) * occurrence_counts[passage["display_id"]]
        if detail["support"] == "full":
            summary["fully_supported_statement_count"] += 1

    if uncited:
        try:
            judge.context = {key: value for key, value in judge.context.items()
                             if key not in {"statement_index", "passage_identity"}}
            found = judge.evaluate("citation_claims", {
                "question": observation["target_turn"].get("question"),
                "statements": [{"n": n + 1, "text": statements[position].text}
                               for n, position in enumerate(uncited)],
            })["claims"]
            summary["claims_judge_status"] = "success"
            summary["uncited_claim_count"] = len(found)
            for n, position in enumerate(uncited, 1):
                details[position]["is_uncited_claim"] = n in found
        except JudgeFailure:
            summary["claims_judge_status"] = "judge_error"
    else:
        summary["uncited_claim_count"] = 0
    for detail in details:
        for citation in detail["citations"]:
            relations.append({"statement_index": detail["index"], **citation})
    if missing_snapshot:
        unavailable = metric(None, status="not_measurable", method="judge",
                             reason="delivered_source_text_not_proven")
        return details, relations, unavailable, unavailable if expectation == "required_for_factual_claims" else na("optional"), summary
    if summary["failed_statement_count"]:
        unavailable = metric(None, status="judge_error", method="judge", reason="statement_judge_failed",
                             completed=summary["cited_statement_count"] - summary["failed_statement_count"],
                             expected=summary["cited_statement_count"])
        return details, relations, unavailable, unavailable if expectation == "required_for_factual_claims" else na("optional"), summary
    count = summary["citation_count"]
    precision = (metric(summary["supporting_citation_count"] / count, method="judge",
                        numerator=summary["supporting_citation_count"], denominator=count)
                 if count else na("no_actual_citations"))
    if expectation != "required_for_factual_claims":
        recall = na("optional")
    elif summary["claims_judge_status"] == "judge_error":
        recall = metric(None, status="judge_error", method="judge", reason="claims_judge_failed")
    else:
        denominator = summary["cited_statement_count"] + summary["uncited_claim_count"]
        recall = (metric(summary["fully_supported_statement_count"] / denominator, method="judge",
                         numerator=summary["fully_supported_statement_count"], denominator=denominator)
                  if denominator else na("no_statements_requiring_citation"))
    return details, relations, precision, recall, summary
