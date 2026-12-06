"""Build E3 observations from validated, immutable E2 Raw Result bytes."""
from __future__ import annotations

import hashlib
from typing import Any

from evaluation.offline.raw import RawResultError
from evaluation.offline.statements import CITATION, FENCE

_STATUSES = {"complete", "partial", "incomplete", "unverifiable"}


def _document_index(documents: dict) -> dict:
    index = {}
    runtime_ids = set()
    for stable, row in documents.items():
        if not isinstance(stable, str) or not isinstance(row, dict):
            raise RawResultError("Invalid Attempt document map")
        doc_id, version = row.get("id"), row.get("content_version")
        if type(doc_id) is not int or type(version) is not int or doc_id in runtime_ids:
            raise RawResultError("Invalid or duplicate runtime document mapping")
        runtime_ids.add(doc_id)
        index[stable] = {"document_id": doc_id, "content_version": version,
                         "document_version_id": row.get("version_id"),
                         "source_sha256": row.get("sha256")}
    return index


def _runtime_evidence(rows: list[dict] | None, documents: dict) -> list[dict]:
    by_id = {item["document_id"]: (stable, item) for stable, item in documents.items()}
    output = []
    for row in rows or []:
        source = row.get("source") if isinstance(row.get("source"), dict) else {}
        doc_id = row.get("runtime_document_id", row.get("document_id"))
        stable, mapped = by_id.get(doc_id, (None, {}))
        version = row.get("content_version", source.get("content_version"))
        if not mapped:
            version_status = "document_unmapped"
        elif any(value is None for value in (version, row.get("document_version_id"),
                                              mapped.get("content_version"),
                                              mapped.get("document_version_id"))):
            version_status = "missing"
        elif (version == mapped["content_version"] and
              row["document_version_id"] == mapped["document_version_id"]):
            version_status = "match"
        else:
            version_status = "mismatch"
        output.append({"evidence_id": row.get("evidence_id"),
                       "citation_ref": row.get("citation_ref"),
                       "stable_document_id": stable,
                       "declared_stable_document_id": row.get("stable_document_id"),
                       "runtime_document_id": doc_id,
                       "content_version": version,
                       "document_version_id": row.get("document_version_id"),
                       "version_match": version_status == "match",
                       "version_status": version_status,
                       "locator": row.get("locator", source.get("locator")),
                       "quote": source.get("quote"),
                       "quote_sha256": row.get("quote_sha256"),
                       "snapshot_boundary": row.get("snapshot_boundary", "legacy_post_delivery_unknown"),
                       "delivery_state": row.get("delivery_state"),
                       "call_ref": row.get("call_ref"),
                       "tool_call_id": row.get("tool_call_id"),
                       "start_char": row.get("start_char", source.get("start_char")),
                       "end_char": row.get("end_char", source.get("end_char")),
                       "start_page": row.get("start_page", source.get("start_page")),
                       "end_page": row.get("end_page", source.get("end_page")),
                       "read_range": row.get("read_range"),
                       "has_more": row.get("has_more"), "truncated": row.get("truncated"),
                       "source_status": source.get("status"), "source": source,
                       "raw_record": row})
    return output


def _gold_evidence(case: dict | None, extracts: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    if case is None:
        return [], []
    excerpt_by_key = {(row.get("case_id"), row.get("evidence_index")): row
                      for row in extracts or []}
    evidence = []
    for i, row in enumerate(case.get("candidate_gold_evidence") or []):
        external = excerpt_by_key.get((case["id"], i), {})
        if external and (external.get("document") != row.get("document") or
                         external.get("original_location") != row.get("location")):
            raise RawResultError("Pinned Gold excerpt identity or location mismatch")
        evidence.append({"case_id": case["id"], "evidence_index": i,
                         "stable_document_id": row.get("document"),
                         "location": row.get("location"), "anchor": row.get("anchor"),
                         "source_excerpt": row.get("source_excerpt") or external.get("source_excerpt"),
                         "source_excerpt_locator": row.get("source_excerpt_locator") or
                                                   external.get("source_excerpt_locator"),
                         "excerpt_source": "embedded" if row.get("source_excerpt") else
                                           ("identity_pinned_extract" if external else "missing"),
                         "human_review_status": row.get("human_review_status", row.get("source_excerpt_review_status")),
                         "supports_fact_indexes": [j for j, fact in enumerate(case.get("key_facts") or [])
                                                   if i in (fact.get("evidence_indexes") or [])],
                         "raw_record": row})
    facts = [{"case_id": case["id"], "fact_index": i, **fact}
             for i, fact in enumerate(case.get("key_facts") or [])]
    return evidence, facts


def _location_comparison(gold: dict, runtime: dict) -> bool | None:
    """True/False only for a shared, explicit location coordinate system."""
    loc = gold.get("location") or {}
    actual = runtime.get("locator") or {}
    kind = loc.get("type")
    if kind == "pdf":
        page, start, end = loc.get("physical_page"), runtime.get("start_page"), runtime.get("end_page")
        return start <= page <= end if all(type(v) is int for v in (page, start, end)) else None
    if kind == "pptx_slide":
        slide = actual.get("slide_number")
        return slide == loc.get("number") if type(slide) is int else None
    if kind == "xlsx_cell":
        if "sheet_name" in actual and "cell" in actual:
            return actual["sheet_name"] == loc.get("sheet") and actual["cell"] == loc.get("cell")
        return None
    if kind == "docx_paragraph":
        # Current DOCX runtime Evidence exposes character spans, not Gold ordinals.
        return None
    if kind == "csv_cell":
        # Gold data-row numbering and parser header-inclusive numbering differ.
        return None
    if kind in {"source_line", "source_line_range"}:
        first, last = loc.get("start_line", loc.get("line")), loc.get("end_line", loc.get("line"))
        rs, re_ = actual.get("start_line"), actual.get("end_line")
        return rs <= last and first <= re_ if all(type(v) is int for v in (first, last, rs, re_)) else None
    return None


def map_gold_evidence(gold: list[dict], runtime: list[dict]) -> list[dict]:
    mapping = []
    for item in gold:
        same_doc = [r for r in runtime if r["stable_document_id"] == item["stable_document_id"]]
        versioned = [r for r in same_doc if r["version_match"]]
        valid = [r for r in versioned if r.get("source_status") == "available" and
                 r.get("delivery_state") == "tool_message"]
        matched = [r for r in valid if _location_comparison(item, r) is True]
        comparable = any(_location_comparison(item, r) is not None for r in valid)
        if matched:
            status = "matched_unique" if len(matched) == 1 else "matched_ambiguous"
        elif same_doc and not versioned and all(
                r.get("version_status", "mismatch") == "mismatch" for r in same_doc):
            status = "version_mismatch"
        elif comparable:
            status = "unmatched_location"
        else:
            status = "not_comparable"
        mapping.append({"case_id": item["case_id"], "evidence_index": item["evidence_index"],
                        "status": status,
                        "candidate_evidence_ids": [r["evidence_id"] for r in matched],
                        "same_document_evidence_ids": [r["evidence_id"] for r in same_doc],
                         "basis": "stable_document_version_and_explicit_location_only",
                         "anchor_verified": False})
    return mapping


def _strings(value: Any, path: str):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _strings(child, f"{path}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _strings(child, f"{path}[{i}]")


def _citation_locations(value: str):
    """Locate answer markers without treating fenced examples as citations."""
    fenced = False
    offset = 0
    for line in value.splitlines(keepends=True):
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            for match in CITATION.finditer(line):
                yield match.group(), offset + match.start(), offset + match.end()
        offset += len(line)


def _final_citations(detail: dict, runtime: list[dict], *, session_id: int | None = None) -> list[dict]:
    # The Run's persisted, validated citation_refs is the offline snapshot of
    # its Session alias resolution. Never resolve a bare number by searching
    # another Run or by matching the same number in a different Session.
    refs = detail.get("citation_refs") or {}
    if session_id is not None and detail.get("session_id") not in (None, session_id):
        refs = {}
    by_evidence = {row["evidence_id"]: row for row in runtime}
    declared = set(detail.get("source_evidence_ids") or [])
    locations = []
    for path, value in _strings(detail.get("answer") or "", "answer"):
        locations.extend((marker, path, start, end)
                         for marker, start, end in _citation_locations(value))
    for path, value in _strings(detail.get("result_data"), "result_data"):
        locations.extend((marker, path, start, end)
                         for marker, start, end in _citation_locations(value))
    return [{"marker": marker, "citation_ref": marker, "evidence_id": refs.get(marker),
             "runtime_evidence": by_evidence.get(refs.get(marker)),
             "declared_final_source": refs.get(marker) in declared,
             "position": {"field": path, "start": start, "end": end}}
            for marker, path, start, end in locations]


def _tool_calls(events: list[dict] | None, sidecar: list[dict] | None) -> tuple[list[dict], list[str]]:
    calls = []
    pending = {}
    issues = []
    side_by_seq = {row.get("seq"): row for row in sidecar or []}
    for event in events or []:
        if event.get("type") != "progress":
            continue
        payload = event.get("payload") or {}
        phase, ref = payload.get("phase"), payload.get("call_ref")
        if phase not in {"tool_started", "tool_completed", "tool_failed"} or not isinstance(ref, str):
            continue
        if event["seq"] in side_by_seq:
            other = side_by_seq[event["seq"]]
            if any(other.get(key) != payload.get(key) for key in ("phase", "call_ref", "tool")):
                issues.append(f"tool_sidecar_mismatch:{event['seq']}")
        elif sidecar is not None:
            issues.append(f"tool_sidecar_missing:{event['seq']}")
        if phase == "tool_started":
            if ref in pending:
                issues.append(f"duplicate_tool_start:{ref}")
                continue
            row = {"call_ref": ref, "tool": payload.get("tool"), "input": payload.get("input"),
                   "status": "unresolved", "started_at": event.get("timestamp"),
                   "finished_at": None, "elapsed_ms": None,
                   "output": None, "result_fidelity": "call_status_only",
                   "start_seq": event["seq"], "terminal_seq": None,
                   "raw_start": event, "raw_terminal": None, "evidence_ids": []}
            pending[ref] = row
            calls.append(row)
        elif ref in pending:
            row = pending.pop(ref)
            summary = payload.get("output")
            row.update(status="success" if phase == "tool_completed" else "failed",
                       finished_at=event.get("timestamp"), elapsed_ms=payload.get("elapsed_ms"),
                       output=summary,
                       result_fidelity="bounded_summary" if summary else "call_status_only",
                       terminal_seq=event["seq"], raw_terminal=event)
        else:
            issues.append(f"orphan_tool_terminal:{ref}")
    return calls, issues


def _context(turn: dict, runtime: list[dict]) -> dict:
    events = turn.get("events") or []
    traces = turn.get("model_requests")
    starts = [row for row in events if row.get("type") == "progress" and
              (row.get("payload") or {}).get("phase") == "model_started"]
    callback_ids = [row.get("callback_run_id") for row in traces or []]
    serialized = all((isinstance(row.get("message_batches"), list) and
                      bool(row["message_batches"]) and
                      all(isinstance(batch, list) and bool(batch) and
                          all(isinstance(message, dict) and isinstance(message.get("type"), str)
                              for message in batch) for batch in row["message_batches"])) or
                     (isinstance(row.get("prompts"), list) and bool(row["prompts"]))
                     for row in traces or [])
    stable_start_ids = [(row.get("payload") or {}).get("callback_run_id") for row in starts]
    has_stable_join = bool(starts and traces and all(stable_start_ids) and
                           len(set(stable_start_ids)) == len(starts) and
                           set(stable_start_ids) == set(callback_ids))
    if not traces:
        state = "incomplete"
        reason = "model_request_trace_missing"
    elif not serialized:
        state = "incomplete"
        reason = "model_messages_not_serialized"
    elif len(traces) < len(starts):
        state = "partial"
        reason = "fewer_callback_records_than_model_starts"
    elif not has_stable_join:
        state = "unverifiable"
        reason = "no_stable_callback_to_model_start_join"
    else:
        state = "complete"
        reason = None
    text = "\n".join(str(message.get("data", {}).get("content", ""))
                     for row in traces or [] for batch in row.get("message_batches") or []
                     for message in batch if isinstance(message, dict))
    delivered = {row.get("citation_ref"): (row.get("citation_ref") in text)
                 for row in runtime if isinstance(row.get("citation_ref"), str)}
    return {"langchain_callback": {"state": state, "reason": reason,
                                    "capture_boundary": "langchain_model_start",
                                    "record_count": len(traces or []),
                                    "model_started_count": len(starts),
                                    "callback_run_ids": callback_ids,
                                    "stable_join": has_stable_join,
                                    "messages_serialized": serialized,
                                    "evidence_marker_in_recorded_inputs": delivered,
                                    "marker_after_delivery_state": "unverifiable"
                                    if delivered else "not_applicable"},
            "provider_payload": {"state": "unverifiable", "reason": "provider_http_payload_not_captured"},
            "context_capture_state": state,
            "faithfulness_input_ready": False,  # Provider payload is not independently verified.
            "checkpoint_scope": ((turn.get("checkpoint_messages") or {}).get("scope"))}


def _metric(raw: dict, key: str, mode: str) -> dict:
    if key not in raw:
        return {"value": None, "status": "not_captured", "reason": "field_absent", "source": "e2_turn_metrics"}
    value = raw[key]
    if value is None:
        reason = ("no_answer_text_delta" if key == "ttft_ms" else "e2_recorded_null")
        return {"value": None, "status": "explicit_null", "reason": reason, "source": "e2_turn_metrics"}
    if key == "provider_tokens" and mode in {"mock", "fixture"}:
        return {"value": value, "status": "captured", "reason": None,
                "source": "deterministic_mock_provider_not_formal_usage"}
    return {"value": value, "status": "captured", "reason": None, "source": "e2_turn_metrics"}


def _scoring_requirements(case: dict | None) -> dict:
    if case is None:
        return {"status": "fixture_only", "citation_expectation": None,
                "tool_assertions": None, "partial_completion_allowed": None}
    direct = case.get("scoring_requirements") or {}
    behavior = case.get("tool_behavior") or {}
    return {"status": "explicit" if direct else "derived_with_defaults",
            "citation_expectation": direct.get("citation_expectation", "optional"),
            "citation_source": "case" if "citation_expectation" in direct else "e3_spec_default",
            "tool_assertions": direct.get("tool_assertions") or {
                "required_all": behavior.get("expect_tools", []),
                "required_any": behavior.get("expect_any_tools", []),
                "forbidden": behavior.get("forbid_tools", [])},
            "tool_assertions_source": "case" if "tool_assertions" in direct else "case.tool_behavior",
            "partial_completion_allowed": direct.get("partial_completion_allowed"),
            "partial_completion_source": "case" if "partial_completion_allowed" in direct else "undetermined"}


def _evidence_capture(turn: dict, documents: dict) -> dict:
    """Audit the complete delivery sidecar separately from source availability."""
    events = [row for row in turn.get("events") or [] if row.get("type") == "evidence_delivered"]
    registry = turn.get("evidence_registry")
    if registry is None and events:
        return {"event_registry_integrity": "incomplete", "source_snapshot_availability": "incomplete",
                "state": "incomplete", "issues": ["registry_missing"]}
    indexed = {row["document_id"]: stable for stable, row in documents.items()}
    by_seq = {row.get("seq"): row for row in registry or []}
    issues = []
    if len(by_seq) != len(registry or []):
        issues.append("duplicate_registry_seq")
    if {row["seq"] for row in events} != set(by_seq):
        issues.append("delivery_seq_mismatch")
    evidence_identity: dict[str, tuple] = {}
    reference_identity: dict[str, str] = {}
    snapshot_missing = False
    snapshot_unverified = False
    for event in events:
        row = by_seq.get(event["seq"])
        if row is None:
            continue
        payload = event.get("payload") or {}
        evidence_id, citation_ref = row.get("evidence_id"), row.get("citation_ref")
        if not isinstance(evidence_id, str) or not evidence_id or not isinstance(
                citation_ref, str) or not citation_ref:
            issues.append(f"delivery_identity_missing:{event['seq']}")
        else:
            identity = (row.get("runtime_document_id"), row.get("content_version"),
                        row.get("document_version_id"), row.get("locator"),
                        (row.get("source") or {}).get("quote")
                        if isinstance(row.get("source"), dict) else None)
            if evidence_id in evidence_identity and evidence_identity[evidence_id] != identity:
                issues.append(f"evidence_identity_conflict:{event['seq']}")
            if citation_ref in reference_identity and reference_identity[citation_ref] != evidence_id:
                issues.append(f"citation_reference_conflict:{event['seq']}")
            evidence_identity[evidence_id] = identity
            reference_identity[citation_ref] = evidence_id
        for field in ("evidence_id", "citation_ref", "document_id", "content_version",
                      "locator", "start_page", "end_page", "start_char", "end_char",
                      "call_ref", "tool_call_id"):
            if row.get(field) != payload.get(field):
                issues.append(f"delivery_field_mismatch:{event['seq']}:{field}")
        if row.get("runtime_document_id") != payload.get("document_id") or row.get(
                "stable_document_id") != indexed.get(payload.get("document_id")):
            issues.append(f"document_mapping_mismatch:{event['seq']}")
        mapped = documents.get(indexed.get(payload.get("document_id")))
        if (mapped is None or row.get("document_version_id") != mapped.get("document_version_id") or
                row.get("content_version") != mapped.get("content_version")):
            issues.append(f"document_version_mismatch:{event['seq']}")
        if row.get("delivery_state") != "tool_message":
            issues.append(f"delivery_state_mismatch:{event['seq']}")
        source = row.get("source")
        if not isinstance(source, dict) or source.get("status") != "available" or not isinstance(
                source.get("quote"), str) or not source["quote"]:
            snapshot_missing = True
            continue
        if row.get("snapshot_boundary") == "post_delivery_snapshot":
            snapshot_unverified = True
        for field in ("evidence_id", "document_id", "content_version", "locator",
                      "start_page", "end_page", "start_char", "end_char"):
            if field in payload and source.get(field) != payload.get(field):
                issues.append(f"source_field_mismatch:{event['seq']}:{field}")
    integrity = "complete" if not issues else "partial"
    snapshot = "complete" if not snapshot_missing and not snapshot_unverified else "partial"
    return {"event_registry_integrity": integrity, "source_snapshot_availability": snapshot,
            "state": "complete" if integrity == snapshot == "complete" else "partial",
            "issues": issues + (["source_snapshot_unavailable"] if snapshot_missing else []) +
            (["post_delivery_snapshot_unverified"] if snapshot_unverified else [])}


def build_observations(batch: dict) -> list[dict]:
    """One Observation per scored turn; synthetic Mock cases never gain Gold."""
    manifest = batch["run_manifest"]
    mode = manifest["mode"]
    output = []
    for attempt in batch["attempts"]:
        raw = attempt["raw"]
        scored = [turn for turn in attempt["turns"] if turn["raw"].get("scored") is True]
        if not scored:
            continue  # Incomplete Attempt remains in the parsed batch, not a scored Run.
        turn = scored[0]
        detail = turn["raw"]["detail"]
        cid = raw["case_id"]
        case = batch["e1"]["cases"].get(cid) if mode in {"fixture", "formal"} else None
        documents = _document_index(raw.get("documents") or {})
        runtime = _runtime_evidence(turn.get("evidence_registry"), documents)
        gold, facts = _gold_evidence(case, batch["e1"].get("evidence_extracts"))
        calls, tool_issues = _tool_calls(turn.get("events"), turn.get("tool_events"))
        for call in calls:
            call["evidence_ids"] = [row["evidence_id"] for row in runtime
                                    if row["call_ref"] == call["call_ref"]]
        context = _context(turn, runtime)
        prior = []
        verified_prior_evidence = []
        for item in attempt["turns"]:
            if item["index"] >= turn["index"]:
                continue
            prior_raw = item["raw"]
            prior_registry = item.get("evidence_registry") or []
            prior_capture = _evidence_capture(item, documents)
            same_context = (prior_raw.get("session_id") == raw.get("session_id") and
                            prior_raw.get("thread_id") == turn["raw"].get("thread_id"))
            same_tool_context = (same_context and type(raw.get("session_id")) is int and
                                 raw["session_id"] > 0 and
                                 (prior_raw.get("detail") or {}).get("session_id") == raw["session_id"] and
                                 (prior_raw.get("detail") or {}).get("knowledge_base_id") == raw.get("kb_id"))
            prior_calls, prior_tool_issues = (
                _tool_calls(item.get("events"), item.get("tool_events"))
                if same_tool_context else ([], []))
            for evidence in _runtime_evidence(prior_registry, documents):
                source = evidence.get("source") or {}
                quote = evidence.get("quote")
                original = evidence["raw_record"]
                verified = (same_context and prior_capture["event_registry_integrity"] == "complete" and
                            original.get("attempt_id") == raw["attempt_id"] and
                            original.get("case_id") == cid and
                            original.get("run_id") == prior_raw.get("run_id") and
                            original.get("turn_id") == item["turn_id"] and
                            original.get("user_id") == raw.get("user_id") and
                            original.get("knowledge_base_id") == raw.get("kb_id") and
                            source.get("owner_id") in (None, raw.get("user_id")) and
                            source.get("current_knowledge_base_id") in (None, raw.get("kb_id")) and
                            evidence.get("delivery_state") == "tool_message" and
                            evidence.get("snapshot_boundary") == "tool_message" and
                            evidence.get("version_status") == "match" and
                            evidence.get("source_status") == "available" and
                            isinstance(quote, str) and bool(quote) and
                            hashlib.sha256(quote.encode("utf-8")).hexdigest() == evidence.get("quote_sha256") and
                            evidence.get("stable_document_id") in (case or {}).get("allowed_documents", []))
                if verified:
                    verified_prior_evidence.append({**evidence, "prior_delivery_verified": True,
                                                    "origin_run_id": prior_raw.get("run_id"),
                                                    "origin_turn_id": item["turn_id"]})
            prior.append({"question": prior_raw.get("question"),
                          "answer": prior_raw.get("detail", {}).get("answer"),
                          "run_id": prior_raw.get("run_id"),
                          "status": prior_raw.get("detail", {}).get("status"),
                          "thread_id": prior_raw.get("thread_id"),
                          "session_id": prior_raw.get("session_id"),
                          "knowledge_base_id": (prior_raw.get("detail") or {}).get("knowledge_base_id"),
                          "tool_calls": prior_calls,
                          "tool_event_capture_state": (
                              "complete" if same_tool_context and item.get("events") is not None and
                              not prior_tool_issues else "incomplete"),
                          "citation_refs": prior_raw.get("detail", {}).get("citation_refs"),
                          "tool_events": item.get("tool_events"),
                          "evidence_registry": item.get("evidence_registry"),
                          "evidence_capture": prior_capture})
        citation_evidence = [*verified_prior_evidence, *runtime]
        raw_hashes = {name: value for name, value in batch["raw_file_hashes"].items()
                      if not name.startswith("attempts/") or
                      name.startswith(f"attempts/{raw['attempt_id']}/")}
        performance = {key: _metric(turn["raw"].get("metrics") or {}, key, mode)
                       for key in ("wall_ms", "ttft_ms", "model_calls", "model_latencies_ms",
                                   "provider_tokens", "embedding_usage", "cost")}
        evidence_capture = _evidence_capture(turn, documents)
        evidence_state = evidence_capture["state"]
        completed_models = [event.get("payload") or {} for event in turn.get("events") or []
                            if event.get("type") == "progress" and
                            (event.get("payload") or {}).get("phase") == "model_completed"]
        started_models = [event for event in turn.get("events") or []
                          if event.get("type") == "progress" and
                          (event.get("payload") or {}).get("phase") == "model_started"]
        if (performance["model_calls"]["status"] == "captured" and
                performance["model_calls"]["value"] != len(started_models)):
            performance["model_calls"].update(status="capture_failed", reason="model_start_count_mismatch")
        if (performance["provider_tokens"]["status"] == "captured" and
                (len(completed_models) != len(started_models) or
                 any(any(type(row.get(key)) is not int for key in
                         ("input_tokens", "output_tokens", "total_tokens"))
                     for row in completed_models))):
            performance["provider_tokens"].update(status="capture_failed",
                                                  reason="incomplete_per_call_provider_usage")
        capture = {"event_capture_state": "complete" if turn.get("events") else "incomplete",
                   "raw_index_status": (turn.get("raw_index") or {}).get("status"),
                   "evidence_capture_state": evidence_state,
                   "evidence_capture_reason": None if evidence_state == "complete" else "registry_delivery_mismatch_or_absent",
                   "evidence_event_registry_integrity": evidence_capture["event_registry_integrity"],
                   "source_snapshot_availability": evidence_capture["source_snapshot_availability"],
                   "evidence_capture_issues": evidence_capture["issues"],
                   "context": context,
                   "telemetry_capture_state": "partial" if any(row["status"] != "captured" for row in performance.values()) else "complete",
                   "tool_sidecar_issues": tool_issues}
        observation = {
            "observation_schema_version": "deepdoc-e3-observation-v1",
            "identity": {"dataset_version": batch["e1"]["identity"].get("version"),
                         "dataset_identity_sha256": batch["e1"]["identity_sha256"],
                         "batch_id": manifest["batch_id"], "mode": mode,
                         "attempt_id": raw["attempt_id"], "replicate_index": raw.get("replicate_index"),
                         "retry_index": raw.get("retry_index"), "case_id": cid,
                          "user_id": raw.get("user_id"), "kb_id": raw.get("kb_id"),
                          "session_id": raw.get("session_id"),
                         "run_id": detail["run_id"], "turn_id": turn["turn_id"],
                          "category": (case or batch["batch_cases"][cid]).get("category"),
                         "schema_version": manifest["schema_version"],
                         "runner_files_sha256": manifest.get("runner_files_sha256"),
                         "raw_file_hashes": raw_hashes},
            "case": {"fixture_only": mode in {"mock", "fixture"}, "raw": case or batch["batch_cases"][cid],
                     "gold_facts": facts, "gold_evidence": gold,
                     "tool_behavior": (case or {}).get("tool_behavior"),
                     "scoring_requirements": _scoring_requirements(case)},
            "target_turn": {"question": turn["raw"].get("question"),
                            "answer": detail.get("answer"), "result_kind": detail.get("result_kind"),
                            "result_data": detail.get("result_data"), "status": detail.get("status"),
                            "started_at": detail.get("started_at"), "finished_at": detail.get("finished_at"),
                            "error": {"code": detail.get("error_code"), "message": detail.get("error_message")},
                            "sources": detail.get("sources") or [],
                            "selected_document_ids": detail.get("selected_document_ids"),
                            "selected_document_versions": detail.get("selected_document_versions"),
                            "thread_id": turn["raw"].get("thread_id")},
            "prior_turns": prior, "document_index": documents,
            "runtime_evidence": runtime, "citation_evidence": citation_evidence,
            "gold_runtime_evidence_mapping": map_gold_evidence(gold, runtime),
            "final_citations": _final_citations(detail, citation_evidence,
                                                  session_id=raw.get("session_id")),
            "final_source_evidence_ids": detail.get("source_evidence_ids") or [],
            "final_citation_map": detail.get("citation_refs") or {},
            "final_sources": detail.get("sources") or [],
            "activity": {"events": turn.get("events"), "tool_calls": calls,
                         "tool_event_sidecar": turn.get("tool_events"),
                         "evidence_registry_sidecar": turn.get("evidence_registry"),
                         "model_requests": turn.get("model_requests"),
                         "verified_model_inputs": None,
                         "checkpoint_messages": turn.get("checkpoint_messages")},
            "performance": performance, "capture": capture,
            "formal_gold_scoring_allowed": mode == "formal" and case is not None and
                                           batch["e1"]["validation_level"] == "e1_loader" and
                                           cid in batch["e1"]["formal_eligible_ids"],
        }
        output.append(observation)
    return output


def _scorer_events(observation: dict) -> list[dict]:
    """Project complete delivered IDs for the legacy scorer without changing Raw events."""
    delivered: dict[str, list[str]] = {}
    for row in observation["runtime_evidence"]:
        if row.get("delivery_state") == "tool_message" and isinstance(row.get("call_ref"), str):
            delivered.setdefault(row["call_ref"], []).append(row["evidence_id"])
    projected = []
    for event in observation["activity"].get("events") or []:
        payload = event.get("payload") or {}
        if event.get("type") == "progress" and payload.get("phase") == "tool_completed":
            output = payload.get("output") or {}
            enriched = {**output, "evidence_ids": list(dict.fromkeys(
                [*(output.get("evidence_ids") or []), *delivered.get(payload.get("call_ref"), [])]))}
            projected.append({**event, "payload": {**payload, "output": enriched}})
        else:
            projected.append(event)
    return projected


def tool_behavior_input(observation: dict) -> tuple[dict, dict]:
    """Adapt only the target Run to the existing Agent-only tool scorer."""
    if observation["case"]["fixture_only"]:
        raise RawResultError("Mock fixture has no E1 Gold tool contract")
    runtime = observation["runtime_evidence"]
    first = (observation["activity"].get("model_requests") or [{}])[0]
    history_messages = []
    for batch in first.get("message_batches") or []:
        for position, message in enumerate(batch):
            kind = message.get("type")
            content = (message.get("data") or {}).get("content")
            if kind in {"human", "ai"} and isinstance(content, str) and content:
                history_messages.append({"role": "user" if kind == "human" else "assistant",
                                         "content": content})
            if kind == "ai" and position + 1 < len(batch):
                calls = (message.get("data") or {}).get("tool_calls") or []
                following = batch[position + 1]
                if (len(calls) == 1 and isinstance(calls[0], dict) and
                        calls[0].get("name") == "_AnswerResult" and
                        isinstance(calls[0].get("args"), dict) and
                        calls[0]["args"].get("kind") == "answer" and
                        following.get("type") == "tool" and
                        (following.get("data") or {}).get("tool_call_id") == calls[0].get("id") and
                        (following.get("data") or {}).get("name") == "_AnswerResult"):
                    answer = calls[0]["args"].get("answer")
                    tool_content = (following.get("data") or {}).get("content")
                    if (isinstance(answer, str) and answer and
                            isinstance(tool_content, str) and
                            tool_content.startswith("Returning structured response:") and
                            answer in tool_content):
                        history_messages.append({"role": "assistant", "content": answer})
    prior = [{"question": row["question"], "answer": row["answer"],
              "run_id": row["run_id"], "status": row["status"],
              "thread_id": row.get("thread_id")}
             for row in observation["prior_turns"]]
    scorer_observation = {
        "run_id": observation["identity"]["run_id"],
        "events": _scorer_events(observation),
        "evidence": [{**row["source"], "evidence_id": row["evidence_id"]} for row in runtime],
        "source_evidence_ids": observation["final_source_evidence_ids"],
        "sources": observation["target_turn"].get("sources") or [],
        "result_data": observation["target_turn"]["result_data"],
        "answer": observation["target_turn"]["answer"],
        "prior_turns": prior,
        "thread_id": observation["target_turn"].get("thread_id"),
        "model_history_messages": (history_messages if first.get("message_batches") and
                                   (not prior or any(item["role"] == "assistant"
                                                     for item in history_messages)) else None),
    }
    index = {stable: {"document_id": row["document_id"],
                      "content_version": row["content_version"]}
             for stable, row in observation["document_index"].items()}
    return scorer_observation, index
