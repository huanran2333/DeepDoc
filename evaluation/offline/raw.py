"""Read and validate immutable E2 artifacts for E3; never run an Agent or write Raw data."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from evaluation.agent_dataset import V2_IDENTITY, V2_LOCAL, load_v2_cases

SCHEMA = "deepdoc-e2-raw-v2"
_HASH = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
_RUN_ID = re.compile(r"[0-9a-fA-F-]{36}")


class RawResultError(ValueError):
    """An E2 identity, path, or required record is invalid."""


def _inside(root: Path, relative: str, *, required: bool = True) -> Path:
    """Resolve a named artifact without following it outside its declared root."""
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise RawResultError("Invalid raw artifact path")
    parts = Path(relative).parts
    if Path(relative).is_absolute() or any(part in (".", "..") for part in parts):
        raise RawResultError("Raw artifact path traversal")
    base = root.resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise RawResultError("Raw artifact escapes its root")
    if required and not path.is_file():
        raise RawResultError(f"Missing raw artifact: {relative}")
    return path


def _bytes(root: Path, relative: str, hashes: dict[str, str], *, required: bool = True) -> bytes | None:
    path = _inside(root, relative, required=required)
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        current = path.stat()
        if (not path.resolve().is_relative_to(root.resolve()) or
                (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
            raise RawResultError("Raw artifact changed between path validation and open")
        data = stream.read()
        finished = os.fstat(stream.fileno())
        if (opened.st_size, opened.st_mtime_ns) != (finished.st_size, finished.st_mtime_ns):
            raise RawResultError("Raw artifact changed while reading")
    hashes[relative] = hashlib.sha256(data).hexdigest()
    return data


def _json(root: Path, relative: str, hashes: dict[str, str], *, required: bool = True) -> Any:
    data = _bytes(root, relative, hashes, required=required)
    if data is None:
        return None
    try:
        return json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RawResultError(f"Invalid JSON artifact: {relative}") from exc


def _jsonl(root: Path, relative: str, hashes: dict[str, str], *, required: bool = True) -> list[dict] | None:
    data = _bytes(root, relative, hashes, required=required)
    if data is None:
        return None
    try:
        text = data.decode("utf-8-sig")
        if text and not text.endswith("\n"):
            raise RawResultError(f"Incomplete JSONL artifact: {relative}")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RawResultError(f"Invalid JSONL artifact: {relative}") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise RawResultError(f"Non-object JSONL row: {relative}")
    return rows


def _turn_sidecar(turn: dict, directory: str, name: str) -> str:
    declared = (turn.get("raw_sidecars") or {}).get(name)
    if isinstance(declared, str):
        declared = declared.replace("\\", "/")
    ordinary = f"{directory}/{name}"
    recovered = re.fullmatch(
        re.escape(f"{directory}/recovery_diagnostics/{name}.recovered") +
        r"(?:[2-9][0-9]*)?\.jsonl", declared or "")
    if declared is None:
        return ordinary
    if declared != ordinary and recovered is None:
        raise RawResultError("E2 recovered sidecar crosses its Turn")
    return declared


def _e1_assets(identity_path: Path, dataset_root: Path, declared: dict,
               *, fixture_only: bool = False) -> dict:
    identity_path = Path(identity_path)
    if not identity_path.is_file():
        raise RawResultError("Explicit E1 identity file is missing")
    identity_bytes = identity_path.read_bytes()
    try:
        identity = json.loads(identity_bytes.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RawResultError("Invalid E1 identity file") from exc
    if not isinstance(identity, dict) or identity != declared:
        raise RawResultError("E1 identity does not match the E2 batch")
    root = Path(dataset_root).resolve()
    file_hashes: dict[str, str] = {}
    pinned = identity.get("files_sha256")
    if not isinstance(pinned, dict) or not pinned:
        raise RawResultError("E1 identity has no pinned asset hashes")
    for relative, expected in pinned.items():
        if not isinstance(expected, str) or not _HASH.fullmatch(expected):
            raise RawResultError("Invalid E1 pinned hash")
        data = _bytes(root, relative, file_hashes)
        if hashlib.sha256(data).hexdigest() != expected:
            raise RawResultError(f"E1 asset hash mismatch: {relative}")
    corpus_manifest = _json(root, "review_materials/corpus_manifest.json", file_hashes)
    cases = _jsonl(root, "review_materials/candidate_cases.jsonl", file_hashes)
    # The parsed bytes must still be the identity-pinned bytes, even if a
    # file changed between the initial hash pass and parsing.
    if any(file_hashes.get(relative) != expected for relative, expected in pinned.items()):
        raise RawResultError("E1 asset changed during loading")
    if not cases or len(cases) != identity.get("case_count"):
        raise RawResultError("E1 case count mismatch")
    by_id = {row.get("id"): row for row in cases}
    if len(by_id) != len(cases) or any(not isinstance(key, str) for key in by_id):
        raise RawResultError("Duplicate or invalid E1 case ID")
    corpus_index = {row.get("stable_id"): row for row in corpus_manifest.get("files", [])}
    eligible = {cid for cid, case in by_id.items()
                if corpus_manifest.get("formal_dataset") is True and
                all(corpus_index.get(doc, {}).get("formal_run_eligible") is True
                    for doc in case.get("allowed_documents") or [])}
    # Only the active identity or a version directory may use the complete
    # E1 schema validator. Arbitrary identity paths remain rejected.
    active = identity_path.resolve() == V2_IDENTITY.resolve() and root == V2_LOCAL.resolve()
    versioned = (root.parent == (V2_LOCAL / "versions").resolve() and
                 root.name == identity.get("version") and
                 identity_path.resolve() == (root / "deepdoc_agent_v2_identity.json").resolve())
    full_validation = active or versioned
    if not full_validation and not fixture_only:
        raise RawResultError("No complete E1 schema validator for this identity")
    if full_validation:
        checked = load_v2_cases(dataset_root=root, identity_path=identity_path)
        if {case.id for case in checked} != set(by_id):
            raise RawResultError("E1 loader and pinned cases disagree")
    if hashlib.sha256(identity_path.read_bytes()).digest() != hashlib.sha256(identity_bytes).digest():
        raise RawResultError("E1 identity changed during loading")
    if any(hashlib.sha256(_bytes(root, name, {})).hexdigest() != digest
           for name, digest in file_hashes.items()):
        raise RawResultError("E1 asset changed during loading")
    extracts = _jsonl(root, "review_materials/evidence_source_extracts.jsonl", file_hashes) or []
    if any(file_hashes.get(relative) != expected for relative, expected in pinned.items()):
        raise RawResultError("E1 asset changed while reading Gold excerpts")
    return {"identity": identity, "identity_sha256": hashlib.sha256(identity_bytes).hexdigest(),
            "cases": by_id, "file_hashes": file_hashes,
             "validation_level": "e1_loader" if full_validation else "fixture_hashes_only",
             "corpus_manifest": corpus_manifest,
            "evidence_extracts": extracts,
            "formal_eligible_ids": eligible}


def _formal_attempt(attempt: dict, case: dict, corpus: dict) -> None:
    """Bind a saved attempt to the pinned questions and uploaded corpus."""
    expected_questions = [turn["user"] for turn in case.get("turns") or [] if not turn.get("scored")]
    expected_questions.append(case["question"])
    history = attempt.get("history") or []
    if len(history) > len(expected_questions) or any(
        turn.get("question") != expected_questions[index] or
        (turn.get("scored") is True) != (index == len(expected_questions) - 1)
        for index, turn in enumerate(history)
    ):
        raise RawResultError("Formal Attempt questions or scored turn differ from E1")
    all_documents = set(case["knowledge_base"]["all_documents"])
    documents = attempt.get("documents") or {}
    if history and set(documents) != all_documents:
        raise RawResultError("Formal Attempt corpus differs from E1 knowledge base")
    indexed = {row["stable_id"]: row for row in corpus["files"]}
    seen: set[int] = set()
    for stable, row in documents.items():
        if (stable not in all_documents or not isinstance(row, dict) or
                type(row.get("id")) is not int or row["id"] <= 0 or row["id"] in seen or
                type(row.get("content_version")) is not int or row["content_version"] <= 0 or
                type(row.get("version_id")) is not int or row["version_id"] <= 0 or
                row.get("sha256") != indexed[stable]["sha256"]):
            raise RawResultError("Formal Attempt document identity or version is invalid")
        seen.add(row["id"])
    for key in ("user_id", "kb_id", "session_id"):
        if history and (type(attempt.get(key)) is not int or attempt[key] <= 0):
            raise RawResultError(f"Formal Attempt {key} is missing")
    expected_thread = f"user-{attempt.get('user_id')}-chat-{attempt.get('session_id')}"
    if history and attempt.get("thread_id") != expected_thread:
        raise RawResultError("Formal Attempt Thread identity is inconsistent")
    expected_scope = case.get("system_setup", {}).get("scored_turn_selected_documents")
    expected_ids = ({documents[stable]["id"] for stable in expected_scope}
                    if expected_scope is not None and history else None)
    if expected_scope is None and set(case["allowed_documents"]) != all_documents:
        raise RawResultError("Formal Attempt cannot prove allowed document scope")
    for index, turn in enumerate(history):
        detail = turn.get("detail") or {}
        if (turn.get("session_id") != attempt["session_id"] or
                turn.get("thread_id") != expected_thread or
                detail.get("session_id") != attempt["session_id"] or
                detail.get("knowledge_base_id") != attempt["kb_id"]):
            raise RawResultError("Formal Attempt Run session or KB mismatch")
        selected = detail.get("selected_document_ids")
        if index == len(expected_questions) - 1 and expected_ids is not None:
            if not isinstance(selected, list) or set(selected) != expected_ids:
                raise RawResultError("Formal Attempt selected document scope mismatch")
        elif index == len(expected_questions) - 1 and selected is not None:
            raise RawResultError("Formal Attempt selected document scope differs from E2 case")
        elif selected is not None and (not isinstance(selected, list) or
                                         not set(selected) <= seen):
            raise RawResultError("Formal Attempt selected documents are unknown")
        versions = detail.get("selected_document_versions") or {}
        mapped_versions = {str(row["id"]): row["content_version"] for row in documents.values()}
        if not isinstance(versions, dict) or any(mapped_versions.get(str(doc_id)) != version
                                                  for doc_id, version in versions.items()):
            raise RawResultError("Formal Attempt selected document version mismatch")


def _check_sidecar(rows: list[dict] | None, *, run_id: str, case_id: str,
                   attempt_id: str, schema: bool = True,
                   version: str = SCHEMA) -> None:
    for row in rows or []:
        if row.get("run_id") != run_id or row.get("schema_version") != version:
            raise RawResultError("Turn sidecar Run/schema mismatch")
        if schema and (row.get("case_id") != case_id or row.get("attempt_id") != attempt_id):
            raise RawResultError("Turn sidecar Attempt/Case mismatch")


def load_raw_batch(batch_dir: Path, *, identity_path: Path, dataset_root: Path) -> dict:
    """Return parsed bytes and SHA-256s; source files are never opened for writing."""
    root = Path(batch_dir).resolve()
    if not root.is_dir():
        raise RawResultError("E2 batch directory is missing")
    hashes: dict[str, str] = {}
    manifest = _json(root, "run_manifest.json", hashes)
    result = _json(root, "result_manifest.json", hashes, required=False)
    batch_cases = _jsonl(root, "cases.jsonl", hashes)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA:
        raise RawResultError("Unsupported E2 manifest schema")
    version = manifest["schema_version"]
    batch_id = manifest.get("batch_id")
    mode = manifest.get("mode")
    if batch_id != root.name or mode not in {"mock", "fixture", "formal"}:
        raise RawResultError("E2 batch ID or mode mismatch")
    if mode == "fixture" and manifest.get("synthetic_fixture") is not True:
        raise RawResultError("Gold-linked fixture must declare synthetic provenance")
    if manifest.get("status") not in {"provisioning", "running", "cleanup_pending", "completed", "failed"}:
        raise RawResultError("Invalid E2 batch status")
    if manifest.get("status") == "completed" and result is None:
        raise RawResultError("Completed batch has no result manifest")
    if result is not None and (result.get("schema_version") != version or
                               result.get("batch_id") != batch_id or
                               result.get("status") != manifest.get("status")):
        raise RawResultError("E2 result manifest mismatch")
    facts = manifest.get("dataset")
    if not isinstance(facts, dict) or facts.get("schema_version") != version:
        raise RawResultError("E2 dataset preflight is missing")
    e1 = _e1_assets(identity_path, dataset_root, facts.get("dataset_identity"),
                    fixture_only=mode == "mock")
    corpus_hash = e1["file_hashes"].get("review_materials/corpus_manifest.json")
    if corpus_hash != facts.get("corpus_manifest_sha256"):
        raise RawResultError("E1 corpus manifest hash mismatch")
    if not isinstance(batch_cases, list) or not batch_cases:
        raise RawResultError("E2 case list is missing")
    cases = {}
    for row in batch_cases:
        cid = row.get("case_id")
        if row.get("schema_version") != version or not isinstance(cid, str) or cid in cases:
            raise RawResultError("Invalid or duplicate E2 case")
        if mode in {"fixture", "formal"}:
            gold = e1["cases"].get(cid)
            if (gold is None or cid not in facts.get("selected_cases", []) or
                    (mode == "formal" and cid not in e1["formal_eligible_ids"])):
                raise RawResultError("Formal case is absent from its pinned E1 dataset")
            expected = {"question": gold["question"], "knowledge_base": gold["knowledge_base"],
                        "allowed_documents": gold["allowed_documents"], "turns": gold.get("turns") or []}
            if any(row.get(key) != value for key, value in expected.items()):
                raise RawResultError("Formal case content differs from pinned E1")
        elif cid in e1["cases"]:
            raise RawResultError("Mock case collides with a pinned Gold case")
        cases[cid] = row
    if mode in {"fixture", "formal"} and set(cases) != set(facts.get("selected_cases") or []):
        raise RawResultError("Formal case selection mismatch")
    listed = (result or {}).get("attempts")
    if listed is not None and (not isinstance(listed, list) or
                               len(listed) != result.get("attempt_count") or
                               len({row.get("attempt_id") for row in listed}) != len(listed)):
        raise RawResultError("Invalid E2 attempt manifest")
    disk_attempts = {path.parent.name for path in (root / "attempts").glob("*/attempt.json")}
    attempt_names = ([row.get("attempt_id") for row in listed] if listed is not None else
                     sorted(disk_attempts))
    if listed is not None and set(attempt_names) != disk_attempts:
        raise RawResultError("E2 attempt directories differ from result manifest")
    attempts = []
    seen_runs: set[str] = set()
    for attempt_id in attempt_names:
        if not isinstance(attempt_id, str) or not _NAME.fullmatch(attempt_id):
            raise RawResultError("Invalid E2 attempt ID")
        attempt = _json(root, f"attempts/{attempt_id}/attempt.json", hashes)
        if not isinstance(attempt, dict) or attempt.get("schema_version") != version or attempt.get("attempt_id") != attempt_id:
            raise RawResultError("E2 Attempt identity mismatch")
        cid = attempt.get("case_id")
        if cid not in cases:
            raise RawResultError("E2 Attempt case mismatch")
        if mode in {"fixture", "formal"}:
            _formal_attempt(attempt, e1["cases"][cid], e1["corpus_manifest"])
        if listed is not None:
            row = next(item for item in listed if item["attempt_id"] == attempt_id)
            if any(attempt.get(key) != row.get(key) for key in ("case_id", "replicate_index", "retry_index", "status", "cleanup_status")):
                raise RawResultError("E2 Attempt differs from result manifest")
        turns = []
        scored_count = 0
        for index, turn in enumerate(attempt.get("history") or [], 1):
            run_id = turn.get("run_id")
            detail = turn.get("detail")
            if (not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id) or
                    run_id in seen_runs or not isinstance(detail, dict) or detail.get("run_id") != run_id):
                raise RawResultError("Duplicate or mismatched E2 Run ID")
            seen_runs.add(run_id)
            if turn.get("scored") is True:
                scored_count += 1
            directory = f"attempts/{attempt_id}/turn-{index}"
            events = _jsonl(root, _turn_sidecar(turn, directory, "events.jsonl"), hashes,
                            required=detail.get("status") in {"completed", "partial_completed", "failed", "cancelled", "interrupted"})
            tool_events = _jsonl(root, _turn_sidecar(turn, directory, "tool_events.jsonl"),
                                 hashes, required=False)
            evidence = _jsonl(root, _turn_sidecar(turn, directory, "evidence_registry.jsonl"),
                              hashes, required=False)
            checkpoint = _json(root, f"{directory}/checkpoint_messages.json", hashes, required=False)
            trace_name = turn.get("model_request_trace")
            model_requests = None
            if trace_name is not None:
                if not isinstance(trace_name, str) or trace_name.replace("\\", "/") != f"model_requests/{run_id}.jsonl":
                    raise RawResultError("Model request path crosses its Run")
                model_requests = _jsonl(root, f"model_requests/{run_id}.jsonl", hashes, required=False)
                _check_sidecar(model_requests, run_id=run_id, case_id=cid,
                               attempt_id=attempt_id, schema=False, version=version)
            _check_sidecar(tool_events, run_id=run_id, case_id=cid,
                           attempt_id=attempt_id, version=version)
            _check_sidecar(evidence, run_id=run_id, case_id=cid,
                           attempt_id=attempt_id, version=version)
            if events is not None:
                seqs = [row.get("seq") for row in events]
                if (not seqs or seqs != list(range(1, len(seqs) + 1)) or
                        any(row.get("run_id") != run_id for row in events) or
                        detail.get("last_event_seq") != seqs[-1]):
                    raise RawResultError("E2 event sequence or Run mismatch")
                terminal = {"completed": "run_completed", "partial_completed": "run_partial_completed",
                            "failed": "run_failed", "cancelled": "run_cancelled",
                            "interrupted": "run_interrupted"}.get(detail.get("status"))
                if terminal and events[-1].get("type") != terminal:
                    raise RawResultError("E2 Run terminal event/status mismatch")
                by_seq = {row["seq"]: row for row in events}
                for side in (tool_events or []) + (evidence or []):
                    if side.get("seq") not in by_seq:
                        raise RawResultError("Sidecar event sequence is absent from RunEvent")
            raw_index = None
            index_name = f"{directory}/raw_index.json"
            raw_index = _json(root, index_name, hashes)
            if (not isinstance(raw_index, dict) or raw_index.get("schema_version") != SCHEMA or
                    raw_index.get("run_id") != run_id or raw_index.get("attempt_id") != attempt_id or
                    raw_index.get("case_id") != cid or raw_index.get("turn_id") != f"turn-{index}"):
                raise RawResultError("E2 raw index identity mismatch")
            allowed = {_turn_sidecar(turn, directory, "events.jsonl"),
                       _turn_sidecar(turn, directory, "evidence_registry.jsonl"),
                       f"model_requests/{run_id}.jsonl"}
            declared = raw_index.get("files")
            if (not isinstance(declared, dict) or not declared or
                    set(declared) - allowed or
                    any(not isinstance(item, dict) or
                        hashes.get(name) != item.get("sha256") or
                        _inside(root, name).stat().st_size != item.get("size_bytes")
                        for name, item in declared.items())):
                raise RawResultError("E2 raw index file hash or path mismatch")
            if (events is not None and
                    _turn_sidecar(turn, directory, "events.jsonl") not in declared):
                raise RawResultError("E2 raw index omits the event stream")
            if (evidence is not None and
                    _turn_sidecar(turn, directory, "evidence_registry.jsonl") not in declared):
                raise RawResultError("E2 raw index omits the Evidence Registry")
            if model_requests is not None and f"model_requests/{run_id}.jsonl" not in declared:
                raise RawResultError("E2 raw index omits model callback input")
            if (raw_index.get("event_count") != len(events or []) or
                    raw_index.get("evidence_count") != len(evidence or []) or
                    raw_index.get("status") not in {"complete", "partial", "failed"} or
                    (raw_index.get("status") == "complete" and raw_index.get("issues"))):
                raise RawResultError("E2 raw index count or status mismatch")
            for item in evidence or []:
                quote = (item.get("source") or {}).get("quote")
                if (item.get("snapshot_boundary") not in
                        {"tool_message", "post_delivery_snapshot"} or
                        (isinstance(quote, str) and
                         item.get("quote_sha256") != hashlib.sha256(
                             quote.encode("utf-8")).hexdigest())):
                    raise RawResultError("E2 Evidence quote or boundary mismatch")
            if any(row.get("event_id") != f"{run_id}:{row.get('seq')}" or
                   row.get("turn_id") != f"turn-{index}" or
                   row.get("event_type") != row.get("type") for row in events or []):
                raise RawResultError("E2 Raw v2 event identity mismatch")
            for name, rows in (("tool", tool_events), ("evidence", evidence)):
                if rows is not None and len({row.get("seq") for row in rows}) != len(rows):
                    raise RawResultError(f"Duplicate {name} sidecar event sequence")
            turns.append({"turn_id": f"turn-{index}", "index": index,
                          "raw": turn, "events": events, "tool_events": tool_events,
                          "evidence_registry": evidence, "checkpoint_messages": checkpoint,
                          "model_requests": model_requests, "raw_index": raw_index})
        if scored_count > 1 or (scored_count == 1 and turns[-1]["raw"].get("scored") is not True):
            raise RawResultError("Invalid E2 scored-turn boundary")
        if attempt.get("status") == "completed" and scored_count != 1:
            raise RawResultError("Completed E2 Attempt has no scored turn")
        attempts.append({"raw": attempt, "turns": turns})
    if any(hashlib.sha256(_bytes(root, name, {})).hexdigest() != digest
           for name, digest in hashes.items()):
        raise RawResultError("E2 raw artifact changed during loading")
    return {"root": root, "run_manifest": manifest, "result_manifest": result,
            "batch_cases": cases, "e1": e1, "attempts": attempts,
            "raw_file_hashes": hashes}
