"""E2 raw-observation runner over isolated Compose and real HTTP APIs.

Validate and formal eligibility checks run before Docker or database access.
Mock uses only synthetic material and an in-Compose deterministic provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import secrets
import socket
import subprocess
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

from evaluation.agent_dataset import V2_LOCAL, dataset_identity, file_hash, load_cases, load_v2_cases
from evaluation.model_config import e2_compose_environment, e2_configuration_status
from app.agent.trace_v3 import safe as redact_trace_value

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "evaluation" / "compose.e2.yml"
FORMAL_COMPOSE = ROOT / "evaluation" / "compose.e2.formal.yml"
RESULTS = ROOT / "evaluation" / "results"
TERMINAL = {"completed", "partial_completed", "failed", "cancelled", "interrupted"}
SCHEMA = "deepdoc-e2-raw-v2"
SYNTHETIC = b"# E2 sample\n\nThe blue whale sample count is 42.\n"


class WorkerProcessingError(RuntimeError):
    pass


class WorkerWaitTimeout(TimeoutError):
    pass


class RunnerCaptureTimeout(TimeoutError):
    pass


class UploadRejectedError(RuntimeError):
    pass


class TraceArchiveIncomplete(RuntimeError):
    """The host Raw archive cannot yet replace the live Compose source."""


def now() -> str:
    return datetime.now(UTC).isoformat()


def runner_failure(exc: BaseException, stage: str) -> dict:
    message = str(redact_trace_value(str(exc)))
    if stage == "sse_reconnect":
        origin = "runner_sse"
        detail = ("read_timeout" if isinstance(exc, httpx.ReadTimeout) else
                  "disconnect" if isinstance(exc, httpx.HTTPError) else "parse_error")
    elif isinstance(exc, (WorkerProcessingError, WorkerWaitTimeout)):
        origin = "worker"
        detail = "processing_failed" if isinstance(exc, WorkerProcessingError) else "wait_expired"
    elif isinstance(exc, UploadRejectedError):
        origin = "runner_upload"
        detail = None
    elif stage == "compose_cleanup":
        origin = "cleanup"
        detail = None
    elif stage == "trace_verification":
        origin = "trace"
        detail = None
    elif isinstance(exc, TimeoutError):
        origin = "runner_wait"
        detail = None
    elif isinstance(exc, httpx.HTTPError):
        origin = "runner_http"
        detail = None
    elif stage.startswith("worker"):
        origin = "worker"
        detail = None
    else:
        origin = "runner"
        detail = None
    return {"schema_version": SCHEMA, "occurred_at": now(),
            "origin": origin, "stage": stage, "detail": detail,
            "exception_type": type(exc).__name__,
            "exception_message": message,
            "traceback": redact_trace_value("".join(traceback.format_exception(exc)))}


def atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if path.name in {".credentials.json", ".e2-secrets.json"}:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def append(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def atomic_text(path: Path, value: str, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if private:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def rows(path: Path, *, diagnostic_dir: Path | None = None) -> list[dict]:
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        # Preserve the exact Raw bytes. The durable RunEvent cursor can replay
        # into a separate derived file; reading must never repair in place.
        torn = data[data.rfind(b"\n") + 1:]
        diagnostic = diagnostic_dir / (path.name + ".damage.json") if diagnostic_dir else None
        if diagnostic is not None and not diagnostic.exists():
            atomic(diagnostic, {"schema_version": "deepdoc-e2-damage-v1",
                                "source": path.name,
                                "source_sha256": hashlib.sha256(data).hexdigest(),
                                "tail_sha256": hashlib.sha256(torn).hexdigest(),
                                "tail_size_bytes": len(torn),
                                "valid_prefix_size_bytes": len(data) - len(torn),
                                "reason": "unterminated_jsonl_tail"})
        data = data[:len(data) - len(torn)]
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line]


def writable_jsonl(path: Path, diagnostic_dir: Path) -> Path:
    """Fork a torn Raw log once; never append behind its damaged tail."""
    if not path.exists():
        return path
    prior = sorted(diagnostic_dir.glob(path.name + ".recovered*.jsonl"),
                   key=lambda candidate: int(candidate.name.removesuffix(".jsonl").split(
                       ".recovered")[-1] or "1"))
    if prior:
        initial = read(diagnostic_dir / (path.name + ".damage.json"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != initial["source_sha256"]:
            raise RuntimeError("Damaged Raw file changed after recovery was recorded")
    source = prior[-1] if prior else path
    data = source.read_bytes()
    if not data or data.endswith(b"\n"):
        return source
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    number = len(prior) + 1
    suffix = "" if number == 1 else str(number)
    derivative = diagnostic_dir / (path.name + f".recovered{suffix}.jsonl")
    original_hash = hashlib.sha256(data).hexdigest()
    prefix = data[:data.rfind(b"\n") + 1]
    tail = data[len(prefix):]
    atomic(diagnostic_dir / (source.name + ".damage.json"), {
        "schema_version": "deepdoc-e2-damage-v1", "source": str(source),
        "source_sha256": original_hash, "tail_sha256": hashlib.sha256(tail).hexdigest(),
        "tail_size_bytes": len(tail), "valid_prefix_sha256": hashlib.sha256(prefix).hexdigest(),
        "recovered_file": derivative.name, "recovery_method": "valid_prefix_then_durable_run_event_replay"})
    temporary = derivative.with_name(derivative.name + "." + uuid4().hex + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(prefix)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, derivative)
    return derivative


def effective_jsonl(path: Path) -> Path:
    diagnostics = path.parent / "recovery_diagnostics"
    derivatives = sorted(diagnostics.glob(path.name + ".recovered*.jsonl"),
                         key=lambda candidate: int(candidate.name.removesuffix(".jsonl").split(
                             ".recovered")[-1] or "1"))
    return derivatives[-1] if derivatives else path


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def batch_ownership(directory: Path):
    """Hold an OS lock for every side effect in one batch, including cleanup."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".runner.lock"
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Evaluation batch already owned: {directory.name}") from exc
        try:
            # Metadata is diagnostic only; the OS lock owns exclusion and is
            # released even if the process is killed.
            atomic(directory / ".runner-owner.json", {
                "batch_id": directory.name, "pid": os.getpid(),
                "acquired_at": now()})
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def verify_v3_trace(root: Path, turn_dir: Path, run_id: str,
                    *, wait_seconds: float = 120, required: bool = False) -> str | None:
    """Wait for backend archival, then independently verify V3 bytes and links."""
    trace_dir = root / "run_traces" / run_id / "v3"
    deadline = None if wait_seconds is None else time.monotonic() + wait_seconds
    while required and not trace_dir.exists() and (deadline is None or time.monotonic() < deadline):
        time.sleep(0.5)
    if not trace_dir.exists():
        if not required:
            return None  # Historical E2 Raw v1 and V2 remain readable.
        output = turn_dir / "trace_v3_verification.json"
        if output.exists():
            output = turn_dir / f"trace_v3_verification-{uuid4().hex}.json"
        atomic(output, {"schema_version": "deepdoc-trace-v3-review", "run_id": run_id,
                        "status": "failed", "issues": ["required_trace_missing"],
                        "verified_at": now()})
        return str(output.relative_to(root))
    manifest_path = trace_dir / "capture_manifest.json"
    while deadline is None or time.monotonic() < deadline:
        if manifest_path.is_file():
            try:
                if read(manifest_path).get("finished"):
                    break
            except (OSError, ValueError):
                pass
        time.sleep(0.5)
    issues: list[str] = []
    try:
        manifest = read(manifest_path) if manifest_path.is_file() else {}
    except (OSError, ValueError):
        manifest = {}
        issues.append("manifest_unreadable")
    if manifest.get("schema_version") != "deepdoc-trace-v3" or manifest.get("run_id") != run_id:
        issues.append("manifest_identity_mismatch")
    if required and manifest.get("trace_schema_version") != "deepdoc-trace-v4":
        issues.append("required_trace_schema_missing")
    if not manifest.get("finished"):
        issues.append("backend_trace_not_finished")
    declared_files = manifest.get("files") or []
    if required and manifest.get("files_sha256") != hashlib.sha256(json.dumps(
            declared_files, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest():
        issues.append("manifest_file_list_digest_mismatch")
    declared_paths = [item.get("path") for item in declared_files if isinstance(item, dict)]
    actual_paths = [path.relative_to(trace_dir).as_posix() for path in trace_dir.rglob("*")
                    if path.is_file() and path.name != "capture_manifest.json"]
    if (len(declared_paths) != len(set(declared_paths)) or
            set(declared_paths) != set(actual_paths)):
        issues.append("trace_file_inventory_mismatch")
    verified_hashes = 0
    for item in declared_files:
        if not isinstance(item, dict):
            issues.append("invalid_file_reference")
            continue
        relative = item.get("path")
        if not isinstance(relative, str):
            issues.append("invalid_file_reference")
            continue
        target = (trace_dir / relative).resolve()
        if not target.is_relative_to(trace_dir.resolve()) or not target.is_file():
            issues.append("missing_or_escaping_file:" + relative)
        elif target.stat().st_size != item.get("size_bytes") or file_hash(target) != item.get("sha256"):
            issues.append("file_integrity_mismatch:" + relative)
        else:
            verified_hashes += 1
    event_file = trace_dir / "run_events.jsonl"
    try:
        events = rows(event_file) if event_file.is_file() else []
    except (OSError, ValueError, UnicodeError):
        events = []
        issues.append("trace_event_stream_unreadable")
    sequences = [row.get("seq") for row in events]
    if sequences != list(range(1, len(events) + 1)) or len(events) != manifest.get("last_seq"):
        issues.append("event_sequence_mismatch")
    for dimension_name, category, field, start_phase, terminal_phases in (
        ("model_calls", "model", "call_id", "started", {"completed", "failed"}),
        ("provider_calls", "model_http", "http_call_id", "request_started",
         {"response_completed", "response_partial", "request_failed"}),
        ("tool_calls", "tool", "call_ref", "started", {"completed", "failed", "cancelled"}),
        ("tool_executions", "tool_execution", "callback_id", "started",
         {"completed", "failed", "cancelled"}),
        ("graph_nodes", "graph", "node_id", "node_started",
         {"node_completed", "node_failed", "node_cancelled"}),
    ):
        starts = [row.get("data", {}).get(field) for row in events
                  if row.get("category") == category and row.get("phase") == start_phase]
        terminals = [row.get("data", {}).get(field) for row in events
                     if row.get("category") == category and row.get("phase") in terminal_phases]
        declared = (manifest.get("dimensions") or {}).get(dimension_name, {})
        if declared.get("expected_count") != len(starts):
            issues.append(dimension_name + "_expected_count_mismatch")
        if (None in starts or None in terminals or len(starts) != len(set(starts))
                or len(terminals) != len(set(terminals)) or set(starts) != set(terminals)):
            issues.append(dimension_name + "_call_pair_mismatch")
        if declared.get("actual_count") != len(terminals):
            issues.append(dimension_name + "_terminal_count_mismatch")
        for identifier in starts:
            if not isinstance(identifier, str) or not identifier:
                continue
            key = hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:16] if (
                dimension_name in {"model_calls", "tool_executions"}) else identifier
            if dimension_name == "model_calls":
                directory_name, request_name, response_name = (
                    f"model_calls/{key}", "callback_request.json", "callback_response.json")
            elif dimension_name == "provider_calls":
                directory_name, request_name, response_name = (
                    f"model_calls/http-{key}", "request.json", "response.json")
            elif dimension_name == "tool_calls":
                directory_name, request_name, response_name = (
                    f"tool_calls/{key}", "request.json", "response.json")
            elif dimension_name == "tool_executions":
                directory_name, request_name, response_name = (
                    f"tool_executions/{key}", "request.json", "response.json")
            else:
                directory_name, request_name, response_name = (
                    "state_snapshots", f"{key}-input.json", f"{key}-output.json")
            base = trace_dir / directory_name
            try:
                request_payload = read(base / request_name)
                if request_payload.get(field) != identifier:
                    issues.append(dimension_name + "_request_identity_mismatch")
            except (OSError, ValueError, AttributeError):
                issues.append(dimension_name + "_request_missing_or_invalid")
            if identifier not in terminals:
                continue
            terminal = next(row for row in events if row.get("category") == category and
                            row.get("phase") in terminal_phases and
                            row.get("data", {}).get(field) == identifier)
            if terminal["phase"] in {"cancelled", "node_cancelled"}:
                continue
            response = base / response_name
            if dimension_name == "provider_calls" and terminal["phase"] == "request_failed" and not response.is_file():
                response = base / "error.json"
            try:
                response_payload = read(response)
                if response_payload.get(field) != identifier:
                    issues.append(dimension_name + "_response_identity_mismatch")
                if (dimension_name == "model_calls" and terminal["phase"] == "completed"
                        and not response_payload.get("generation_records")):
                    issues.append("model_outputs_generations_missing")
                if (dimension_name == "tool_calls" and terminal["phase"] in {"completed", "failed"}
                        and "tool_message" not in response_payload):
                    issues.append("tool_outputs_message_missing")
            except (OSError, ValueError, AttributeError):
                issues.append(dimension_name + "_response_missing_or_invalid")
    structured_drafts = sum(row.get("category") == "structured" and
                            row.get("phase") == "draft_captured" for row in events)
    structured_verdicts = sum(row.get("category") == "structured" and
                              row.get("phase") in {"accepted", "rejected"} for row in events)
    if structured_drafts:
        draft_path = trace_dir / "structured_results" / "raw_draft.json"
        verdict_path = trace_dir / "structured_results" / "validation.jsonl"
        if structured_drafts != 1 or not draft_path.is_file():
            issues.append("structured_draft_missing_or_duplicate")
        if structured_verdicts != 1 or not verdict_path.is_file():
            issues.append("structured_validation_missing_or_duplicate")
        else:
            try:
                if len(rows(verdict_path)) != structured_verdicts:
                    issues.append("structured_validation_count_mismatch")
            except (OSError, ValueError, UnicodeError):
                issues.append("structured_validation_unreadable")
    for name, observed in (("structured_result", structured_drafts),
                           ("validation", structured_verdicts)):
        declared = (manifest.get("dimensions") or {}).get(name, {})
        if required and declared.get("expected_count") != structured_drafts:
            issues.append(name + "_expected_count_mismatch")
        if required and declared.get("captured_count") != observed and name == "validation":
            issues.append(name + "_captured_count_mismatch")
    error_count = sum(row.get("category") == "run" and
                      row.get("phase") in {"error", "timeout_before_cancel"}
                      for row in events)
    error_files = list((trace_dir / "errors").glob("*.json"))
    if error_count != len(error_files):
        issues.append("error_diagnostics_count_mismatch")
    if required and (manifest.get("dimensions") or {}).get("events", {}).get(
            "captured_count") != len(events):
        issues.append("events_captured_count_mismatch")
    product_file = effective_jsonl(turn_dir / "events.jsonl")
    if required and not product_file.is_file():
        issues.append("product_event_stream_missing")
    if product_file.is_file():
        try:
            product_events = rows(product_file)
        except (OSError, ValueError, UnicodeError):
            product_events = []
            issues.append("product_event_stream_unreadable")
        for phase, dimension_name in (("model_started", "model_calls"),
                                      ("tool_execution_started", "tool_executions"),
                                      ("tool_started", "tool_calls")):
            observed = sum(row.get("type") == "progress" and
                           (row.get("payload") or {}).get("phase") == phase
                           for row in product_events)
            declared = (manifest.get("dimensions") or {}).get(dimension_name, {})
            if observed != declared.get("expected_count"):
                issues.append(dimension_name + "_product_event_count_mismatch")
    for name, dimension in (manifest.get("dimensions") or {}).items():
        if dimension.get("unresolved_count", 0):
            issues.append(name + "_unresolved")
        elif dimension.get("status") in {"partial", "incomplete", "failed", "unresolved"}:
            issues.append(name + "_" + dimension["status"])
        elif name == "tool_executions" and dimension.get("status") == "unverifiable":
            issues.append(name + "_unverifiable")
        elif (name == "provider_calls" and dimension.get("status") == "unverifiable"
              and dimension.get("expected_count", 0)):
            issues.append(name + "_unverifiable")
    if manifest.get("failures"):
        issues.append("backend_capture_failures")
    if required and manifest.get("capture_status") != "complete":
        issues.append("capture_not_complete")
    if not issues:
        review_status = "complete"
    elif any(token in issue for issue in issues for token in (
            "integrity_mismatch", "digest_mismatch", "identity_mismatch",
            "unreadable", "missing_or_invalid", "response_identity_mismatch",
            "request_identity_mismatch", "expected_count_mismatch")):
        review_status = "failed"
    elif any("unresolved" in issue or "call_pair_mismatch" in issue for issue in issues):
        review_status = "unresolved"
    elif any("unverifiable" in issue for issue in issues):
        review_status = "unverifiable"
    else:
        review_status = "partial"
    result = {"schema_version": "deepdoc-trace-v3-review", "run_id": run_id,
               "verified_at": now(), "status": review_status,
              "issues": issues, "manifest_path": str(manifest_path.relative_to(root)),
              "manifest_sha256": file_hash(manifest_path) if manifest_path.is_file() else None,
               "verified_file_count": len(declared_files),
               "hash_verified_count": verified_hashes,
              "event_count": len(events)}
    output = turn_dir / "trace_v3_verification.json"
    if output.exists():
        output = turn_dir / f"trace_v3_verification-{uuid4().hex}.json"
    atomic(output, result)
    return str(output.relative_to(root))


def git(command: str) -> str | None:
    result = subprocess.run(["git", *command.split()], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def preflight(mode: str, case_ids: list[str], root: Path = V2_LOCAL) -> dict:
    """Never create infrastructure if formal eligibility is absent."""
    v1 = load_cases()
    v2 = load_v2_cases(dataset_root=root)
    if len(v1) != 25 or len(v2) != dataset_identity(version="v2")["case_count"]:
        raise ValueError("Pinned dataset case counts changed")
    selected = [case for case in v2 if not case_ids or case.id in case_ids]
    if case_ids and {case.id for case in selected} != set(case_ids):
        raise ValueError("Unknown E2 case ID")
    eligible = load_v2_cases(dataset_root=root, formal_only=True)
    if mode == "formal" and (not selected or
                             {case.id for case in selected} - {case.id for case in eligible}):
        raise PermissionError("Formal run blocked before side effects: corpus not eligible for external model processing")
    identity = dataset_identity(version="v2")
    model_status = e2_configuration_status()
    return {"schema_version": SCHEMA, "v1_count": len(v1), "v2_count": len(v2),
            "formal_eligible": len(eligible), "selected_cases": [case.id for case in selected],
            "application_deadline_policy": "configured",
            "dataset_identity": identity,
            "corpus_manifest_sha256": file_hash(root / "review_materials" / "corpus_manifest.json"),
            "environment": {"project_prefix": "deepdoc-e2-",
                            "database": "deepdoc_evaluation",
                            "storage_volume": "e2-documents",
                            **model_status}}


def formal_configuration() -> dict[str, str]:
    """Use the effective project Chat and Embedding settings for Formal."""
    return e2_compose_environment()


def free_port() -> int:
    with socket.socket() as stream:
        stream.bind(("127.0.0.1", 0))
        return stream.getsockname()[1]


class Store:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.manifest = self.directory / "run_manifest.json"

    def begin(self, facts: dict, *, mode: str = "mock", repeats: int = 1,
              model: str = "e2-deterministic", embedding: str = "e2-deterministic-embedding",
              diagnostics: bool = False) -> None:
        if self.manifest.exists():
            raise FileExistsError("Existing batch requires --resume")
        if mode == "formal" and repeats != 3:
            raise ValueError("Formal attempts require exactly three independent repetitions")
        self.directory.mkdir(parents=True, exist_ok=True)
        diff = subprocess.run(["git", "diff", "--binary", "HEAD"], cwd=ROOT, capture_output=True).stdout
        runner_files = ("evaluation/runner.py", "evaluation/mock_provider.py",
                        "evaluation/compose.e2.yml", "evaluation/compose.e2.formal.yml",
                        "app/agent/e2_trace.py",
                        "app/agent/trace_v3.py", "app/agent/trace_v3_http.py",
                        "app/agent/trace_v3_embedding.py",
                        "app/agent/diagnostics.py", "app/agent/tool_events.py",
                        "app/agent/execution.py", "app/agent/analysis.py",
                        "app/agent/factory.py", "app/agent/runtime.py",
                        "app/embeddings.py", "app/document_processing.py",
                        "app/document_worker.py")
        runner_hashes = {name: file_hash(ROOT / name) for name in runner_files}
        worktree_hash = hashlib.sha256(
            diff + json.dumps(runner_hashes, sort_keys=True).encode("utf-8")).hexdigest()
        atomic(self.manifest, {"schema_version": SCHEMA, "batch_id": self.directory.name,
                              "mode": mode, "status": "provisioning", "created_at": now(),
                              "dataset": facts, "git_commit": git("rev-parse HEAD"),
                              "git_dirty": bool(git("status --porcelain")),
                              "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
                              "runner_files_sha256": runner_hashes,
                              "worktree_sha256": worktree_hash,
                              "model": model, "embedding": embedding,
                              "diagnostics_enabled": diagnostics,
                              "concurrency": 1, "repeats": repeats})

    def update(self, **fields) -> dict:
        value = read(self.manifest)
        value.update(fields)
        value["updated_at"] = now()
        atomic(self.manifest, value)
        return value

    def verify_resume(self, facts: dict, mode: str, *, diagnostics: bool = False) -> dict:
        manifest = read(self.manifest)
        if manifest.get("schema_version") != SCHEMA or manifest.get("mode") != mode:
            raise ValueError("Resume batch schema or mode mismatch")
        if manifest.get("status") == "completed":
            raise ValueError("Completed Evaluation batch cannot be resumed")
        if manifest.get("dataset") != facts:
            raise ValueError("Pinned Evaluation dataset changed since batch creation")
        if manifest.get("diagnostics_enabled", False) != diagnostics:
            raise ValueError("Resume diagnostics mode differs from the batch")
        return manifest

    def save_cases(self, rows: list[dict]) -> None:
        path = self.directory / "cases.jsonl"
        if path.exists():
            return
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps({"schema_version": SCHEMA, **row},
                                        ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def finish(self, status: str) -> dict:
        result = read(self.manifest)
        result.update(status=status, finished_at=now(), updated_at=now())
        attempts = [read(path) for path in sorted((self.directory / "attempts").glob("*/attempt.json"))]
        atomic(self.directory / "result_manifest.json", {
            "schema_version": SCHEMA, "batch_id": result["batch_id"], "status": status,
            "attempt_count": len(attempts), "attempts": [
                {"attempt_id": item["attempt_id"], "case_id": item["case_id"],
                 "status": item.get("status"), "cleanup_status": item.get("cleanup_status"),
                 "raw_capture_status": item.get("raw_capture_status"),
                 "diagnostics_status": item.get("diagnostics_status"),
                 "replicate_index": item["replicate_index"],
                 "retry_index": item["retry_index"]} for item in attempts],
            "finished_at": now(),
        })
        # Commit the terminal batch status last. A crash between these writes
        # can resume and rebuild the result manifest without losing attempts.
        atomic(self.manifest, result)
        return result


class Stack:
    def __init__(self, store: Store, resume: bool, *, mode: str = "mock",
                  provider: dict[str, str] | None = None, diagnostics: bool = False):
        self.store = store
        self.compose = COMPOSE if mode == "mock" else FORMAL_COMPOSE
        secret_path = store.directory / ".e2-secrets.json"
        if resume:
            self.secret = read(secret_path)
        else:
            self.secret = {"project": "deepdoc-e2-" + uuid4().hex[:10],
                           "app_port": free_port(), "db_port": free_port(),
                           "password": secrets.token_urlsafe(24), "jwt": secrets.token_urlsafe(36)}
            atomic(secret_path, self.secret)
            try:
                os.chmod(secret_path, 0o600)
            except OSError:
                pass
        if not self.secret["project"].startswith("deepdoc-e2-"):
            raise ValueError("Not an Evaluation Compose project")
        self.env_file = store.directory / ".e2-compose.env"
        self.provider_environment = {**(provider or {}),
                                     "E2_DIAGNOSTICS_ENABLED": str(diagnostics).lower()}
        env_text = (
            f"E2_POSTGRES_PASSWORD={self.secret['password']}\n"
            f"E2_JWT_SECRET={self.secret['jwt']}\n"
            f"E2_APP_PORT={self.secret['app_port']}\n"
            f"E2_DB_PORT={self.secret['db_port']}\n"
            f"E2_RESULT_DIR={self.store.directory.as_posix()}\n")
        if mode == "formal":
            if provider is None:
                raise ValueError("Real-run provider configuration missing")
            if any("\n" in value or "\r" in value for value in provider.values()):
                raise ValueError("Invalid Formal provider configuration")
        atomic_text(self.env_file, env_text, private=True)
        self.url = f"http://127.0.0.1:{self.secret['app_port']}"

    def command(self, *args: str, timeout: int = 900) -> subprocess.CompletedProcess:
        result = subprocess.run(["docker", "compose", "-p", self.secret["project"],
                                 "-f", str(self.compose), "--env-file", str(self.env_file), *args],
                                cwd=ROOT, capture_output=True, timeout=timeout,
                                env={**os.environ, **self.provider_environment})
        if result.returncode:
            raise RuntimeError("Isolated Evaluation Compose command failed: " + args[0])
        return result

    def start(self) -> None:
        self.command("build", "backend", timeout=1800)
        self.command("up", "-d", "--no-build", timeout=180)
        deadline = time.monotonic() + 120
        with httpx.Client(base_url=self.url, timeout=4) as client:
            while time.monotonic() < deadline:
                try:
                    if client.get("/ready").status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(2)
        raise TimeoutError("Evaluation API did not become ready")

    def stop(self) -> None:
        self.command("down", timeout=120)  # No -v: never remove a named volume.

    def revoke_local_secrets(self) -> None:
        manifest = read(self.store.manifest)
        attempts = list((self.store.directory / "attempts").glob("*/attempt.json"))
        expected_attempts = len(manifest.get("dataset", {}).get("selected_cases") or []) * int(
            manifest.get("repeats") or 0)
        if manifest.get("mode") == "mock":
            expected_attempts = 2 * int(manifest.get("repeats") or 0)
        def archived(path: Path) -> bool:
            state = read(path)
            if state.get("cleanup_status") != "complete" or state.get("resume_status") == "resumable":
                return False
            return (bool(state.get("history")) and state.get("active_turn") is None and
                    all(turn.get("detail", {}).get("status") in TERMINAL
                        for turn in state["history"]) and
                    all(status in TERMINAL | {"skipped"} for status in
                        (state.get("turn_statuses") or {}).values()))

        if (manifest.get("status") in {"completed", "failed"} and
                manifest.get("environment_stopped") is True and attempts and
                len(attempts) == expected_attempts and
                (self.store.directory / "result_manifest.json").is_file() and
                all(archived(path) for path in attempts)):
            self.env_file.unlink(missing_ok=True)
            (self.store.directory / ".e2-secrets.json").unlink(missing_ok=True)
            for attempt in attempts:
                (attempt.parent / ".credentials.json").unlink(missing_ok=True)

    def version_id(self, document_id: int, version: int) -> int:
        """Read only from this unique Evaluation project, never the dev DB."""
        query = ("SELECT id FROM document_content_versions WHERE document_id = "
                 f"{int(document_id)} AND version = {int(version)}")
        result = self.command("exec", "-T", "postgres", "psql", "-U", "e2_runner",
                              "-d", "deepdoc_evaluation", "-At", "-c", query)
        value = result.stdout.decode("utf-8").strip()
        if not value.isdecimal():
            raise RuntimeError("Evaluation document version ID unavailable")
        return int(value)

    def checkpoint_messages(self, thread_id: str) -> dict:
        """Read graph state through official PostgresSaver before cleanup.

        These are persisted graph messages. Middleware may transform the exact
        model input, so the artifact labels that distinction explicitly.
        """
        import psycopg
        from langchain_core.messages import messages_to_dict
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row

        uri = (f"postgresql://e2_runner:{self.secret['password']}"
               f"@127.0.0.1:{self.secret['db_port']}/deepdoc_evaluation")
        with psycopg.connect(uri, autocommit=True, row_factory=dict_row,
                             connect_timeout=5) as connection:
            result = PostgresSaver(connection).get_tuple({
                "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}})
        if result is None:
            raise RuntimeError("Evaluation checkpoint unavailable")
        state = result.checkpoint.get("channel_values", {})
        messages = state.get("messages", [])
        return {"schema_version": SCHEMA, "thread_id": thread_id,
                "scope": "persisted_graph_messages_not_exact_model_request",
                "messages": messages_to_dict(messages)}


class API:
    def __init__(self, url: str, *, unbounded: bool = False):
        if not url.startswith("http://127.0.0.1:"):
            raise ValueError("Evaluation API must be on loopback")
        self.unbounded = unbounded
        self.client = httpx.Client(base_url=url, timeout=None if unbounded else 30)
        self.auth_file: Path | None = None
        self.auth_token: str | None = None
        self.known_tokens: set[str] = set()

    def bind_credentials(self, path: Path) -> None:
        account = read(path)
        self.auth_file = path
        self.auth_token = account["token"]
        self.known_tokens = {self.auth_token}

    def current_token(self, token: str) -> str:
        return self.auth_token if token in self.known_tokens and self.auth_token else token

    def refresh_token(self, token: str) -> str:
        if self.auth_file is None or token not in self.known_tokens:
            raise RuntimeError("Evaluation token cannot be refreshed for this Attempt")
        account = read(self.auth_file)
        response = self.client.post("/auth/login", json=account["credentials"])
        if response.status_code != 200:
            raise RuntimeError(f"Evaluation account login failed: HTTP {response.status_code}")
        renewed = response.json()["access_token"]
        self.known_tokens.add(renewed)
        self.auth_token = renewed
        account["token"] = renewed
        atomic(self.auth_file, account)
        return renewed

    def call(self, method: str, path: str, token: str | None = None, **kwargs):
        headers = kwargs.pop("headers", {})
        if token:
            headers["Authorization"] = "Bearer " + self.current_token(token)
        response = self.client.request(method, path, headers=headers, **kwargs)
        if response.status_code == 401 and token and path != "/auth/login":
            headers["Authorization"] = "Bearer " + self.refresh_token(token)
            response = self.client.request(method, path, headers=headers, **kwargs)
        if response.status_code >= 400:
            raise RuntimeError(f"Evaluation HTTP {response.status_code}: {method} {path}")
        return response.json() if response.content else {}

    def account(self, attempt_id: str, credentials: dict | None = None) -> dict:
        credentials = credentials or {"email": f"e2-{attempt_id}@example.invalid",
                                      "password": secrets.token_urlsafe(24)}
        try:
            self.call("POST", "/auth/register", json=credentials)
        except RuntimeError:
            # Resume after registration but before the account record was saved.
            # Login below must still prove these exact per-attempt credentials.
            pass
        token = self.call("POST", "/auth/login", json=credentials)["access_token"]
        user = self.call("GET", "/auth/me", token)
        kb = self.call("GET", "/knowledge-bases", token)[0]
        return {"user_id": user["id"], "token": token, "kb_id": kb["id"],
                "credentials": credentials}

    def ingest(self, token: str, kb_id: int, filename: str, data: bytes,
               timeout: int | None = None) -> dict:
        started = time.monotonic()
        response = self.client.post("/documents", headers={"Authorization": "Bearer " + token},
                                    data={"knowledge_base_id": kb_id},
                                    files={"file": (filename, data,
                                            mimetypes.guess_type(filename)[0] or "application/octet-stream")})
        if response.status_code != 202:
            raise UploadRejectedError(f"Upload did not return 202: {response.status_code}")
        return self.wait_document(token, response.json()["id"], timeout=timeout,
                                  started=started)

    def wait_document(self, token: str, doc_id: int, *, timeout: int | None = None,
                      started: float | None = None) -> dict:
        started = time.monotonic() if started is None else started
        delay = 0.25
        while timeout is None or time.monotonic() - started < timeout:
            row = self.call("GET", f"/documents/{doc_id}", token)
            processing = row.get("processing") or {}
            if row["status"] == "ready" and processing.get("status") == "succeeded":
                return {"id": doc_id, "content_version": row["content_version"],
                        "sha256": row["sha256_digest"],
                        "processing_attempt_id": processing.get("attempt_id"),
                        "ingest_ms": round((time.monotonic() - started) * 1000)}
            if processing.get("status") == "failed" or row["status"] == "failed":
                raise WorkerProcessingError("Document Worker failed")
            time.sleep(delay)
            delay = min(delay * 1.5, 2)
        raise WorkerWaitTimeout("Document Worker timed out")

    def capture(self, token: str, run_id: str, directory: Path, documents: dict,
                timeout: int | None = None) -> tuple[dict, list[dict]]:
        batch_root = directory.parent.parent.parent
        batch_file = batch_root / "run_manifest.json"
        raw_v2 = batch_file.is_file() and read(batch_file).get("schema_version") == SCHEMA
        diagnostics = directory / "recovery_diagnostics"
        events_file = writable_jsonl(directory / "events.jsonl", diagnostics)
        events = rows(events_file, diagnostic_dir=directory / "recovery_diagnostics")
        highest = max((row["seq"] for row in events), default=0)
        deadline = None if timeout is None else time.monotonic() + timeout
        reverse = {v["id"]: k for k, v in documents.items()}
        tool_outputs = {payload.get("call_ref"): payload.get("output")
                        for event in events if event.get("type") == "progress"
                        for payload in [event.get("payload") or {}]
                        if payload.get("phase") == "tool_completed"}
        tool_path = (None if raw_v2 else
                     writable_jsonl(directory / "tool_events.jsonl", diagnostics))
        evidence_path = writable_jsonl(directory / "evidence_registry.jsonl", diagnostics)
        tool_seqs = ({row["seq"] for row in rows(tool_path, diagnostic_dir=diagnostics)}
                     if tool_path is not None else set())
        evidence_seqs = {row["seq"] for row in rows(evidence_path, diagnostic_dir=directory / "recovery_diagnostics")}
        attempt = read(directory.parent / "attempt.json")

        def persist_auxiliary(event: dict) -> None:
            seq = event["seq"]
            payload = event.get("payload") or {}
            if (tool_path is not None and
                    payload.get("phase") in {"tool_started", "tool_completed", "tool_failed"}
                    and seq not in tool_seqs):
                append(tool_path, {"schema_version": SCHEMA, "seq": seq,
                                   "case_id": attempt["case_id"], "attempt_id": directory.parent.name,
                                   "run_id": run_id, "timestamp": event["timestamp"], **payload})
                tool_seqs.add(seq)
            if payload.get("phase") == "tool_completed":
                tool_outputs[payload.get("call_ref")] = payload.get("output")
            if event["type"] == "evidence_delivered" and seq not in evidence_seqs:
                output = tool_outputs.get(payload.get("call_ref")) or {}
                direct = []
                if raw_v2:
                    direct = [row for row in rows(batch_root / "delivery_snapshots" /
                                                   f"{run_id}.jsonl")
                              if row.get("evidence_id") == payload.get("evidence_id") and
                              row.get("call_ref") == payload.get("call_ref") and
                              row.get("citation_ref") == payload.get("citation_ref") and
                              row.get("quote_sha256") == hashlib.sha256(
                                  str(row.get("quote", "")).encode("utf-8")).hexdigest()]
                if len(direct) == 1:
                    source = {"status": "available", "evidence_id": payload["evidence_id"],
                              "document_id": payload.get("document_id"),
                              "content_version": payload.get("content_version"),
                              "quote": direct[0]["quote"], "locator": direct[0].get("locator"),
                              "start_char": payload.get("start_char"),
                              "end_char": payload.get("end_char"),
                              "start_page": payload.get("start_page"),
                              "end_page": payload.get("end_page")}
                    snapshot_boundary = "tool_message"
                else:
                    try:
                        source = self.call("GET", f"/agent/evidence/{payload['evidence_id']}", token)
                    except RuntimeError:
                        source = {"status": "unavailable"}
                    snapshot_boundary = "post_delivery_snapshot"
                quote = source.get("quote")
                append(evidence_path, {
                    "schema_version": SCHEMA, "run_id": run_id, "seq": seq,
                    "case_id": attempt["case_id"], "attempt_id": directory.parent.name,
                    "stable_document_id": reverse.get(payload.get("document_id")),
                    "runtime_document_id": payload.get("document_id"),
                    "document_version_id": next((
                        item.get("version_id") for item in documents.values()
                        if item["id"] == payload.get("document_id")), None),
                    "delivery_state": "tool_message",
                    "turn_id": directory.name, "user_id": attempt.get("user_id"),
                    "knowledge_base_id": attempt.get("kb_id"),
                    "delivered_at": event.get("timestamp"),
                    "snapshot_boundary": snapshot_boundary,
                    "quote_sha256": (hashlib.sha256(quote.encode("utf-8")).hexdigest()
                                     if isinstance(quote, str) else None),
                    "has_more": output.get("has_more"),
                    "truncated": output.get("truncated"),
                    "read_range": [output.get("start_char"), output.get("end_char")],
                    "source": source, **payload})
                evidence_seqs.add(seq)

        # Complete sidecars after a process crash between events.jsonl and a
        # derived trace append. The RunEvent remains the source of truth.
        for previous in events:
            persist_auxiliary(previous)
        while deadline is None or time.monotonic() < deadline:
            try:
                with self.client.stream("GET", f"/agent/runs/{run_id}/events",
                                        params={"after_seq": highest},
                                        headers={"Authorization": "Bearer " + self.current_token(token)},
                                        timeout=None if self.unbounded else 20) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.startswith("data: "):
                            continue
                        event = json.loads(line[6:])
                        if event["seq"] <= highest:
                            continue
                        if raw_v2:
                            event = {**event, "event_id": f"{run_id}:{event['seq']}",
                                     "turn_id": directory.name,
                                     "event_type": event["type"]}
                        highest = event["seq"]
                        append(events_file, event)
                        events.append(event)
                        persist_auxiliary(event)
                        if event["type"] in {"run_completed", "run_partial_completed", "run_failed",
                                             "run_cancelled", "run_interrupted"}:
                            return self.call("GET", f"/agent/runs/{run_id}", token), events
            except (httpx.HTTPError, ValueError) as exc:
                append(directory / "capture_recovery.jsonl", runner_failure(exc, "sse_reconnect"))
                time.sleep(0.5)  # Reconnect by persisted event seq; never resubmit.
            detail = self.call("GET", f"/agent/runs/{run_id}", token)
            if detail["status"] in TERMINAL and highest >= detail["last_event_seq"]:
                return detail, events
        raise RunnerCaptureTimeout("E2 Runner capture wait expired; Agent Run was not cancelled")


def finish_raw_index(root: Path, turn_dir: Path, run_id: str,
                     detail: dict, *, attempt_id: str, case_id: str) -> dict:
    """Verify the one authoritative RunEvent stream and its E3 sidecars."""
    index_path = turn_dir / "raw_index.json"
    previous = read(index_path) if index_path.is_file() else None
    issues: list[str] = []
    files: dict[str, dict] = {}

    def load(name: str, *, required: bool) -> list[dict]:
        path = effective_jsonl(turn_dir / name)
        if not path.is_file():
            if required:
                issues.append(f"{name}:missing")
            return []
        data = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        files[relative] = {"sha256": hashlib.sha256(data).hexdigest(),
                           "size_bytes": len(data)}
        if data and not data.endswith(b"\n"):
            issues.append(f"{name}:torn_tail")
            return []
        try:
            records = [json.loads(line) for line in data.splitlines() if line.strip()]
        except (UnicodeError, ValueError):
            issues.append(f"{name}:invalid_jsonl")
            return []
        if any(not isinstance(row, dict) for row in records):
            issues.append(f"{name}:invalid_row")
            return []
        return records

    events = load("events.jsonl", required=True)
    delivered = load("evidence_registry.jsonl", required=any(
        row.get("type") == "evidence_delivered" for row in events))
    sequences = [row.get("seq") for row in events]
    if (not events or sequences != list(range(1, len(events) + 1)) or
            detail.get("last_event_seq") != len(events) or
            any(row.get("run_id") != run_id or row.get("turn_id") != turn_dir.name or
                row.get("event_id") != f"{run_id}:{row.get('seq')}" for row in events)):
        issues.append("event_identity_or_sequence")
    terminal = {"completed": "run_completed", "partial_completed": "run_partial_completed",
                "failed": "run_failed", "cancelled": "run_cancelled",
                "interrupted": "run_interrupted"}.get(detail.get("status"))
    if terminal and (not events or events[-1].get("type") != terminal):
        issues.append("terminal_event_mismatch")
    starts: set[str] = set()
    terminals: set[str] = set()
    for event in events:
        payload = event.get("payload") or {}
        phase, ref = payload.get("phase"), payload.get("call_ref")
        if event.get("type") != "progress" or phase not in {
                "tool_started", "tool_completed", "tool_failed"}:
            continue
        if not isinstance(ref, str) or ref in (starts if phase == "tool_started" else terminals):
            issues.append("tool_call_identity_conflict")
        elif phase == "tool_started":
            starts.add(ref)
        else:
            terminals.add(ref)
    if starts != terminals:
        issues.append("tool_call_unpaired")
    evidence_events = {row["seq"]: row for row in events
                       if row.get("type") == "evidence_delivered"}
    if len(delivered) != len(evidence_events) or len({row.get("seq") for row in delivered}) != len(delivered):
        issues.append("evidence_registry_count_or_duplicate")
    post_delivery = 0
    for row in delivered:
        original = evidence_events.get(row.get("seq"))
        payload = (original or {}).get("payload") or {}
        quote = (row.get("source") or {}).get("quote")
        if (row.get("run_id") != run_id or row.get("attempt_id") != attempt_id or
                row.get("case_id") != case_id or
                any(row.get(key) != payload.get(key) for key in
                    ("call_ref", "evidence_id", "citation_ref")) or
                not isinstance(quote, str) or
                row.get("quote_sha256") != hashlib.sha256(quote.encode("utf-8")).hexdigest()):
            issues.append(f"evidence_registry_invalid:{row.get('seq')}")
        if row.get("snapshot_boundary") == "post_delivery_snapshot":
            post_delivery += 1
        elif row.get("snapshot_boundary") != "tool_message":
            issues.append(f"evidence_boundary_unknown:{row.get('seq')}")
    callback_path = root / "model_requests" / f"{run_id}.jsonl"
    model_starts = sum(row.get("type") == "progress" and
                       (row.get("payload") or {}).get("phase") == "model_started"
                       for row in events)
    if callback_path.is_file():
        data = callback_path.read_bytes()
        files[callback_path.relative_to(root).as_posix()] = {
            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
        if data and not data.endswith(b"\n"):
            issues.append("model_callback_torn_tail")
        else:
            try:
                callbacks = [json.loads(line) for line in data.splitlines() if line.strip()]
            except (UnicodeError, ValueError):
                issues.append("model_callback_invalid_jsonl")
            else:
                ids = [row.get("callback_run_id") for row in callbacks if isinstance(row, dict)]
                if (len(callbacks) != model_starts or len(ids) != len(callbacks) or
                        len(set(ids)) != len(ids) or
                        any(not isinstance(row, dict) or row.get("run_id") != run_id or
                            row.get("schema_version") != SCHEMA or
                            row.get("capture_boundary") != "langchain_model_start" or
                            not (isinstance(row.get("message_batches"), list) or
                                 isinstance(row.get("prompts"), list) or
                                 isinstance(row.get("serialization_error"), str))
                            for row in callbacks)):
                    issues.append("model_callback_count_or_identity")
                if any(isinstance(row, dict) and row.get("serialization_error")
                       for row in callbacks):
                    issues.append("model_callback_serialization_error")
    elif model_starts:
        issues.append("model_callback_missing")
    status = "complete" if not issues else "partial" if events else "failed"
    index = {"schema_version": SCHEMA, "run_id": run_id,
             "turn_id": turn_dir.name, "attempt_id": attempt_id,
             "case_id": case_id, "status": status,
             "issues": issues, "post_delivery_snapshot_count": post_delivery,
             "snapshot_provenance": ("post_delivery_unverified" if post_delivery else
                                      "tool_message"),
             "event_count": len(events), "tool_call_count": len(starts),
             "evidence_count": len(delivered), "files": files}
    if previous is not None:
        if previous != index:
            raise RuntimeError(f"Existing Raw index differs from current files: {index_path}")
        return previous
    atomic(index_path, index)
    return index


def metrics(events: list[dict], detail: dict, start: float,
            *, submitted_at: str | None = None) -> dict:
    text = next((row for row in events if row["type"] == "text_delta"
                 and (row.get("payload") or {}).get("text")), None)
    origin = submitted_at or detail.get("created_at")
    ttft = (max(0, round((datetime.fromisoformat(text["timestamp"]) -
                          datetime.fromisoformat(origin)).total_seconds() * 1000))
            if text and origin else None)
    started_calls = [row["payload"] for row in events if row["type"] == "progress"
                     and (row.get("payload") or {}).get("phase") == "model_started"]
    calls = [row["payload"] for row in events if row["type"] == "progress"
             and (row.get("payload") or {}).get("phase") == "model_completed"]
    usage = [row for row in calls if any(type(row.get(key)) is int for key in
             ("input_tokens", "output_tokens", "total_tokens"))]
    tokens = ({key: sum(row.get(key, 0) for row in usage)
               for key in ("input_tokens", "output_tokens", "total_tokens")} if usage else None)
    started_at, finished_at = detail.get("started_at"), detail.get("finished_at")
    agent_ms = (max(0, round((datetime.fromisoformat(finished_at) -
                               datetime.fromisoformat(started_at)).total_seconds() * 1000))
                if started_at and finished_at else None)
    submission_ms = (max(0, round((datetime.fromisoformat(finished_at) -
                                   datetime.fromisoformat(submitted_at)).total_seconds() * 1000))
                     if submitted_at and finished_at else None)
    return {"wall_ms": submission_ms if submitted_at else agent_ms,
            "submission_to_terminal_ms": submission_ms,
            "submission_to_terminal_missing_reason": None if submission_ms is not None else "submission_or_terminal_timestamp_missing",
            "agent_execution_ms": agent_ms,
            "runner_active_ms": round((time.monotonic() - start) * 1000),
            "resume_gap_ms": None, "paused_duration_ms": None,
            "wall_elapsed_ms": (max(0, round((datetime.fromisoformat(finished_at) -
                                            datetime.fromisoformat(detail["created_at"])).total_seconds() * 1000))
                                if finished_at and detail.get("created_at") else None),
            "ttft_ms": ttft, "ttft_boundary": (
                "first_nonempty_user_visible_text_since_submission" if submitted_at else
                "first_nonempty_user_visible_text_since_run_created"),
            "model_calls": len(started_calls), "model_latencies_ms":
            [row.get("elapsed_ms") for row in calls], "provider_tokens": tokens,
            "embedding_usage": None, "cost": None}


def recover_or_create_session(api: API, token: str) -> int:
    """An isolated Attempt user must not silently acquire a second thread."""
    existing = api.call("GET", "/chat/sessions", token)
    if len(existing) > 1:
        raise RuntimeError("Ambiguous Evaluation session recovery")
    return existing[0]["id"] if existing else api.call("POST", "/chat/sessions", token)["id"]


def cleanup(api: API, stack: Stack, directory: Path) -> None:
    cleanup_started = time.monotonic()
    path = directory / "attempt.json"
    state = read(path)
    if state.get("cleanup_status") == "complete":
        return
    batch_manifest = directory.parent.parent / "run_manifest.json"
    if batch_manifest.is_file() and read(batch_manifest).get("diagnostics_enabled"):
        for turn in state.get("history") or []:
            if (turn.get("raw_capture_status") != "complete" or
                    turn.get("diagnostics_status") != "complete"):
                raise TraceArchiveIncomplete(
                    "Run Raw or Trace archive is incomplete; source environment retained")
    private = directory / ".credentials.json"
    account = read(private)
    if "token" in account:
        api.bind_credentials(private)
    if "token" not in account:
        account = api.account(directory.name, account["credentials"])
        atomic(private, account)
    token = account["token"]
    if not re.fullmatch(r"e2-[a-z0-9-]+@example\.invalid",
                        account["credentials"]["email"]):
        raise ValueError("Refusing cleanup of non-Evaluation account")
    for session in api.call("GET", "/chat/sessions", token):
        response = api.client.delete(f"/chat/sessions/{session['id']}",
                                     headers={"Authorization": "Bearer " + token})
        if response.status_code not in {204, 404}:
            raise RuntimeError("Evaluation session cleanup failed")
    deadline = None if api.unbounded else time.monotonic() + 120
    while True:
        documents = api.call("GET", "/documents", token)
        if not any((document.get("processing") or {}).get("status")
                   in {"running", "queued", "retry_wait"} for document in documents):
            break
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Evaluation Worker still active; cleanup remains pending")
        time.sleep(1)
    for document in documents:
        response = api.client.delete(f"/documents/{document['id']}",
                                     headers={"Authorization": "Bearer " + token})
        if response.status_code not in {204, 404}:
            raise RuntimeError("Evaluation document cleanup failed")
    stack.command("exec", "-T", "postgres", "psql", "-U", "e2_runner",
                  "-d", "deepdoc_evaluation", "-v", "ON_ERROR_STOP=1",
                  "-c", (f"DELETE FROM users WHERE id = {int(account['user_id'])} "
                         f"AND email = '{account['credentials']['email']}'"))
    state["cleanup_status"] = "complete"
    state["cleanup_at"] = now()
    state["cleanup_ms"] = round((time.monotonic() - cleanup_started) * 1000)
    for turn in state.get("history") or []:
        if isinstance(turn.get("failure_layers"), dict):
            turn["failure_layers"]["cleanup_status"] = "complete"
    state["raw_capture_status"] = ("complete" if state.get("history") and all(
        turn.get("raw_capture_status") == "complete" for turn in state["history"])
        else "partial")
    atomic(path, state)


def execute_turns(api: API, stack: Stack, directory: Path, state: dict,
                  questions: list[str], selected_ids: list[int] | None,
                  *, timeout: int | None = None, select_all_turns: bool = False) -> dict:
    """Continue a persisted Run after interruption; never submit it twice.

    The idempotency key also covers a crash after HTTP submission but before
    the returned Run ID was written to the attempt manifest.
    """
    if isinstance(api, API):
        api.bind_credentials(directory / ".credentials.json")
    close_runner_pause(state, directory / "attempt.json")
    account = read(directory / ".credentials.json")
    token = account["token"]
    history = list(state.get("history") or [])
    turn_statuses = dict(state.get("turn_statuses") or {})
    for completed_index, previous in enumerate(history, 1):
        turn_statuses.setdefault(str(completed_index), previous["detail"]["status"])
    if history and len(history) < len(questions) and history[-1]["detail"]["status"] != "completed":
        state["status"] = "prerequisite_turn_incomplete"
        atomic(directory / "attempt.json", state)
        return state
    for index, question in enumerate(questions, 1):
        if index <= len(history):
            continue
        started = time.monotonic()
        resumed_run = state.get("active_turn") == index and bool(state.get("run_id"))
        if resumed_run:
            run_id = state["run_id"]
        else:
            turn_statuses[str(index)] = "running"
            state["turn_statuses"] = turn_statuses
            state["active_turn"] = index
            idempotency_keys = state.setdefault("idempotency_keys", {})
            idempotency_key = idempotency_keys.setdefault(
                str(index), f"{directory.name}-turn-{index}")
            state["active_turn_submitted_at"] = now()
            atomic(directory / "attempt.json", state)
            submitted = api.call("POST", "/agent/runs", token, json={
                "session_id": state["session_id"],
                "knowledge_base_id": state["kb_id"],
                "content": question,
                "selected_document_ids": (selected_ids if select_all_turns or index == len(questions)
                                          else None),
                "idempotency_key": idempotency_key})
            run_id = submitted["run_id"]
            state.update({"run_id": run_id, "user_message_id": submitted["user_message_id"],
                          "active_turn": index, "active_turn_started_at": now()})
            atomic(directory / "attempt.json", state)
        context_path = directory.parent.parent / "run_context" / f"{run_id}.json"
        if not context_path.exists():
            atomic(context_path, {"run_id": run_id, "attempt_id": directory.name,
                                  "case_id": state.get("case_id"), "thread_id": state.get("thread_id"),
                                  "turn_index": index, "session_id": state.get("session_id")})
        detail, events = api.capture(token, run_id, directory / f"turn-{index}",
                                     state["documents"], timeout=timeout)
        try:
            checkpoint = stack.checkpoint_messages(state["thread_id"])
        except RuntimeError:
            checkpoint = {"schema_version": SCHEMA, "thread_id": state["thread_id"],
                          "scope": "checkpoint_unavailable", "messages": []}
        atomic(directory / f"turn-{index}" / "checkpoint_messages.json", checkpoint)
        observations = metrics(events, detail, started,
                               submitted_at=state.get("active_turn_submitted_at"))
        if resumed_run:
            # A process killed during capture has no reliable stop timestamp.
            # Keep its prior activity and the resume gap unknown rather than
            # charging the whole downtime to Agent execution.
            observations["runner_active_ms"] = None
            observations["wall_clock_resumed"] = True
            observations["resume_gap_ms"] = state.get("resume_gap_ms")
            observations["paused_duration_ms"] = state.get("paused_duration_ms")
            # A paused Runner does not pause the Backend Agent. Its persisted
            # Run timestamps remain authoritative for actual Agent duration.
            if observations["resume_gap_ms"] is None:
                observations["timing_missing_reason"] = "prior_runner_stop_not_observed"
        history.append({"question": question, "run_id": run_id, "detail": detail,
                        "session_id": state["session_id"], "thread_id": state["thread_id"],
                        "metrics": observations, "scored": index == len(questions)})
        turn_dir = directory / f"turn-{index}"
        history[-1]["raw_sidecars"] = {
            name: str(effective_jsonl(turn_dir / name).relative_to(directory.parent.parent))
            for name in ("events.jsonl", "tool_events.jsonl", "evidence_registry.jsonl")
            if effective_jsonl(turn_dir / name).is_file()}
        model_path = directory.parent.parent / "model_requests" / f"{run_id}.jsonl"
        history[-1]["model_request_trace"] = (
            str(model_path.relative_to(directory.parent.parent)) if model_path.is_file() else None)
        batch_manifest = directory.parent.parent / "run_manifest.json"
        raw_index = finish_raw_index(directory.parent.parent, turn_dir, run_id, detail,
                                     attempt_id=directory.name,
                                     case_id=state.get("case_id", directory.name))
        history[-1]["raw_index"] = str((turn_dir / "raw_index.json").relative_to(directory.parent.parent))
        history[-1]["raw_capture_status"] = raw_index["status"]
        diagnostic_enabled = (read(batch_manifest).get("diagnostics_enabled", False)
                              if batch_manifest.is_file() else False)
        if diagnostic_enabled:
            review_path = verify_v3_trace(
                directory.parent.parent, turn_dir, run_id,
                wait_seconds=None if read(batch_manifest).get("dataset", {}).get("application_deadline_policy") == "disabled" else (0 if detail["status"] == "interrupted" else 120),
                required=True)
            history[-1]["diagnostics_status"] = read(directory.parent.parent / review_path)["status"]
        else:
            history[-1]["diagnostics_status"] = "not_applicable"
        history[-1]["failure_layers"] = {
            "agent_run_status": detail["status"],
            "agent_error_code": detail.get("error_code"),
            "runner_capture_status": "complete",
            "raw_capture_status": raw_index["status"],
            "diagnostics_status": history[-1]["diagnostics_status"],
            "worker_status": "not_applicable_to_agent_turn",
            "cleanup_status": "pending"}
        state.update({"history": history, "status": detail["status"],
                      "raw_capture_status": raw_index["status"],
                      "diagnostics_status": history[-1]["diagnostics_status"],
                      "active_turn": None,
                      "resume_status": "not_required"})
        turn_statuses[str(index)] = detail["status"]
        state["turn_statuses"] = turn_statuses
        atomic(directory / "attempt.json", state)
        if diagnostic_enabled and history[-1]["diagnostics_status"] != "complete":
            state["archive_status"] = "trace_pending"
            state["resume_status"] = "resumable"
            atomic(directory / "attempt.json", state)
            raise TraceArchiveIncomplete(
                f"Run {run_id} Trace verification is {history[-1]['diagnostics_status']}")
        if raw_index["status"] == "complete":
            # The registry now contains the delivery-boundary quote and hash.
            # This per-Run staging file is not a second Raw archive.
            (directory.parent.parent / "delivery_snapshots" /
             f"{run_id}.jsonl").unlink(missing_ok=True)
        if index < len(questions) and detail["status"] != "completed":
            state["status"] = "prerequisite_turn_incomplete"
            for skipped_index in range(index + 1, len(questions) + 1):
                turn_statuses[str(skipped_index)] = "skipped"
            state["turn_statuses"] = turn_statuses
            state["resume_status"] = "not_required"
            atomic(directory / "attempt.json", state)
            return state
    return state


def attempt_turns_recorded(state: dict, count: int) -> bool:
    turns = state.get("turn_statuses") or {}
    if len(state.get("history") or []) == count:
        return all(turn.get("detail", {}).get("status") in TERMINAL
                   for turn in state["history"])
    return (bool(state.get("history")) and
            all(turns.get(str(index)) in TERMINAL | {"skipped"}
                for index in range(1, count + 1)))


def mark_runner_pause(store: Store) -> None:
    paused_at = now()
    for path in (store.directory / "attempts").glob("*/attempt.json"):
        state = read(path)
        if state.get("active_turn") and not state.get("pause_started_at"):
            state.update(pause_started_at=paused_at, resume_status="resumable")
            atomic(path, state)
    store.update(status="interrupted", runner_paused_at=paused_at)


def close_runner_pause(state: dict, path: Path) -> None:
    started = state.pop("pause_started_at", None)
    if started:
        duration = max(0, round((datetime.now(UTC) - datetime.fromisoformat(
            started)).total_seconds() * 1000))
        state["paused_duration_ms"] = state.get("paused_duration_ms", 0) + duration
        state["resume_gap_ms"] = state.get("resume_gap_ms", 0) + duration
        state["resume_count"] = state.get("resume_count", 0) + 1
        atomic(path, state)


def mock(store: Store, facts: dict, resume: bool = False,
         *, diagnostics: bool = True) -> dict:
    if not resume:
        store.begin(facts, repeats=3, diagnostics=diagnostics)
    else:
        store.verify_resume(facts, "mock", diagnostics=diagnostics)
    store.save_cases([
        {"case_id": "e2-mock-single", "turns": ["请根据合成文档回答蓝鲸样本数量。"]},
        {"case_id": "e2-mock-followup",
         "turns": ["请根据合成文档回答蓝鲸样本数量。", "上一轮的数量是多少？"]},
    ])
    stack = Stack(store, resume, diagnostics=diagnostics)
    api: API | None = None
    try:
        stack.start()
        store.update(status="running", compose_project=stack.secret["project"])
        api = API(stack.url)
        cases = [("e2-mock-single", ["请根据合成文档回答蓝鲸样本数量。"]),
                 ("e2-mock-followup", ["请根据合成文档回答蓝鲸样本数量。", "上一轮的数量是多少？"])]
        for case_id, turns, replicate_index in (
                (case_id, turns, replicate_index) for case_id, turns in cases
                for replicate_index in range(1, 4)):
            directory = store.directory / "attempts" / f"{case_id}-r{replicate_index}"
            path = directory / "attempt.json"
            if path.exists():
                if read(path).get("cleanup_status") == "complete":
                    if attempt_turns_recorded(read(path), len(turns)):
                        continue
                    state = read(path)
                    state.update(status="failed", resume_status="unrecoverable",
                                 resume_reason="cleanup_completed_before_required_turns")
                    atomic(path, state)
                    continue
                if (directory / ".credentials.json").exists():
                    state = read(path)
                    account = read(directory / ".credentials.json")
                    if "token" not in account:
                        account = api.account(directory.name, account["credentials"])
                        atomic(directory / ".credentials.json", account)
                    api.bind_credentials(directory / ".credentials.json")
                    state.update(user_id=account["user_id"], kb_id=account["kb_id"])
                    atomic(path, state)
                    mapping = dict(state.get("documents") or {})
                    if "e2-sample.md" not in mapping:
                        digest = hashlib.sha256(SYNTHETIC).hexdigest()
                        existing = [row for row in api.call("GET", "/documents", account["token"])
                                    if row.get("knowledge_base_id") == account["kb_id"]
                                    and row.get("sha256_digest") == digest]
                        if len(existing) > 1:
                            raise RuntimeError("Ambiguous Mock document recovery")
                        document = (api.wait_document(account["token"], existing[0]["id"])
                                    if existing else api.ingest(account["token"], account["kb_id"],
                                                               "e2-sample.md", SYNTHETIC))
                        document["version_id"] = stack.version_id(
                            document["id"], document["content_version"])
                        mapping["e2-sample.md"] = document
                        state["documents"] = mapping
                        state["ingest_ms"] = document.get("ingest_ms")
                        atomic(path, state)
                    if not state.get("session_id"):
                        session_id = recover_or_create_session(api, account["token"])
                        state.update(session_id=session_id,
                                     thread_id=f"user-{account['user_id']}-chat-{session_id}",
                                     checkpoint_ns="", status="executing",
                                     history_mode="real_prior_runs" if len(turns) > 1 else "single_turn")
                        atomic(path, state)
                    execute_turns(api, stack, directory, state, turns,
                                  [mapping["e2-sample.md"]["id"]], select_all_turns=True)
                    cleanup(api, stack, directory)
                    continue
                state = read(path)
                state.update(status="failed", resume_status="unrecoverable",
                             resume_reason="attempt_credentials_missing")
                atomic(path, state)
                continue
            atomic(path, {"schema_version": SCHEMA, "case_id": case_id,
                          "attempt_id": directory.name, "replicate_index": replicate_index,
                          "retry_index": 0, "status": "provisioning",
                          "cleanup_status": "pending"})
            credentials = {"email": f"e2-{directory.name}@example.invalid",
                           "password": secrets.token_urlsafe(24)}
            atomic(directory / ".credentials.json", {"credentials": credentials})
            account = api.account(directory.name, credentials)
            atomic(directory / ".credentials.json", account)
            state = read(path)
            state.update({"user_id": account["user_id"], "kb_id": account["kb_id"],
                          "status": "ingesting"})
            atomic(path, state)
            document = api.ingest(account["token"], account["kb_id"], "e2-sample.md", SYNTHETIC)
            document["version_id"] = stack.version_id(document["id"], document["content_version"])
            session_id = recover_or_create_session(api, account["token"])
            state.update({"documents": {"e2-sample.md": document}, "session_id": session_id,
                          "thread_id": f"user-{account['user_id']}-chat-{session_id}",
                          "checkpoint_ns": "",
                          "history_mode": "real_prior_runs" if len(turns) > 1 else "single_turn",
                          "ingest_ms": document["ingest_ms"], "status": "executing"})
            atomic(path, state)
            execute_turns(api, stack, directory, state, turns, [document["id"]],
                          select_all_turns=True)
            cleanup(api, stack, directory)
        all_attempts = list((store.directory / "attempts").glob("*/attempt.json"))
        succeeded = len(all_attempts) == 6 and all(
            read(path).get("cleanup_status") == "complete" and
            read(path).get("raw_capture_status") == "complete" and
            read(path).get("history") and all(
            turn["detail"]["status"] == "completed" for turn in read(path)["history"])
            for path in all_attempts)
        stack.stop()
        store.update(environment_stopped=True)
        return store.finish("completed" if succeeded else "failed")
    except KeyboardInterrupt:
        mark_runner_pause(store)
        raise
    except TraceArchiveIncomplete as exc:
        append(store.directory / "errors.jsonl", runner_failure(exc, "trace_verification"))
        store.update(status="trace_pending", environment_stopped=False)
        raise
    except Exception as exc:
        append(store.directory / "errors.jsonl", runner_failure(exc, "mock"))
        store.update(status="cleanup_pending")
        raise
    finally:
        if api is not None:
            api.client.close()
        try:
            logs = stack.command("logs", "--no-color", "--tail", "200").stdout
            (store.directory / "compose.log").write_bytes(logs)
        except Exception:
            pass
        attempt_paths = list((store.directory / "attempts").glob("*/attempt.json"))
        batch_status = read(store.manifest).get("status")
        safe_to_release = (
            (batch_status in {"completed", "failed"} or
             (not attempt_paths and batch_status != "trace_pending"))
            and all(read(path).get("cleanup_status") == "complete"
                    for path in attempt_paths))
        if safe_to_release and not read(store.manifest).get("environment_stopped"):
            try:
                stack.stop()
                store.update(environment_stopped=True)
            except Exception as exc:
                append(store.directory / "errors.jsonl", runner_failure(exc, "compose_cleanup"))
                store.update(status="cleanup_pending", environment_stopped=False)
        if safe_to_release and read(store.manifest).get("environment_stopped"):
            stack.revoke_local_secrets()


def corpus_path(root: Path, stable_id: str) -> Path:
    """Resolve only pinned source-corpus IDs; the loader checked their hashes."""
    if stable_id.startswith("synthetic/"):
        relative = Path(stable_id.removeprefix("synthetic/"))
        base = root / "source_corpus" / "synthetic"
    else:
        relative = Path(stable_id)
        base = root / "source_corpus" / "real"
    source = (base / relative).resolve()
    if not source.is_relative_to(base.resolve()) or not source.is_file():
        raise ValueError("Pinned corpus file unavailable")
    return source


def case_questions(case) -> list[str]:
    """Use each real prior user turn, then the scored user question."""
    prior = [turn["user"] for turn in case.data.get("turns") or []
             if not turn.get("scored")]
    return [*prior, case.question]


def formal(store: Store, facts: dict, root: Path, provider: dict[str, str],
           *, resume: bool = False, diagnostics: bool = True) -> dict:
    """Run eligible v2 cases three times using isolated real HTTP/Worker.

    Formal runs require eligible cases. Multi-turn cases execute each user
    turn through the API.
    """
    mode = "formal"
    repeats = 3
    cases = {case.id: case for case in load_v2_cases(
        dataset_root=root, formal_only=True)}
    selected = [cases[case_id] for case_id in facts["selected_cases"]]
    if not resume:
        store.begin(facts, mode=mode, repeats=repeats,
                    model=provider["CHAT_MODEL"],
                    embedding=provider["EMBEDDING_MODEL"], diagnostics=diagnostics)
    else:
        store.verify_resume(facts, mode, diagnostics=diagnostics)
    store.save_cases([{"case_id": case.id, "question": case.question,
                       "knowledge_base": case.data["knowledge_base"],
                       "allowed_documents": case.data["allowed_documents"],
                       "turns": case.data.get("turns") or []}
                      for case in selected])
    stack = Stack(store, resume, mode=mode, provider=provider,
                  diagnostics=diagnostics)
    api: API | None = None
    try:
        stack.start()
        store.update(status="running", compose_project=stack.secret["project"])
        api = API(stack.url, unbounded=provider.get("E4_UNBOUNDED_EXECUTION") == "true")
        case_timeout = None
        ingest_timeout = None
        for case in selected:
            questions = case_questions(case)
            setup = case.data.get("system_setup") or {}
            for replicate_index in range(1, repeats + 1):
                attempt_id = f"{case.id}-r{replicate_index}"
                directory = store.directory / "attempts" / attempt_id
                path = directory / "attempt.json"
                if path.exists():
                    if read(path).get("cleanup_status") == "complete":
                        if attempt_turns_recorded(read(path), len(questions)):
                            continue
                        state = read(path)
                        state.update(status="failed", resume_status="unrecoverable",
                                     resume_reason="cleanup_completed_before_required_turns")
                        atomic(path, state)
                        continue
                    if (directory / ".credentials.json").exists():
                        state = read(path)
                        account = read(directory / ".credentials.json")
                        if "credentials" in account and "user_id" in account:
                            renewed = api.call("POST", "/auth/login",
                                               json=account["credentials"])
                            account["token"] = renewed["access_token"]
                            atomic(directory / ".credentials.json", account)
                        if state.get("session_id") and state.get("documents"):
                            selected_ids = ([state["documents"][stable]["id"] for stable in
                                             setup["scored_turn_selected_documents"]]
                                            if setup.get("scored_turn_selected_documents") else None)
                            execute_turns(api, stack, directory, state, questions,
                                          selected_ids, timeout=case_timeout)
                        elif state.get("user_id") and state.get("kb_id"):
                            account = read(directory / ".credentials.json")
                            mapping = dict(state.get("documents") or {})
                            for stable_id in case.data["knowledge_base"]["all_documents"]:
                                if stable_id in mapping:
                                    continue
                                source = corpus_path(root, stable_id)
                                digest = file_hash(source)
                                existing = [row for row in api.call("GET", "/documents",
                                                                    account["token"])
                                            if row.get("knowledge_base_id") == state["kb_id"]
                                            and row.get("sha256_digest") == digest]
                                if len(existing) > 1:
                                    raise RuntimeError("Ambiguous Evaluation document recovery")
                                document = (api.wait_document(account["token"], existing[0]["id"],
                                                              timeout=ingest_timeout) if existing else
                                            api.ingest(account["token"], state["kb_id"],
                                                       source.name, source.read_bytes(), timeout=ingest_timeout))
                                document["version_id"] = stack.version_id(
                                    document["id"], document["content_version"])
                                mapping[stable_id] = document
                                state["documents"] = mapping
                                atomic(path, state)
                            session_id = recover_or_create_session(api, account["token"])
                            state.update({"session_id": session_id,
                                          "thread_id": f"user-{state['user_id']}-chat-{session_id}",
                                          "checkpoint_ns": "", "documents": mapping,
                                          "status": "executing",
                                          "history_mode": "real_prior_runs" if len(questions) > 1 else "single_turn"})
                            atomic(path, state)
                            selected_ids = ([mapping[stable]["id"] for stable in
                                             setup["scored_turn_selected_documents"]]
                                            if setup.get("scored_turn_selected_documents") else None)
                            execute_turns(api, stack, directory, state, questions,
                                          selected_ids, timeout=case_timeout)
                        else:
                            raise RuntimeError("Evaluation Attempt has no recoverable account")
                        cleanup(api, stack, directory)
                        continue
                    state = read(path)
                    state.update(status="failed", resume_status="unrecoverable",
                                 resume_reason="attempt_credentials_missing")
                    atomic(path, state)
                    continue
                atomic(path, {"schema_version": SCHEMA, "case_id": case.id,
                              "attempt_id": attempt_id,
                              "replicate_index": replicate_index, "retry_index": 0,
                              "status": "provisioning", "cleanup_status": "pending"})
                credentials = {"email": f"e2-{attempt_id}@example.invalid",
                               "password": secrets.token_urlsafe(24)}
                atomic(directory / ".credentials.json", {"credentials": credentials})
                account = api.account(attempt_id, credentials)
                atomic(directory / ".credentials.json", account)
                state = read(path)
                state.update({"user_id": account["user_id"], "kb_id": account["kb_id"],
                              "status": "ingesting"})
                atomic(path, state)
                mapping: dict[str, dict] = {}
                for stable_id in case.data["knowledge_base"]["all_documents"]:
                    source = corpus_path(root, stable_id)
                    document = api.ingest(account["token"], account["kb_id"],
                                          source.name, source.read_bytes(), timeout=ingest_timeout)
                    document["version_id"] = stack.version_id(
                        document["id"], document["content_version"])
                    mapping[stable_id] = document
                    state["documents"] = mapping
                    atomic(path, state)
                session_id = recover_or_create_session(api, account["token"])
                state.update({"session_id": session_id,
                              "thread_id": f"user-{account['user_id']}-chat-{session_id}",
                              "checkpoint_ns": "", "documents": mapping,
                              "status": "executing",
                              "history_mode": "real_prior_runs" if len(questions) > 1 else "single_turn"})
                atomic(path, state)
                selected_ids = ([mapping[stable]["id"] for stable in
                                 setup["scored_turn_selected_documents"]]
                                if setup.get("scored_turn_selected_documents") else None)
                execute_turns(api, stack, directory, state, questions, selected_ids,
                              timeout=case_timeout)
                cleanup(api, stack, directory)
        attempts = list((store.directory / "attempts").glob("*/attempt.json"))
        all_recorded = len(attempts) == len(selected) * repeats
        all_clean = all(read(path).get("cleanup_status") == "complete" for path in attempts)
        all_raw = all(read(path).get("raw_capture_status") == "complete" for path in attempts)
        all_executed = all(attempt_turns_recorded(read(path), len(case_questions(
            cases[read(path)["case_id"]]))) for path in attempts)
        stack.stop()
        store.update(environment_stopped=True)
        return store.finish("completed" if all_recorded and all_clean and all_raw and
                            all_executed
                            else "failed")
    except KeyboardInterrupt:
        mark_runner_pause(store)
        raise
    except TraceArchiveIncomplete as exc:
        append(store.directory / "errors.jsonl", runner_failure(exc, "trace_verification"))
        store.update(status="trace_pending", environment_stopped=False)
        raise
    except Exception as exc:
        append(store.directory / "errors.jsonl", runner_failure(exc, "formal"))
        store.update(status="cleanup_pending")
        raise
    finally:
        if api is not None:
            api.client.close()
        attempt_paths = list((store.directory / "attempts").glob("*/attempt.json"))
        batch_status = read(store.manifest).get("status")
        safe_to_release = (
            (batch_status in {"completed", "failed"} or
             (not attempt_paths and batch_status != "trace_pending"))
            and all(read(path).get("cleanup_status") == "complete"
                    for path in attempt_paths))
        if safe_to_release and not read(store.manifest).get("environment_stopped"):
            try:
                stack.stop()
                store.update(environment_stopped=True)
            except Exception as exc:
                append(store.directory / "errors.jsonl", runner_failure(exc, "compose_cleanup"))
                store.update(status="cleanup_pending", environment_stopped=False)
        if safe_to_release and read(store.manifest).get("environment_stopped"):
            stack.revoke_local_secrets()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepDoc E2 Evaluation Runner")
    parser.add_argument("mode", choices=["validate", "mock", "formal"])
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--dataset-root", type=Path, default=V2_LOCAL)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    facts = preflight(args.mode, args.case, args.dataset_root)
    if args.mode == "validate":
        print(json.dumps(facts, ensure_ascii=False, indent=2))
        return 0
    if args.mode == "formal":
        provider = formal_configuration()  # After eligibility, before any side effect.
        store = Store(args.resume if args.resume else
                      RESULTS / args.mode / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") +
                                             "-" + uuid4().hex[:8]))
        with batch_ownership(store.directory):
            # New E2 batches capture the complete V4 trace.
            required_trace = (read(store.directory / "run_manifest.json").get(
                "diagnostics_enabled", False) if args.resume else True)
            result = formal(store, facts, args.dataset_root, provider,
                            resume=bool(args.resume), diagnostics=required_trace)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    store = Store(args.resume if args.resume else
                  RESULTS / "mock" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") +
                                       "-" + uuid4().hex[:8]))
    with batch_ownership(store.directory):
        required_trace = (read(store.directory / "run_manifest.json").get(
            "diagnostics_enabled", False) if args.resume else True)
        result = mock(store, facts, resume=bool(args.resume),
                      diagnostics=required_trace)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
