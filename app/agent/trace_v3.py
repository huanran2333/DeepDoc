"""Evaluation-only V3 execution archive.

V2 files remain untouched. V3 records are local, redacted observations; an
unobservable provider-internal operation is never reported as captured.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import traceback
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

SCHEMA = "deepdoc-trace-v3"
TRACE_SCHEMA_VERSION = "deepdoc-trace-v4"
_SECRET = re.compile(r"(api[_-]?key|authorization|cookie|password|secret|credential|access[_-]?token|refresh[_-]?token)", re.I)
_VALUE = re.compile(r"(?i)((?:api[_-]?key|authorization|cookie|password|secret|token)\s*[=:]\s*)[^\s,;\"']+")
_BEARER = re.compile(r"(?i)bearer\s+[^\s\"']+")
_URL_SECRET = re.compile(r"(?i)([?&](?:api[_-]?key|token|secret|password)=)[^&\s]+")
_URL_USERINFO = re.compile(
    r"(?i)([a-z][a-z0-9+.-]{0,20}://)[^/@\s]{1,256}:[^/@\s]{1,256}@")
_SENSITIVE_VALUES = tuple(value for name, value in os.environ.items()
                          if _SECRET.search(name) and len(value) >= 8)
_CALLBACK_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if _SECRET.search(str(k)) else safe(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [safe(v) for v in value]
    if isinstance(value, bytes):
        metadata = {"original_size_bytes": len(value),
                    "original_sha256": hashlib.sha256(value).hexdigest()}
        try:
            original = value.decode("utf-8")
        except UnicodeError:
            if any(secret.encode("utf-8") in value for secret in _SENSITIVE_VALUES):
                return {**metadata, "capture_state": "redacted_binary_secret"}
            return {**metadata, "base64": base64.b64encode(value).decode("ascii"),
                    "encoding": "base64", "capture_state": "complete"}
        cleaned = safe(original)
        return {**metadata, "text": cleaned, "encoding": "utf-8",
                "capture_state": "complete" if cleaned == original else "redacted_text"}
    if isinstance(value, str):
        redacted = _URL_USERINFO.sub(r"\1[REDACTED]@", value)
        for secret in _SENSITIVE_VALUES:
            redacted = redacted.replace(secret, "[REDACTED]")
        return _URL_SECRET.sub(r"\1[REDACTED]", _VALUE.sub(
            r"\1[REDACTED]", _BEARER.sub("Bearer [REDACTED]", redacted)))
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "model_dump"):
        try:
            return safe(value.model_dump(mode="json"))
        except Exception:
            pass
    if type(value).__module__ == "types" and hasattr(value, "__dict__"):
        return safe(vars(value))
    return safe(str(value))


def encoded(value: Any) -> bytes:
    return json.dumps(safe(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str).encode("utf-8")


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def digest(path: Path) -> dict:
    data = path.read_bytes()
    return {"path": path.name, "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}


class TraceV3:
    """One Run, append-only diagnostic streams and atomically written snapshots."""

    def __init__(self, run_id: str, root: Path):
        self.run_id = str(UUID(run_id))
        self.directory = root / "run_traces" / self.run_id / "v3"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.seq = 0
        self.calls: dict[str, dict] = {}
        self.provider_calls: dict[str, dict] = {}
        self.tools: dict[str, dict] = {}
        self.tool_parent_model: dict[str, str] = {}
        self.tool_executions: dict[str, dict] = {}
        self.nodes: dict[str, dict] = {}
        self.failures: list[dict] = []
        self.last_event_at: str | None = None
        self.known_references: dict[str, str] = {}
        self.pending_model_chunks: dict[str, list[dict]] = {}
        self.last_model_flush: dict[str, float] = {}
        self.last_manifest_mono = 0.0
        self.started_at = _now()
        self.finished = False
        self.manifest()

    @classmethod
    def for_runtime(cls, runtime: Any) -> TraceV3 | None:
        if (runtime is None or os.environ.get("APP_ENV") != "evaluation"
                or os.environ.get("E2_TRACE_V3_ENABLED") != "true"):
            return None
        try:
            run_id = str(UUID(str(getattr(runtime, "run_id", ""))))
        except (ValueError, AttributeError):
            return None
        existing = getattr(runtime, "trace_v3", None)
        if existing is not None:
            return existing
        with _CALLBACK_LOCK:
            existing = getattr(runtime, "trace_v3", None)
            if existing is None:
                existing = cls(run_id, Path(os.environ.get("E2_TRACE_ROOT", "/app/e2-results")))
                runtime.trace_v3 = existing
            return existing

    def _append(self, relative: str, record: dict, *, durable: bool = True) -> None:
        path = self.directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as handle:
            handle.write(encoded({"schema_version": SCHEMA, "run_id": self.run_id,
                                  "recorded_at": _now(), **record}) + b"\n")
            handle.flush()
            if durable:
                os.fsync(handle.fileno())

    def sync_file(self, relative: str) -> None:
        path = self.directory / relative
        if path.is_file():
            with path.open("ab") as handle:
                os.fsync(handle.fileno())

    def event(self, category: str, phase: str, data: dict | None = None) -> int:
        with self.lock:
            self.seq += 1
            record = {"seq": self.seq, "category": category, "phase": phase,
                      "data": safe(data or {})}
            self._append("run_events.jsonl", record)
            self.last_event_at = _now()
            return self.seq

    def blob(self, relative: str, payload: Any, *, overwrite: bool = False) -> dict:
        with self.lock:
            path = self.directory / relative
            if path.exists() and not overwrite:
                raise FileExistsError(path)
            data = encoded(payload)
            if b'"capture_state":"redacted_binary_secret"' in data:
                self.failures.append({"operation": "blob", "path": relative,
                                      "error": "binary_secret_redacted"})
            atomic(path, data)
            return {"path": relative, "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "capture_state": "complete"}

    @staticmethod
    def _call_key(call_id: str) -> str:
        return hashlib.sha256(call_id.encode("utf-8")).hexdigest()[:16]

    def model_start(self, call_id: str, parent_id: str | None, data: Any,
                    *, boundary: str, metadata: dict | None = None) -> None:
        with self.lock:
            if call_id in self.calls:
                return
            self.calls[call_id] = {"started_at": _now(), "started_mono": monotonic(),
                                   "parent_run_id": parent_id, "state": "running"}
            self.blob(f"model_calls/{self._call_key(call_id)}/callback_request.json",
                      {"call_id": call_id, "parent_run_id": parent_id,
                       "capture_boundary": boundary, "messages": data,
                       "metadata": metadata or {}, "started_at": self.calls[call_id]["started_at"]})
            self.event("model", "started", {"call_id": call_id, "parent_run_id": parent_id,
                                            "capture_boundary": boundary})
            self.manifest(force=True)

    def model_chunk(self, call_id: str, chunk: Any) -> None:
        with self.lock:
            call = self.calls.get(call_id)
            if call is None:
                self.event("model", "orphan_stream", {"call_id": call_id})
                return
            call["chunks"] = call.get("chunks", 0) + 1
            pending = self.pending_model_chunks.setdefault(call_id, [])
            pending.append({"index": call["chunks"], "chunk": chunk})
            if (call_id not in self.last_model_flush or len(pending) >= 16
                    or monotonic() - self.last_model_flush[call_id] >= 0.5):
                self._flush_model_chunks(call_id)

    def _flush_model_chunks(self, call_id: str) -> None:
        pending = self.pending_model_chunks.pop(call_id, [])
        if not pending:
            return
        self._append(f"model_calls/{self._call_key(call_id)}/stream.jsonl",
                     {"call_id": call_id, "chunks": pending,
                      "capture_boundary": "langchain_stream_callback"})
        self.last_model_flush[call_id] = monotonic()
        self.event("model", "stream_batch", {"call_id": call_id,
                                             "last_index": pending[-1]["index"]})

    def model_end(self, call_id: str, response: Any = None, error: BaseException | None = None) -> None:
        with self.lock:
            call = self.calls.get(call_id)
            if call is None:
                ref = self.blob(f"model_calls/{self._call_key(call_id)}/orphan_response.json",
                                {"call_id": call_id, "response": response,
                                 "error": {"type": type(error).__name__, "message": str(error),
                                           "traceback": "".join(traceback.format_exception(error))}
                                           if error else None})
                self.event("model", "orphan_terminal", {"call_id": call_id, "payload": ref})
                self.failures.append({"operation": "model_end", "error": "orphan_terminal"})
                self.manifest(force=True)
                return
            if call["state"] != "running":
                return
            self._flush_model_chunks(call_id)
            phase = "failed" if error else "completed"
            output = {"call_id": call_id, "capture_boundary": "langchain_model_end",
                      "phase": phase, "finished_at": _now(),
                      "elapsed_ms": round((monotonic() - call["started_mono"]) * 1000),
                      "generations": [[getattr(item, "message", item) for item in batch]
                                      for batch in getattr(response, "generations", [])] if response else None,
                      "generation_records": [list(batch) for batch in
                                             getattr(response, "generations", [])] if response else None,
                      "llm_output": getattr(response, "llm_output", None) if response else None,
                      "error": {"type": type(error).__name__, "message": str(error),
                                "traceback": "".join(traceback.format_exception(error))}
                                if error else None}
            self.blob(f"model_calls/{self._call_key(call_id)}/callback_response.json", output)
            if response is not None:
                for batch in getattr(response, "generations", []):
                    for generation in batch:
                        message = getattr(generation, "message", None)
                        for requested in getattr(message, "tool_calls", []) or []:
                            tool_id = requested.get("id") if isinstance(requested, dict) else None
                            if isinstance(tool_id, str) and tool_id:
                                self.tool_parent_model[tool_id] = call_id
            call["state"] = phase
            if error is not None:
                for http_id, provider in self.provider_calls.items():
                    if provider.get("callback_run_id") == call_id and provider["state"] == "running":
                        provider["state"] = "failed"
                        self.blob(f"model_calls/http-{http_id}/error.json", {
                            "http_call_id": http_id, "callback_run_id": call_id,
                            "exception_type": type(error).__name__,
                            "exception_message": str(error),
                            "capture_boundary": "langchain_error_after_client_request"})
                        self.event("model_http", "request_failed", {"http_call_id": http_id})
            self.event("model", phase, {"call_id": call_id, "elapsed_ms": output["elapsed_ms"]})
            self.manifest(force=True)

    def tool_start(self, call_ref: str, tool_call_id: str, name: str, arguments: Any,
                   *, node_id: str | None = None) -> None:
        with self.lock:
            if call_ref in self.tools:
                return
            parent_model_call_id = self.tool_parent_model.get(tool_call_id)
            self.tools[call_ref] = {"started_mono": monotonic(), "state": "running",
                                    "tool_call_id": tool_call_id, "node_id": node_id,
                                    "parent_model_call_id": parent_model_call_id}
            self.blob(f"tool_calls/{call_ref}/request.json",
                      {"call_ref": call_ref, "tool_call_id": tool_call_id,
                       "node_id": node_id, "parent_model_call_id": parent_model_call_id,
                       "name": name, "arguments": arguments,
                       "capture_boundary": "ai_message_tool_calls"})
            self.event("tool", "started", {"call_ref": call_ref,
                                           "tool_call_id": tool_call_id, "node_id": node_id,
                                           "parent_model_call_id": parent_model_call_id})
            self.manifest(force=True)

    def tool_end(self, call_ref: str, message: Any, *, failed: bool) -> None:
        with self.lock:
            call = self.tools.get(call_ref)
            if call is None:
                ref = self.blob(f"tool_calls/{call_ref}/orphan_response.json",
                                {"call_ref": call_ref, "tool_message": message,
                                 "failed": failed})
                self.event("tool", "orphan_terminal", {"call_ref": call_ref, "payload": ref})
                self.failures.append({"operation": "tool_end", "error": "orphan_terminal"})
                self.manifest(force=True)
                return
            if call["state"] != "running":
                return
            phase = "failed" if failed else "completed"
            try:
                original = json.dumps(message.model_dump(mode="json"),
                                      ensure_ascii=False, sort_keys=True).encode("utf-8")
                original_basis = "tool_message_json"
            except Exception:
                original = repr(message).encode("utf-8", errors="replace")
                original_basis = "repr_fallback"
                call["serialization_failed"] = True
            payload = {"call_ref": call_ref, "tool_call_id": call["tool_call_id"],
                       "node_id": call["node_id"], "phase": phase,
                       "elapsed_ms": round((monotonic() - call["started_mono"]) * 1000),
                       "original_size_bytes": len(original),
                       "original_sha256": hashlib.sha256(original).hexdigest(),
                       "original_hash_basis": original_basis,
                       "tool_message": message}
            reference = self.blob(f"tool_calls/{call_ref}/response.json", payload)
            call["state"] = phase
            self.event("tool", phase, {"call_ref": call_ref, "payload": reference})
            self.manifest(force=True)

    def tool_cancel_open(self, reason: str) -> None:
        with self.lock:
            for ref, call in self.tools.items():
                if call["state"] == "running":
                    call["state"] = "cancelled"
                    self.event("tool", "cancelled", {"call_ref": ref, "reason": reason})
            self.manifest()

    def tool_execution_cancel_open(self, reason: str) -> None:
        with self.lock:
            for callback_id, call in self.tool_executions.items():
                if call["state"] == "running":
                    call["state"] = "cancelled"
                    self.event("tool_execution", "cancelled", {
                        "callback_id": callback_id, "tool_call_id": call["tool_call_id"],
                        "reason": reason})
            self.manifest(force=True)

    def tool_execution_start(self, callback_id: str, name: str, arguments: Any,
                             *, parent_id: str | None = None,
                             tool_call_id: str | None = None) -> None:
        with self.lock:
            if callback_id in self.tool_executions:
                return
            self.tool_executions[callback_id] = {"state": "running", "started_mono": monotonic(),
                                                 "tool_call_id": tool_call_id,
                                                 "parent_id": parent_id}
            key = self._call_key(callback_id)
            self.blob(f"tool_executions/{key}/request.json", {
                "callback_id": callback_id, "parent_id": parent_id,
                "tool_call_id": tool_call_id, "name": name,
                "arguments": arguments,
                "capture_boundary": "langchain_tool_execution_start"})
            self.event("tool_execution", "started", {"callback_id": callback_id,
                                                       "tool_call_id": tool_call_id})
            self.manifest(force=True)

    def tool_execution_end(self, callback_id: str, output: Any = None,
                           *, error: BaseException | None = None) -> None:
        with self.lock:
            call = self.tool_executions.get(callback_id)
            if call is None:
                ref = self.blob(f"tool_executions/{self._call_key(callback_id)}/orphan_response.json",
                                {"callback_id": callback_id, "output": output,
                                 "error": {"type": type(error).__name__, "message": str(error),
                                           "traceback": "".join(traceback.format_exception(error))}
                                           if error else None})
                self.event("tool_execution", "orphan_terminal", {"callback_id": callback_id,
                                                                   "payload": ref})
                self.failures.append({"operation": "tool_execution_end", "error": "orphan_terminal"})
                self.manifest(force=True)
                return
            if call["state"] != "running":
                return
            phase = "failed" if error else "completed"
            key = self._call_key(callback_id)
            ref = self.blob(f"tool_executions/{key}/response.json", {
                "callback_id": callback_id, "tool_call_id": call["tool_call_id"],
                "output": output, "elapsed_ms": round((monotonic() - call["started_mono"]) * 1000),
                "error": {"type": type(error).__name__, "message": str(error),
                          "traceback": "".join(traceback.format_exception(error))} if error else None,
                "capture_boundary": "langchain_tool_execution_end"})
            call["state"] = phase
            self.event("tool_execution", phase, {"callback_id": callback_id,
                                                  "tool_call_id": call["tool_call_id"],
                                                  "payload": ref})
            self.manifest(force=True)

    def graph_start(self, node_id: str, parent_id: str | None, name: str,
                    value: Any, *, metadata: Any = None) -> None:
        with self.lock:
            if node_id in self.nodes:
                return
            self.nodes[node_id] = {"state": "running", "started_mono": monotonic(),
                                   "name": name, "parent_id": parent_id}
            ref = self.blob(f"state_snapshots/{node_id}-input.json",
                            {"node_id": node_id, "parent_id": parent_id, "node": name,
                             "input": value, "metadata": metadata})
            self.event("graph", "node_started", {"node_id": node_id, "node": name,
                                                  "parent_id": parent_id, "snapshot": ref})
            self.manifest(force=True)

    def graph_end(self, node_id: str, value: Any = None,
                  error: BaseException | None = None) -> None:
        with self.lock:
            node = self.nodes.get(node_id)
            if node is None:
                ref = self.blob(f"state_snapshots/{node_id}-orphan-output.json",
                                {"node_id": node_id, "output": value,
                                 "error": {"type": type(error).__name__, "message": str(error),
                                           "traceback": "".join(traceback.format_exception(error))}
                                           if error else None})
                self.event("graph", "orphan_terminal", {"node_id": node_id, "snapshot": ref})
                self.failures.append({"operation": "graph_end", "error": "orphan_terminal"})
                self.manifest(force=True)
                return
            if node["state"] != "running":
                return
            phase = "node_failed" if error else "node_completed"
            ref = self.blob(f"state_snapshots/{node_id}-output.json",
                            {"node_id": node_id, "output": value,
                             "error": {"type": type(error).__name__, "message": str(error),
                                       "traceback": "".join(traceback.format_exception(error))}
                                       if error else None})
            node["state"] = phase
            self.event("graph", phase, {"node_id": node_id, "node": node["name"],
                                        "elapsed_ms": round((monotonic() - node["started_mono"]) * 1000),
                                        "snapshot": ref})
            self.manifest(force=True)

    def graph_update(self, node: str, value: Any) -> None:
        with self.lock:
            ref = self.blob(f"state_snapshots/update-{self.seq + 1}.json",
                            {"node": node, "output_delta": value})
            self.event("graph", "state_update", {"node": node, "snapshot": ref})

    def structured(self, raw: Any, *, kind: str | None) -> None:
        with self.lock:
            self.blob("structured_results/raw_draft.json",
                      {"kind": kind, "value": raw, "captured_before_validation": True})
            self.event("structured", "draft_captured", {"kind": kind})
            self.manifest(force=True)

    def parsed_result(self, value: Any, *, validator: str,
                      expected_kind: str) -> None:
        ref = self.blob("structured_results/parsed_result.json", {
            "validator": validator, "expected_kind": expected_kind,
            "parsed_result": value}, overwrite=True)
        self.event("structured", "parsed", {"reference": ref})

    def normalized_result(self, value: Any, *, validator: str) -> None:
        ref = self.blob("structured_results/normalized_result.json", {
            "validator": validator, "normalized_result": value}, overwrite=True)
        self.event("structured", "normalized", {"reference": ref})

    def validation_rule(self, rule: str, field_path: str, accepted: bool,
                        *, actual: Any = None, expected: Any = None) -> None:
        self._append("structured_results/rules.jsonl", {
            "rule": rule, "field_path": field_path, "accepted": accepted,
            "actual": actual, "expected": expected})

    def validation(self, *, validator: str, accepted: bool,
                   error: BaseException | None = None, code: str | None = None,
                   field_path: str | None = None, field_value: Any = None,
                   stage: str = "structured_validation") -> None:
        with self.lock:
            detail = getattr(error, "diagnostic", None) if error is not None else None
            pydantic_errors = None
            if error is not None and callable(getattr(error, "errors", None)):
                try:
                    pydantic_errors = error.errors(include_url=False)
                except TypeError:
                    pydantic_errors = error.errors()
            result = {"validator": validator, "accepted": accepted, "error_code": code,
                      "stage": stage, "exception_type": type(error).__name__ if error else None,
                      "error_message": str(error) if error else None,
                      "exception_traceback": "".join(traceback.format_exception(error))
                                             if error else None,
                      "pydantic_errors": pydantic_errors,
                      "validator_diagnostic": detail,
                      "field_path": field_path or (detail or {}).get("field_path"),
                      "field_value": field_value if field_path else (detail or {}).get("actual"),
                      "rule": (detail or {}).get("rule"),
                      "expected": (detail or {}).get("expected"),
                      "evidence": (detail or {}).get("evidence"),
                      "field_path_state": "exposed" if field_path or (detail or {}).get("field_path")
                                          else "not_exposed_by_validator"}
            self._append("structured_results/validation.jsonl", result)
            self.event("structured", "accepted" if accepted else "rejected",
                       {"validator": validator, "field_path": result["field_path"]})
            self.manifest(force=True)

    def evidence(self, phase: str, data: Any) -> None:
        self._append("evidence_flow/records.jsonl", {"phase": phase, "data": data})
        self.event("evidence", phase)

    def retrieval(self, data: Any) -> None:
        self._append("retrieval/results.jsonl", {"data": data})
        self.event("retrieval", "returned")

    def context(self, phase: str, data: Any) -> None:
        self._append("context/records.jsonl", {"phase": phase, "data": data})
        self.event("context", phase)

    def runtime(self, data: Any) -> None:
        self.blob("runtime/configuration.json", data, overwrite=True)
        self.event("runtime", "configuration")

    def error(self, exc: BaseException, *, stage: str | None, context: Any = None) -> None:
        with self.lock:
            run_context_file = self.directory.parents[2] / "run_context" / f"{self.run_id}.json"
            try:
                run_context = json.loads(run_context_file.read_bytes())
            except (OSError, ValueError):
                run_context = {}
            ref = self.blob(f"errors/{self.seq + 1}.json",
                            {"run_id": self.run_id, "attempt_id": run_context.get("attempt_id"),
                             "turn_id": run_context.get("turn_index"),
                             "thread_id": run_context.get("thread_id"),
                             "occurred_at": _now(),
                             "exception_type": type(exc).__name__, "message": str(exc),
                             "traceback": "".join(traceback.format_exception(exc)),
                             "exception_cause": str(exc.__cause__) if exc.__cause__ else None,
                             "exception_context": str(exc.__context__) if exc.__context__ else None,
                             "stage": stage, "context": context,
                             "last_model_call_id": next(reversed(self.calls), None),
                             "last_tool_call_id": next(reversed(self.tools), None),
                             "last_event_at": self.last_event_at})
            self.event("run", "error", {"reference": ref})
            self.manifest(force=True)

    def manifest(self, *, force: bool = False) -> None:
        with self.lock:
            if not force and self.last_manifest_mono and monotonic() - self.last_manifest_mono < 0.5:
                return
            self.last_manifest_mono = monotonic()
            categories = {
                "model_calls": self.calls, "provider_calls": self.provider_calls,
                "tool_calls": self.tools, "tool_executions": self.tool_executions,
                "graph_nodes": self.nodes,
            }
            event_rows = []
            event_file = self.directory / "run_events.jsonl"
            if event_file.is_file():
                try:
                    event_rows = [json.loads(line) for line in event_file.read_bytes().splitlines()]
                except (ValueError, UnicodeError):
                    self.failures.append({"operation": "manifest_event_parse",
                                          "error": "event_stream_corrupt"})
            identity = {"model_calls": ("model", "call_id", "started", {"completed", "failed"},
                                        "model_calls/{key}/callback_request.json",
                                        "model_calls/{key}/callback_response.json"),
                        "provider_calls": ("model_http", "http_call_id", "request_started",
                                           {"response_completed", "response_partial", "request_failed"},
                                           "model_calls/http-{key}/request.json",
                                           "model_calls/http-{key}/response.json"),
                        "tool_calls": ("tool", "call_ref", "started",
                                       {"completed", "failed", "cancelled"},
                                       "tool_calls/{key}/request.json",
                                       "tool_calls/{key}/response.json"),
                        "tool_executions": ("tool_execution", "callback_id", "started",
                                            {"completed", "failed", "cancelled"},
                                            "tool_executions/{key}/request.json",
                                            "tool_executions/{key}/response.json"),
                        "graph_nodes": ("graph", "node_id", "node_started",
                                        {"node_completed", "node_failed", "node_cancelled"},
                                        "state_snapshots/{key}-input.json",
                                        "state_snapshots/{key}-output.json")}
            dimensions = {}
            for name, records in categories.items():
                category, id_field, start_phase, terminal_phases, request_name, response_name = identity[name]
                starts = [row for row in event_rows if row.get("category") == category
                          and row.get("phase") == start_phase]
                terminals = [row for row in event_rows if row.get("category") == category
                             and row.get("phase") in terminal_phases]
                start_ids = [row.get("data", {}).get(id_field) for row in starts]
                terminal_ids = [row.get("data", {}).get(id_field) for row in terminals]
                missing_payload = 0
                for identifier in start_ids:
                    if not isinstance(identifier, str) or not identifier:
                        missing_payload += 1
                        continue
                    key = self._call_key(identifier) if name in {"model_calls", "tool_executions"} else identifier
                    request = self.directory / request_name.format(key=key)
                    if not request.is_file():
                        missing_payload += 1
                    if identifier in terminal_ids:
                        terminal = next(row for row in terminals
                                        if row.get("data", {}).get(id_field) == identifier)
                        if terminal["phase"] not in {"cancelled", "node_cancelled"}:
                            response = self.directory / response_name.format(key=key)
                            if name == "provider_calls" and terminal["phase"] == "request_failed":
                                if not response.is_file():
                                    response = self.directory / f"model_calls/http-{key}/error.json"
                            if not response.is_file():
                                missing_payload += 1
                unresolved = len(set(start_ids) - set(terminal_ids))
                duplicate = len(start_ids) != len(set(start_ids)) or len(terminal_ids) != len(set(terminal_ids))
                failed = sum(row["phase"] in {"failed", "node_failed", "request_failed"}
                             for row in terminals)
                completed = len(terminals) - failed
                unlinked = (sum(item.get("callback_run_id") not in self.calls
                                for item in records.values()) if name == "provider_calls" and
                            self.calls else 0)
                if name == "tool_executions" and self.tools:
                    tool_ids = {item.get("tool_call_id") for item in self.tools.values()}
                    unlinked = sum(item.get("tool_call_id") not in tool_ids
                                   for item in records.values())
                if (duplicate or missing_payload or set(terminal_ids) - set(start_ids)
                        or any(item.get("serialization_failed") for item in records.values())):
                    status = "failed"
                elif unresolved:
                    status = "unresolved"
                elif unlinked:
                    status = "unverifiable"
                elif not starts:
                    status = "unverifiable" if name == "provider_calls" and self.calls else "not_applicable"
                elif any(row["phase"] == "response_partial" for row in terminals):
                    status = "partial"
                else:
                    status = "complete"
                dimensions[name] = {
                    "status": status, "expected_count": len(starts),
                    "captured_count": len(records), "actual_count": len(terminals),
                    "completed_count": completed, "failed_count": failed,
                    "unresolved_count": unresolved,
                    "missing_payload_count": missing_payload,
                    "serialization_failure_count": sum(bool(item.get("serialization_failed"))
                                                       for item in records.values()),
                    "unlinked_count": unlinked,
                    "hash_verified_count": 0,
                    "duplicate_or_orphan_terminal": duplicate or bool(set(terminal_ids) - set(start_ids))}
            for name in ("embedding_calls", "structured_results", "retrieval",
                         "evidence_flow", "context", "errors", "runtime"):
                folder = self.directory / name
                files = sorted(folder.rglob("*")) if folder.exists() else []
                files = [path for path in files if path.is_file()]
                dimensions[name] = {"status": "unverifiable" if files else "not_applicable",
                                    "file_count": len(files)}
            # Independently derive payload coverage from durable events and files.
            model_starts = [row["data"]["call_id"] for row in event_rows
                            if row.get("category") == "model" and row.get("phase") == "started"]
            model_terminals = {row["data"]["call_id"]: row["phase"] for row in event_rows
                               if row.get("category") == "model"
                               and row.get("phase") in {"completed", "failed"}}
            output_missing = 0
            stream_missing = 0
            stream_expected = 0
            stream_captured = 0
            for call_id in model_starts:
                key = self._call_key(call_id)
                response = self.directory / f"model_calls/{key}/callback_response.json"
                if call_id in model_terminals:
                    try:
                        payload = json.loads(response.read_bytes())
                        if (payload.get("call_id") != call_id or
                                payload.get("phase") != model_terminals[call_id] or
                                model_terminals[call_id] == "completed" and
                                not payload.get("generation_records")):
                            output_missing += 1
                    except (OSError, ValueError, TypeError):
                        output_missing += 1
                stream = self.directory / f"model_calls/{key}/stream.jsonl"
                stream_expected += self.calls.get(call_id, {}).get("chunks", 0)
                if stream.is_file():
                    try:
                        indices = [item["index"] for line in stream.read_bytes().splitlines()
                                   for item in json.loads(line).get("chunks", [])]
                        stream_captured += len(indices)
                        if indices != list(range(1, len(indices) + 1)):
                            stream_missing += 1
                    except (ValueError, KeyError, TypeError):
                        stream_missing += 1
            stream_missing += max(0, stream_expected - stream_captured)
            model_dimension = dimensions["model_calls"]
            dimensions["model_inputs"] = {
                "status": model_dimension["status"] if model_starts else "not_applicable",
                "expected_count": len(model_starts), "captured_count": len(model_starts),
                "missing_count": model_dimension["missing_payload_count"]}
            dimensions["model_outputs"] = {
                "status": ("incomplete" if output_missing else model_dimension["status"])
                          if model_starts else "not_applicable",
                "expected_count": len(model_terminals),
                "captured_count": len(model_terminals) - output_missing,
                "missing_count": output_missing}
            dimensions["model_stream"] = {
                "status": "incomplete" if stream_missing else
                          "complete" if stream_expected else "not_applicable",
                "expected_count": stream_expected, "captured_count": stream_captured,
                "missing_count": stream_missing}
            tool_starts = [row["data"]["call_ref"] for row in event_rows
                           if row.get("category") == "tool" and row.get("phase") == "started"]
            tool_terminals = {row["data"]["call_ref"]: row["phase"] for row in event_rows
                              if row.get("category") == "tool"
                              and row.get("phase") in {"completed", "failed", "cancelled"}}
            tool_request_missing = tool_output_missing = 0
            for call_ref in tool_starts:
                base = self.directory / "tool_calls" / call_ref
                try:
                    request = json.loads((base / "request.json").read_bytes())
                    if request.get("call_ref") != call_ref or "arguments" not in request:
                        tool_request_missing += 1
                except (OSError, ValueError, TypeError):
                    tool_request_missing += 1
                if tool_terminals.get(call_ref) in {"completed", "failed"}:
                    try:
                        response = json.loads((base / "response.json").read_bytes())
                        if response.get("call_ref") != call_ref or "tool_message" not in response:
                            tool_output_missing += 1
                    except (OSError, ValueError, TypeError):
                        tool_output_missing += 1
            dimensions["tool_requested_inputs"] = {
                "status": "incomplete" if tool_request_missing else
                          "complete" if tool_starts else "not_applicable",
                "expected_count": len(tool_starts),
                "captured_count": len(tool_starts) - tool_request_missing,
                "missing_count": tool_request_missing}
            dimensions["tool_outputs"] = {
                "status": "incomplete" if tool_output_missing else dimensions["tool_calls"]["status"],
                "expected_count": len(tool_terminals),
                "captured_count": len(tool_terminals) - tool_output_missing,
                "missing_count": tool_output_missing}
            actual_input_missing = 0
            execution_starts = [row["data"]["callback_id"] for row in event_rows
                                if row.get("category") == "tool_execution"
                                and row.get("phase") == "started"]
            for callback_id in execution_starts:
                request_path = (self.directory / "tool_executions" /
                                self._call_key(callback_id) / "request.json")
                try:
                    request = json.loads(request_path.read_bytes())
                    if (request.get("callback_id") != callback_id or
                            "arguments" not in request):
                        actual_input_missing += 1
                except (OSError, ValueError, TypeError):
                    actual_input_missing += 1
            dimensions["tool_actual_inputs"] = {
                "status": "incomplete" if actual_input_missing else
                          "complete" if execution_starts else "not_applicable",
                "expected_count": len(execution_starts),
                "captured_count": len(execution_starts) - actual_input_missing,
                "missing_count": actual_input_missing}
            draft_count = sum(row.get("category") == "structured" and
                              row.get("phase") == "draft_captured" for row in event_rows)
            verdict_count = sum(row.get("category") == "structured" and
                                row.get("phase") in {"accepted", "rejected"} for row in event_rows)
            draft = self.directory / "structured_results/raw_draft.json"
            verdict = self.directory / "structured_results/validation.jsonl"
            dimensions["structured_result"] = {
                "status": "complete" if draft_count == 1 and draft.is_file() else
                          "incomplete" if draft_count else "not_applicable",
                "expected_count": draft_count, "captured_count": int(draft.is_file())}
            dimensions["validation"] = {
                "status": "complete" if verdict_count == 1 and verdict.is_file() else
                          "incomplete" if draft_count else "not_applicable",
                "expected_count": draft_count, "captured_count": verdict_count}
            error_count = sum(row.get("category") == "run" and
                              row.get("phase") in {"error", "timeout_before_cancel"}
                              for row in event_rows)
            error_files = list((self.directory / "errors").glob("*.json"))
            dimensions["errors"] = {
                "status": "not_applicable" if not error_count and not error_files else
                          "complete" if error_count == len(error_files) else "incomplete",
                "expected_count": error_count, "captured_count": len(error_files)}
            dimensions["events"] = {
                "status": "complete" if [row.get("seq") for row in event_rows] ==
                          list(range(1, self.seq + 1)) else "incomplete",
                "expected_count": self.seq, "captured_count": len(event_rows)}
            files = []
            for path in sorted(self.directory.rglob("*")):
                if path.is_file() and path.name != "capture_manifest.json":
                    entry = digest(path)
                    entry["path"] = path.relative_to(self.directory).as_posix()
                    files.append(entry)
            context_file = self.directory.parents[2] / "run_context" / f"{self.run_id}.json"
            try:
                run_context = json.loads(context_file.read_bytes()) if context_file.is_file() else {}
            except (OSError, ValueError):
                run_context = {}
            atomic(self.directory / "capture_manifest.json", encoded({
                "schema_version": SCHEMA, "trace_schema_version": TRACE_SCHEMA_VERSION,
                "run_id": self.run_id, "updated_at": _now(),
                "started_at": self.started_at, "finished": self.finished,
                "capture_started_at": self.started_at,
                "capture_finished_at": _now() if self.finished else None,
                "attempt_id": run_context.get("attempt_id"),
                "case_id": run_context.get("case_id"),
                "thread_id": run_context.get("thread_id"),
                "last_event_at": self.last_event_at, "last_seq": self.seq,
                "dimensions": dimensions, "files": files,
                "expected_counts": {name: item.get("expected_count") for name, item in dimensions.items()},
                "captured_counts": {name: item.get("captured_count", item.get("file_count"))
                                    for name, item in dimensions.items()},
                "unresolved_calls": {name: item.get("unresolved_count", 0)
                                     for name, item in dimensions.items()},
                "missing_payloads": {name: item.get("missing_payload_count", 0)
                                     for name, item in dimensions.items()},
                "serialization_failures": list(self.failures),
                "verification_status": "pending_runner_verification",
                "files_sha256": hashlib.sha256(encoded(files)).hexdigest(),
                "unverifiable_reasons": ["provider_internal_state", "context_before_middleware"],
                "capture_status": ("unresolved" if not self.finished else
                                   "failed" if self.failures or any(
                                       item["status"] == "failed" for item in dimensions.values()) else
                                   "partial" if any(item["status"] in {"partial", "incomplete", "unresolved"}
                                                    for item in dimensions.values()) else
                                   "unverifiable" if dimensions["tool_executions"]["status"] == "unverifiable"
                                   else "complete"),
                "capture_boundaries": {
                    "langchain_callbacks": "observed",
                    "client_http_payload": "observed" if self.provider_calls else "not_observed",
                    "provider_internal_state": "unverifiable",
                    "context_before_middleware": "unverifiable",
                    "checkpoint_is_exact_model_request": False},
                "failures": self.failures}))

    def timeout(self, diagnostic: dict) -> None:
        with self.lock:
            ref = self.blob(f"errors/timeout-{self.seq + 1}.json", diagnostic)
            self.event("run", "timeout_before_cancel", {"reference": ref})
            self.manifest()

    def finish(self, status: str) -> None:
        with self.lock:
            if self.finished:
                return
            for call_id in list(self.pending_model_chunks):
                self._flush_model_chunks(call_id)
            if status in {"cancelled", "interrupted"}:
                self.tool_cancel_open("run_" + status)
                self.tool_execution_cancel_open("run_" + status)
                for node_id, node in self.nodes.items():
                    if node["state"] == "running":
                        node["state"] = "cancelled"
                        self.event("graph", "node_cancelled", {"node_id": node_id,
                                                               "reason": "run_" + status})
            self.event("run", "terminal", {"status": status})
            # The Runner waits for this flag before checking file hashes. Never
            # publish it in an intermediate manifest while final events append.
            self.finished = True
            self.manifest(force=True)
