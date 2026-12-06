"""Evaluation-only, callback-boundary diagnostics beside the E2 v1 archive.

These records describe LangChain and ToolMessage observations, not provider HTTP
payloads.  Capture failures never alter the outcome of a user Agent Run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import traceback
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Any
from uuid import UUID, uuid4

logger = logging.getLogger("ddrag.agent.e2_trace")
SCHEMA = "deepdoc-e2-diagnostics-v2"
_SECRET_KEY = re.compile(r"(api[_-]?key|authorization|access[_-]?token|password|secret)", re.I)
_BEARER = re.compile(r"(?i)bearer\s+[^\s\"']+")
_KEY_VALUE = re.compile(r"(?i)(api[_-]?key|token|password|secret)(\s*[=:]\s*)[^\s,;\"']+")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _safe(value: Any) -> Any:
    """Make callback objects JSON-compatible without copying credential fields."""
    if isinstance(value, dict):
        return {str(key): "[REDACTED]" if _SECRET_KEY.search(str(key)) else _safe(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, str):
        return _KEY_VALUE.sub(r"\1\2[REDACTED]", _BEARER.sub("Bearer [REDACTED]", value))
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "model_dump"):
        return _safe(value.model_dump(mode="json"))
    if type(value).__module__ == "types" and hasattr(value, "__dict__"):
        return _safe(vars(value))
    return _safe(str(value))


def _bytes(value: Any) -> bytes:
    return json.dumps(_safe(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _raw_bytes(value: Any) -> bytes:
    """Hash original callback data before redaction; never persist these bytes."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=lambda item:
                      item.model_dump(mode="json") if hasattr(item, "model_dump") else str(item),
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class RunTrace:
    """Incrementally persist one Run's private diagnostic sidecars."""

    def __init__(self, run_id: str, root: Path):
        self.run_id = str(UUID(run_id))
        self.directory = root / "run_traces" / self.run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = RLock()
        self.started: dict[str, float] = {}
        self.inputs: set[str] = set()
        self.outputs: set[str] = set()
        self.partial: set[str] = set()
        self.pending_chunks: dict[str, list[Any]] = {}
        self.last_chunk_flush: dict[str, float] = {}
        self.tool_started: dict[str, dict] = {}
        self.tool_finished: set[str] = set()
        self.last_model_call_id: str | None = None
        self.last_tool_call_id: str | None = None
        self.failures: dict[str, str] = {}
        self.v3 = None
        if os.environ.get('E2_TRACE_V3_ENABLED') == 'true':
            try:
                from app.agent.trace_v3 import TraceV3
                self.v3 = TraceV3(self.run_id, root)
            except Exception as exc:
                self.failures['trace_v3'] = type(exc).__name__
                logger.exception('V3 trace initialization failed run=%s', self.run_id)
        self._manifest()

    @classmethod
    def for_runtime(cls, runtime: Any) -> RunTrace | None:
        if (runtime is None or os.environ.get("APP_ENV") != "evaluation"
                or os.environ.get("E2_MODEL_TRACE_ENABLED") != "true"):
            return None
        try:
            run_id = str(UUID(str(getattr(runtime, "run_id", ""))))
        except (ValueError, AttributeError):
            return None
        trace = getattr(runtime, "e2_trace", None)
        if trace is not None:
            if trace.v3 is not None:
                runtime.trace_v3 = trace.v3
            return trace
        try:
            root = Path(os.environ.get("E2_TRACE_ROOT", "/app/e2-results"))
            trace = cls(run_id, root)
            runtime.e2_trace = trace
            if trace.v3 is not None:
                runtime.trace_v3 = trace.v3
            return trace
        except Exception as exc:
            logger.warning("E2 trace unavailable category=%s", type(exc).__name__)
            return None

    def _v3(self, operation: str, *args: Any, **kwargs: Any) -> None:
        if self.v3 is None:
            return
        try:
            getattr(self.v3, operation)(*args, **kwargs)
        except Exception as exc:
            self.failures['trace_v3'] = type(exc).__name__
            self.v3.failures.append({'operation': operation, 'error': type(exc).__name__,
                                     'occurred_at': _now()})
            logger.exception('V3 trace write failed run=%s operation=%s', self.run_id, operation)
            try:
                self.v3.manifest()
            except Exception:
                logger.exception('V3 trace manifest write failed run=%s', self.run_id)

    def _append(self, name: str, payload: dict) -> None:
        path = self.directory / name
        with path.open("ab") as stream:
            stream.write(_bytes({"schema_version": SCHEMA, "run_id": self.run_id,
                                 "recorded_at": _now(), **payload}) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _dimension(self, name: str, expected: int | None, actual: int,
                   files: list[str], *, applicable: bool = True) -> dict:
        existing = [path for name_ in files if (path := self.directory / name_).is_file()]
        missing = max(expected - actual, 0) if expected is not None else None
        if not applicable:
            status = "not_applicable"
        elif name in self.failures:
            status = "capture_failed"
        elif expected is None:
            status = "unverifiable"
        elif expected == actual and len(existing) == len(files):
            status = "complete"
        elif actual:
            status = "partial"
        else:
            status = "incomplete"
        return {"status": status, "expected_count": expected, "actual_count": actual,
                "missing_count": missing, "missing_reason": self.failures.get(name)
                or ("callback or file unavailable" if status in {"partial", "incomplete", "unverifiable"} else None),
                "files": [{"path": str(path.relative_to(self.directory)),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                          for path in existing]}

    def _manifest(self) -> None:
        with self.lock:
            model_count = len(self.inputs)
            tool_count = len(self.tool_started)
            files = list(self.directory.glob("tool_payloads/*.json"))
            complete_payloads = 0
            for file in files:
                try:
                    complete_payloads += json.loads(file.read_text(encoding="utf-8")).get(
                        "capture_status") == "complete"
                except (OSError, ValueError, TypeError):
                    self.failures["tool_outputs"] = "tool payload unreadable"
            dimensions = {
                "events": self._dimension("events", None, 0, []),
                "model_inputs": self._dimension("model_inputs", len(self.started), model_count,
                                                ["model_calls.jsonl"] if self.started else []),
                "model_outputs": self._dimension("model_outputs", model_count, len(self.outputs),
                                                 ["model_calls.jsonl"] if model_count else []),
                "model_stream": self._dimension("model_stream", None, len(self.partial),
                                                ["model_calls.jsonl"] if model_count else []),
                "tool_inputs": self._dimension("tool_inputs", tool_count, tool_count,
                                               ["tool_calls.jsonl"] if tool_count else []),
                "tool_outputs": self._dimension("tool_outputs", tool_count, len(files),
                                                [str(path.relative_to(self.directory)) for path in files]),
                "evidence": self._dimension("evidence", None, 0, []),
                "structured_result": self._dimension(
                    "structured_result", 1, int((self.directory / "structured_result.json").is_file()),
                    ["structured_result.json"]),
                "error_diagnostics": self._dimension(
                    "error_diagnostics", 1, int((self.directory / "error_diagnostics.json").is_file()),
                    ["error_diagnostics.json"], applicable=(self.directory / "error_diagnostics.json").is_file()),
            }
            if complete_payloads < len(files):
                dimensions["tool_outputs"].update({
                    "status": "capture_failed" if "tool_outputs" in self.failures else "partial",
                    "complete_count": complete_payloads,
                    "missing_count": max(tool_count - complete_payloads, 0),
                    "missing_reason": "tool payload unreadable or serialization failed",
                })
            structured_file = self.directory / "structured_result.json"
            if structured_file.is_file():
                try:
                    if json.loads(structured_file.read_text(encoding="utf-8")).get(
                            "capture_status") != "complete":
                        dimensions["structured_result"].update({
                            "status": "partial", "missing_reason": "raw object required repr fallback"})
                except (OSError, ValueError, TypeError):
                    dimensions["structured_result"].update({
                        "status": "capture_failed", "missing_reason": "structured sidecar unreadable"})
            _atomic(self.directory / "capture_manifest.json", {
                "schema_version": SCHEMA, "run_id": self.run_id, "updated_at": _now(),
                "capture_boundary": "LangChain callbacks and ToolMessage; provider HTTP payload unverified",
                "dimensions": dimensions})

    def model_start(self, callback_id: str, parent_id: str | None, payload: Any,
                    *, boundary: str, metadata: dict | None = None) -> None:
        with self.lock:
            if callback_id in self.inputs:
                return
            self.started[callback_id] = monotonic()
            self.last_model_call_id = callback_id
            self._append("model_calls.jsonl", {"phase": "start", "callback_run_id": callback_id,
                                                "parent_run_id": parent_id, "call_index": len(self.started),
                                                "capture_boundary": boundary, "input": payload})
            self.inputs.add(callback_id)
            self._v3('model_start', callback_id, parent_id, payload, boundary=boundary,
                     metadata=metadata)
            self._manifest()

    def model_chunk(self, callback_id: str, chunk: Any) -> None:
        if not chunk:
            return
        with self.lock:
            self._v3('model_chunk', callback_id, chunk)
            pending = self.pending_chunks.setdefault(callback_id, [])
            pending.append(chunk)
            elapsed = monotonic() - self.last_chunk_flush.get(callback_id, 0)
            if callback_id not in self.partial or len(pending) >= 32 or elapsed >= 0.5:
                self._flush_chunks(callback_id)

    def _flush_chunks(self, callback_id: str) -> None:
        chunks = self.pending_chunks.pop(callback_id, [])
        if not chunks:
            return
        self._append("model_calls.jsonl", {"phase": "stream", "callback_run_id": callback_id,
                                            "capture_boundary": "langchain_model_stream",
                                            "chunks": chunks})
        self.partial.add(callback_id)
        self.last_chunk_flush[callback_id] = monotonic()
        self._manifest()

    def model_end(self, callback_id: str, response: Any, error: BaseException | None = None) -> None:
        with self.lock:
            if callback_id in self.outputs:
                return
            self._flush_chunks(callback_id)
            started = self.started.get(callback_id)
            payload = {"phase": "error" if error else "end", "callback_run_id": callback_id,
                       "capture_boundary": "langchain_model_end",
                       "elapsed_ms": round((monotonic() - started) * 1000) if started else None}
            if error:
                payload.update({"exception_type": type(error).__name__,
                                "exception_message": str(error),
                                "traceback": "".join(traceback.format_exception(error))})
            else:
                payload["generations"] = [[getattr(item, "message", item) for item in batch]
                                          for batch in getattr(response, "generations", [])]
                payload["generation_records"] = [list(batch) for batch in
                                                 getattr(response, "generations", [])]
                payload["llm_output"] = getattr(response, "llm_output", None)
                if any(payload["generations"]):
                    self.outputs.add(callback_id)
                else:
                    self.failures["model_outputs"] = "model end returned no generations"
            self._append("model_calls.jsonl", payload)
            self._v3('model_end', callback_id, response, error)
            self._manifest()

    def flush_open_streams(self) -> None:
        with self.lock:
            for callback_id in list(self.pending_chunks):
                self._flush_chunks(callback_id)

    def tool_start(self, call_ref: str, tool_call_id: str, tool: str, args: Any) -> None:
        with self.lock:
            self.last_tool_call_id = tool_call_id
            self.tool_started[call_ref] = {"tool_call_id": tool_call_id, "tool": tool,
                                           "args": args, "started_at": _now(), "started": monotonic()}
            self._append("tool_calls.jsonl", {"phase": "start", "call_ref": call_ref,
                                               "tool_call_id": tool_call_id, "tool": tool,
                                               "arguments": args, "capture_boundary": "ai_message_tool_calls"})
            self._v3('tool_start', call_ref, tool_call_id, tool, args)
            self._manifest()

    def tool_end(self, call_ref: str, message: Any, *, failed: bool) -> None:
        with self.lock:
            start = self.tool_started.get(call_ref, {})
            payload = {"schema_version": SCHEMA, "run_id": self.run_id, "call_ref": call_ref,
                       "tool_call_id": getattr(message, "tool_call_id", None),
                       "tool": start.get("tool") or getattr(message, "name", None),
                       "arguments": start.get("args"), "started_at": start.get("started_at"),
                       "finished_at": _now(), "elapsed_ms": round((monotonic() - start["started"]) * 1000)
                       if start else None, "status": "failed" if failed else "completed",
                       "content": getattr(message, "content", None),
                       "artifact": getattr(message, "artifact", None),
                       "response_metadata": getattr(message, "response_metadata", None),
                       "capture_boundary": "langchain_tool_message"}
            self._v3('tool_end', call_ref, message, failed=failed)
            terminal = {'phase': 'failed' if failed else 'completed',
                        'call_ref': call_ref,
                        'tool_call_id': getattr(message, 'tool_call_id', None),
                        'tool': payload['tool'], 'elapsed_ms': payload['elapsed_ms'],
                        'payload_ref': f'tool_payloads/{call_ref}.json'}
            try:
                data = _raw_bytes(payload)
            except (TypeError, ValueError, UnicodeError) as exc:
                fallback = repr(payload).encode("utf-8", errors="replace")
                payload.update({"content": None, "artifact": None,
                                "capture_status": "serialization_failed",
                                "missing_reason": type(exc).__name__,
                                "original_size_bytes": len(fallback),
                                "original_sha256": hashlib.sha256(fallback).hexdigest(),
                                "hash_basis": "repr_fallback"})
                _atomic(self.directory / "tool_payloads" / f"{call_ref}.json", payload)
                self._append('tool_calls.jsonl', terminal)
                self.tool_finished.add(call_ref)
                self._manifest()
                return
            original_size = len(data)
            sha = hashlib.sha256(data).hexdigest()
            # UI summaries remain bounded; this private file keeps the full result.
            payload.update({"capture_status": "complete", "original_size_bytes": original_size,
                            "original_sha256": sha, "tool_message": message})
            _atomic(self.directory / "tool_payloads" / f"{call_ref}.json", payload)
            self._append('tool_calls.jsonl', terminal)
            self.tool_finished.add(call_ref)
            self._manifest()

    def structured(self, value: Any, *, kind: str | None = None) -> None:
        with self.lock:
            try:
                raw = _raw_bytes(value)
                capture_status = "complete"
                hash_basis = "canonical_json"
            except (TypeError, ValueError, UnicodeError):
                raw = repr(value).encode("utf-8", errors="replace")
                capture_status = "partial"
                hash_basis = "repr_fallback"
            _atomic(self.directory / "structured_result.json", {
                "schema_version": SCHEMA, "run_id": self.run_id, "generated_at": _now(),
                "raw_sha256": hashlib.sha256(raw).hexdigest(), "raw_result": _safe(value),
                "raw_size_bytes": len(raw), "hash_basis": hash_basis,
                "capture_status": capture_status, "result_kind": kind,
                "validation_status": "pending"})
            self._v3('structured', value, kind=kind or (value.get('kind') if isinstance(value, dict) else None))
            self._manifest()

    def structured_verdict(self, *, accepted: bool, validator: str,
                           error: BaseException | None = None, code: str | None = None,
                           field_path: str | None = None, field_value: Any = None,
                           stage: str = "structured_validation") -> None:
        with self.lock:
            path = self.directory / "structured_result.json"
            if not path.is_file():
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            if error is not None and field_path is None and callable(getattr(error, "errors", None)):
                try:
                    detail = error.errors()[0]
                    field_path = ".".join(str(part) for part in detail.get("loc", [])) or None
                    field_value = detail.get("input")
                except (IndexError, KeyError, TypeError, ValueError):
                    pass
            diagnostic = getattr(error, "diagnostic", None) if error else None
            if isinstance(diagnostic, dict):
                field_path = field_path or diagnostic.get("field_path")
                if field_value is None:
                    field_value = diagnostic.get("actual")
            pydantic_errors = None
            if error is not None and callable(getattr(error, "errors", None)):
                try:
                    pydantic_errors = error.errors(include_url=False)
                except TypeError:
                    pydantic_errors = error.errors()
            payload.update({"validated_at": _now(), "validation_status": "accepted" if accepted else "rejected",
                            "validator": validator, "validation_stage": stage, "error_code": code,
                            "exception_type": type(error).__name__ if error else None,
                            "error_message": str(error) if error else None,
                            "field_path": field_path, "field_value": field_value,
                            "validator_diagnostic": diagnostic,
                            "pydantic_errors": pydantic_errors,
                            "field_diagnostic": None if field_path else "not_exposed_by_validator"})
            _atomic(path, payload)
            self._v3('validation', validator=validator, accepted=accepted, error=error,
                     code=code, field_path=field_path, field_value=field_value, stage=stage)
            self._manifest()

    def exception(self, error: BaseException, *, stage: str | None,
                  recursion_limit: int | None = None, graph_node: str | None = None,
                  graph_step: int | None = None) -> None:
        with self.lock:
            self._v3('error', error, stage=stage,
                     context={'recursion_limit': recursion_limit, 'graph_node': graph_node,
                              'graph_step': graph_step})
            path = self.directory / "error_diagnostics.json"
            if path.is_file():
                return  # Keep the original graph failure when the coordinator catches it again.
            _atomic(path, {
                "schema_version": SCHEMA, "run_id": self.run_id, "occurred_at": _now(),
                "exception_type": type(error).__name__, "exception_message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
                "exception_cause": str(error.__cause__) if error.__cause__ else None,
                "exception_context": str(error.__context__) if error.__context__ else None,
                "execution_stage": stage, "graph_node": graph_node, "graph_step": graph_step,
                "recursion_limit": recursion_limit, "last_model_call_id": self.last_model_call_id,
                "last_tool_call_id": self.last_tool_call_id})
            self._manifest()
