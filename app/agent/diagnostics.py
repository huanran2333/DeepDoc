"""Per-Run timings from actual LangChain model and tool callback boundaries."""

import logging
import re
import asyncio
import json
import os
from threading import RLock
from time import monotonic
from typing import Any, Callable
from uuid import UUID
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import messages_to_dict

from app.agent.e2_trace import RunTrace
from app.agent.trace_v3 import safe as redact_trace_value


logger = logging.getLogger("ddrag.agent.diagnostics")
_SAFE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,79}$")


class ModelCallBudgetExceeded(RuntimeError):
    pass


class ToolCallBudgetExceeded(RuntimeError):
    pass


class TokenBudgetExceeded(RuntimeError):
    pass


def _milliseconds(started: float) -> int:
    return min(3_600_000, max(0, round((monotonic() - started) * 1000)))


def _usage(response: Any) -> dict[str, int]:
    """Use only provider/SDK usage fields, never estimate missing tokens."""
    usage = getattr(response, "llm_output", None) or {}
    usage = usage.get("token_usage") if isinstance(usage, dict) else None
    if not isinstance(usage, dict) or not usage:
        try:
            usage = response.generations[0][0].message.usage_metadata
        except (AttributeError, IndexError, KeyError, TypeError):
            usage = None
    if not isinstance(usage, dict):
        return {}
    result: dict[str, int] = {}
    for target, keys in {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
    }.items():
        value = next((usage[key] for key in keys if key in usage), None)
        if type(value) is int and 0 <= value <= 10_000_000:
            result[target] = value
    return result


class RunDiagnostics(BaseCallbackHandler):
    """Observe real calls; telemetry failure cannot fail a healthy Agent Run."""

    raise_error = True

    def __init__(self, emit: Callable[[str, dict], None] | None, *, runtime: Any = None,
                 max_model_calls: int | None = None, max_tool_calls: int | None = None,
                 max_tokens: int | None = None):
        self.emit = emit
        self.runtime = runtime
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        self.lock = RLock()
        self.model_starts: dict[UUID, float] = {}
        self.tool_starts: dict[UUID, tuple[float, str]] = {}
        self.first_response: set[UUID] = set()
        self.model_calls = 0
        self.tool_calls = 0
        self.tool_budget_exhausted = False
        self.known_input_tokens = 0
        self.known_output_tokens = 0
        self.known_total_tokens = 0
        self.unknown_usage_calls = 0
        self.trace = RunTrace.for_runtime(runtime)

    def _trace(self, operation: str, *args: Any, **kwargs: Any) -> None:
        if self.trace is None:
            return
        try:
            getattr(self.trace, operation)(*args, **kwargs)
        except Exception as exc:
            self.trace.failures["model_outputs" if operation in {"model_end", "model_chunk"}
                                else "model_inputs"] = type(exc).__name__
            try:
                self.trace._manifest()
            except Exception:
                pass
            logger.warning("E2 model trace unavailable operation=%s category=%s",
                           operation, type(exc).__name__)

    def _active(self) -> None:
        if self.runtime is not None and self.runtime.cancelled:
            raise asyncio.CancelledError

    def _emit(self, payload: dict) -> None:
        if self.emit is None:
            return
        try:
            self.emit("progress", payload)
        except Exception as exc:
            logger.warning("Run diagnostic event unavailable category=%s", type(exc).__name__)

    def _model_start(self, run_id: UUID) -> None:
        with self.lock:
            self._active()
            if self.tool_budget_exhausted:
                raise ToolCallBudgetExceeded("Tool call limit reached")
            if run_id in self.model_starts:
                return
            if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
                raise ModelCallBudgetExceeded("Model call limit reached")
            if self.max_tokens is not None and self.known_total_tokens >= self.max_tokens:
                raise TokenBudgetExceeded("Known token limit reached")
            self.model_calls += 1
            self.model_starts[run_id] = monotonic()
            count = self.model_calls
        self._emit({"phase": "model_started", "count": count})

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, **kwargs: Any) -> None:
        self._model_start(run_id)
        if self.trace is not None and self.trace.v3 is not None:
            from app.agent.trace_v3_http import set_model_call
            set_model_call(str(run_id))
        try:
            payload = {"message_batches": [messages_to_dict(batch) for batch in messages]}
        except Exception as exc:
            payload = {"serialization_error": type(exc).__name__}
            if self.trace is not None:
                self.trace.failures["model_inputs"] = type(exc).__name__
        self._capture_e2_request(run_id, payload)
        self._trace("model_start", str(run_id), str(kwargs.get("parent_run_id"))
                    if kwargs.get("parent_run_id") else None, payload,
                    boundary="langchain_model_start",
                    metadata={"serialized": serialized, "invocation_params": kwargs.get("invocation_params"),
                              "options": kwargs.get("options"), "metadata": kwargs.get("metadata"),
                              "tags": kwargs.get("tags")})

    def on_llm_start(self, serialized: dict, prompts: list, *, run_id: UUID, **kwargs: Any) -> None:
        self._model_start(run_id)
        if self.trace is not None and self.trace.v3 is not None:
            from app.agent.trace_v3_http import set_model_call
            set_model_call(str(run_id))
        self._capture_e2_request(run_id, {"prompts": prompts})
        self._trace("model_start", str(run_id), str(kwargs.get("parent_run_id"))
                    if kwargs.get("parent_run_id") else None, {"prompts": prompts},
                    boundary="langchain_llm_start",
                    metadata={"serialized": serialized, "invocation_params": kwargs.get("invocation_params"),
                              "options": kwargs.get("options"), "metadata": kwargs.get("metadata"),
                              "tags": kwargs.get("tags")})

    def _capture_e2_request(self, callback_run_id: UUID, payload: dict) -> None:
        """Persist callback-boundary model input only in isolated E2 storage."""
        if (os.environ.get("APP_ENV") != "evaluation"
                or not (os.environ.get("E2_CALLBACK_INPUT_ENABLED") == "true"
                        or os.environ.get("E2_MODEL_TRACE_ENABLED") == "true")
                or self.runtime is None):
            return
        execution_id = str(getattr(self.runtime, "run_id", ""))
        if not re.fullmatch(r"[0-9a-f-]{36}", execution_id):
            return
        try:
            target = Path("/app/e2-results/model_requests")
            target.mkdir(parents=True, exist_ok=True)
            record = {"schema_version": os.environ.get("E2_RAW_SCHEMA_VERSION", "deepdoc-e2-raw-v1"),
                      "run_id": execution_id, "callback_run_id": str(callback_run_id),
                      "capture_boundary": "langchain_model_start", **payload}
            with self.lock, (target / f"{execution_id}.jsonl").open(
                    "a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(redact_trace_value(record), ensure_ascii=False, default=str) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except Exception as exc:
            logger.warning("E2 model input trace unavailable category=%s", type(exc).__name__)

    def on_llm_new_token(self, token: Any, *, run_id: UUID, **kwargs: Any) -> None:
        chunk = kwargs.get("chunk")
        self._trace("model_chunk", str(run_id), {"token": token, "generation_chunk": chunk}
                    if chunk is not None else token)
        with self.lock:
            self._active()
            started = self.model_starts.get(run_id)
            if started is None or run_id in self.first_response:
                return
            self.first_response.add(run_id)
            elapsed = _milliseconds(started)
        self._emit({"phase": "model_first_response", "elapsed_ms": elapsed})

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._trace("model_end", str(run_id), response)
        if self.trace is not None and self.trace.v3 is not None:
            from app.agent.trace_v3_http import set_model_call
            set_model_call(None)
        with self.lock:
            started = self.model_starts.pop(run_id, None)
            self.first_response.discard(run_id)
            if started is None:
                return
            usage = _usage(response)
            if usage:
                self.known_input_tokens += usage.get("input_tokens", 0)
                self.known_output_tokens += usage.get("output_tokens", 0)
                if "total_tokens" in usage:
                    self.known_total_tokens += usage["total_tokens"]
                elif "input_tokens" in usage and "output_tokens" in usage:
                    self.known_total_tokens += usage["input_tokens"] + usage["output_tokens"]
                else:
                    self.unknown_usage_calls += 1
            else:
                self.unknown_usage_calls += 1
            count = self.model_calls
            elapsed = _milliseconds(started)
        self._emit({"phase": "model_completed", "count": count,
                    "elapsed_ms": elapsed, **usage})

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._trace("model_end", str(run_id), None, error)
        if self.trace is not None and self.trace.v3 is not None:
            from app.agent.trace_v3_http import set_model_call
            set_model_call(None)
        with self.lock:
            started = self.model_starts.pop(run_id, None)
            self.first_response.discard(run_id)
        if started is not None:
            self._emit({"phase": "model_failed", "elapsed_ms": _milliseconds(started)})

    def on_chain_start(self, serialized: dict, inputs: Any, *, run_id: UUID,
                       **kwargs: Any) -> None:
        if self.trace is None or self.trace.v3 is None:
            return
        metadata = kwargs.get("metadata") or {}
        name = (metadata.get("langgraph_node") if isinstance(metadata, dict) else None)
        if not name:
            identifier = serialized.get("id") if isinstance(serialized, dict) else None
            name = identifier[-1] if isinstance(identifier, list) and identifier else "chain"
        self.trace._v3("graph_start", str(run_id),
                       str(kwargs.get("parent_run_id")) if kwargs.get("parent_run_id") else None,
                       str(name), inputs, metadata=metadata)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if self.trace is not None:
            self.trace._v3("graph_end", str(run_id), outputs)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if self.trace is not None:
            self.trace._v3("graph_end", str(run_id), error=error)

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID,
                      **kwargs: Any) -> None:
        raw_name = serialized.get("name") if isinstance(serialized, dict) else None
        name = raw_name if isinstance(raw_name, str) and _SAFE_NAME.fullmatch(raw_name) else "unknown_tool"
        with self.lock:
            self._active()
            if self.max_tool_calls is not None and self.tool_calls >= self.max_tool_calls:
                self.tool_budget_exhausted = True
                raise ToolCallBudgetExceeded("Tool call limit reached")
            self.tool_calls += 1
            self.tool_starts[run_id] = (monotonic(), name)
            count = self.tool_calls
        if self.trace is not None:
            self.trace._v3("tool_execution_start", str(run_id), name,
                           kwargs.get("inputs", input_str),
                           parent_id=str(kwargs["parent_run_id"])
                           if kwargs.get("parent_run_id") else None,
                           tool_call_id=kwargs.get("tool_call_id"))
        self._emit({"phase": "tool_execution_started", "tool": name, "count": count})

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        if self.trace is not None:
            self.trace._v3("tool_execution_end", str(run_id), output)
        with self.lock:
            item = self.tool_starts.pop(run_id, None)
        if item is not None:
            started, name = item
            self._emit({"phase": "tool_execution_completed", "tool": name,
                        "elapsed_ms": _milliseconds(started)})

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        if self.trace is not None:
            self.trace._v3("tool_execution_end", str(run_id), error=error)
        with self.lock:
            item = self.tool_starts.pop(run_id, None)
        if item is not None:
            started, name = item
            self._emit({"phase": "tool_execution_failed", "tool": name,
                        "elapsed_ms": _milliseconds(started)})
