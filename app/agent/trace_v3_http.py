"""HTTPX observation at the actual OpenAI-compatible client boundary.

The archive contains redacted payloads and hashes of original bytes. Response
stream wrappers never change bytes delivered to the SDK.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
from typing import Any
from uuid import uuid4

import httpx

from app.agent.trace_v3 import TraceV3, safe

logger = logging.getLogger('ddrag.agent.trace_v3_http')

_CURRENT_MODEL_CALL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "trace_v3_model_call", default=None)


def set_model_call(call_id: str | None) -> None:
    _CURRENT_MODEL_CALL.set(call_id)


def _body(raw: bytes) -> dict:
    try:
        value: Any = json.loads(raw)
    except (UnicodeError, ValueError):
        value = raw.decode("utf-8", errors="replace")
    return {"redacted": safe(value), "original_size_bytes": len(raw),
            "original_sha256": hashlib.sha256(raw).hexdigest(),
            "original_bytes_preserved": False,
            "capture_boundary": "client_httpx_request_or_response"}


def _start(trace: TraceV3, request: httpx.Request, raw: bytes) -> str:
    call_id = uuid4().hex[:16]
    request.extensions["trace_v3_http_id"] = call_id
    try:
        expects_sse = bool(json.loads(raw).get("stream"))
    except (ValueError, AttributeError):
        expects_sse = False
    trace.provider_calls[call_id] = {"state": "running", "callback_run_id": _CURRENT_MODEL_CALL.get(),
                                     "expects_sse": expects_sse}
    trace.blob(f"model_calls/http-{call_id}/request.json", {
        "http_call_id": call_id, "callback_run_id": _CURRENT_MODEL_CALL.get(),
        "method": request.method, "url": safe(str(request.url)),
        "headers": safe(dict(request.headers)), "body": _body(raw),
        "capture_boundary": "httpx_client_before_send"})
    trace.event("model_http", "request_started", {
        "http_call_id": call_id, "callback_run_id": _CURRENT_MODEL_CALL.get()})
    for marker, evidence_id in getattr(trace, "known_references", {}).items():
        if marker.encode("utf-8") in raw:
            trace.evidence("in_client_request", {
                "http_call_id": call_id, "citation_ref": marker,
                "evidence_id": evidence_id,
                "capture_boundary": "httpx_client_before_send"})
    trace.manifest(force=True)
    return call_id


def _response(trace: TraceV3, response: httpx.Response) -> str | None:
    call_id = response.request.extensions.get("trace_v3_http_id")
    if not call_id:
        return None
    trace.provider_calls[call_id]["status_code"] = response.status_code
    trace.provider_calls[call_id]["content_type"] = response.headers.get("content-type", "")
    trace.blob(f"model_calls/http-{call_id}/response_headers.json", {
        "http_call_id": call_id, "status_code": response.status_code,
        "headers": safe(dict(response.headers)),
        "capture_boundary": "httpx_client_response_headers"})
    trace.event("model_http", "response_headers", {
        "http_call_id": call_id, "status_code": response.status_code})
    return call_id


def _chunk(trace: TraceV3, call_id: str, data: bytes) -> None:
    if not data:
        return
    item = trace.provider_calls[call_id]
    item["chunks"] = item.get("chunks", 0) + 1
    item.setdefault("hasher", hashlib.sha256()).update(data)
    item["response_size_bytes"] = item.get("response_size_bytes", 0) + len(data)
    if item.get("expects_sse"):
        tail = item.get("sse_tail", b"") + data
        parts = tail.replace(b"\r\n", b"\n").split(b"\n\n")
        item["saw_done_marker"] = item.get("saw_done_marker", False) or any(
            b"data: [DONE]" in part.split(b"\n") for part in parts[:-1])
        item["sse_tail"] = parts[-1]
    trace._append(f"model_calls/http-{call_id}/response_stream.jsonl",
                  {"index": item["chunks"], "body": _body(data)}, durable=False)
    if item["chunks"] == 1 or item["chunks"] % 16 == 0:
        trace.sync_file(f"model_calls/http-{call_id}/response_stream.jsonl")
        trace.event("model_http", "response_stream_checkpoint", {
            "http_call_id": call_id, "last_chunk": item["chunks"]})


def _end(trace: TraceV3, call_id: str, *, complete: bool,
         error: BaseException | None = None) -> None:
    item = trace.provider_calls[call_id]
    if item["state"] != "running":
        return
    if error is not None:
        item["end_reason"] = "network_or_stream_error"
        item["state"] = "failed"
    elif item.get("status_code", 200) >= 400:
        item["end_reason"] = "http_error_response"
        item["state"] = "failed"
    elif item.get("expects_sse"):
        item["end_reason"] = ("protocol_done" if item.get("saw_done_marker") else
                              "eof_without_required_done" if complete else "stream_closed_early")
        item["state"] = "completed" if item.get("saw_done_marker") else "partial"
    else:
        item["end_reason"] = "normal_eof" if complete else "response_closed_early"
        item["state"] = "completed" if complete else "partial"
    trace.sync_file(f"model_calls/http-{call_id}/response_stream.jsonl")
    trace.blob(f"model_calls/http-{call_id}/response.json", {
        "http_call_id": call_id, "state": item["state"],
        "response_size_bytes": item.get("response_size_bytes", 0),
        "original_sha256": item["hasher"].hexdigest() if "hasher" in item else hashlib.sha256(b"").hexdigest(),
        "body_chunks": item.get("chunks", 0),
        "saw_sse_done_marker": bool(item.get("saw_done_marker")),
        "end_reason": item["end_reason"], "status_code": item.get("status_code"),
        "error": {"type": type(error).__name__, "message": str(error)} if error else None,
        "body_file": "response_stream.jsonl"})
    phase = {"completed": "response_completed", "partial": "response_partial",
             "failed": "request_failed"}[item["state"]]
    trace.event("model_http", phase,
                {"http_call_id": call_id, "chunks": item.get("chunks", 0),
                 "end_reason": item["end_reason"]})
    trace.manifest(force=True)


class _SyncStream(httpx.SyncByteStream):
    def __init__(self, inner: httpx.SyncByteStream, trace: TraceV3, call_id: str):
        self.inner, self.trace, self.call_id = inner, trace, call_id
        self.complete = False

    def __iter__(self):
        stream_error = None
        try:
            for data in self.inner:
                try:
                    _chunk(self.trace, self.call_id, data)
                except Exception as exc:
                    _failure(self.trace, "response_chunk", exc)
                yield data
            self.complete = True
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            try:
                _end(self.trace, self.call_id, complete=self.complete, error=stream_error)
            except Exception as exc:
                _failure(self.trace, "response_end", exc)

    def close(self):
        try:
            self.inner.close()
        finally:
            try:
                _end(self.trace, self.call_id, complete=self.complete)
            except Exception as exc:
                _failure(self.trace, "response_close", exc)


class _AsyncStream(httpx.AsyncByteStream):
    def __init__(self, inner: httpx.AsyncByteStream, trace: TraceV3, call_id: str):
        self.inner, self.trace, self.call_id = inner, trace, call_id
        self.complete = False

    async def __aiter__(self):
        stream_error = None
        try:
            async for data in self.inner:
                try:
                    _chunk(self.trace, self.call_id, data)
                except Exception as exc:
                    _failure(self.trace, "response_chunk", exc)
                yield data
            self.complete = True
        except BaseException as exc:
            stream_error = exc
            raise
        finally:
            try:
                _end(self.trace, self.call_id, complete=self.complete, error=stream_error)
            except Exception as exc:
                _failure(self.trace, "response_end", exc)

    async def aclose(self):
        try:
            await self.inner.aclose()
        finally:
            try:
                _end(self.trace, self.call_id, complete=self.complete)
            except Exception as exc:
                _failure(self.trace, "response_close", exc)


def _failure(trace: TraceV3, phase: str, error: Exception) -> None:
    trace.failures.append({"operation": "http_" + phase, "error": type(error).__name__})
    logger.error("V3 HTTP capture failed phase=%s category=%s", phase, type(error).__name__)
    try:
        trace.manifest(force=True)
    except Exception:
        logger.exception("V3 HTTP capture failure manifest unavailable")


def clients(trace: TraceV3) -> tuple[httpx.Client, httpx.AsyncClient]:
    """Preserve HTTPX defaults, proxy handling and TLS configuration."""
    def request_hook(request: httpx.Request) -> None:
        try:
            _start(trace, request, request.read())
        except Exception as exc:
            _failure(trace, "request", exc)

    def response_hook(response: httpx.Response) -> None:
        try:
            call_id = _response(trace, response)
            if call_id:
                response.stream = _SyncStream(response.stream, trace, call_id)
        except Exception as exc:
            _failure(trace, "response", exc)

    async def async_request_hook(request: httpx.Request) -> None:
        try:
            _start(trace, request, await request.aread())
        except Exception as exc:
            _failure(trace, "request", exc)

    async def async_response_hook(response: httpx.Response) -> None:
        try:
            call_id = _response(trace, response)
            if call_id:
                response.stream = _AsyncStream(response.stream, trace, call_id)
        except Exception as exc:
            _failure(trace, "response", exc)

    timeout = None if os.getenv("APP_ENV") == "evaluation" and os.getenv(
        "E4_UNBOUNDED_EXECUTION") == "true" else httpx.Timeout(5.0)
    return (httpx.Client(timeout=timeout,
                         event_hooks={"request": [request_hook], "response": [response_hook]}),
            httpx.AsyncClient(timeout=timeout,
                              event_hooks={"request": [async_request_hook],
                                           "response": [async_response_hook]}))
