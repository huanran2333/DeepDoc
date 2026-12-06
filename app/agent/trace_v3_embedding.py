"""Evaluation-only capture of actual OpenAI-compatible Embedding calls."""
from __future__ import annotations

import contextvars
import gzip
import hashlib
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import Any, Iterator
from uuid import uuid4

from app.agent.trace_v3 import SCHEMA, atomic, encoded, safe, _now

logger = logging.getLogger("ddrag.embedding.trace_v3")
_CONTEXT: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "trace_v3_embedding_context", default=None)


@contextmanager
def embedding_scope(**identity: Any) -> Iterator[None]:
    token = _CONTEXT.set({**(_CONTEXT.get() or {}), **identity})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def _directory() -> Path | None:
    if (os.environ.get("APP_ENV") != "evaluation"
            or os.environ.get("E2_TRACE_V3_ENABLED") != "true"):
        return None
    context = _CONTEXT.get() or {}
    root = Path(os.environ.get("E2_TRACE_ROOT", "/app/e2-results"))
    if context.get("run_id"):
        return root / "run_traces" / str(context["run_id"]) / "v3" / "embedding_calls"
    if context.get("task_id"):
        return root / "ingestion_traces" / str(context["task_id"]) / "embedding_calls"
    return root / "ingestion_traces" / "unattributed" / "embedding_calls"


def begin(texts: list[str], model: str, dimension: int, url: str) -> tuple[Path | None, float]:
    started = monotonic()
    directory = _directory()
    if directory is None:
        return None, started
    call = directory / uuid4().hex
    try:
        atomic(call / "request.json", encoded({
            "schema_version": SCHEMA, "request_id": call.name, "context": _CONTEXT.get(),
            "model": model, "dimension_expected": dimension,
            "endpoint": safe(url), "input_count": len(texts), "input_texts": texts,
            "started_at": _now(), "capture_boundary": "openai_embedding_sdk_before_create"}))
    except Exception:
        logger.exception("V3 embedding request trace failed task=%s", (_CONTEXT.get() or {}).get("task_id"))
        return None, started
    return call, started


def finish(call: Path | None, started: float, *, vectors: list[list[float]] | None = None,
           response: Any = None, error: BaseException | None = None) -> None:
    if call is None:
        return
    try:
        output = {
            "schema_version": SCHEMA, "request_id": call.name,
            "finished_at": _now(), "elapsed_ms": round((monotonic() - started) * 1000),
            "status": "failed" if error else "completed",
            "error": {"type": type(error).__name__, "message": str(error)}
                     if error else None,
            "model_response_id": getattr(response, "id", None),
            "output_count": len(vectors) if vectors is not None else None,
            "dimension_actual": len(vectors[0]) if vectors else None,
            "usage": getattr(response, "usage", None),
            "capture_boundary": "openai_embedding_sdk_after_create",
        }
        if vectors is not None:
            compressed = gzip.compress(encoded(vectors), mtime=0)
            atomic(call / "vectors.json.gz", compressed)
            output["vectors_file"] = {
                "path": "vectors.json.gz", "size_bytes": len(compressed),
                "sha256": hashlib.sha256(compressed).hexdigest(),
                "encoding": "gzip+json"}
        atomic(call / "response.json", encoded(output))
    except Exception:
        logger.exception("V3 embedding response trace failed call=%s", call.name)
