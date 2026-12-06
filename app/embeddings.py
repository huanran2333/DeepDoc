"""OpenAI-compatible embedding API for document chunks."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import openai
from sqlalchemy.orm import Session

from app.config import get_settings
from app.agent.trace_v3_embedding import begin as trace_embedding_begin, finish as trace_embedding_finish
from app.db.models import Chunk, Document


class EmbeddingValidationError(ValueError):
    """An embedding response is incompatible with the active profile."""


class EmbeddingServiceError(RuntimeError):
    """The embedding service is unavailable or rejected the request."""


# Temporary compatibility for existing callers and fixtures.
OllamaEmbeddingError = EmbeddingServiceError


@dataclass(frozen=True)
class EmbeddingProfile:
    key: str
    model: str
    revision: str | None
    dimension: int


def resolve_embedding_profile(*, model: str | None = None, base_url: str | None = None) -> EmbeddingProfile:
    """Hash endpoint, model, optional verified revision and dimension, never the key."""
    settings = get_settings()
    resolved_model = (model or settings.embedding_model).strip()
    resolved_url = (base_url or settings.embedding_api_base_url or "").rstrip("/")
    if not resolved_model or not resolved_url:
        raise EmbeddingServiceError("Embedding model and API base URL must be configured")
    identity = json.dumps(
        ["openai-compatible", resolved_url, resolved_model, settings.embedding_model_revision,
         settings.embedding_dimension], ensure_ascii=False, separators=(",", ":"),
    )
    return EmbeddingProfile(
        hashlib.sha256(identity.encode("utf-8")).hexdigest(), resolved_model,
        settings.embedding_model_revision, settings.embedding_dimension,
    )


def validate_embedding_vector(
    vector: Sequence[float] | Sequence[int], *, expected_dimension: int | None = None,
) -> list[float]:
    if not isinstance(vector, (list, tuple)) or not vector:
        raise EmbeddingValidationError("embedding vector must be a nonempty numeric sequence")
    normalized: list[float] = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingValidationError("embedding vector must contain only numeric values")
        numeric = float(value)
        if not isfinite(numeric):
            raise EmbeddingValidationError("embedding vector contains a non-finite value")
        normalized.append(numeric)
    if expected_dimension is not None and len(normalized) != expected_dimension:
        raise EmbeddingValidationError(
            f"embedding dimension mismatch: expected {expected_dimension}, got {len(normalized)}"
        )
    return normalized


def generate_embeddings(
    texts: Sequence[str], *, model: str | None = None, base_url: str | None = None,
) -> list[list[float]]:
    """Call the official SDK for a bounded batch and validate every returned vector."""
    if not texts:
        return []
    if len(texts) > 32 or any(not isinstance(item, str) or not item.strip() for item in texts):
        raise EmbeddingValidationError("embedding batch must contain 1-32 nonblank texts")
    settings = get_settings()
    profile = resolve_embedding_profile(model=model, base_url=base_url)
    if not settings.embedding_api_key:
        raise EmbeddingServiceError("Embedding API key is not configured")
    resolved_url = (base_url or settings.embedding_api_base_url or "").rstrip("/")
    trace_call, trace_started = trace_embedding_begin(
        list(texts), profile.model, profile.dimension, resolved_url)
    try:
        unbounded = settings.app_env == "evaluation" and os.getenv("E4_UNBOUNDED_EXECUTION") == "true"
        with openai.OpenAI(api_key=settings.embedding_api_key, base_url=resolved_url,
                           timeout=None if unbounded else 30.0, max_retries=0) as client:
            response = client.embeddings.create(model=profile.model, input=list(texts), encoding_format="float")
    except (openai.APIError, openai.APITimeoutError, TimeoutError, OSError) as exc:
        trace_embedding_finish(trace_call, trace_started, error=exc)
        # Provider errors can contain secrets in URLs or response bodies.
        raise EmbeddingServiceError(f"Embedding API request failed ({type(exc).__name__})") from None
    try:
        items = response.data
        if len(items) != len(texts):
            raise EmbeddingValidationError("Embedding API returned an unexpected number of vectors")
        ordered: list[list[float] | None] = [None] * len(texts)
        for item in items:
            index = item.index
            if not isinstance(index, int) or not 0 <= index < len(texts) or ordered[index] is not None:
                raise EmbeddingValidationError("Embedding API returned invalid vector indices")
            ordered[index] = validate_embedding_vector(item.embedding, expected_dimension=profile.dimension)
        if any(vector is None for vector in ordered):
            raise EmbeddingValidationError("Embedding API omitted a vector")
        validated = [vector for vector in ordered if vector is not None]
        trace_embedding_finish(trace_call, trace_started, vectors=validated, response=response)
        return validated
    except (AttributeError, TypeError) as exc:
        trace_embedding_finish(trace_call, trace_started, response=response, error=exc)
        raise EmbeddingValidationError("Embedding API returned an invalid response") from exc
    except EmbeddingValidationError as exc:
        trace_embedding_finish(trace_call, trace_started, response=response, error=exc)
        raise


def generate_embedding(text: str, *, model: str | None = None, base_url: str | None = None) -> list[float]:
    return generate_embeddings([text], model=model, base_url=base_url)[0]


def embed_document_chunks(
    session: Session, document: Document, *, model: str | None = None, base_url: str | None = None,
) -> list[Chunk]:
    if document.id is None:
        raise ValueError("document must be persisted before embedding")
    chunks = (session.query(Chunk)
              .filter_by(document_id=document.id, content_version=document.content_version)
              .order_by(Chunk.chunk_order.asc()).all())
    if not chunks:
        return []
    profile = resolve_embedding_profile(model=model, base_url=base_url)
    eligible = [chunk for chunk in chunks if chunk.chunk_text]
    vectors: list[list[float]] = []
    for start in range(0, len(eligible), 32):
        vectors.extend(generate_embeddings(
            [chunk.chunk_text for chunk in eligible[start:start + 32]], model=model, base_url=base_url,
        ))
    if resolve_embedding_profile(model=model, base_url=base_url).key != profile.key:
        raise EmbeddingValidationError("Embedding profile changed during document indexing")
    for chunk, vector in zip(eligible, vectors, strict=True):
        chunk.embedding = vector
        chunk.embedding_profile = profile.key
        chunk.embedding_dimension = profile.dimension
    return chunks


__all__ = ["EmbeddingProfile", "EmbeddingServiceError", "EmbeddingValidationError",
           "OllamaEmbeddingError", "embed_document_chunks", "generate_embedding",
           "generate_embeddings", "resolve_embedding_profile", "validate_embedding_vector"]
