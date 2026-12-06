"""Owner-scoped vector retrieval for persisted document chunks."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
from math import log
from time import perf_counter

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from app.api.knowledge_bases import default_knowledge_base, owned_knowledge_base
from app.config import get_settings
from app.db.models import (Chunk, ChunkSearchIndex, ChunkSearchTerm, Document,
                           DocumentContentVersion, KnowledgeBase, User)
from app.db.models.document_metadata import DocumentTagLink
from app.embeddings import EmbeddingValidationError, generate_embedding, resolve_embedding_profile
from app.lexical_index import TOKENIZER_VERSION, tokenize_v1

DEFAULT_RETRIEVAL_TOP_K = 5
MAX_RETRIEVAL_TOP_K = 50


class RetrievalValidationError(ValueError):
    """Raised when retrieval input is invalid."""


class SearchVectorChanged(RetrievalValidationError):
    """A paginated query no longer has the same query embedding."""


@dataclass(frozen=True)
class SearchChunkHit:
    document_id: int
    knowledge_base_id: int
    knowledge_base_name: str
    title: str
    content_type: str
    content_version: int
    chunk_text: str
    start_char: int
    end_char: int
    distance: float


@dataclass(frozen=True)
class RetrievalResult:
    """A fused chunk; distance is 1.0 when it has no vector candidate."""

    document_id: int
    chunk_id: int
    chunk_order: int
    chunk_text: str
    distance: float
    rrf_score: float = 0.0
    bm25_score: float = 0.0


@dataclass(frozen=True)
class RetrievalDiagnostics:
    """Development diagnostics for one retrieval operation."""

    top_k_requested: int
    candidates_considered: int
    results_returned: int
    embedding_model: str
    embedding_dimension: int
    duration_ms: float


@dataclass(frozen=True)
class RetrievalResponse:
    """Results and diagnostics returned by the retrieval service."""

    results: list[RetrievalResult]
    diagnostics: RetrievalDiagnostics


def validate_top_k(top_k: int) -> int:
    """Validate a bounded positive retrieval count."""

    if top_k < 1:
        raise RetrievalValidationError("top_k must be greater than zero")
    if top_k > MAX_RETRIEVAL_TOP_K:
        raise RetrievalValidationError(f"top_k must be at most {MAX_RETRIEVAL_TOP_K}")
    return top_k


def retrieve_chunks(
    session: Session,
    current_user: User,
    query: str,
    *,
    top_k: int | None = None,
    knowledge_base_id: int | None = None,
    allowed_document_versions: dict[int, int] | None = None,
    document_ids: tuple[int, ...] | None = None,
) -> RetrievalResponse:
    """Fuse exact BM25 postings and pgvector under the same document scope."""

    normalized_query = query.strip()
    if not normalized_query:
        raise RetrievalValidationError("query must not be blank")

    settings = get_settings()
    requested_top_k = validate_top_k(top_k if top_k is not None else settings.retrieval_default_top_k)
    started = perf_counter()
    knowledge_base = (owned_knowledge_base(session, current_user.id, knowledge_base_id)
                      if knowledge_base_id is not None else default_knowledge_base(session, current_user.id))

    scoped_query = (
        session.query(Chunk)
        .join(Document, Chunk.document_id == Document.id)
        .filter(Document.user_id == current_user.id,
                Document.knowledge_base_id == knowledge_base.id, Document.status == "ready",
                Chunk.content_version == Document.content_version)
    )
    if document_ids is not None:
        scoped_query = scoped_query.filter(Document.id.in_(document_ids)) if document_ids else scoped_query.filter(False)
    if allowed_document_versions is not None:
        if not allowed_document_versions:
            scoped_query = scoped_query.filter(False)
        else:
            scoped_query = scoped_query.filter(or_(*(
                and_(Document.id == document_id, Document.content_version == version)
                for document_id, version in sorted(allowed_document_versions.items())
            )))
    if scoped_query.first() is None:
        return RetrievalResponse([], RetrievalDiagnostics(
            requested_top_k, 0, 0, settings.embedding_model, settings.embedding_dimension,
            round((perf_counter() - started) * 1000, 2),
        ))
    profile = resolve_embedding_profile()
    candidates_query = scoped_query.filter(Chunk.embedding.is_not(None),
                                           Chunk.embedding_profile == profile.key,
                                           Chunk.embedding_dimension == profile.dimension)
    candidates_considered = candidates_query.count()
    pool_size = min(MAX_RETRIEVAL_TOP_K, max(requested_top_k * 3, 10))
    vector_rows = []
    if candidates_considered:
        query_vector = generate_embedding(normalized_query)
        if resolve_embedding_profile().key != profile.key:
            raise EmbeddingValidationError("Embedding model changed during retrieval")
        distance_expression = Chunk.embedding.cosine_distance(query_vector)
        vector_rows = (candidates_query.add_columns(distance_expression.label("distance"))
                       .order_by(distance_expression.asc(), Chunk.id.asc())
                       .limit(pool_size).all())

    # The postings are term frequencies, not PostgreSQL ts_rank. IDF and
    # length normalization are computed over the same authorized population.
    indexed = (scoped_query.join(ChunkSearchIndex, ChunkSearchIndex.chunk_id == Chunk.id)
               .filter(ChunkSearchIndex.tokenizer_version == TOKENIZER_VERSION))
    document_count = indexed.count()
    average_length = float(indexed.with_entities(func.avg(ChunkSearchIndex.token_count)).scalar() or 0)
    terms = Counter(tokenize_v1(normalized_query))
    lexical_scores: dict[int, float] = {}
    lexical_chunks: dict[int, Chunk] = {}
    if document_count and average_length and terms:
        rows = (indexed.join(ChunkSearchTerm, ChunkSearchTerm.chunk_id == Chunk.id)
                .filter(ChunkSearchTerm.token.in_(list(terms)[:32]))
                .with_entities(Chunk, ChunkSearchTerm.token, ChunkSearchTerm.frequency,
                               ChunkSearchIndex.token_count).all())
        frequencies = Counter(token for _, token, _, _ in rows)
        for chunk, token, frequency, length in rows:
            lexical_chunks[chunk.id] = chunk
            idf = log(1 + (document_count - frequencies[token] + .5) /
                      (frequencies[token] + .5))
            normalization = frequency + 1.2 * (.25 + .75 * length / average_length)
            lexical_scores[chunk.id] = lexical_scores.get(chunk.id, 0.0) + (
                idf * frequency * 2.2 / normalization * terms[token])
    lexical_rank = sorted(lexical_scores, key=lambda key: (-lexical_scores[key], key))[:pool_size]

    fused: dict[int, float] = {}
    distances: dict[int, float] = {}
    chunks: dict[int, Chunk] = dict(lexical_chunks)
    for rank, (chunk, distance) in enumerate(vector_rows, 1):
        chunks[chunk.id] = chunk
        distances[chunk.id] = float(distance)
        fused[chunk.id] = fused.get(chunk.id, 0.0) + 1 / (60 + rank)
    for rank, chunk_id in enumerate(lexical_rank, 1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (60 + rank)
    winners = sorted(fused, key=lambda key: (-fused[key], key))[:requested_top_k]
    results = [
        RetrievalResult(
            document_id=chunk.document_id,
            chunk_id=chunk.id,
            chunk_order=chunk.chunk_order,
            chunk_text=chunk.chunk_text,
            distance=distances.get(chunk.id, 1.0),
            rrf_score=fused[chunk.id], bm25_score=lexical_scores.get(chunk.id, 0.0),
        )
        for chunk in (chunks[chunk_id] for chunk_id in winners)
    ]
    duration_ms = round((perf_counter() - started) * 1000, 2)
    diagnostics = RetrievalDiagnostics(
        top_k_requested=requested_top_k,
        candidates_considered=max(candidates_considered, document_count),
        results_returned=len(results),
        embedding_model=profile.model,
        embedding_dimension=profile.dimension,
        duration_ms=duration_ms,
    )
    return RetrievalResponse(results=results, diagnostics=diagnostics)


def retrieve_chunks_page(session: Session, current_user: User, query: str, *,
                         knowledge_base_id: int | None, offset: int, limit: int,
                         expected_vector_hash: str | None = None,
                         category_id: int | None = None,
                         tag_ids: tuple[int, ...] = ()) -> tuple[list[SearchChunkHit], str | None]:
    """Page the same authorized, active-version vector population as retrieve_chunks.

    Distance is cosine distance (smaller is closer). An extra row lets the
    caller determine has_more without claiming a total hit count.
    """
    if knowledge_base_id is not None:
        owned_knowledge_base(session, current_user.id, knowledge_base_id)
    profile = resolve_embedding_profile()
    candidates = (session.query(Chunk.id)
                  .join(Document, Chunk.document_id == Document.id)
                  .join(KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id)
                  .join(DocumentContentVersion,
                        (DocumentContentVersion.document_id == Document.id) &
                        (DocumentContentVersion.version == Document.content_version))
                  .filter(Document.user_id == current_user.id,
                          KnowledgeBase.user_id == current_user.id,
                          Document.status == "ready",
                          Chunk.content_version == Document.content_version,
                          Chunk.embedding.is_not(None),
                          Chunk.start_char.is_not(None), Chunk.end_char.is_not(None),
                          Chunk.embedding_profile == profile.key,
                          Chunk.embedding_dimension == profile.dimension,
                          func.substring(DocumentContentVersion.extracted_text,
                                         Chunk.start_char + 1,
                                         Chunk.end_char - Chunk.start_char) == Chunk.chunk_text))
    if knowledge_base_id is not None:
        candidates = candidates.filter(Document.knowledge_base_id == knowledge_base_id)
    if category_id is not None:
        candidates = candidates.filter(Document.category_id == category_id)
    for tag_id in tag_ids:
        candidates = candidates.filter(session.query(DocumentTagLink.document_id)
                                       .filter(DocumentTagLink.document_id == Document.id,
                                               DocumentTagLink.user_id == current_user.id,
                                               DocumentTagLink.tag_id == tag_id).exists())
    if candidates.first() is None:
        return [], None
    vector = generate_embedding(query)
    if resolve_embedding_profile().key != profile.key:
        raise EmbeddingValidationError("Embedding model changed during retrieval")
    vector_hash = hashlib.sha256(json.dumps(vector, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if expected_vector_hash is not None and vector_hash != expected_vector_hash:
        raise SearchVectorChanged("Query embedding changed; restart the search")
    distance = Chunk.embedding.cosine_distance(vector)
    rows = (candidates.add_columns(Document.id, Document.knowledge_base_id, KnowledgeBase.name,
                                   func.coalesce(Document.display_name, Document.original_filename), Document.content_type,
                                   Document.content_version, Chunk.chunk_text, Chunk.start_char,
                                   Chunk.end_char, distance.label("distance"))
            .order_by(distance.asc(), Chunk.id.asc()).offset(offset).limit(limit + 1).all())
    return ([SearchChunkHit(document_id=doc_id, knowledge_base_id=kb_id, knowledge_base_name=kb_name,
                            title=title, content_type=content_type,
                            content_version=version, chunk_text=body, start_char=start,
                            end_char=end, distance=float(score))
             for _, doc_id, kb_id, kb_name, title, content_type, version, body, start, end, score in rows], vector_hash)


__all__ = [
    "DEFAULT_RETRIEVAL_TOP_K",
    "MAX_RETRIEVAL_TOP_K",
    "RetrievalDiagnostics",
    "RetrievalResponse",
    "RetrievalResult",
    "RetrievalValidationError",
    "retrieve_chunks",
    "validate_top_k",
]
