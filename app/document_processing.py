"""Stage a complete extracted/indexed version before an atomic commit."""

from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.chunking import chunk_spans, page_ranges_for_spans, persist_document_chunks
from app.db.models import Chunk, Document, DocumentContentVersion
from app.embeddings import EmbeddingValidationError, embed_document_chunks, generate_embeddings, resolve_embedding_profile
from app.agent.trace_v3_embedding import embedding_scope
from app.extraction import ExtractionError, extract_document


@dataclass(frozen=True)
class PreparedChunk:
    text: str
    start_char: int
    end_char: int
    start_page: int | None
    end_page: int | None
    embedding: list[float]


@dataclass(frozen=True)
class PreparedDocumentVersion:
    text: str
    source_units: list[dict]
    parser_version: str
    profile_key: str
    dimension: int
    chunks: tuple[PreparedChunk, ...]


def prepare_document_version(
    content_type: str, data: bytes, *, chunk_size: int, overlap: int,
    embed_batch: Callable | None = None, on_phase: Callable[[str], None] | None = None,
) -> PreparedDocumentVersion:
    """Do all parsing and external model I/O without a DB session or row lock."""
    embed_batch = embed_batch or generate_embeddings
    extracted = extract_document(content_type, data)
    if not extracted.text.strip():
        raise ExtractionError("Document contains no extractable text")
    if on_phase is not None:
        on_phase("chunking")
    spans = chunk_spans(extracted.text, chunk_size=chunk_size, overlap=overlap)
    if not spans:
        raise EmbeddingValidationError("Indexing produced no chunks")
    profile = resolve_embedding_profile()
    texts = [extracted.text[start:end] for start, end in spans]
    if on_phase is not None:
        on_phase("embedding")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 32):
        with embedding_scope(chunk_orders=list(range(start, min(start + 32, len(texts)))),
                             chunk_ranges=[list(span) for span in spans[start:start + 32]]):
            vectors.extend(embed_batch(texts[start:start + 32]))
    if len(vectors) != len(spans) or resolve_embedding_profile().key != profile.key:
        raise EmbeddingValidationError("Embedding profile changed or returned incomplete chunks")
    chunks = []
    page_ranges = page_ranges_for_spans(extracted.units, spans)
    for (start, end), vector, (start_page, end_page) in zip(spans, vectors, page_ranges, strict=True):
        if len(vector) != profile.dimension:
            raise EmbeddingValidationError("Indexed embedding dimension does not match the active profile")
        chunks.append(PreparedChunk(texts[len(chunks)], start, end, start_page, end_page, vector))
    return PreparedDocumentVersion(
        extracted.text, [unit.to_dict() for unit in extracted.units], extracted.parser_version,
        profile.key, profile.dimension, tuple(chunks),
    )


def publish_prepared_document_version(
    session: Session, document: Document, prepared: PreparedDocumentVersion, *,
    chunk_size: int, overlap: int, chunking_version: str,
) -> int:
    """Publish a prepared version inside the caller's fenced, short transaction."""
    if resolve_embedding_profile().key != prepared.profile_key:
        raise EmbeddingValidationError("Embedding profile changed before publication")
    latest = session.query(func.max(DocumentContentVersion.version)).filter_by(document_id=document.id).scalar() or 0
    next_version = latest + 1
    session.add(DocumentContentVersion(
        document_id=document.id, version=next_version, extracted_text=prepared.text,
        source_units=prepared.source_units, parser_version=prepared.parser_version,
    ))
    records = [
        Chunk(document_id=document.id, content_version=next_version, chunk_order=index,
              chunk_text=item.text, start_char=item.start_char, end_char=item.end_char,
              start_page=item.start_page, end_page=item.end_page,
              chunk_size_chars=chunk_size, chunk_overlap_chars=overlap,
              chunking_version=chunking_version, embedding=item.embedding,
              embedding_profile=prepared.profile_key, embedding_dimension=prepared.dimension)
        for index, item in enumerate(prepared.chunks)
    ]
    session.add_all(records)
    from app.lexical_index import index_chunks
    index_chunks(session, records)
    document.content_version = next_version
    document.extracted_text = prepared.text
    document.extraction_error = None
    document.status = "ready"
    return next_version


def stage_document_version(
    session: Session,
    document: Document,
    data: bytes,
    *,
    chunk_size: int,
    overlap: int,
    chunking_version: str,
    chunk_writer: Callable = persist_document_chunks,
    embedder: Callable = embed_document_chunks,
) -> list[Chunk]:
    """Add a new body and indexed chunks; caller commits or rolls back as one unit.

    Reprocessing a ready document keeps its previous committed version untouched
    until the new body and every embedding are ready to commit.
    """

    extracted = extract_document(document.content_type, data)
    if not extracted.text.strip():
        raise ExtractionError("Document contains no extractable text")
    latest = session.query(func.max(DocumentContentVersion.version)).filter_by(document_id=document.id).scalar() or 0
    next_version = max(latest, document.content_version if document.status == "ready" else 0) + 1
    document.content_version = next_version
    document.extracted_text = extracted.text
    document.extraction_error = None
    document.status = "ready"
    session.add(DocumentContentVersion(
        document_id=document.id,
        version=next_version,
        extracted_text=extracted.text,
        source_units=[unit.to_dict() for unit in extracted.units],
        parser_version=extracted.parser_version,
    ))
    records = chunk_writer(
        session, document, chunk_size=chunk_size, overlap=overlap,
        chunking_version=chunking_version, source_units=extracted.units,
    )
    if not records:
        raise EmbeddingValidationError("Indexing produced no chunks")
    embedder(session, document)
    if any(record.embedding is None for record in records):
        raise EmbeddingValidationError("Indexing left chunks without embeddings")
    profile = resolve_embedding_profile()
    for record in records:
        if record.embedding_profile is not None and record.embedding_profile != profile.key:
            raise EmbeddingValidationError("Embedding profile changed during document indexing")
        if len(record.embedding) != profile.dimension:
            raise EmbeddingValidationError("Indexed embedding dimension does not match the active profile")
        record.embedding_profile = profile.key
        record.embedding_dimension = profile.dimension
    return records
