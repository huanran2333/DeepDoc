"""Deterministic chunking for normalized extracted document text."""

from __future__ import annotations

from bisect import bisect_right

from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.extraction import SourceUnit

DEFAULT_CHUNK_SIZE_CHARS = 1000
DEFAULT_CHUNK_OVERLAP_CHARS = 200
DEFAULT_CHUNKING_VERSION = "ddrag-chunking-v1"


def validate_chunking_config(chunk_size: int, overlap: int) -> None:
    """Validate chunking configuration values.

    A valid configuration must define a positive chunk size and an overlap
    smaller than the chunk size so the chunking step always advances.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Split text into a deterministic sequence of overlapping chunks.

    The chunk size is measured in characters, and overlap is applied between
    sequential windows. A chunk may be returned as a single value when the text is
    shorter than or equal to the configured size.
    """
    return [text[start:end] for start, end in chunk_spans(text, chunk_size=chunk_size, overlap=overlap)]


def chunk_spans(text: str, *, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Use original text offsets so every new chunk can be traced to the full body."""
    validate_chunking_config(chunk_size, overlap)
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start += step

    return spans


def page_range(units: tuple[SourceUnit, ...] | None, start: int, end: int) -> tuple[int | None, int | None]:
    pages = [unit.page_number for unit in units or ()
             if unit.page_number is not None and start < unit.end_char and end > unit.start_char]
    return (min(pages), max(pages)) if pages else (None, None)


def page_ranges_for_spans(
    units: tuple[SourceUnit, ...], spans: list[tuple[int, int]],
) -> list[tuple[int | None, int | None]]:
    """Locate real PDF pages without rescanning every unit for every chunk."""
    pages = [unit for unit in units if unit.page_number is not None]
    if not pages:
        return [(None, None)] * len(spans)
    ends = [unit.end_char for unit in pages]
    ranges = []
    for start, end in spans:
        index = bisect_right(ends, start)
        matched = []
        while index < len(pages) and pages[index].start_char < end:
            if pages[index].end_char > start:
                matched.append(pages[index].page_number)
            index += 1
        ranges.append((min(matched), max(matched)) if matched else (None, None))
    return ranges


def persist_document_chunks(
    session: Session,
    document: Document,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    chunking_version: str = DEFAULT_CHUNKING_VERSION,
    source_units: tuple[SourceUnit, ...] | None = None,
) -> list[Chunk]:
    """Persist deterministic chunks for one eligible document.

    A document is eligible when it is `ready` and has extracted text. Existing
    chunks for the document are replaced so the function can be called safely
    for reprocessing with the same or different configuration.
    """

    validate_chunking_config(chunk_size, overlap)
    if not chunking_version.strip():
        raise ValueError("chunking_version must not be blank")

    if document.id is None:
        raise ValueError("document must be persisted before chunking")
    if document.status != "ready":
        return []
    if document.extracted_text is None:
        return []

    session.query(Chunk).filter_by(document_id=document.id, content_version=document.content_version).delete(synchronize_session=False)

    spans = chunk_spans(document.extracted_text, chunk_size=chunk_size, overlap=overlap)
    records = [
        Chunk(
            document_id=document.id,
            content_version=document.content_version,
            chunk_order=index,
            chunk_text=document.extracted_text[start:end],
            start_char=start,
            end_char=end,
            start_page=page_range(source_units, start, end)[0],
            end_page=page_range(source_units, start, end)[1],
            chunk_size_chars=chunk_size,
            chunk_overlap_chars=overlap,
            chunking_version=chunking_version,
        )
        for index, (start, end) in enumerate(spans)
    ]

    session.add_all(records)
    # Postings and chunks share the publishing transaction; the FK cascade
    # removes old postings when the replaced chunks above are deleted.
    from app.lexical_index import index_chunks
    index_chunks(session, records)
    return records
