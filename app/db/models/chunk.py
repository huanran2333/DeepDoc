"""Chunk records for document retrieval."""

from datetime import datetime
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.document import Document


class Chunk(Base):
    """Persisted chunk metadata for a document's normalized text."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "content_version", "chunk_order", name="uq_chunks_document_version_order"),
        CheckConstraint("chunk_size_chars > 0", name="chunk_size_positive"),
        CheckConstraint("chunk_overlap_chars >= 0", name="chunk_overlap_non_negative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_order: Mapped[int] = mapped_column(nullable=False)
    content_version: Mapped[int] = mapped_column(nullable=False, default=1)
    start_char: Mapped[int | None] = mapped_column(nullable=True)
    end_char: Mapped[int | None] = mapped_column(nullable=True)
    start_page: Mapped[int | None] = mapped_column(nullable=True)
    end_page: Mapped[int | None] = mapped_column(nullable=True)
    chunk_text: Mapped[str] = mapped_column(Text(), nullable=False)
    chunk_size_chars: Mapped[int] = mapped_column(nullable=False)
    chunk_overlap_chars: Mapped[int] = mapped_column(nullable=False)
    chunking_version: Mapped[str] = mapped_column(String(64), nullable=False, default="ddrag-chunking-v1")
    embedding: Mapped[list[float] | None] = mapped_column(Vector(), nullable=True)
    embedding_profile: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    embedding_dimension: Mapped[int | None] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")
