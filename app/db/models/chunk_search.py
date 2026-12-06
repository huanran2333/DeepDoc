"""PostgreSQL inverted index for exact BM25 ranking of document Chunks."""

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ChunkSearchIndex(Base):
    __tablename__ = "chunk_search_index"
    __table_args__ = (CheckConstraint("token_count >= 0", name="ck_chunk_search_token_count"),)

    chunk_id: Mapped[int] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    tokenizer_version: Mapped[str] = mapped_column(String(64), nullable=False)


class ChunkSearchTerm(Base):
    __tablename__ = "chunk_search_terms"
    __table_args__ = (
        CheckConstraint("frequency > 0", name="ck_chunk_search_frequency"),
        Index("ix_chunk_search_terms_token", "token"),
    )

    chunk_id: Mapped[int] = mapped_column(ForeignKey("chunks.id", ondelete="CASCADE"), primary_key=True)
    token: Mapped[str] = mapped_column(String(128), primary_key=True)
    frequency: Mapped[int] = mapped_column(Integer, nullable=False)
