"""Document metadata model for ingestion."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.chunk import Chunk
    from app.db.models.knowledge_base import KnowledgeBase


class Document(Base):
    """Minimal document metadata for uploaded user files."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("id", "user_id", name="uq_documents_id_user"),
        UniqueConstraint("user_id", "knowledge_base_id", "sha256_digest", name="uq_documents_user_kb_sha256"),
        ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"],
            ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_documents_knowledge_base_owner",
        ),
        ForeignKeyConstraint(
            ["category_id", "user_id"], ["document_categories.id", "document_categories.user_id"],
            name="fk_documents_category_owner", deferrable=True, initially="DEFERRED",
        ),
        CheckConstraint(
            "status IN ('uploaded', 'processing', 'ready', 'failed')",
            name="document_status_check",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    knowledge_base_id: Mapped[int] = mapped_column(nullable=False, index=True)
    content_version: Mapped[int] = mapped_column(nullable=False, default=1)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(255))
    category_id: Mapped[int | None] = mapped_column(nullable=True, index=True)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(nullable=False)
    sha256_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="uploaded")
    extracted_text: Mapped[str | None] = mapped_column(Text(), nullable=True)
    extraction_error: Mapped[str | None] = mapped_column(Text(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    chunks: Mapped[list["Chunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    knowledge_base: Mapped["KnowledgeBase"] = relationship(back_populates="documents")
