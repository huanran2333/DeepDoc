"""User-owned document categories and tags."""

from sqlalchemy import ForeignKey, ForeignKeyConstraint, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DocumentCategory(Base):
    __tablename__ = "document_categories"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_document_category_user_name"),
        UniqueConstraint("id", "user_id", name="uq_document_category_id_user"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)


class DocumentTag(Base):
    __tablename__ = "document_tags"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_document_tag_user_name"),
        UniqueConstraint("id", "user_id", name="uq_document_tag_id_user"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)


class DocumentTagLink(Base):
    __tablename__ = "document_tag_links"
    __table_args__ = (
        ForeignKeyConstraint(["document_id", "user_id"], ["documents.id", "documents.user_id"],
                             ondelete="CASCADE", name="fk_document_tag_link_document_owner"),
        ForeignKeyConstraint(["tag_id", "user_id"], ["document_tags.id", "document_tags.user_id"],
                             ondelete="CASCADE", name="fk_document_tag_link_tag_owner"),
    )

    document_id: Mapped[int] = mapped_column(primary_key=True)
    tag_id: Mapped[int] = mapped_column(primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(nullable=False)
