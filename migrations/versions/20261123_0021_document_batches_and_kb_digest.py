"""Durable upload batches and per-knowledge-base duplicate scope.

Revision ID: 20261123_0021
Revises: 20261123_0020
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "20261123_0021"
down_revision = "20261123_0020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_batches",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.String(128)),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(["knowledge_base_id", "user_id"],
                                ["knowledge_bases.id", "knowledge_bases.user_id"],
                                name="fk_document_batch_knowledge_base_owner"),
    )
    op.create_index("ix_document_batch_idempotency", "document_batches",
                    ["user_id", "knowledge_base_id", "idempotency_key"], unique=True,
                    postgresql_where=sa.text("idempotency_key IS NOT NULL"))
    op.create_table(
        "document_batch_items",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("batch_id", UUID(as_uuid=True), sa.ForeignKey("document_batches.id", ondelete="CASCADE"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_type", sa.String(128), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256_digest", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), server_default="pending", nullable=False),
        sa.Column("error_code", sa.String(64)),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("documents.id", ondelete="SET NULL")),
        sa.Column("attempt_id", UUID(as_uuid=True), sa.ForeignKey("document_processing_attempts.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("status IN ('pending','accepted','failed','deleted')", name="ck_document_batch_item_status"),
        sa.UniqueConstraint("batch_id", "position", name="uq_document_batch_item_position"),
    )
    op.create_index("ix_document_batch_items_batch_id", "document_batch_items", ["batch_id"])
    op.drop_constraint("uq_documents_user_sha256", "documents", type_="unique")
    op.create_unique_constraint("uq_documents_user_kb_sha256", "documents",
                                ["user_id", "knowledge_base_id", "sha256_digest"])


def downgrade() -> None:
    # The new scope permits same-byte documents in different KBs; removing it
    # could destroy such rows. Downgrade is intentionally refused.
    raise RuntimeError("Duplicate-scope migration cannot be downgraded without auditing cross-KB rows")
