"""Durable document processing attempts and worker heartbeat.

Revision ID: 20261123_0020
Revises: 20261120_0019
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "20261123_0020"
down_revision = "20261120_0019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_processing_attempts",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("operation", sa.String(16), nullable=False),
        sa.Column("idempotency_key", sa.String(128)),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("input_digest", sa.String(64), nullable=False),
        sa.Column("input_version", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("phase", sa.String(24), nullable=False),
        sa.Column("run_after", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False),
        sa.Column("worker_id", sa.String(128)),
        sa.Column("lease_token", UUID(as_uuid=True)),
        sa.Column("claim_generation", sa.Integer(), server_default="0", nullable=False),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("error_code", sa.String(64)),
        sa.Column("published_content_version", sa.Integer()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("status IN ('queued','running','retry_wait','succeeded','failed')", name="ck_document_attempt_status"),
        sa.CheckConstraint("attempt_count >= 0 AND max_attempts > 0 AND claim_generation >= 0", name="ck_document_attempt_counts"),
    )
    op.create_index("ix_document_attempt_active", "document_processing_attempts", ["document_id"], unique=True,
                    postgresql_where=sa.text("status IN ('queued','running','retry_wait')"))
    op.create_index("ix_document_attempt_idempotency", "document_processing_attempts",
                    ["user_id", "knowledge_base_id", "idempotency_key"], unique=True,
                    postgresql_where=sa.text("idempotency_key IS NOT NULL"))
    op.create_index("ix_document_attempt_queue", "document_processing_attempts", ["status", "run_after", "created_at"])
    op.create_table(
        "document_worker_heartbeats",
        sa.Column("worker_id", sa.String(128), primary_key=True),
        sa.Column("started_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("document_worker_heartbeats")
    op.drop_table("document_processing_attempts")
