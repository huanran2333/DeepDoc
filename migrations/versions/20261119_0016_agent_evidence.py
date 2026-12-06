"""Persist Agent evidence without depending on future Run schema.

Revision ID: 20261119_0016
Revises: 20261119_0015
"""

from alembic import op
import sqlalchemy as sa

revision = "20261119_0016"
down_revision = "20261119_0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_evidence",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("content_version", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("start_page", sa.Integer(), nullable=True),
        sa.Column("end_page", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_agent_evidence_user_id", "agent_evidence", ["user_id"])
    op.create_index("ix_agent_evidence_document_id", "agent_evidence", ["document_id"])


def downgrade() -> None:
    op.drop_index("ix_agent_evidence_document_id", table_name="agent_evidence")
    op.drop_index("ix_agent_evidence_user_id", table_name="agent_evidence")
    op.drop_table("agent_evidence")
