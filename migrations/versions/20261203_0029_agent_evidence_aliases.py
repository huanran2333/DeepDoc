"""Add stable, session-scoped Evidence citation numbers.

Revision ID: 20261203_0029
Revises: 20261125_0028
"""
from alembic import op
import sqlalchemy as sa

revision = "20261203_0029"
down_revision = "20261125_0028"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_evidence_aliases",
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("citation_no", sa.Integer(), primary_key=True),
        sa.Column("evidence_id", sa.String(36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("citation_no > 0", name="ck_agent_evidence_alias_positive"),
        sa.UniqueConstraint("session_id", "evidence_id", name="uq_agent_evidence_alias_session_evidence"),
    )


def downgrade() -> None:
    op.drop_table("agent_evidence_aliases")
