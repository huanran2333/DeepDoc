"""Persist Agent runs and per-run ordered events without changing old records.

Revision ID: 20261120_0017
Revises: 20261119_0016
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "20261120_0017"
down_revision = "20261119_0016"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", sa.Integer(), sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("user_message_id", sa.Integer(), nullable=False),
        sa.Column("assistant_message_id", sa.Integer(), sa.ForeignKey("chat_messages.id", ondelete="SET NULL")),
        sa.Column("idempotency_key", sa.String(128), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("last_event_seq", sa.Integer(), nullable=False),
        sa.Column("cancel_requested_at", sa.DateTime(timezone=True)),
        sa.Column("error_code", sa.String(80)),
        sa.Column("error_message", sa.String(512)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"], ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_agent_runs_knowledge_base_owner", ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["user_message_id", "session_id"], ["chat_messages.id", "chat_messages.session_id"],
            name="fk_agent_runs_user_message_session", ondelete="CASCADE",
        ),
        sa.UniqueConstraint("session_id", "idempotency_key", name="uq_agent_runs_session_idempotency"),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'partial_completed', 'failed', 'cancelled', 'interrupted')",
            name="agent_run_status_check",
        ),
        sa.CheckConstraint("last_event_seq >= 0", name="agent_run_event_seq_check"),
    )
    op.create_index("ux_agent_runs_active_session", "agent_runs", ["session_id"], unique=True,
                    postgresql_where=sa.text("status IN ('pending', 'running')"))
    op.create_index("ix_agent_runs_user_created", "agent_runs", ["user_id", "created_at"])
    op.create_table(
        "agent_run_events",
        sa.Column("run_id", sa.String(36), sa.ForeignKey("agent_runs.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("seq", sa.Integer(), primary_key=True),
        sa.Column("event_type", sa.String(40), nullable=False),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("seq > 0", name="agent_run_event_seq_check"),
    )


def downgrade() -> None:
    op.drop_table("agent_run_events")
    op.drop_index("ix_agent_runs_user_created", table_name="agent_runs")
    op.drop_index("ux_agent_runs_active_session", table_name="agent_runs")
    op.drop_table("agent_runs")
