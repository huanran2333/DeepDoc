"""Durable, user-owned Agent turns and their ordered event log."""

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, ForeignKeyConstraint, Index, Integer, String, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


RUN_STATUSES = (
    "pending", "running", "completed", "partial_completed", "failed", "cancelled", "interrupted",
)
ACTIVE_RUN_STATUSES = ("pending", "running")
TERMINAL_RUN_STATUSES = frozenset(RUN_STATUSES) - frozenset(ACTIVE_RUN_STATUSES)


class AgentRun(Base):
    __tablename__ = "agent_runs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"],
            ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_agent_runs_knowledge_base_owner", ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["user_message_id", "session_id"],
            ["chat_messages.id", "chat_messages.session_id"],
            name="fk_agent_runs_user_message_session", ondelete="CASCADE",
        ),
        UniqueConstraint("session_id", "idempotency_key", name="uq_agent_runs_session_idempotency"),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'partial_completed', 'failed', 'cancelled', 'interrupted')",
            name="agent_run_status_check",
        ),
        CheckConstraint("last_event_seq >= 0", name="agent_run_event_seq_check"),
        CheckConstraint("result_kind IN ('answer', 'summary', 'extraction', 'comparison', 'analysis')",
                        name="agent_run_result_kind_check"),
        Index("ux_agent_runs_active_session", "session_id", unique=True,
              postgresql_where=text("status IN ('pending', 'running')")),
        Index("ix_agent_runs_user_created", "user_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    session_id: Mapped[int] = mapped_column(ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=False)
    knowledge_base_id: Mapped[int] = mapped_column(Integer, nullable=False)
    user_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    assistant_message_id: Mapped[int | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="SET NULL"), nullable=True,
    )
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending")
    last_event_seq: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(80))
    error_message: Mapped[str | None] = mapped_column(String(512))
    source_evidence_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    citation_refs: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict)
    selected_document_ids: Mapped[list[int] | None] = mapped_column(JSONB)
    selected_skill: Mapped[str | None] = mapped_column(String(64))
    selected_document_versions: Mapped[dict[str, int] | None] = mapped_column(JSONB)
    result_kind: Mapped[str] = mapped_column(String(24), nullable=False, default="answer", server_default="answer")
    result_data: Mapped[dict | None] = mapped_column(JSONB)
    task_spec: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False,
    )

    events: Mapped[list["AgentRunEvent"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="AgentRunEvent.seq",
    )


class AgentRunEvent(Base):
    __tablename__ = "agent_run_events"
    __table_args__ = (CheckConstraint("seq > 0", name="agent_run_event_seq_check"),)

    run_id: Mapped[str] = mapped_column(
        ForeignKey("agent_runs.id", ondelete="CASCADE"), primary_key=True,
    )
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    run: Mapped[AgentRun] = relationship(back_populates="events")
