"""Stable citation numbers for one chat session.

The evidence UUID is intentionally retained without a foreign key: deletion of
an Evidence row must not free or reassign its historical citation number.
"""
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class AgentEvidenceAlias(Base):
    __tablename__ = "agent_evidence_aliases"
    __table_args__ = (
        CheckConstraint("citation_no > 0", name="ck_agent_evidence_alias_positive"),
        UniqueConstraint("session_id", "evidence_id", name="uq_agent_evidence_alias_session_evidence"),
    )

    session_id: Mapped[int] = mapped_column(
        ForeignKey("chat_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    citation_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    evidence_id: Mapped[str] = mapped_column(String(36), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
