"""Transactional, session-scoped Evidence citation aliases."""
from __future__ import annotations

import re

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import AgentEvidence, AgentEvidenceAlias, AgentRun, ChatMessage, ChatSession

OLD_REF = re.compile(r"\[[0-9a-f]{16}:[1-9][0-9]*\]", re.IGNORECASE)


def _lock(db: Session, session_id: int, user_id: int) -> None:
    owner = (db.query(ChatSession).filter_by(id=session_id, user_id=user_id)
             .with_for_update().one_or_none())
    if owner is None:
        raise ValueError("Unknown or unowned chat session")


def register(db: Session, *, session_id: int, user_id: int, evidence_id: str) -> int:
    """Caller commits the alias and Evidence together before tool delivery."""
    _lock(db, session_id, user_id)
    existing = db.query(AgentEvidenceAlias).filter_by(
        session_id=session_id, evidence_id=evidence_id).one_or_none()
    if existing is not None:
        return existing.citation_no
    next_no = (db.query(func.max(AgentEvidenceAlias.citation_no))
               .filter_by(session_id=session_id).scalar() or 0) + 1
    db.add(AgentEvidenceAlias(session_id=session_id, citation_no=next_no,
                              evidence_id=evidence_id))
    db.flush()
    return next_no


def load_and_backfill(db: Session, *, session_id: int, user_id: int) -> tuple[dict[str, str], dict[str, str]]:
    """Backfill only old final citations proven by trusted Run and message rows."""
    _lock(db, session_id, user_id)
    legacy: dict[str, str] = {}
    runs = (db.query(AgentRun).filter(
        AgentRun.session_id == session_id, AgentRun.user_id == user_id,
        AgentRun.status.in_(("completed", "partial_completed")))
        .order_by(AgentRun.user_message_id, AgentRun.id).all())
    for run in runs:
        if run.assistant_message_id is None:
            continue
        message = db.get(ChatMessage, run.assistant_message_id)
        if message is None or message.session_id != session_id or message.role != "assistant":
            continue
        for marker, evidence_id in (run.citation_refs or {}).items():
            if not OLD_REF.fullmatch(marker) or marker not in message.content:
                continue
            if evidence_id not in (run.source_evidence_ids or []):
                continue
            row = db.query(AgentEvidence.id).filter_by(id=evidence_id, user_id=user_id).one_or_none()
            if row is None:
                continue
            number = register(db, session_id=session_id, user_id=user_id,
                              evidence_id=evidence_id)
            legacy[marker] = f"[{number}]"
    aliases = db.query(AgentEvidenceAlias).filter_by(session_id=session_id).all()
    return ({f"[{row.citation_no}]": row.evidence_id for row in aliases}, legacy)
