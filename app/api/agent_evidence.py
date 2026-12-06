"""Authenticated lookup of exact Agent evidence and current source validity."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.agent.historical_evidence import historical_source
from app.auth.dependencies import get_current_user
from app.db.models import AgentEvidence, User
from app.db.session import get_db

router = APIRouter(prefix="/agent/evidence", tags=["agent-evidence"])


@router.get("/{evidence_id}")
def get_agent_evidence(
    evidence_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> dict:
    row = session.query(AgentEvidence).filter_by(id=evidence_id, user_id=current_user.id).one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Evidence not found")
    current = historical_source(session, row, current_user.id)
    if current["status"] == "available":
        return {"evidence_id": row.id, "status": "available", "document_id": row.document_id,
                "content_version": row.content_version,
                "title": row.title, "quote": row.quote, "start_char": row.start_char,
                "end_char": row.end_char, "start_page": row.start_page,
                "end_page": row.end_page, "locator": current["locator"],
                "moved": current["moved"], "current_knowledge_base_id": current["current_knowledge_base_id"],
                "current_knowledge_base_name": current["current_knowledge_base_name"]}
    return {"evidence_id": row.id, "status": current["status"],
            "content_version": row.content_version,
            "document_id": row.document_id, "title": row.title,
            "quote": None, "start_page": None, "end_page": None, "locator": None}
