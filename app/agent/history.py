"""History source status derived from current ownership and document versions."""

from sqlalchemy.orm import Session

from app.agent.historical_evidence import historical_source
from app.db.models import AgentEvidence


def describe_run_sources(db: Session, *, user_id: int, evidence_ids: list[str]) -> list[dict]:
    """Return metadata only; original text remains behind the evidence endpoint."""
    sources = []
    for evidence_id in dict.fromkeys(evidence_ids):
        row = db.query(AgentEvidence).filter_by(id=evidence_id, user_id=user_id).one_or_none()
        if row is None:
            sources.append({"evidence_id": evidence_id, "status": "unverifiable",
                            "document_id": None, "title": None, "start_page": None, "end_page": None})
            continue
        current = historical_source(db, row, user_id)
        status = current["status"]
        sources.append({"evidence_id": row.id, "status": status,
                        "document_id": row.document_id, "title": row.title,
                        "moved": current.get("moved", False),
                        "current_knowledge_base_id": current.get("current_knowledge_base_id"),
                        "current_knowledge_base_name": current.get("current_knowledge_base_name"),
                        "start_page": row.start_page if status == "available" else None,
                        "end_page": row.end_page if status == "available" else None})
    return sources
