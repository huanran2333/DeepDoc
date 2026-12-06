"""Historical citation access after a same-owner knowledge-base move.

This is deliberately separate from DocumentRuntime.verify_evidence: a new Run
must still use its current KB and selected-document scope.
"""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import AgentEvidence, Document, DocumentContentVersion, KnowledgeBase
from app.extraction import locator_for_range


def historical_source(db: Session, row: AgentEvidence, user_id: int) -> dict:
    if row.user_id != user_id:
        return {"status": "unverifiable"}
    if row.start_char < 0 or row.end_char <= row.start_char:
        return {"status": "unverifiable"}
    # A single statement supplies a consistent snapshot of ownership, current
    # version, exact quote and source units, including a concurrent move.
    source = db.execute(select(
        Document.knowledge_base_id, Document.status, Document.content_version,
        KnowledgeBase.name.label("knowledge_base_name"),
        DocumentContentVersion.source_units,
        func.char_length(DocumentContentVersion.extracted_text).label("total_chars"),
        func.substring(DocumentContentVersion.extracted_text, row.start_char + 1,
                       row.end_char - row.start_char).label("actual_quote"),
    ).outerjoin(KnowledgeBase,
                (KnowledgeBase.id == Document.knowledge_base_id) &
                (KnowledgeBase.user_id == Document.user_id))
     .outerjoin(DocumentContentVersion,
                (DocumentContentVersion.document_id == Document.id) &
                (DocumentContentVersion.version == Document.content_version))
     .where(Document.id == row.document_id, Document.user_id == user_id)).first()
    if source is None:
        return {"status": "source_deleted"}
    if (not row.quote or source.knowledge_base_name is None or source.status != "ready" or
            source.total_chars is None or row.end_char > source.total_chars or
            source.content_version != row.content_version or source.actual_quote != row.quote):
        return {"status": "unverifiable"}
    return {"status": "available", "current_knowledge_base_id": source.knowledge_base_id,
            "current_knowledge_base_name": source.knowledge_base_name,
            "moved": source.knowledge_base_id != row.knowledge_base_id,
            "locator": locator_for_range(source.source_units, row.start_char, row.end_char)}
