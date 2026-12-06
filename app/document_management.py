"""Small, owner-checked metadata updates and KB moves for existing documents."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (AgentRun, Document, DocumentCategory, DocumentContentVersion, DocumentProcessingAttempt,
                           DocumentTag, DocumentTagLink, KnowledgeBase)
from app.db.models.agent_run import ACTIVE_RUN_STATUSES
from app.db.models.document_processing_attempt import ACTIVE as ACTIVE_JOBS


class ManagementConflict(ValueError):
    pass


def clean_name(value: str, limit: int) -> str:
    name = value.strip()
    if not name or len(name) > limit or any(ord(char) < 32 for char in name):
        raise ManagementConflict("Name must be nonempty, within the length limit, and contain no control characters")
    return name


def replace_document_metadata(db: Session, document: Document, *, display_name: str | None | object,
                              category_id: int | None | object, tag_ids: list[int] | object,
                              unset: object) -> None:
    """Apply only supplied fields; a null display name resets to the upload name."""
    if display_name is not unset:
        document.display_name = clean_name(display_name, 255) if display_name is not None else None
    if category_id is not unset:
        if category_id is not None and db.scalar(select(DocumentCategory.id).where(
            DocumentCategory.id == category_id, DocumentCategory.user_id == document.user_id)) is None:
            raise ManagementConflict("Category is unavailable")
        document.category_id = category_id
    if tag_ids is not unset:
        ids = sorted(set(tag_ids))
        if len(ids) > 20 or any(type(item) is not int or item <= 0 for item in ids):
            raise ManagementConflict("Invalid tag selection")
        if ids and len(db.scalars(select(DocumentTag.id).where(
            DocumentTag.id.in_(ids), DocumentTag.user_id == document.user_id)).all()) != len(ids):
            raise ManagementConflict("Tag is unavailable")
        db.query(DocumentTagLink).filter_by(document_id=document.id, user_id=document.user_id).delete()
        db.flush()
        db.add_all(DocumentTagLink(document_id=document.id, tag_id=tag_id, user_id=document.user_id)
                   for tag_id in ids)


def move_document(db: Session, *, user_id: int, document_id: int, source_kb_id: int,
                  target_kb_id: int, expected_version: int) -> str:
    """Move a ready document under KB then Document locks; never touch content or vectors."""
    if source_kb_id == target_kb_id:
        raise ManagementConflict("Source and target knowledge bases must differ")
    bases = db.scalars(select(KnowledgeBase).where(
        KnowledgeBase.id.in_([source_kb_id, target_kb_id]), KnowledgeBase.user_id == user_id,
    ).order_by(KnowledgeBase.id).with_for_update()).all()
    base_ids = {base.id for base in bases}
    if target_kb_id not in base_ids:
        raise ManagementConflict("Knowledge base is unavailable")
    document = db.scalar(select(Document).where(
        Document.id == document_id, Document.user_id == user_id,
    ).with_for_update())
    if document is None:
        raise ManagementConflict("Document is unavailable")
    if document.content_version != expected_version or document.status != "ready":
        raise ManagementConflict("Document version or status changed")
    if db.scalar(select(DocumentContentVersion.id).where(
        DocumentContentVersion.document_id == document_id,
        DocumentContentVersion.version == expected_version,
        DocumentContentVersion.extracted_text.is_not(None),
    )) is None:
        raise ManagementConflict("Published document body is unavailable")
    if document.knowledge_base_id == target_kb_id:
        return "already_moved"
    if source_kb_id not in base_ids:
        raise ManagementConflict("Source knowledge base is unavailable")
    if document.knowledge_base_id != source_kb_id:
        raise ManagementConflict("Document no longer belongs to the source knowledge base")
    if db.scalar(select(DocumentProcessingAttempt.id).where(
        DocumentProcessingAttempt.document_id == document_id,
        DocumentProcessingAttempt.status.in_(ACTIVE_JOBS)).limit(1)) is not None:
        raise ManagementConflict("Document processing is active")
    if db.scalar(select(AgentRun.id).where(
        AgentRun.user_id == user_id,
        AgentRun.knowledge_base_id.in_([source_kb_id, target_kb_id]),
        AgentRun.status.in_(ACTIVE_RUN_STATUSES),
    ).limit(1)) is not None:
        raise ManagementConflict("An Agent Run is active in the source or target knowledge base")
    if db.scalar(select(Document.id).where(
        Document.user_id == user_id, Document.knowledge_base_id == target_kb_id,
        Document.sha256_digest == document.sha256_digest).limit(1)) is not None:
        raise ManagementConflict("The target knowledge base already contains this file")
    document.knowledge_base_id = target_kb_id
    try:
        db.flush()
    except IntegrityError as exc:
        raise ManagementConflict("The target knowledge base already contains this file") from exc
    return "moved"
