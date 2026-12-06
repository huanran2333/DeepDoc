"""PostgreSQL-owned document work with leases and fenced publication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document, DocumentProcessingAttempt, DocumentWorkerHeartbeat
from app.document_processing import PreparedDocumentVersion, publish_prepared_document_version


class JobConflict(ValueError):
    """A request conflicts with an existing operation or idempotency key."""


class LeaseLost(RuntimeError):
    """The current worker no longer owns this execution generation."""


@dataclass(frozen=True)
class Claim:
    attempt_id: UUID
    document_id: int
    worker_id: str
    lease_token: UUID
    generation: int
    input_digest: str
    input_version: int


def request_fingerprint(operation: str, document_id: int | None, digest: str, filename: str = "") -> str:
    settings = get_settings()
    data = [operation, document_id, digest, filename, settings.chunk_size_chars,
            settings.chunk_overlap_chars, settings.chunking_version, settings.embedding_model,
            settings.embedding_api_base_url, settings.embedding_dimension, settings.embedding_model_revision]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def prior_idempotent(
    session: Session, *, user_id: int, kb_id: int, key: str | None, fingerprint: str,
) -> DocumentProcessingAttempt | None:
    if key is None:
        return None
    prior = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.user_id == user_id,
        DocumentProcessingAttempt.knowledge_base_id == kb_id,
        DocumentProcessingAttempt.idempotency_key == key,
    ))
    if prior is not None and prior.request_hash != fingerprint:
        raise JobConflict("Idempotency key was used for a different document request")
    return prior


def queue_attempt(
    session: Session, document: Document, *, operation: str, key: str | None,
    fingerprint: str,
) -> DocumentProcessingAttempt:
    prior = prior_idempotent(session, user_id=document.user_id, kb_id=document.knowledge_base_id,
                             key=key, fingerprint=fingerprint)
    if prior is not None:
        return prior
    active = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.document_id == document.id,
        DocumentProcessingAttempt.status.in_(("queued", "running", "retry_wait"))))
    if active is not None:
        raise JobConflict("Document already has an active processing request")
    job = DocumentProcessingAttempt(
        document_id=document.id, user_id=document.user_id, knowledge_base_id=document.knowledge_base_id,
        operation=operation, idempotency_key=key, request_hash=fingerprint,
        input_digest=document.sha256_digest, input_version=document.content_version,
        status="queued", phase="queued", attempt_count=0,
        max_attempts=get_settings().document_job_max_attempts,
    )
    session.add(job)
    session.flush()
    return job


def _lease_expr(seconds: int):
    return func.clock_timestamp() + text(f"INTERVAL '{seconds} seconds'")


def touch_worker(session: Session, worker_id: str) -> None:
    statement = insert(DocumentWorkerHeartbeat).values(
        worker_id=worker_id, started_at=func.clock_timestamp(), heartbeat_at=func.clock_timestamp(),
    ).on_conflict_do_update(index_elements=["worker_id"], set_={"heartbeat_at": func.clock_timestamp()})
    session.execute(statement)


def recover_expired(session: Session, *, limit: int = 20) -> int:
    """Invalidate expired generations; a healthy worker later reclaims them."""
    candidate_ids = session.scalars(select(DocumentProcessingAttempt.id).where(
        DocumentProcessingAttempt.status == "running",
        DocumentProcessingAttempt.lease_expires_at <= func.clock_timestamp(),
    ).order_by(DocumentProcessingAttempt.lease_expires_at).limit(limit)).all()
    recovered = 0
    for attempt_id in candidate_ids:
        # Keep the same Document -> attempt lock order as publish/delete/reindex.
        document_id = session.scalar(select(DocumentProcessingAttempt.document_id).where(
            DocumentProcessingAttempt.id == attempt_id))
        if document_id is None:
            continue
        document = session.scalar(select(Document).where(Document.id == document_id).with_for_update(skip_locked=True))
        if document is None:
            continue
        job = session.scalar(select(DocumentProcessingAttempt).where(
            DocumentProcessingAttempt.id == attempt_id,
            DocumentProcessingAttempt.status == "running",
            DocumentProcessingAttempt.lease_expires_at <= func.clock_timestamp(),
        ).with_for_update(skip_locked=True))
        if job is None:
            continue
        exhausted = job.attempt_count >= job.max_attempts
        job.status = "failed" if exhausted else "retry_wait"
        job.phase = "failed" if exhausted else "queued"
        job.run_after = _lease_expr(min(60, 2 ** max(0, job.attempt_count - 1)))
        job.error_code = "lease_expired" if not exhausted else "retry_exhausted"
        job.worker_id = None
        job.lease_token = None
        job.lease_expires_at = None
        job.finished_at = func.clock_timestamp() if exhausted else None
        if exhausted and document.status != "ready":
            document.status = "failed"
            document.extraction_error = "retry_exhausted"
        recovered += 1
    return recovered


def claim_next(session: Session, worker_id: str) -> Claim | None:
    job = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.status.in_(("queued", "retry_wait")),
        DocumentProcessingAttempt.run_after <= func.clock_timestamp(),
    ).order_by(DocumentProcessingAttempt.run_after, DocumentProcessingAttempt.created_at)
        .limit(1).with_for_update(skip_locked=True))
    if job is None:
        return None
    job.status = "running"
    job.phase = "parsing"
    job.attempt_count += 1
    job.claim_generation += 1
    job.worker_id = worker_id
    job.lease_token = uuid4()
    job.lease_expires_at = _lease_expr(get_settings().document_job_lease_seconds)
    job.heartbeat_at = func.clock_timestamp()
    job.started_at = func.clock_timestamp()
    job.error_code = None
    session.flush()
    return Claim(job.id, job.document_id, worker_id, job.lease_token,
                 job.claim_generation, job.input_digest, job.input_version)


def _owned(job: DocumentProcessingAttempt | None, claim: Claim, session: Session) -> bool:
    return bool(job and job.status == "running" and job.worker_id == claim.worker_id
                and job.lease_token == claim.lease_token
                and job.claim_generation == claim.generation
                and session.scalar(select(job.lease_expires_at > func.clock_timestamp())))


def renew(session: Session, claim: Claim, *, phase: str | None = None) -> bool:
    job = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.id == claim.attempt_id).with_for_update())
    if not _owned(job, claim, session):
        return False
    job.lease_expires_at = _lease_expr(get_settings().document_job_lease_seconds)
    job.heartbeat_at = func.clock_timestamp()
    if phase is not None:
        job.phase = phase
    return True


def fail_claim(session: Session, claim: Claim, *, error_code: str, transient: bool) -> bool:
    """Record a safe error without allowing an expired generation to write."""
    document = session.scalar(select(Document).where(Document.id == claim.document_id).with_for_update())
    if document is None:
        return False
    job = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.id == claim.attempt_id).with_for_update())
    if not _owned(job, claim, session):
        return False
    retry = transient and job.attempt_count < job.max_attempts
    job.status = "retry_wait" if retry else "failed"
    job.phase = "queued" if retry else "failed"
    job.run_after = _lease_expr(min(60, 2 ** max(0, job.attempt_count - 1)))
    job.error_code = error_code if retry or not transient else "retry_exhausted"
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    job.finished_at = None if retry else func.clock_timestamp()
    if not retry and document.status != "ready":
        document.status = "failed"
        document.extraction_error = job.error_code
    return True


def publish_claim(session: Session, claim: Claim, prepared: PreparedDocumentVersion) -> int:
    """One short transaction owns both the index/version switch and job success."""
    document = session.scalar(select(Document).where(Document.id == claim.document_id).with_for_update())
    if document is None:
        raise LeaseLost("Document was deleted")
    job = session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.id == claim.attempt_id).with_for_update())
    if not _owned(job, claim, session):
        raise LeaseLost("Document processing lease is no longer owned")
    if (document.sha256_digest != claim.input_digest or document.content_version != claim.input_version
            or document.user_id != job.user_id or document.knowledge_base_id != job.knowledge_base_id):
        raise LeaseLost("Document changed while it was being processed")
    settings = get_settings()
    version = publish_prepared_document_version(
        session, document, prepared, chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars, chunking_version=settings.chunking_version,
    )
    job.status = "succeeded"
    job.phase = "completed"
    job.published_content_version = version
    job.finished_at = func.clock_timestamp()
    job.worker_id = None
    job.lease_token = None
    job.lease_expires_at = None
    session.flush()
    return version
