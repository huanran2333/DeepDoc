"""Durable multi-file intake built on the single-file document queue."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import aclosing
from datetime import datetime, timedelta, timezone
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.routing import APIRoute
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.documents import _key, create_document
from app.api.knowledge_bases import owned_knowledge_base
from app.auth.dependencies import get_current_user
from app.config import get_settings
from app.db.models import Document, DocumentBatch, DocumentBatchItem, DocumentProcessingAttempt, User
from app.db.session import SessionLocal, get_db

class _BoundedFileParser(MultiPartParser):
    """Stop oversized file parts before Starlette spools their remaining bytes."""

    def __init__(self, *args, max_file_bytes: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_file_bytes = max_file_bytes
        self.current_file_bytes = 0

    def on_part_begin(self) -> None:
        self.current_file_bytes = 0
        super().on_part_begin()

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            self.current_file_bytes += end - start
            if self.current_file_bytes > self.max_file_bytes:
                # Keep receiving the bounded HTTP request so other files in
                # the batch can succeed, but stop spooling this rejected part.
                self._current_part.file._deepdoc_rejected_size = self.current_file_bytes
                return
        super().on_part_data(data, start, end)


class BoundedBatchRoute(APIRoute):
    def get_route_handler(self):
        route_handler = super().get_route_handler()

        async def handle(request: Request):
            if request.method == "POST" and request.headers.get("content-type", "").startswith("multipart/form-data"):
                settings = get_settings()
                try:
                    async with aclosing(request.stream()) as stream:
                        request._form = await _BoundedFileParser(
                            request.headers, stream, max_files=settings.max_batch_files,
                            max_fields=4, max_part_size=8192,
                            max_file_bytes=settings.max_upload_size_bytes,
                        ).parse()
                except MultiPartException as exc:
                    raise HTTPException(status_code=413, detail=exc.message) from None
                except ClientDisconnect:
                    # The client left before a complete multipart form existed.
                    # No batch or document transaction has started at this point.
                    return Response(status_code=499)
            return await route_handler(request)

        return handle


router = APIRouter(prefix="/documents/batches", tags=["documents"], route_class=BoundedBatchRoute)
logger = logging.getLogger(__name__)


class BatchItemResponse(BaseModel):
    position: int
    filename: str
    file_size_bytes: int
    document_id: int | None
    current_knowledge_base_id: int | None = None
    moved: bool = False
    attempt_id: UUID | None
    status: str
    phase: str | None
    run_after: datetime | None
    error_code: str | None
    updated_at: datetime


class BatchResponse(BaseModel):
    batch_id: UUID
    knowledge_base_id: int
    created_at: datetime
    items: list[BatchItemResponse]


def _item_key(batch_id: UUID, position: int) -> str:
    return f"batch:{batch_id.hex}:{position}"


def _find_batch(session: Session, batch_id: UUID, user_id: int, kb_id: int | None = None) -> DocumentBatch:
    query = select(DocumentBatch).where(DocumentBatch.id == batch_id, DocumentBatch.user_id == user_id)
    if kb_id is not None:
        query = query.where(DocumentBatch.knowledge_base_id == kb_id)
    batch = session.scalar(query)
    if batch is None:
        raise HTTPException(status_code=404, detail="Upload batch not found")
    return batch


def _reconcile_items(session: Session, batch: DocumentBatch) -> list[DocumentBatchItem]:
    """Recover a committed file task whose HTTP acknowledgement/link was lost."""
    items = session.scalars(select(DocumentBatchItem).where(
        DocumentBatchItem.batch_id == batch.id,
    ).order_by(DocumentBatchItem.position).with_for_update()).all()
    now = datetime.now(timezone.utc)
    for item in items:
        if item.status == "accepted":
            continue
        job = session.scalar(select(DocumentProcessingAttempt).where(
            DocumentProcessingAttempt.user_id == batch.user_id,
            DocumentProcessingAttempt.knowledge_base_id == batch.knowledge_base_id,
            DocumentProcessingAttempt.idempotency_key == _item_key(batch.id, item.position),
        ))
        if job is not None:
            item.status = "accepted"
            item.document_id = job.document_id
            item.attempt_id = job.id
            item.updated_at = now
        elif item.status == "pending" and now - item.created_at > timedelta(minutes=10):
            # The request may have died before a file was durably accepted.
            item.status = "failed"
            item.error_code = "acceptance_interrupted"
            item.updated_at = now
    return items


def _batch_response(session: Session, batch: DocumentBatch) -> BatchResponse:
    items = _reconcile_items(session, batch)
    response = []
    for item in items:
        job = session.get(DocumentProcessingAttempt, item.attempt_id) if item.attempt_id else None
        document = session.get(Document, item.document_id) if item.document_id else None
        state = ("deleted" if item.status == "accepted" and document is None else
                 job.status if job is not None else item.status)
        updated = (job.finished_at or job.heartbeat_at or job.started_at or job.created_at
                   if job is not None else item.updated_at)
        response.append(BatchItemResponse(
            position=item.position, filename=item.filename, file_size_bytes=item.file_size_bytes,
            document_id=document.id if document is not None else None,
            current_knowledge_base_id=document.knowledge_base_id if document is not None else None,
            moved=document is not None and document.knowledge_base_id != batch.knowledge_base_id,
            attempt_id=job.id if job is not None else item.attempt_id,
            status=state, phase=job.phase if job is not None else None,
            run_after=job.run_after if job is not None and job.status == "retry_wait" else None,
            error_code=job.error_code if job is not None else item.error_code,
            updated_at=updated,
        ))
    session.commit()  # Persist reconciliation, including an interrupted intake.
    return BatchResponse(batch_id=batch.id, knowledge_base_id=batch.knowledge_base_id,
                         created_at=batch.created_at, items=response)


def _batch_fingerprint(kb_id: int, metadata: list[dict]) -> str:
    body = [[row["filename"], row["content_type"], row["size"], row["digest"]] for row in metadata]
    return hashlib.sha256(json.dumps([kb_id, body], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


async def _file_metadata(files: list[UploadFile], max_single: int, max_total: int) -> list[dict]:
    metadata = []
    total = 0
    for file in files:
        digest = hashlib.sha256()
        size = 0
        measured_size = getattr(file, "_deepdoc_rejected_size", file.size)
        preflight_error = ("file_too_large" if measured_size is not None and measured_size > max_single else
                           "batch_total_limit" if measured_size is not None and total + measured_size > max_total else None)
        if preflight_error is None:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_single or total + size > max_total:
                    preflight_error = "file_too_large" if size > max_single else "batch_total_limit"
                    break
                digest.update(chunk)
            await file.seek(0)
        else:
            size = measured_size or 0
        if preflight_error is not None:
            # Rejected bytes are not accepted as a document. Avoid hashing the
            # oversized tail; the stable metadata identifies this rejection.
            size = measured_size if measured_size is not None else size
            digest.update(f"rejected:{preflight_error}:{size}".encode())
        reason = ("invalid_filename" if not file.filename or len(file.filename) > 255 else
                  "empty_file" if size == 0 else
                  "file_too_large" if size > max_single else
                  "batch_total_limit" if total + size > max_total else preflight_error)
        if reason is None:
            total += size
        metadata.append({"filename": file.filename or "", "content_type": file.content_type or "",
                         "size": size, "digest": digest.hexdigest(), "error_code": reason})
    return metadata


def _existing_key(session: Session, user_id: int, kb_id: int, key: str) -> DocumentBatch | None:
    return session.scalar(select(DocumentBatch).where(
        DocumentBatch.user_id == user_id, DocumentBatch.knowledge_base_id == kb_id,
        DocumentBatch.idempotency_key == key,
    ))


@router.post("", response_model=BatchResponse, status_code=202)
async def create_batch(
    files: Annotated[list[UploadFile], File(alias="files")],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    knowledge_base_id: Annotated[int, Form()],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> BatchResponse:
    settings = get_settings()
    if not 1 <= len(files) <= settings.max_batch_files:
        raise HTTPException(status_code=413, detail=f"Batch must contain 1-{settings.max_batch_files} files")
    kb = owned_knowledge_base(session, current_user.id, knowledge_base_id)
    user_id, kb_id = current_user.id, kb.id
    session.rollback()  # Release the authentication/KB read transaction before file I/O.
    key = _key(idempotency_key)
    if key is None:
        raise HTTPException(status_code=422, detail="Idempotency-Key is required for recoverable batch upload")
    metadata = await _file_metadata(files, settings.max_upload_size_bytes, settings.max_batch_total_bytes)
    fingerprint = _batch_fingerprint(kb_id, metadata)
    batch_id = uuid4()
    try:
        with SessionLocal() as db:
            prior = _existing_key(db, user_id, kb_id, key) if key else None
            if prior is not None:
                if prior.request_hash != fingerprint:
                    raise HTTPException(status_code=409, detail="Idempotency key was used for a different batch")
                batch_id = prior.id
            else:
                batch = DocumentBatch(id=batch_id, user_id=user_id, knowledge_base_id=kb_id,
                                      idempotency_key=key, request_hash=fingerprint)
                db.add(batch)
                db.add_all(DocumentBatchItem(
                    batch_id=batch_id, position=position, filename=row["filename"][:255],
                    content_type=row["content_type"][:128], file_size_bytes=row["size"],
                    sha256_digest=row["digest"],
                ) for position, row in enumerate(metadata))
                db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        # A failed COMMIT acknowledgement is not proof of a rollback.
        try:
            with SessionLocal() as verification:
                prior = verification.get(DocumentBatch, batch_id)
                if prior is None and key:
                    prior = _existing_key(verification, user_id, kb_id, key)
                if prior is not None:
                    if prior.request_hash != fingerprint:
                        raise HTTPException(status_code=409, detail="Idempotency key was used for a different batch")
                    batch_id = prior.id
                else:
                    logger.warning("Batch intake transaction was not confirmed: %s", type(exc).__name__)
                    raise HTTPException(status_code=503, detail="Batch acceptance is unconfirmed; retry with the same key") from None
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=503, detail="Batch acceptance could not be verified") from None

    for position, (file, row) in enumerate(zip(files, metadata, strict=True)):
        with SessionLocal() as inspection:
            current = inspection.scalar(select(DocumentBatchItem).where(
                DocumentBatchItem.batch_id == batch_id, DocumentBatchItem.position == position,
            ))
            if current is None or (current.status != "pending" and current.error_code != "acceptance_interrupted"):
                continue
        if row["error_code"] is not None:
            result_code = row["error_code"]
        else:
            try:
                with SessionLocal() as file_session:
                    await create_document(file, current_user, file_session, kb_id,
                                          _item_key(batch_id, position))
                result_code = None
            except HTTPException as exc:
                if exc.status_code == 503:
                    continue  # Unknown commit outcome: reconcile by the stable child key.
                result_code = ({400: "invalid_file", 409: "duplicate_document",
                                413: "file_too_large", 415: "unsupported_type"}.get(exc.status_code,
                                                                                      "acceptance_failed"))
            except Exception:
                logger.exception("Batch file intake failed: batch=%s position=%d", batch_id, position)
                continue  # Leave pending until independent reconciliation.
        with SessionLocal.begin() as db:
            item = db.scalar(select(DocumentBatchItem).where(
                DocumentBatchItem.batch_id == batch_id,
                DocumentBatchItem.position == position,
            ).with_for_update())
            if item is None:
                continue
            durable_job = db.scalar(select(DocumentProcessingAttempt).where(
                DocumentProcessingAttempt.user_id == user_id,
                DocumentProcessingAttempt.knowledge_base_id == kb_id,
                DocumentProcessingAttempt.idempotency_key == _item_key(batch_id, position),
            ))
            if durable_job is not None:
                item.status = "accepted"
                item.document_id = durable_job.document_id
                item.attempt_id = durable_job.id
                item.error_code = None
            elif result_code is None:
                # A successful child response without a visible durable task is
                # uncertain, not proof that intake failed.
                item.status = "pending"
            else:
                item.status = "failed"
                item.error_code = result_code
            item.updated_at = datetime.now(timezone.utc)
    with SessionLocal() as db:
        return _batch_response(db, _find_batch(db, batch_id, user_id, kb_id))


@router.get("/by-key/{idempotency_key}", response_model=BatchResponse)
def get_batch_by_key(
    idempotency_key: str,
    knowledge_base_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> BatchResponse:
    """Recover a committed batch after its HTTP acknowledgement was lost."""
    key = _key(idempotency_key)
    owned_knowledge_base(session, current_user.id, knowledge_base_id)
    batch = _existing_key(session, current_user.id, knowledge_base_id, key)
    if batch is None:
        raise HTTPException(status_code=404, detail="Upload batch not found")
    return _batch_response(session, batch)


@router.get("/{batch_id}", response_model=BatchResponse)
def get_batch(
    batch_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    knowledge_base_id: int | None = None,
) -> BatchResponse:
    batch = _find_batch(session, batch_id, current_user.id, knowledge_base_id)
    return _batch_response(session, batch)
