"""Document upload API."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import exc as sqlalchemy_exc
from sqlalchemy.orm import Session

from app.api.knowledge_bases import default_knowledge_base, owned_knowledge_base
from app.auth.dependencies import get_current_user
from app.config import get_settings
from app.db.models import AgentEvidence, Document, DocumentCategory, DocumentContentVersion, DocumentProcessingAttempt, DocumentTag, DocumentTagLink, QuerySource, User
from app.db.session import SessionLocal, engine, get_db
from app.document_jobs import JobConflict, prior_idempotent, queue_attempt, request_fingerprint
from app.storage import delete_document_file, save_document_file, sha256_bytes, stored_document_path
from app.extraction import CSV_TYPE, XLSX_TYPE, PPTX_TYPE
from sqlalchemy import select, text

router = APIRouter(prefix="/documents", tags=["documents"])
settings = get_settings()
logger = logging.getLogger(__name__)
DOCUMENT_DUPLICATE_CONSTRAINT = "uq_documents_user_kb_sha256"

EXTENSION_CONTENT_TYPES = {
    ".pdf": "application/pdf", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown", ".markdown": "text/markdown", ".txt": "text/plain",
    ".csv": CSV_TYPE, ".xlsx": XLSX_TYPE, ".pptx": PPTX_TYPE,
}


def _is_document_duplicate_violation(error: sqlalchemy_exc.IntegrityError) -> bool:
    """Return whether the PostgreSQL violation is the document duplicate constraint."""

    original_error = getattr(error, "orig", None)
    diagnostics = getattr(original_error, "diag", None)
    return getattr(diagnostics, "constraint_name", None) == DOCUMENT_DUPLICATE_CONSTRAINT


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    knowledge_base_id: int
    content_version: int
    original_filename: str
    display_name: str | None = None
    category_id: int | None = None
    category_name: str | None = None
    tag_ids: list[int] = []
    tag_names: list[str] = []
    storage_path: str
    content_type: str
    file_size_bytes: int
    sha256_digest: str
    status: str
    created_at: datetime
    processing: "ProcessingResponse | None" = None


class ProcessingResponse(BaseModel):
    attempt_id: UUID
    operation: str
    status: str
    phase: str
    attempt_count: int
    max_attempts: int
    run_after: datetime
    error_code: str | None
    published_content_version: int | None


def _processing(job: DocumentProcessingAttempt) -> ProcessingResponse:
    return ProcessingResponse(
        attempt_id=job.id, operation=job.operation, status=job.status, phase=job.phase,
        attempt_count=job.attempt_count, max_attempts=job.max_attempts,
        run_after=job.run_after, error_code=job.error_code,
        published_content_version=job.published_content_version,
    )


def _document_response(
    session: Session, document: Document, job_override: DocumentProcessingAttempt | None = None,
) -> DocumentResponse:
    latest = job_override or session.scalar(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.document_id == document.id,
    ).order_by(DocumentProcessingAttempt.created_at.desc(), DocumentProcessingAttempt.id.desc()).limit(1))
    response = DocumentResponse.model_validate(document)
    if document.category_id is not None:
        response.category_name = session.scalar(select(DocumentCategory.name).where(
            DocumentCategory.id == document.category_id, DocumentCategory.user_id == document.user_id))
    tags = session.execute(select(DocumentTag.id, DocumentTag.name).join(
        DocumentTagLink, (DocumentTagLink.tag_id == DocumentTag.id) &
        (DocumentTagLink.user_id == DocumentTag.user_id)).where(
        DocumentTagLink.document_id == document.id, DocumentTag.user_id == document.user_id,
    ).order_by(DocumentTag.id)).all()
    response.tag_ids = [tag.id for tag in tags]
    response.tag_names = [tag.name for tag in tags]
    response.processing = _processing(latest) if latest is not None else None
    return response


def _committed_upload_response(user_id: int, knowledge_base_id: int, storage_name: str) -> DocumentResponse | None:
    """Check an uncertain upload commit using a fresh database connection."""
    with SessionLocal() as verification:
        document = verification.scalar(select(Document).where(
            Document.user_id == user_id,
            Document.knowledge_base_id == knowledge_base_id,
            Document.storage_path == storage_name,
        ))
        if document is None:
            return None
        job = verification.scalar(select(DocumentProcessingAttempt).where(
            DocumentProcessingAttempt.document_id == document.id,
            DocumentProcessingAttempt.operation == "upload",
        ))
        return _document_response(verification, document, job) if job is not None else None


def _key(value: str | None) -> str | None:
    if value is None:
        return None
    if not value.strip() or len(value) > 128:
        raise HTTPException(status_code=422, detail="Invalid Idempotency-Key")
    return value


class DocumentTextResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    content_version: int
    status: str
    extracted_text: str | None
    extraction_error: str | None


class PreviewUnit(BaseModel):
    order: int
    kind: str
    start_char: int
    end_char: int
    locator: dict | None
    value: str
    value_truncated: bool


class DocumentPreviewResponse(BaseModel):
    document_id: int
    knowledge_base_id: int
    content_version: int
    content_type: str
    sections: list[str]
    section: str | None
    total_units: int
    offset: int
    has_more: bool
    next_offset: int | None
    units: list[PreviewUnit]


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    knowledge_base_id: int | None = None,
    name: str | None = None,
    category_id: int | None = None,
    tag_id: int | None = None,
) -> list[DocumentResponse]:
    """List all documents belonging to the authenticated user."""

    query = session.query(Document).filter_by(user_id=current_user.id)
    if knowledge_base_id is not None:
        owned_knowledge_base(session, current_user.id, knowledge_base_id)
        query = query.filter_by(knowledge_base_id=knowledge_base_id)
    if name:
        if len(name) > 120:
            raise HTTPException(status_code=422, detail="Name filter is too long")
        pattern = "%" + name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        query = query.filter((Document.display_name.ilike(pattern, escape="\\")) |
                             (Document.display_name.is_(None) & Document.original_filename.ilike(
                                 pattern, escape="\\")))
    if category_id is not None:
        query = query.filter(Document.category_id == category_id)
    if tag_id is not None:
        query = query.filter(Document.id.in_(select(DocumentTagLink.document_id).where(
            DocumentTagLink.tag_id == tag_id, DocumentTagLink.user_id == current_user.id)))
    return [_document_response(session, row) for row in query.order_by(Document.created_at.desc()).all()]


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> DocumentResponse:
    """Return one document owned by the authenticated user."""

    document = (
        session.query(Document)
        .filter_by(id=document_id, user_id=current_user.id)
        .one_or_none()
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return _document_response(session, document)


@router.get("/{document_id}/text", response_model=DocumentTextResponse)
async def get_document_text(
    document_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> Document:
    """Return extraction status and text for one document owned by the authenticated user."""

    document = (
        session.query(Document)
        .filter_by(id=document_id, user_id=current_user.id)
        .one_or_none()
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return document


class DocumentTextRangeResponse(BaseModel):
    document_id: int
    knowledge_base_id: int
    content_version: int
    start_char: int
    text: str
    has_more: bool
    next_start_char: int | None


@router.get("/{document_id}/text-range", response_model=DocumentTextRangeResponse)
def get_document_text_range(document_id: int, knowledge_base_id: int, content_version: int,
                            current_user: Annotated[User, Depends(get_current_user)],
                            session: Annotated[Session, Depends(get_db)],
                            start_char: int = 0, max_chars: int = 4000) -> DocumentTextRangeResponse:
    """Read a bounded portion of the current published body, with version fencing."""
    if start_char < 0 or not 1 <= max_chars <= 8000:
        raise HTTPException(status_code=422, detail="Invalid text range")
    row = session.execute(text("""
        SELECT substring(v.extracted_text FROM :start + 1 FOR :length),
               char_length(v.extracted_text)
        FROM documents d JOIN document_content_versions v
          ON v.document_id = d.id AND v.version = d.content_version
        WHERE d.id = :document_id AND d.user_id = :user_id
          AND d.knowledge_base_id = :kb_id AND d.status = 'ready'
          AND d.content_version = :version
    """), {"start": start_char, "length": max_chars, "document_id": document_id,
            "version": content_version, "user_id": current_user.id,
            "kb_id": knowledge_base_id}).one_or_none()
    if row is None or row[0] is None:
        # This follow-up only classifies failure; it never returns body data.
        document = session.scalar(select(Document).where(
            Document.id == document_id, Document.user_id == current_user.id,
            Document.knowledge_base_id == knowledge_base_id, Document.status == "ready"))
        if document is not None and document.content_version != content_version:
            raise HTTPException(status_code=409, detail="Document version changed; search again")
        raise HTTPException(status_code=404, detail="Current document body unavailable")
    has_more = start_char + len(row[0]) < row[1]
    return DocumentTextRangeResponse(document_id=document_id, knowledge_base_id=knowledge_base_id,
                                     content_version=content_version, start_char=start_char,
                                     text=row[0], has_more=has_more,
                                     next_start_char=start_char + len(row[0]) if has_more else None)


@router.get("/{document_id}/preview", response_model=DocumentPreviewResponse)
def get_document_preview(
    document_id: int,
    knowledge_base_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    offset: int = 0,
    limit: int = 60,
    section: str | None = None,
    content_version: int | None = None,
) -> DocumentPreviewResponse:
    # Authentication uses the request Session; the content read uses an independent
    # REPEATABLE READ snapshot so all preview SQL sees one published version.
    with Session(bind=engine.execution_options(isolation_level="REPEATABLE READ"),
                 autoflush=False) as snapshot_session:
        return _get_document_preview_snapshot(
            document_id, knowledge_base_id, current_user, snapshot_session,
            offset, limit, section, content_version)


def _get_document_preview_snapshot(
    document_id: int, knowledge_base_id: int, current_user: User,
    session: Session, offset: int = 0, limit: int = 60,
    section: str | None = None, content_version: int | None = None,
) -> DocumentPreviewResponse:
    """Page through real source units from the currently published body only."""
    if offset < 0 or not 1 <= limit <= 100:
        raise HTTPException(status_code=422, detail="offset must be >= 0 and limit 1-100")
    document = session.scalar(select(Document).where(
        Document.id == document_id, Document.user_id == current_user.id,
        Document.knowledge_base_id == knowledge_base_id, Document.status == "ready",
    ))
    if document is None:
        raise HTTPException(status_code=404, detail="Document is unavailable in this knowledge base")
    if content_version is not None and content_version != document.content_version:
        raise HTTPException(status_code=409, detail="Document version changed; reload preview")
    version_id = session.scalar(select(DocumentContentVersion.id).where(
        DocumentContentVersion.document_id == document_id,
        DocumentContentVersion.version == document.content_version,
    ))
    if version_id is None:
        raise HTTPException(status_code=404, detail="Current document body is unavailable")
    section_key = "sheet_name" if document.content_type == XLSX_TYPE else "slide_number" if document.content_type == PPTX_TYPE else None
    if section is not None and section_key is None:
        raise HTTPException(status_code=422, detail="This format has no sections")
    source = """FROM document_content_versions v
        CROSS JOIN LATERAL jsonb_array_elements(COALESCE(v.source_units, '[]'::jsonb))
            WITH ORDINALITY AS u(item, ordinal)
        WHERE v.id = :version_id"""
    params = {"version_id": version_id, "section_key": section_key, "section": section}
    sections = []
    if section_key:
        sections = list(session.execute(text("""
            SELECT u.item #>> ARRAY['locator', :section_key] AS name
            """ + source + """
            AND u.item #>> ARRAY['locator', :section_key] IS NOT NULL
            GROUP BY name ORDER BY MIN(u.ordinal)
        """), params).scalars())
    if section is not None and section not in sections:
        raise HTTPException(status_code=404, detail="Section is unavailable")
    scoped = source + (" AND u.item #>> ARRAY['locator', :section_key] = :section" if section is not None else "")
    if section is None:
        total_units = session.scalar(text("""
            SELECT jsonb_array_length(COALESCE(source_units, '[]'::jsonb))
            FROM document_content_versions WHERE id = :version_id
        """), params) or 0
        # A JSONB array index retrieves just the requested page. Deep OFFSET
        # used to expand and substring every preceding item on each request.
        page_source = """FROM (
            SELECT v.extracted_text, v.source_units -> ix.ordinal AS item
            FROM document_content_versions v
            CROSS JOIN LATERAL generate_series(
              :offset, LEAST(jsonb_array_length(COALESCE(v.source_units, '[]'::jsonb)) - 1,
                             :offset + :limit - 1)) AS ix(ordinal)
            WHERE v.id = :version_id
        ) AS page"""
    else:
        total_units = session.scalar(text("SELECT COUNT(*) " + scoped), params) or 0
        page_source = "FROM (SELECT u.item, v.extracted_text " + scoped + " ORDER BY u.ordinal LIMIT :limit OFFSET :offset) AS page"
    rows = session.execute(text("""
        SELECT page.item,
          substring(page.extracted_text FROM (page.item->>'start_char')::int
            + COALESCE((page.item->'locator'->>'value_offset')::int, 0) + 1
            FOR LEAST(2000, GREATEST(0,
              (page.item->>'end_char')::int - (page.item->>'start_char')::int
              - COALESCE((page.item->'locator'->>'value_offset')::int, 0))))
        """ + page_source), {**params, "limit": limit, "offset": offset}).all()
    page = []
    for unit, source_text in rows:
        start, end = unit["start_char"], unit["end_char"]
        if not 0 <= start <= end or source_text is None:
            continue
        locator = unit.get("locator")
        value_offset = locator.get("value_offset", 0) if isinstance(locator, dict) else 0
        value = source_text
        page.append(PreviewUnit(order=unit["order"], kind=unit["kind"],
                                start_char=start, end_char=end, locator=locator,
                                value=value[:2000], value_truncated=end - start - value_offset > 2000))
    next_offset = offset + len(rows)
    has_more = next_offset < total_units
    return DocumentPreviewResponse(
        document_id=document_id, knowledge_base_id=knowledge_base_id,
        content_version=document.content_version, content_type=document.content_type,
        sections=sections, section=section,
        total_units=total_units, offset=offset, has_more=has_more,
        next_offset=next_offset if has_more else None, units=page,
    )


@router.get("/{document_id}/file")
async def get_document_file(
    document_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    knowledge_base_id: int | None = None,
    content_version: int | None = None,
) -> FileResponse:
    """Stream owner bytes; search previews can also bind current KB and version."""

    if (knowledge_base_id is None) != (content_version is None):
        raise HTTPException(status_code=422, detail="Knowledge base and content version must be supplied together")

    scoped = knowledge_base_id is not None
    query = session.query(Document).filter_by(id=document_id, user_id=current_user.id)
    if scoped:
        query = (query.join(DocumentContentVersion,
                            (DocumentContentVersion.document_id == Document.id) &
                            (DocumentContentVersion.version == Document.content_version))
                 .filter(Document.knowledge_base_id == knowledge_base_id,
                         Document.content_version == content_version,
                         Document.status == "ready"))
    document = query.one_or_none()
    if document is None:
        if scoped and session.query(Document.id).filter_by(id=document_id, user_id=current_user.id).first() is not None:
            raise HTTPException(status_code=409, detail="Document location or version changed; search again")
        raise HTTPException(status_code=404, detail="Document not found")
    if document.file_size_bytes > settings.max_upload_size_bytes:
        raise HTTPException(status_code=413, detail="Stored document exceeds the preview limit")
    try:
        path = stored_document_path(settings.document_storage_path, document.storage_path)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Document file not found") from None
    return FileResponse(
        path, media_type=document.content_type,
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
                 "Content-Security-Policy": "sandbox", "Content-Disposition": "inline"},
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> None:
    """Delete one document owned by the authenticated user and its stored file."""

    document = (
        session.query(Document)
        .filter_by(id=document_id, user_id=current_user.id)
        .with_for_update()
        .one_or_none()
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    storage_path = document.storage_path
    try:
        # The Document row lock serializes deletion with fenced publication. The
        # job rows cascade away; a late worker cannot publish after this commit.
        session.query(AgentEvidence).filter_by(document_id=document.id).update(
            {AgentEvidence.quote: ""}, synchronize_session=False,
        )
        session.query(QuerySource).filter_by(document_id=document.id).update(
            {QuerySource.source_deleted: True}, synchronize_session=False,
        )
        session.delete(document)
        session.commit()
    except Exception:
        session.rollback()
        raise
    # A failed unlink leaves an unreferenced file for the worker's orphan
    # quarantine. The committed deletion already revokes every read endpoint.
    try:
        delete_document_file(settings.document_storage_path, storage_path)
    except (OSError, ValueError):
        import logging
        logging.getLogger(__name__).exception("Document bytes require orphan cleanup: %s", document_id)


@router.post("", response_model=DocumentResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_document(
    file: Annotated[UploadFile, File(...)],
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    knowledge_base_id: Annotated[int | None, Form()] = None,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DocumentResponse:
    """Durably accept one file; an independent worker performs all indexing."""

    knowledge_base = (
        owned_knowledge_base(session, current_user.id, knowledge_base_id)
        if knowledge_base_id is not None else default_knowledge_base(session, current_user.id)
    )

    if not file.filename or len(file.filename) > 255 or "/" in file.filename or "\\" in file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required for upload",
        )

    extension = Path(file.filename).suffix.lower()
    normalized_type = EXTENSION_CONTENT_TYPES.get(extension)
    supplied_type = file.content_type or "application/octet-stream"
    allowed_for_extension = {normalized_type, "application/octet-stream"}
    if extension == ".csv":
        allowed_for_extension.update(("application/csv", "application/vnd.ms-excel", "text/plain"))
    if extension in (".md", ".markdown"):
        allowed_for_extension.add("text/plain")
    if normalized_type is None or supplied_type not in allowed_for_extension:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported document type",
        )

    uploaded_bytes = await file.read(settings.max_upload_size_bytes + 1)
    if len(uploaded_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    if len(uploaded_bytes) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Uploaded file exceeds the 10 MB size limit",
        )

    digest = sha256_bytes(uploaded_bytes)
    key = _key(idempotency_key)
    fingerprint = request_fingerprint("upload", None, digest, file.filename)
    try:
        prior = prior_idempotent(session, user_id=current_user.id, kb_id=knowledge_base.id,
                                 key=key, fingerprint=fingerprint)
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if prior is not None:
        document = session.get(Document, prior.document_id)
        if document is None:
            raise HTTPException(status_code=409, detail="Previous upload is no longer available")
        if document.knowledge_base_id != knowledge_base.id:
            raise HTTPException(status_code=409, detail="Previous upload was moved to another knowledge base")
        return _document_response(session, document, prior)
    existing = (
        session.query(Document)
        .filter_by(user_id=current_user.id, knowledge_base_id=knowledge_base.id, sha256_digest=digest)
        .one_or_none()
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A duplicate document was already uploaded by this user",
        )

    storage_path = settings.document_storage_path

    try:
        saved_name = save_document_file(storage_path, file.filename, uploaded_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded document",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save uploaded document",
        ) from exc

    document = Document(
        user_id=current_user.id,
        knowledge_base_id=knowledge_base.id,
        original_filename=file.filename,
        storage_path=saved_name,
        content_type=normalized_type,
        file_size_bytes=len(uploaded_bytes),
        sha256_digest=digest,
        status="processing",
    )

    commit_started = False
    try:
        session.add(document)
        session.flush()
        queue_attempt(session, document, operation="upload", key=key, fingerprint=fingerprint)
        commit_started = True
        session.commit()
    except Exception as error:
        try:
            session.rollback()
        except Exception:
            logger.warning("Upload transaction rollback could not be confirmed", exc_info=True)
        # A connection can fail after PostgreSQL commits but before the client
        # receives its acknowledgement. Never infer rollback from commit() raising.
        verification_ok = False
        try:
            committed = _committed_upload_response(current_user.id, knowledge_base.id, saved_name)
            verification_ok = True
        except Exception:
            committed = None
            logger.warning("Upload commit could not be independently verified", exc_info=True)
        if committed is not None:
            return committed

        # A statement error or a failure before commit proves this transaction
        # cannot have persisted the file reference. An unknown commit outcome
        # remains on disk for the worker's aged orphan reconciliation.
        proven_uncommitted = not commit_started or isinstance(error, sqlalchemy_exc.IntegrityError)
        if verification_ok and proven_uncommitted:
            try:
                delete_document_file(storage_path, saved_name)
            except (OSError, ValueError):
                logger.warning("Uncommitted upload requires orphan cleanup", exc_info=True)

        if isinstance(error, sqlalchemy_exc.IntegrityError) and verification_ok:
            if key:
                try:
                    with SessionLocal() as verification:
                        prior = prior_idempotent(verification, user_id=current_user.id,
                                                 kb_id=knowledge_base.id, key=key,
                                                 fingerprint=fingerprint)
                        if prior is not None:
                            previous_document = verification.get(Document, prior.document_id)
                            if previous_document is not None:
                                return _document_response(verification, previous_document, prior)
                except JobConflict as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from None
            if _is_document_duplicate_violation(error):
                raise HTTPException(status_code=409,
                                    detail="A duplicate document was already uploaded by this user") from None
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE if not proven_uncommitted else status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Upload commit outcome is being reconciled" if not proven_uncommitted
                   else "Failed to record uploaded document metadata",
        ) from None

    # The file must not be removed if a response read fails after commit.
    session.refresh(document)
    return _document_response(session, document)


@router.get("/{document_id}/processing", response_model=list[ProcessingResponse])
async def document_processing_history(
    document_id: int, current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> list[ProcessingResponse]:
    document = session.scalar(select(Document).where(Document.id == document_id,
                                                     Document.user_id == current_user.id))
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    jobs = session.scalars(select(DocumentProcessingAttempt).where(
        DocumentProcessingAttempt.document_id == document_id,
    ).order_by(DocumentProcessingAttempt.created_at.desc())).all()
    return [_processing(job) for job in jobs]


async def _queue_existing(
    document_id: int, operation: str, current_user: User, session: Session,
    idempotency_key: str | None,
) -> DocumentResponse:
    document = session.scalar(select(Document).where(
        Document.id == document_id, Document.user_id == current_user.id,
    ).with_for_update())
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    key = _key(idempotency_key)
    fingerprint = request_fingerprint(operation, document.id, document.sha256_digest)
    try:
        prior = prior_idempotent(session, user_id=current_user.id, kb_id=document.knowledge_base_id,
                                 key=key, fingerprint=fingerprint)
        if prior is not None:
            return _document_response(session, document, prior)
        latest = session.scalar(select(DocumentProcessingAttempt).where(
            DocumentProcessingAttempt.document_id == document.id,
        ).order_by(DocumentProcessingAttempt.created_at.desc()).limit(1))
        if operation == "retry" and (latest is None or latest.status != "failed"):
            raise JobConflict("No failed document processing request to retry")
        if operation == "reindex" and document.status != "ready":
            raise JobConflict("Only ready documents can be reindexed")
        try:
            stored_document_path(settings.document_storage_path, document.storage_path)
        except (FileNotFoundError, ValueError):
            raise JobConflict("Stored document file is unavailable") from None
        queue_attempt(session, document, operation=operation, key=key, fingerprint=fingerprint)
        session.commit()
        return _document_response(session, document)
    except JobConflict as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except sqlalchemy_exc.IntegrityError:
        session.rollback()
        if key:
            prior = prior_idempotent(session, user_id=current_user.id, kb_id=document.knowledge_base_id,
                                     key=key, fingerprint=fingerprint)
            if prior is not None:
                return _document_response(session, document, prior)
        raise HTTPException(status_code=409, detail="Document processing request conflicts with an active request") from None


@router.post("/{document_id}/retry", response_model=DocumentResponse, status_code=202)
async def retry_document(
    document_id: int, current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DocumentResponse:
    return await _queue_existing(document_id, "retry", current_user, session, idempotency_key)


@router.post("/{document_id}/reindex", response_model=DocumentResponse, status_code=202)
async def reindex_document(
    document_id: int, current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> DocumentResponse:
    return await _queue_existing(document_id, "reindex", current_user, session, idempotency_key)
