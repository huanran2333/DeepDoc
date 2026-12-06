"""Authenticated Agent Run submission, cancellation, and event streaming."""

import asyncio
import json
import logging
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StrictInt, field_validator

from app.agent.execution import RunQueueFull, _public_error_message
from app.agent.history import describe_run_sources
from app.agent.result_export import csv_export, markdown_export
from app.config import get_settings
from app.agent.runs import (IdempotencyConflict, InvalidRunTransition, RunConflict, RunNotFound,
                            create_run, get_owned_run, list_owned_events, request_cancel, transition_run)
from app.auth.dependencies import get_current_user, get_stream_user_id
from app.db.models import AgentEvidence, AgentRun, ChatMessage, ChatSession, User
from app.db.session import SessionLocal


router = APIRouter(prefix="/agent/runs", tags=["agent-runs"])
model_info_router = APIRouter(prefix="/agent", tags=["agent-runs"])
logger = logging.getLogger("ddrag.agent.runs")


class RunSubmitRequest(BaseModel):
    session_id: int = Field(gt=0)
    knowledge_base_id: int = Field(gt=0)
    content: str = Field(min_length=1, max_length=20_000)
    idempotency_key: str = Field(min_length=1, max_length=128)
    selected_document_ids: list[StrictInt] | None = Field(default=None, max_length=100)
    selected_skill: Literal["information-extraction", "document-comparison", "comprehensive-analysis"] | None = None

    @field_validator("selected_document_ids")
    @classmethod
    def validate_selected_documents(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and (not value or any(type(item) is not int or item <= 0 for item in value)):
            raise ValueError("Select at least one valid document or use automatic mode")
        if value is not None and len(set(value)) > 20:
            raise ValueError("Select no more than 20 distinct documents")
        return sorted(set(value)) if value is not None else None

    @field_validator("content", "idempotency_key")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be blank")
        return value


class RunSubmitResponse(BaseModel):
    run_id: str
    status: str
    session_id: int
    knowledge_base_id: int
    user_message_id: int
    deduplicated: bool


class RunCancelResponse(BaseModel):
    run_id: str
    status: str
    cancel_requested: bool


class RunDetailResponse(BaseModel):
    run_id: str
    status: str
    session_id: int
    knowledge_base_id: int
    user_message_id: int
    assistant_message_id: int | None
    answer: str | None
    error_code: str | None
    error_message: str | None
    source_evidence_ids: list[str]
    citation_refs: dict[str, str]
    selected_document_ids: list[int] | None
    selected_skill: str | None
    selected_document_versions: dict[str, int] | None
    result_kind: str
    result_data: dict | None
    task_spec: dict | None
    sources: list[dict]
    last_event_seq: int
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime


def _create_in_session(*, user_id: int, request: RunSubmitRequest):
    with SessionLocal() as db:
        return create_run(
            db, user_id=user_id, session_id=request.session_id,
            knowledge_base_id=request.knowledge_base_id, content=request.content,
            idempotency_key=request.idempotency_key,
            selected_document_ids=request.selected_document_ids,
            selected_skill=request.selected_skill,
        )


def _fail_schedule(run_id: str, code: str) -> str:
    with SessionLocal() as db:
        try:
            transition_run(db, run_id=run_id, target="failed", error_code=code,
                           error_message=_public_error_message("failed", code, "queued"))
        except InvalidRunTransition:
            # A concurrent cancellation already committed the sole terminal event.
            pass
        return db.get(AgentRun, run_id).status


@router.post("", response_model=RunSubmitResponse, status_code=status.HTTP_201_CREATED)
async def submit_run(
    request: RunSubmitRequest,
    response: Response,
    http_request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> RunSubmitResponse:
    """Persist first, then schedule once; a replay never starts work again."""
    try:
        run, deduplicated = await asyncio.to_thread(
            _create_in_session, user_id=current_user.id, request=request,
        )
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IdempotencyConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if deduplicated:
        response.status_code = status.HTTP_200_OK
    else:
        manager = getattr(http_request.app.state, "run_manager", None)
        try:
            if manager is None:
                raise RuntimeError("Run executor is unavailable")
            manager.schedule(run_id=run.id, user_id=run.user_id)
        except RunQueueFull:
            run.status = await asyncio.to_thread(_fail_schedule, run.id, "queue_full")
            manager.notify(run.id)
        except Exception as exc:
            logger.error("Run scheduling failed: %s", type(exc).__name__)
            run.status = await asyncio.to_thread(_fail_schedule, run.id, "scheduler_unavailable")
            if manager is not None:
                manager.notify(run.id)
    return RunSubmitResponse(
        run_id=run.id, status=run.status, session_id=run.session_id,
        knowledge_base_id=run.knowledge_base_id, user_message_id=run.user_message_id,
        deduplicated=deduplicated,
    )


def _cancel_in_session(*, user_id: int, run_id: str) -> tuple[str, bool]:
    with SessionLocal() as db:
        changed = request_cancel(db, user_id=user_id, run_id=run_id, finish=True)
        return get_owned_run(db, user_id=user_id, run_id=run_id).status, changed


@router.post("/{run_id}/cancel", response_model=RunCancelResponse)
async def cancel_run(
    run_id: str,
    http_request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> RunCancelResponse:
    """Commit a terminal cancellation before signalling the in-memory Task."""
    try:
        current_status, changed = await asyncio.to_thread(
            _cancel_in_session, user_id=current_user.id, run_id=run_id,
        )
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if changed:
        manager = getattr(http_request.app.state, "run_manager", None)
        if manager is not None:
            manager.notify(run_id)
            manager.cancel(run_id)
    return RunCancelResponse(run_id=run_id, status=current_status, cancel_requested=changed)


def _owned_detail(user_id: int, run_id: str) -> dict:
    with SessionLocal() as db:
        run = get_owned_run(db, user_id=user_id, run_id=run_id)
        message = db.get(ChatMessage, run.assistant_message_id) if run.assistant_message_id else None
        return {
            "run_id": run.id, "status": run.status, "session_id": run.session_id,
            "knowledge_base_id": run.knowledge_base_id,
            "user_message_id": run.user_message_id,
            "assistant_message_id": run.assistant_message_id,
            "answer": message.content if message and message.session_id == run.session_id else None,
            "error_code": run.error_code, "error_message": run.error_message,
            "source_evidence_ids": list(run.source_evidence_ids or []),
            "citation_refs": dict(run.citation_refs or {}),
            "selected_document_ids": run.selected_document_ids,
            "selected_skill": run.selected_skill,
            "selected_document_versions": run.selected_document_versions,
            "result_kind": run.result_kind or "answer",
            "result_data": run.result_data,
            "task_spec": run.task_spec,
            "sources": describe_run_sources(db, user_id=user_id,
                                            evidence_ids=run.source_evidence_ids or []),
            "last_event_seq": run.last_event_seq,
            "cancel_requested": run.cancel_requested_at is not None,
            "created_at": run.created_at, "started_at": run.started_at,
            "finished_at": run.finished_at, "updated_at": run.updated_at,
        }


@model_info_router.get("/model")
def get_agent_model_info(current_user: Annotated[User, Depends(get_current_user)]) -> dict:
    """Display the configured primary model, never the model used by an individual Run."""
    del current_user
    return {"name": get_settings().chat_model or "未配置"}


@router.get("/{run_id}", response_model=RunDetailResponse)
async def read_run(
    run_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> RunDetailResponse:
    try:
        detail = await asyncio.to_thread(_owned_detail, current_user.id, run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return RunDetailResponse(**detail)


def _export_in_session(user_id: int, run_id: str, export_format: str) -> str:
    with SessionLocal() as db:
        run = get_owned_run(db, user_id=user_id, run_id=run_id)
        if run.status not in {"completed", "partial_completed"} or run.assistant_message_id is None:
            raise HTTPException(status_code=409, detail="Run has no exportable final result")
        session = db.query(ChatSession.id).filter_by(id=run.session_id, user_id=user_id).one_or_none()
        message = db.query(ChatMessage).filter_by(id=run.assistant_message_id, session_id=run.session_id,
                                                   role="assistant").one_or_none()
        if session is None or message is None or (not message.content.strip() and not run.result_data):
            raise HTTPException(status_code=409, detail="Run has no exportable final result")
        if len(message.content) > 200_000 or run.result_kind not in {"answer", "summary", "extraction", "comparison", "analysis"}:
            raise HTTPException(status_code=409, detail="Run result cannot be exported")
        evidence_ids = list(dict.fromkeys(run.source_evidence_ids or []))
        mapping = dict(run.citation_refs or {})
        if len(evidence_ids) > 100 or set(mapping.values()) - set(evidence_ids):
            raise HTTPException(status_code=409, detail="Run sources cannot be verified")
        evidence = {row.id: row for row in db.query(AgentEvidence).filter(
            AgentEvidence.id.in_(evidence_ids), AgentEvidence.user_id == user_id,
            AgentEvidence.knowledge_base_id == run.knowledge_base_id).all()}
        if set(evidence_ids) != set(evidence):
            raise HTTPException(status_code=409, detail="Run sources cannot be verified")
        current = {row["evidence_id"]: row for row in describe_run_sources(db, user_id=user_id, evidence_ids=evidence_ids)}
        sources = [{"evidence_id": row.id, "document_id": row.document_id, "content_version": row.content_version,
                    "title": row.title, "status": current[row.id]["status"],
                    "start_page": current[row.id]["start_page"], "end_page": current[row.id]["end_page"]}
                   for evidence_id in evidence_ids for row in [evidence[evidence_id]]]
        partial = run.status == "partial_completed"
        if export_format == "csv":
            if run.result_kind not in {"extraction", "comparison"} or not run.result_data:
                raise HTTPException(status_code=422, detail="CSV is available only for table results")
            return csv_export(run.result_data, mapping, sources, partial=partial)
        return markdown_export(message.content, run.result_data, mapping, sources, partial=partial)


@router.get("/{run_id}/export")
async def export_run(run_id: str, current_user: Annotated[User, Depends(get_current_user)],
                     format: Literal["md", "csv"] = Query()) -> Response:
    try:
        content = await asyncio.to_thread(_export_in_session, current_user.id, run_id, format)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc
    media_type = "text/csv; charset=utf-8" if format == "csv" else "text/markdown; charset=utf-8"
    return Response(content=content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="deepdoc-{run_id}.{format}"',
                             "Cache-Control": "no-store"})


def _event_batch(user_id: int, run_id: str, after_seq: int):
    with SessionLocal() as db:
        run = get_owned_run(db, user_id=user_id, run_id=run_id)
        rows = list_owned_events(db, user_id=user_id, run_id=run_id,
                                 after_seq=after_seq, limit=500)
        return rows, run.status, run.last_event_seq


def _sse_event(event) -> str:
    data = {
        "run_id": event.run_id, "seq": event.seq, "type": event.event_type,
        "timestamp": event.created_at.isoformat(), "payload": event.payload,
    }
    return (f"id: {event.seq}\nevent: {event.event_type}\n"
            f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n")


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    request: Request,
    user_id: Annotated[int, Depends(get_stream_user_id)],
    after_seq: Annotated[int, Query(ge=0)] = 0,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """Subscribe before replay; PostgreSQL rows close the replay/live race."""
    if last_event_id is not None and not last_event_id.isdecimal():
        raise HTTPException(status_code=400, detail="Invalid Last-Event-ID")
    cursor = max(after_seq, int(last_event_id or 0))
    try:
        await asyncio.to_thread(_owned_detail, user_id, run_id)
    except RunNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    manager = getattr(request.app.state, "run_manager", None)

    async def generate():
        queue = manager.subscribe(run_id) if manager is not None else None
        highest = cursor
        try:
            while True:
                if await request.is_disconnected():
                    return
                try:
                    rows, run_status, last_seq = await asyncio.to_thread(
                        _event_batch, user_id, run_id, highest,
                    )
                except RunNotFound:
                    return  # Session was deleted while this connection was open.
                for event in rows:
                    if event.seq <= highest:
                        continue
                    highest = event.seq
                    yield _sse_event(event)
                    if event.event_type in {
                        "run_completed", "run_partial_completed", "run_failed",
                        "run_cancelled", "run_interrupted",
                    }:
                        return
                if len(rows) == 500:
                    continue
                if run_status not in {"pending", "running"} and highest >= last_seq:
                    return
                try:
                    if queue is None:
                        await asyncio.sleep(1)
                    else:
                        await asyncio.wait_for(queue.get(), timeout=10)
                except TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            if manager is not None and queue is not None:
                manager.unsubscribe(run_id, queue)

    return StreamingResponse(
        generate(), media_type="text/event-stream",
        headers={"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"},
    )
