"""Authenticated persistent chat-session API."""

import asyncio
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from langgraph.checkpoint.postgres import PostgresSaver
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.agent.history import describe_run_sources
from app.agent.runs import request_cancel
from app.db.models import (AgentEvidence, AgentRun, AgentRunEvent, ChatMessage, ChatQuery,
                           ChatSession, Document, QuerySource, User)
from app.db.models.agent_run import ACTIVE_RUN_STATUSES
from app.db.session import SessionLocal, get_db


router = APIRouter(prefix="/chat", tags=["chat"])
CHAT_TITLE_MAX_LENGTH = 120


class ChatSessionResponse(BaseModel):
    """Public representation of a user-owned chat session."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime


class ChatSessionTitleUpdate(BaseModel):
    """Validated title update for an owned chat session."""

    title: str = Field(max_length=CHAT_TITLE_MAX_LENGTH)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("title must not be blank")
        return normalized


class ChatMessageCreate(BaseModel):
    """The allowed fields for a message created in an owned chat session."""

    role: Literal["user"]
    content: str = Field(min_length=1)


class ChatMessageResponse(BaseModel):
    """Public representation of a persisted chat message."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class ChatQuestionRequest(BaseModel):
    """A validated question submitted to an owned chat session."""

    question: str = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("question must not be blank")
        return normalized


class QuerySourceResponse(BaseModel):
    """Public source metadata preserved for answer attribution."""

    citation_id: int
    document_id: int
    chunk_id: int
    chunk_order: int
    distance: float


class HistoricalSourceResponse(QuerySourceResponse):
    status: Literal["available", "source_deleted", "unverifiable"]


class ChatQuestionResponse(BaseModel):
    """A persisted grounded answer and its source attribution."""

    query_id: int
    assistant_message_id: int
    answer: str
    context_available: bool
    sources: list[QuerySourceResponse]
    citation_validation: dict[str, object]


def _owned_session(session: Session, current_user: User, session_id: int) -> ChatSession:
    """Load a chat session only when it belongs to the authenticated user."""

    chat_session = (
        session.query(ChatSession)
        .filter_by(id=session_id, user_id=current_user.id)
        .one_or_none()
    )
    if chat_session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
    return chat_session


@router.post("/sessions", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED)
def create_session(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> ChatSession:
    """Create a chat session owned by the authenticated user."""

    chat_session = ChatSession(user_id=current_user.id)
    session.add(chat_session)
    session.commit()
    session.refresh(chat_session)
    return chat_session


@router.get("/sessions", response_model=list[ChatSessionResponse])
def list_sessions(
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> list[ChatSession]:
    """List only chat sessions owned by the authenticated user."""

    return (
        session.query(ChatSession)
        .filter_by(user_id=current_user.id)
        .order_by(ChatSession.id.desc())
        .all()
    )


@router.get("/sessions/{session_id}", response_model=ChatSessionResponse)
def get_session(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> ChatSession:
    """Return one chat session owned by the authenticated user."""

    return _owned_session(session, current_user, session_id)


@router.patch("/sessions/{session_id}", response_model=ChatSessionResponse)
def update_session_title(
    session_id: int,
    request: ChatSessionTitleUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> ChatSession:
    """Rename one chat session owned by the authenticated user."""

    chat_session = _owned_session(session, current_user, session_id)
    chat_session.title = request.title
    chat_session.title_is_manual = True
    session.commit()
    session.refresh(chat_session)
    return chat_session


def _session_runs(user_id: int, session_id: int) -> list[tuple[str, str]]:
    with SessionLocal() as db:
        owned = db.query(ChatSession).filter_by(id=session_id, user_id=user_id).one_or_none()
        if owned is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        return [(row.id, row.status) for row in db.query(AgentRun).filter_by(session_id=session_id).all()]


def _cancel_for_session(user_id: int, run_id: str) -> None:
    with SessionLocal() as db:
        request_cancel(db, user_id=user_id, run_id=run_id, finish=True)


def _delete_session_transaction(user_id: int, session_id: int, expected_run_ids: set[str]) -> None:
    """Delete the LangGraph thread and SQL rows in the same PG transaction."""
    with SessionLocal() as db:
        try:
            chat_session = (db.query(ChatSession).filter_by(id=session_id, user_id=user_id)
                            .with_for_update().one_or_none())
            if chat_session is None:
                raise HTTPException(status_code=404, detail="Chat session not found")
            runs = db.query(AgentRun).filter_by(session_id=session_id).all()
            if {run.id for run in runs} != expected_run_ids:
                raise HTTPException(status_code=409, detail="Session changed during deletion; retry")
            if any(run.status in ACTIVE_RUN_STATUSES for run in runs):
                raise HTTPException(status_code=409, detail="Session still has an active Run")
            cited_ids = set().union(*(set(run.source_evidence_ids or []) for run in runs)) if runs else set()
            # Use the official checkpointer on SQLAlchemy's psycopg connection so
            # checkpoint deletion rolls back if the session deletion fails.
            if db.execute(text("SELECT to_regclass('public.checkpoints')")).scalar() is not None:
                connection = db.connection().connection.driver_connection
                PostgresSaver(connection).delete_thread(f"user-{user_id}-chat-{session_id}")
            db.delete(chat_session)
            db.flush()
            for evidence_id in cited_ids:
                shared = db.query(AgentRun.id).filter(
                    AgentRun.user_id == user_id,
                    AgentRun.source_evidence_ids.contains([evidence_id]),
                ).first()
                if shared is None:
                    db.query(AgentEvidence).filter_by(id=evidence_id, user_id=user_id).delete()
            db.commit()
        except Exception:
            db.rollback()
            raise


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: int,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    """Cancel active work, then remove one session and its checkpoint atomically."""
    runs = await asyncio.to_thread(_session_runs, current_user.id, session_id)
    manager = getattr(request.app.state, "run_manager", None)
    for run_id, run_status in runs:
        if run_status not in ACTIVE_RUN_STATUSES:
            continue
        await asyncio.to_thread(_cancel_for_session, current_user.id, run_id)
        if manager is not None:
            manager.notify(run_id)
            manager.cancel(run_id)
    if manager is not None:
        active_tasks = [manager.tasks[run_id] for run_id, _ in runs
                        if run_id in manager.tasks and not manager.tasks[run_id].done()]
        if active_tasks:
            _, pending = await asyncio.wait(active_tasks, timeout=5)
            if pending:
                raise HTTPException(status_code=409, detail="Run is stopping; retry session deletion")
    await asyncio.to_thread(_delete_session_transaction, current_user.id, session_id,
                            {run_id for run_id, _ in runs})


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_message(
    session_id: int,
    request: ChatMessageCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> ChatMessage:
    """Persist a message in a chat session owned by the authenticated user."""

    chat_session = _owned_session(session, current_user, session_id)
    message = ChatMessage(
        session_id=chat_session.id,
        role=request.role,
        content=request.content,
    )
    session.add(message)
    session.commit()
    session.refresh(message)
    return message


@router.get("/sessions/{session_id}/messages", response_model=list[ChatMessageResponse])
def list_messages(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> list[ChatMessage]:
    """List messages from one chat session owned by the authenticated user."""

    chat_session = _owned_session(session, current_user, session_id)
    return (
        session.query(ChatMessage)
        .filter_by(session_id=chat_session.id)
        .order_by(ChatMessage.id.asc())
        .all()
    )


@router.get("/sessions/{session_id}/history")
def get_session_history(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> dict:
    """Restore persisted turns, safe event metadata and current source status."""
    chat_session = _owned_session(session, current_user, session_id)
    messages = (session.query(ChatMessage).filter_by(session_id=session_id)
                .order_by(ChatMessage.id).all())
    runs = (session.query(AgentRun).filter_by(session_id=session_id)
            .order_by(AgentRun.created_at, AgentRun.id).all())
    legacy_queries = (session.query(ChatQuery).filter_by(session_id=session_id)
                      .order_by(ChatQuery.id).all())
    return {
        "session_id": chat_session.id,
        "title": chat_session.title,
        "messages": [{"id": row.id, "role": row.role, "content": row.content,
                      "created_at": row.created_at} for row in messages],
        "runs": [{
            "run_id": run.id, "status": run.status, "knowledge_base_id": run.knowledge_base_id,
            "user_message_id": run.user_message_id,
            "assistant_message_id": run.assistant_message_id,
            "answer": (session.get(ChatMessage, run.assistant_message_id).content
                       if run.assistant_message_id else None),
            "error_code": run.error_code, "error_message": run.error_message,
            "created_at": run.created_at,
            "citation_refs": dict(run.citation_refs or {}),
            "selected_document_ids": run.selected_document_ids,
            "selected_skill": run.selected_skill,
            "selected_document_versions": run.selected_document_versions,
            "result_kind": run.result_kind or "answer",
            "result_data": run.result_data,
            "task_spec": run.task_spec,
            "sources": describe_run_sources(session, user_id=current_user.id,
                                            evidence_ids=run.source_evidence_ids or []),
            "events": [{"seq": event.seq, "type": event.event_type,
                        "timestamp": event.created_at, "payload": event.payload}
                       for event in session.query(AgentRunEvent).filter_by(run_id=run.id)
                       .order_by(AgentRunEvent.seq).all()],
        } for run in runs],
        "legacy_queries": [{
            "query_id": query.id, "status": query.status,
            "user_message_id": query.user_message_id,
            "assistant_message_id": query.assistant_message_id,
            "sources": [{"citation_id": source.citation_id,
                         "document_id": source.document_id,
                         "status": ("source_deleted" if source.source_deleted or
                                    session.get(Document, source.document_id) is None else
                                    "unverifiable")}
                        for source in query.sources],
        } for query in legacy_queries],
    }


@router.get("/queries/{query_id}/sources", response_model=list[HistoricalSourceResponse])
def list_query_sources(
    query_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> list[HistoricalSourceResponse]:
    """Restore old citation metadata without exposing deleted source text."""

    query = (session.query(ChatQuery).join(ChatSession, ChatQuery.session_id == ChatSession.id)
             .filter(ChatQuery.id == query_id, ChatSession.user_id == current_user.id).one_or_none())
    if query is None:
        raise HTTPException(status_code=404, detail="Query not found")
    rows = (session.query(QuerySource, Document)
            .outerjoin(Document, QuerySource.document_id == Document.id)
            .filter(QuerySource.query_id == query.id)
            .order_by(QuerySource.citation_id).all())
    return [HistoricalSourceResponse(
        citation_id=source.citation_id, document_id=source.document_id,
        chunk_id=source.chunk_id, chunk_order=source.chunk_order, distance=source.distance,
        status=("source_deleted" if source.source_deleted or document is None else
                "unverifiable" if document.user_id != current_user.id or document.status != "ready" else
                "available"),
    ) for source, document in rows]


@router.post(
    "/sessions/{session_id}/questions",
    response_model=ChatQuestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_question(
    session_id: int,
    current_user: Annotated[User, Depends(get_current_user)],
    session: Annotated[Session, Depends(get_db)],
) -> None:
    """Keep the old route explicit while all new turns use Agent Runs."""
    _owned_session(session, current_user, session_id)
    raise HTTPException(status_code=status.HTTP_410_GONE,
                        detail="Use /agent/runs for document questions")


__all__ = [
    "ChatMessageCreate",
    "ChatMessageResponse",
    "ChatQuestionRequest",
    "ChatQuestionResponse",
    "ChatSessionResponse",
    "ChatSessionTitleUpdate",
    "QuerySourceResponse",
    "router",
]
