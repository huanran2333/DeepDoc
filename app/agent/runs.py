"""Transactional Agent Run storage shared by submission and execution."""

import hashlib
import json
import re
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (AgentEvidence, AgentRun, AgentRunEvent, ChatMessage, ChatSession,
                           Document, DocumentContentVersion, KnowledgeBase)
from app.db.models.agent_run import ACTIVE_RUN_STATUSES, RUN_STATUSES, TERMINAL_RUN_STATUSES


class RunNotFound(Exception):
    pass


class RunConflict(Exception):
    pass


class IdempotencyConflict(RunConflict):
    pass


class InvalidRunTransition(RunConflict):
    pass


TRANSITIONS = {
    "pending": frozenset({"running", "failed", "cancelled", "interrupted"}),
    "running": frozenset({"completed", "partial_completed", "failed", "cancelled", "interrupted"}),
}
_EVENT_TYPES = frozenset({"progress", "text_delta", "evidence_delivered"})
_PAYLOAD_KEYS = frozenset({"phase", "tool", "status", "code", "count",
                           "elapsed_ms", "input_tokens", "output_tokens", "total_tokens"})
_SAFE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_TOOL_PHASES = frozenset({"tool_started", "tool_completed", "tool_failed"})
_TOOL_INPUT_NUMBERS = frozenset({"document_id", "offset", "limit", "top_k", "start_line",
                                 "max_lines", "start_char", "max_chars"})
_TOOL_OUTPUT_NUMBERS = frozenset({"document_id", "count", "total_lines",
                                  "lines_read", "start_line", "end_line", "start_char",
                                  "end_char", "next_start_char", "next_offset",
                                  "content_version", "total_chars"})


def _safe_tool_progress(payload: dict, question: str) -> bool:
    if set(payload) != {"phase", "tool", "call_ref", "input"} and set(payload) != {
        "phase", "tool", "call_ref", "elapsed_ms", "output"
    }:
        return False
    if payload["phase"] not in _TOOL_PHASES or not isinstance(payload["tool"], str):
        return False
    if len(payload["tool"]) > 80 or not _SAFE_NAME.fullmatch(payload["tool"]):
        return False
    if not isinstance(payload["call_ref"], str) or not re.fullmatch(r"[0-9a-f]{16}", payload["call_ref"]):
        return False
    if payload["phase"] == "tool_started":
        values = payload["input"]
        if not isinstance(values, dict) or len(values) > 12:
            return False
        for key, value in values.items():
            if key in _TOOL_INPUT_NUMBERS:
                if type(value) is not int or not 0 <= value <= 1_000_000:
                    return False
            elif key in {"query", "text"}:
                if not isinstance(value, str) or not 0 < len(value) <= 120 or value not in question:
                    return False
            else:
                return False
    else:
        if payload["elapsed_ms"] is not None and (
            type(payload["elapsed_ms"]) is not int or not 0 <= payload["elapsed_ms"] <= 3_600_000
        ):
            return False
        values = payload["output"]
        if not isinstance(values, dict) or len(values) > 18:
            return False
        for key, value in values.items():
            if key in _TOOL_OUTPUT_NUMBERS:
                if type(value) is not int or not 0 <= value <= 1_000_000:
                    return False
            elif key in {"has_more", "truncated", "partial_line", "repeat_blocked"}:
                if type(value) is not bool:
                    return False
            elif key == "error":
                if value != "tool_error":
                    return False
            elif key == "document_ids":
                if not isinstance(value, list) or len(value) > 5 or any(type(item) is not int or item < 0 for item in value):
                    return False
            elif key == "evidence_ids":
                if not isinstance(value, list) or len(value) > 5 or any(
                    not isinstance(item, str) or not re.fullmatch(r"[0-9a-f-]{36}", item, re.IGNORECASE)
                    for item in value
                ):
                    return False
            elif key == "preview_items":
                if not isinstance(value, list) or len(value) > 5:
                    return False
                for item in value:
                    if not isinstance(item, dict) or not set(item) <= {"evidence_id", "document_id", "start_page", "end_page", "distance"}:
                        return False
                    if not isinstance(item.get("evidence_id"), str) or not re.fullmatch(r"[0-9a-f-]{36}", item["evidence_id"], re.IGNORECASE):
                        return False
                    if any(type(item[field]) is not int or not 1 <= item[field] <= 1_000_000
                           for field in ("document_id", "start_page", "end_page") if field in item):
                        return False
                    if "distance" in item and (type(item["distance"]) not in {int, float} or not 0 <= item["distance"] <= 1_000_000):
                        return False
            else:
                return False
    return True


def _safe_evidence_delivery(payload: dict) -> bool:
    if set(payload) != {"call_ref", "tool_call_id", "evidence_id", "citation_ref",
                        "document_id", "content_version", "start_char", "end_char",
                        "start_page", "end_page"}:
        return False
    if (not isinstance(payload["call_ref"], str)
            or not re.fullmatch(r"[0-9a-f]{16}", payload["call_ref"])
            or not isinstance(payload["tool_call_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", payload["tool_call_id"])
            or not isinstance(payload["evidence_id"], str)
            or not re.fullmatch(r"[0-9a-f-]{36}", payload["evidence_id"], re.I)
            or not isinstance(payload["citation_ref"], str)
            or not (re.fullmatch(r"\[[1-9][0-9]*\]", payload["citation_ref"])
                    or re.fullmatch(r"\[[0-9a-f]{16}:[1-9][0-9]*\]", payload["citation_ref"]))):
        return False
    if any(type(payload[key]) is not int or not 0 <= payload[key] <= 1_000_000_000
           for key in ("document_id", "content_version", "start_char", "end_char")):
        return False
    if payload["document_id"] < 1 or payload["content_version"] < 1 or (
            payload["start_char"] >= payload["end_char"]):
        return False
    return all(payload[key] is None or (type(payload[key]) is int and 1 <= payload[key] <= 1_000_000)
               for key in ("start_page", "end_page"))


def _request_hash(content: str, knowledge_base_id: int,
                  selected_document_ids: list[int] | None = None,
                  selected_skill: str | None = None) -> str:
    payload = [content, knowledge_base_id]
    if selected_document_ids is not None:
        payload.append(selected_document_ids)
    if selected_skill is not None:
        payload.append({"selected_skill": selected_skill})
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _append_locked(db: Session, run: AgentRun, event_type: str, payload: dict | None = None) -> AgentRunEvent:
    """Caller holds a PostgreSQL row lock on this Run until commit."""
    run.last_event_seq += 1
    event = AgentRunEvent(run_id=run.id, seq=run.last_event_seq, event_type=event_type, payload=payload or {})
    db.add(event)
    return event


def _terminal_sources_current(db: Session, run: AgentRun, evidence_ids: list[str],
                              result_data: dict | None) -> bool:
    """Lock every result dependency before publishing a terminal success.

    Worker publication and deletion both update/lock Document rows. Locks are
    acquired in document ID order, after the Run row and before writing the
    assistant message; no model or network work takes place under these locks.
    """
    # Selection is an access ceiling. Only documents actually used by the
    # result (or a separately trusted legacy specification) are dependencies.
    selected = ({int(key): value for key, value in run.selected_document_versions.items()}
                if run.selected_document_versions is not None else None)
    expected: dict[int, int] = {}
    for key, value in (run.task_spec or {}).get("target_versions", {}).items():
        document_id = int(key)
        if type(value) is not int or (document_id in expected and expected[document_id] != value):
            return False
        expected[document_id] = value
    if result_data is not None:
        for row in result_data.get("coverage", []):
            if not isinstance(row, dict) or type(row.get("document_id")) is not int:
                return False
            document_id, version = row["document_id"], row.get("content_version")
            if type(version) is not int or (document_id in expected and expected[document_id] != version):
                return False
            expected[document_id] = version
    evidence_rows = (db.query(AgentEvidence).filter(AgentEvidence.id.in_(evidence_ids)).all()
                     if evidence_ids else [])
    if len(evidence_rows) != len(evidence_ids):
        return False
    for row in evidence_rows:
        if (row.user_id != run.user_id or row.knowledge_base_id != run.knowledge_base_id
                or (row.document_id in expected and expected[row.document_id] != row.content_version)):
            return False
        expected[row.document_id] = row.content_version
    if selected is not None and any(
        document_id not in selected or selected[document_id] != version
        for document_id, version in expected.items()
    ):
        return False
    if not expected:
        return True  # A verified, non-document virtual-file answer.
    documents = (db.query(Document).filter(Document.id.in_(sorted(expected)))
                 .order_by(Document.id).with_for_update().all())
    if len(documents) != len(expected):
        return False
    for document in documents:
        if (document.user_id != run.user_id or
                document.knowledge_base_id != run.knowledge_base_id or
                document.status != "ready" or
                document.content_version != expected[document.id]):
            return False
    for row in evidence_rows:
        body = (db.query(DocumentContentVersion.extracted_text)
                .filter_by(document_id=row.document_id, version=row.content_version)
                .scalar())
        if body is None or body[row.start_char:row.end_char] != row.quote:
            return False
    return True


def create_run(
    db: Session, *, user_id: int, session_id: int, knowledge_base_id: int,
    content: str, idempotency_key: str,
    selected_document_ids: list[int] | None = None,
    selected_skill: str | None = None,
) -> tuple[AgentRun, bool]:
    """Atomically create a pending Run, one user message and its first event.

    The ChatSession row lock serializes submissions to one Thread. The two
    database unique constraints remain the final guard against other writers.
    """
    content = content.strip()
    idempotency_key = idempotency_key.strip()
    from app.agent.skills import validate_skill_id
    validate_skill_id(selected_skill)
    if not content or len(content) > 20_000 or not 0 < len(idempotency_key) <= 128:
        raise ValueError("Invalid Run submission")
    if selected_document_ids is not None:
        if not selected_document_ids or len(selected_document_ids) > 100 or any(
            type(value) is not int or value <= 0 for value in selected_document_ids
        ):
            raise ValueError("Invalid selected document set")
        selected_document_ids = sorted(set(selected_document_ids))
        if len(selected_document_ids) > 20:
            raise ValueError("Select no more than 20 distinct documents")
    fingerprint = _request_hash(content, knowledge_base_id, selected_document_ids, selected_skill)
    try:
        owned_session = (
            db.query(ChatSession).filter_by(id=session_id, user_id=user_id)
            .with_for_update().one_or_none()
        )
        if owned_session is None:
            raise RunNotFound("Chat session not found")
        existing = db.query(AgentRun).filter_by(
            session_id=session_id, idempotency_key=idempotency_key,
        ).one_or_none()
        if existing is not None:
            if existing.request_hash != fingerprint:
                raise IdempotencyConflict("Idempotency key belongs to a different request")
            db.commit()
            return existing, True
        if db.query(KnowledgeBase).filter_by(id=knowledge_base_id, user_id=user_id).with_for_update().one_or_none() is None:
            raise RunNotFound("Knowledge base not found")
        selected_versions = None
        if selected_document_ids is not None:
            # Lock in ID order: a concurrent Worker publication or deletion
            # cannot change one selected version midway through this snapshot.
            documents = (db.query(Document).filter(
                Document.id.in_(selected_document_ids), Document.user_id == user_id,
                Document.knowledge_base_id == knowledge_base_id,
                Document.status == "ready",
            ).order_by(Document.id).with_for_update().all())
            if len(documents) != len(selected_document_ids):
                raise RunNotFound("Selected document is unavailable")
            current = {doc.id: doc.content_version for doc in documents}
            published = {row[0] for row in db.query(DocumentContentVersion.document_id).join(
                Document, Document.id == DocumentContentVersion.document_id).filter(
                DocumentContentVersion.document_id.in_(selected_document_ids),
                DocumentContentVersion.version == Document.content_version,
                DocumentContentVersion.extracted_text.is_not(None),
            ).all()}
            if published != set(selected_document_ids):
                raise RunNotFound("Selected document has no published body")
            selected_versions = {str(doc_id): version for doc_id, version in current.items()}
        if db.query(AgentRun.id).filter(
            AgentRun.session_id == session_id, AgentRun.status.in_(ACTIVE_RUN_STATUSES),
        ).first() is not None:
            raise RunConflict("Chat session already has an active Run")

        if (not owned_session.title_is_manual and
                db.query(ChatMessage.id).filter_by(session_id=session_id).first() is None):
            owned_session.title = " ".join(content.split())[:120]

        message = ChatMessage(session_id=session_id, role="user", content=content)
        db.add(message)
        db.flush()
        run = AgentRun(
            id=str(uuid4()), user_id=user_id, session_id=session_id,
            knowledge_base_id=knowledge_base_id, user_message_id=message.id,
            idempotency_key=idempotency_key, request_hash=fingerprint,
            status="pending", last_event_seq=0,
            selected_document_ids=selected_document_ids,
            selected_skill=selected_skill,
            selected_document_versions=selected_versions,
            # The Deep Agent chooses the result shape during execution. Keep
            # pending Runs neutral instead of guessing from the user's text.
            result_kind="answer",
        )
        db.add(run)
        db.flush()
        _append_locked(db, run, "run_created", {"status": "pending"})
        db.commit()
        return run, False
    except IntegrityError as exc:
        db.rollback()
        # A concurrent identical insert can only be a replay, never a second Run.
        existing = db.query(AgentRun).filter_by(
            session_id=session_id, user_id=user_id, idempotency_key=idempotency_key,
        ).one_or_none()
        if existing is not None:
            if existing.request_hash != fingerprint:
                raise IdempotencyConflict("Idempotency key belongs to a different request") from exc
            return existing, True
        if db.query(KnowledgeBase).filter_by(id=knowledge_base_id, user_id=user_id).one_or_none() is None:
            raise RunNotFound("Knowledge base not found") from exc
        raise RunConflict("Chat session already has an active Run") from exc
    except Exception:
        db.rollback()
        raise


def get_owned_run(db: Session, *, user_id: int, run_id: str) -> AgentRun:
    run = db.query(AgentRun).filter_by(id=run_id, user_id=user_id).one_or_none()
    if run is None:
        raise RunNotFound("Run not found")
    return run


def list_owned_events(
    db: Session, *, user_id: int, run_id: str, after_seq: int = 0, limit: int = 500,
) -> list[AgentRunEvent]:
    get_owned_run(db, user_id=user_id, run_id=run_id)
    if after_seq < 0 or not 1 <= limit <= 500:
        raise ValueError("Invalid event cursor")
    return (
        db.query(AgentRunEvent).filter(AgentRunEvent.run_id == run_id, AgentRunEvent.seq > after_seq)
        .order_by(AgentRunEvent.seq).limit(limit).all()
    )


def append_event(db: Session, *, run_id: str, event_type: str, payload: dict | None = None) -> AgentRunEvent:
    """Persist safe progress metadata, with a Run-local sequence under row lock."""
    payload = payload or {}
    if event_type not in _EVENT_TYPES or not isinstance(payload, dict):
        raise ValueError("Unsupported Run event")
    if event_type == "text_delta":
        if set(payload) != {"text"} or not isinstance(payload["text"], str) or not 1 <= len(payload["text"]) <= 2048:
            raise ValueError("Invalid text delta")
    elif event_type == "evidence_delivered":
        if not _safe_evidence_delivery(payload):
            raise ValueError("Unsafe Evidence delivery event")
    elif event_type == "progress" and payload.get("phase") in _TOOL_PHASES and "call_ref" in payload:
        if len(json.dumps(payload, ensure_ascii=False)) > 4096:
            raise ValueError("Unsafe Run event payload")
    elif (not set(payload) <= _PAYLOAD_KEYS or any(
            (key in {"count", "elapsed_ms", "input_tokens", "output_tokens", "total_tokens"}
             and (type(value) is not int or not 0 <= value <= 10_000_000))
            or (key not in {"count", "elapsed_ms", "input_tokens", "output_tokens", "total_tokens"}
                and (not isinstance(value, str) or len(value) > 80
                                    or not _SAFE_NAME.fullmatch(value)))
            for key, value in payload.items()
    )):
        raise ValueError("Unsafe Run event payload")
    try:
        run = db.query(AgentRun).filter_by(id=run_id).with_for_update().one_or_none()
        if run is None:
            raise RunNotFound("Run not found")
        if run.status in TERMINAL_RUN_STATUSES:
            raise InvalidRunTransition("Cannot append progress after a terminal event")
        if event_type == "progress" and payload.get("phase") in _TOOL_PHASES and "call_ref" in payload:
            question = db.get(ChatMessage, run.user_message_id).content
            if not _safe_tool_progress(payload, question):
                raise ValueError("Unsafe tool progress payload")
        event = _append_locked(db, run, event_type, payload)
        db.commit()
        return event
    except Exception:
        db.rollback()
        raise


def claim_run(db: Session, *, run_id: str) -> bool:
    """Atomically claim only a still-pending, uncancelled Run."""
    try:
        now = datetime.now(timezone.utc)
        claimed = db.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status == "pending",
                   AgentRun.cancel_requested_at.is_(None))
            .values(status="running", started_at=now, updated_at=now)
            .returning(AgentRun.id)
        ).scalar_one_or_none()
        if claimed is None:
            db.commit()
            return False
        run = db.query(AgentRun).filter_by(id=run_id).with_for_update().one()
        _append_locked(db, run, "run_running", {"status": "running"})
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise


def request_cancel(db: Session, *, user_id: int, run_id: str, finish: bool = False) -> bool:
    """Set the cancellation marker; optionally finish atomically for the HTTP API."""
    try:
        run = db.query(AgentRun).filter_by(id=run_id, user_id=user_id).with_for_update().one_or_none()
        if run is None:
            raise RunNotFound("Run not found")
        if run.status in TERMINAL_RUN_STATUSES:
            db.commit()
            return False
        changed = run.cancel_requested_at is None
        if changed:
            run.cancel_requested_at = datetime.now(timezone.utc)
            _append_locked(db, run, "cancel_requested", {"status": run.status})
        if finish:
            run.status = "cancelled"
            run.finished_at = datetime.now(timezone.utc)
            _append_locked(db, run, "run_cancelled", {"status": "cancelled"})
        db.commit()
        return changed or finish
    except Exception:
        db.rollback()
        raise


def transition_run(
    db: Session, *, run_id: str, target: str,
    error_code: str | None = None, error_message: str | None = None,
    assistant_message_id: int | None = None, assistant_content: str | None = None,
    source_evidence_ids: list[str] | None = None,
    citation_refs: dict[str, str] | None = None,
    result_kind: str | None = None, result_data: dict | None = None,
) -> bool:
    """Change state and write its event atomically; only the first terminal wins."""
    if target not in RUN_STATUSES or target == "pending":
        raise ValueError("Invalid target Run status")
    if error_code is not None and (len(error_code) > 80 or not _SAFE_NAME.fullmatch(error_code)):
        raise ValueError("Invalid public error code")
    if error_message is not None and (len(error_message) > 512 or "\n" in error_message):
        raise ValueError("Invalid public error message")
    if assistant_content is not None and (target not in {"completed", "partial_completed"}
                                          or not assistant_content.strip()):
        raise ValueError("Assistant content requires a successful terminal status")
    if source_evidence_ids is not None:
        if target not in {"completed", "partial_completed"} or len(source_evidence_ids) > 100:
            raise ValueError("Verified sources require a successful terminal status")
        try:
            source_evidence_ids = list(dict.fromkeys(str(UUID(value)) for value in source_evidence_ids))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid evidence ID") from exc
    if citation_refs is not None:
        if target not in {"completed", "partial_completed"} or len(citation_refs) > 100:
            raise ValueError("Verified citations require a successful terminal status")
        if source_evidence_ids is None or any(
            not (re.fullmatch(r"\[[1-9][0-9]*\]", marker)
                 or re.fullmatch(r"\[[0-9a-f]{16}:[1-9][0-9]*\]", marker, re.IGNORECASE))
            or evidence_id not in source_evidence_ids
            for marker, evidence_id in citation_refs.items()
        ):
            raise ValueError("Citation mapping must reference verified Run sources")
    if result_kind is not None:
        if result_kind not in {"answer", "summary", "extraction", "comparison", "analysis"}:
            raise ValueError("Invalid result kind")
        if target not in {"completed", "partial_completed"}:
            raise ValueError("Structured results require a successful terminal status")
        if result_data is not None and not isinstance(result_data, dict):
            raise ValueError("Invalid structured result data")
    try:
        run = db.query(AgentRun).filter_by(id=run_id).with_for_update().one_or_none()
        if run is None:
            raise RunNotFound("Run not found")
        if run.status == target and target in TERMINAL_RUN_STATUSES:
            db.commit()
            return False
        if target not in TRANSITIONS.get(run.status, ()):
            raise InvalidRunTransition(f"Cannot change Run from {run.status} to {target}")
        if run.cancel_requested_at is not None and target in {"completed", "partial_completed"}:
            raise InvalidRunTransition("Cancelled Run cannot complete successfully")
        if target in {"completed", "partial_completed"} and not _terminal_sources_current(
            db, run, source_evidence_ids or [], result_data,
        ):
            target = "failed"
            error_code = "source_version_changed"
            error_message = "Document source changed before the Run result could be saved."
            assistant_content = None
            source_evidence_ids = None
            citation_refs = None
            result_kind = None
            result_data = None
        if assistant_message_id is not None:
            message = db.query(ChatMessage).filter_by(
                id=assistant_message_id, session_id=run.session_id, role="assistant",
            ).one_or_none()
            if message is None:
                raise RunNotFound("Assistant message not found in Run session")
            run.assistant_message_id = message.id
        if assistant_content is not None:
            message = ChatMessage(session_id=run.session_id, role="assistant", content=assistant_content)
            db.add(message)
            db.flush()
            run.assistant_message_id = message.id
        if source_evidence_ids is not None:
            run.source_evidence_ids = source_evidence_ids
        if citation_refs is not None:
            run.citation_refs = citation_refs
        if result_kind is not None:
            run.result_kind = result_kind
            run.result_data = result_data
        run.status = target
        now = datetime.now(timezone.utc)
        if target == "running":
            run.started_at = now
        else:
            run.finished_at = now
            run.error_code = error_code
            run.error_message = error_message
        _append_locked(db, run, f"run_{target}", {"status": target, **({"code": error_code} if error_code else {})})
        db.commit()
        return True
    except Exception:
        db.rollback()
        raise
