"""Independent, restartable document processor. Never executes Agent Runs."""

from __future__ import annotations

import argparse
import hashlib
from itertools import islice
import logging
import os
import signal
import time
from uuid import UUID
from threading import Event, Thread, current_thread, main_thread
from collections.abc import Iterable
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from psycopg import Error as PsycopgError, OperationalError as PsycopgOperationalError
from alembic.config import Config
from alembic.script import ScriptDirectory

from app.config import get_settings
from app.db.models import Document, DocumentContentVersion, DocumentProcessingAttempt
from app.db.session import SessionLocal
from app.document_jobs import Claim, LeaseLost, claim_next, fail_claim, publish_claim, recover_expired, renew, request_fingerprint, touch_worker
from app.document_processing import prepare_document_version
from app.embeddings import EmbeddingServiceError, EmbeddingValidationError
from app.agent.trace_v3_embedding import embedding_scope
from app.extraction import ExtractionError
from app.storage import ensure_storage_root, stored_document_path

logger = logging.getLogger(__name__)

RETRYABLE_SQLSTATES = {"55P03", "57P01", "53300"}  # lock timeout, shutdown, connection capacity


def _retryable_database_error(exc: BaseException) -> bool:
    """Retry transport failures and PostgreSQL transaction aborts, not every SQL error."""
    if isinstance(exc, DBAPIError) and exc.connection_invalidated:
        return True
    original = exc.orig if isinstance(exc, DBAPIError) else exc
    if not isinstance(original, PsycopgError):
        return False
    sqlstate = original.sqlstate
    if sqlstate is None:
        return isinstance(original, PsycopgOperationalError)
    return bool(sqlstate and (sqlstate.startswith(("08", "40")) or sqlstate in RETRYABLE_SQLSTATES))


def _published_version(claim: Claim) -> int | None:
    """Resolve a possibly lost COMMIT acknowledgement on a fresh connection."""
    with SessionLocal() as session:
        job = session.get(DocumentProcessingAttempt, claim.attempt_id)
        if job is None or job.status != "succeeded" or job.published_content_version is None:
            return None
        published_body = session.scalar(select(DocumentContentVersion.id).where(
            DocumentContentVersion.document_id == claim.document_id,
            DocumentContentVersion.version == job.published_content_version,
        ))
        if published_body is None:
            return None
        return job.published_content_version


def wait_for_document_schema(*, timeout_seconds: int = 120) -> None:
    """The backend owns Alembic upgrades; the worker waits for that DB head."""
    root = Path(__file__).resolve().parent.parent
    expected = ScriptDirectory.from_config(Config(str(root / "alembic.ini"))).get_current_head()
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with SessionLocal() as session:
                if session.scalar(text("SELECT version_num FROM alembic_version")) == expected:
                    return
        except SQLAlchemyError:
            pass  # PostgreSQL is starting or the API is still applying migrations.
        time.sleep(2)
    raise RuntimeError("Document worker cannot start: application database migration is not ready")


class ProcessingConfigurationChanged(ValueError):
    """A queued task's indexing profile differs from this worker's configuration."""


def _snapshot(claim: Claim) -> tuple[str, bytes]:
    with SessionLocal() as session:
        document = session.scalar(select(Document).where(Document.id == claim.document_id))
        if document is None or document.content_version != claim.input_version:
            raise LeaseLost("Document changed or was deleted")
        job = session.get(DocumentProcessingAttempt, claim.attempt_id)
        if job is None or request_fingerprint(
            job.operation, None if job.operation == "upload" else document.id,
            document.sha256_digest, document.original_filename if job.operation == "upload" else "",
        ) != job.request_hash:
            raise ProcessingConfigurationChanged("Queued indexing configuration changed")
        content_type, path = document.content_type, document.storage_path
    data = stored_document_path(get_settings().document_storage_path, path).read_bytes()
    if hashlib.sha256(data).hexdigest() != claim.input_digest:
        raise ValueError("Stored document checksum changed")
    return content_type, data


def _heartbeat(claim: Claim, stop: Event, lost: Event) -> None:
    while not stop.wait(get_settings().document_job_heartbeat_seconds):
        try:
            with SessionLocal.begin() as session:
                touch_worker(session, claim.worker_id)
                if not renew(session, claim):
                    lost.set()
                    return
        except Exception:
            logger.exception("Document task heartbeat failed: %s", claim.attempt_id)
            lost.set()
            return


def execute_claim(claim: Claim) -> None:
    stop, lost = Event(), Event()
    heartbeat = Thread(target=_heartbeat, args=(claim, stop, lost), daemon=True)
    heartbeat.start()
    try:
        content_type, data = _snapshot(claim)
        def set_phase(phase: str) -> None:
            if lost.is_set():
                raise LeaseLost("Document task heartbeat lost")
            with SessionLocal.begin() as session:
                if not renew(session, claim, phase=phase):
                    raise LeaseLost("Document task lease expired during processing")

        with embedding_scope(task_id=str(claim.attempt_id), document_id=claim.document_id,
                             generation=claim.generation):
            prepared = prepare_document_version(
                content_type, data,
                chunk_size=get_settings().chunk_size_chars,
                overlap=get_settings().chunk_overlap_chars,
                on_phase=set_phase,
            )
        if lost.is_set():
            raise LeaseLost("Document task heartbeat lost")
        set_phase("finalizing")
        # Catch a missing or changed upload before attempting publication. The
        # Document row lock in publish_claim serializes API deletion afterward.
        _snapshot(claim)
        with SessionLocal.begin() as session:
            version = publish_claim(session, claim, prepared)
        logger.info("Document task published: task=%s version=%d", claim.attempt_id, version)
    except LeaseLost:
        logger.info("Document task no longer owned: %s", claim.attempt_id)
    except Exception as exc:
        database_error = isinstance(exc, (DBAPIError, PsycopgError))
        if database_error:
            try:
                published = _published_version(claim)
            except Exception:
                # Database outage: do not invent a failure. The lease will expire
                # and another worker will reconcile the committed task or retry it.
                logger.warning("Document task outcome unconfirmed; awaiting lease recovery: %s", claim.attempt_id)
                return
            if published is not None:
                logger.info("Document task publication confirmed after lost acknowledgement: task=%s version=%d",
                            claim.attempt_id, published)
                return
        transient = (isinstance(exc, (EmbeddingServiceError, TimeoutError, OSError))
                     or (database_error and _retryable_database_error(exc)))
        code = ("file_missing" if isinstance(exc, FileNotFoundError) else
                "configuration_changed" if isinstance(exc, ProcessingConfigurationChanged) else
                "checksum_mismatch" if isinstance(exc, ValueError) and not isinstance(exc, EmbeddingValidationError) else
                "extraction_failed" if isinstance(exc, ExtractionError) else
                "embedding_invalid" if isinstance(exc, EmbeddingValidationError) else
                "embedding_unavailable" if isinstance(exc, EmbeddingServiceError) else
                "database_unavailable" if database_error else
                "processing_failed")
        logger.warning("Document task failed: task=%s code=%s type=%s", claim.attempt_id, code, type(exc).__name__)
        try:
            with SessionLocal.begin() as session:
                fail_claim(session, claim, error_code=code, transient=transient)
        except Exception:
            logger.exception("Could not persist document task failure: %s", claim.attempt_id)
    finally:
        stop.set()
        heartbeat.join(timeout=2)


def _abandoned_upload_name(name: str) -> bool:
    parts = name.split(".")
    if not name.startswith(".") or parts[-1] != "tmp" or len(parts) not in (4, 5):
        return False
    file_id, nonce = parts[1], parts[-2]
    try:
        return (str(UUID(file_id)) == file_id and UUID(file_id).version == 4
                and len(nonce) == 32 and UUID(nonce).version == 4)
    except ValueError:
        return False


def reconcile_orphan_files(*, min_age_seconds: int = 3600,
                           paths: Iterable[Path] | None = None) -> int:
    """Quarantine old unreferenced uploads and abandoned atomic-write files."""
    root = ensure_storage_root(get_settings().document_storage_path)
    with SessionLocal() as session:
        referenced = set(session.scalars(select(Document.storage_path)).all())
    quarantine = root / ".orphaned"
    count = 0
    now = time.time()
    for path in root.iterdir() if paths is None else paths:
        try:
            old_enough = path.is_file() and now - path.stat().st_mtime >= min_age_seconds
        except FileNotFoundError:  # A concurrent upload/delete changed the directory.
            continue
        if not old_enough or path.name in referenced:
            continue
        try:
            if path.name.startswith(".") and path.name.endswith(".tmp"):
                if not _abandoned_upload_name(path.name):
                    continue
            else:
                UUID(path.stem)
        except ValueError:
            continue
        try:
            quarantine.mkdir(exist_ok=True)
            os.replace(path, quarantine / path.name)
            count += 1
        except OSError:
            logger.exception("Could not quarantine orphaned upload %s", path.name)
    return count


def run_worker(*, once: bool = False) -> None:
    wait_for_document_schema()
    worker_id = f"{os.getpid()}-{uuid4()}"
    stopping = Event()
    if current_thread() is main_thread():
        signal.signal(signal.SIGTERM, lambda *_: stopping.set())
        signal.signal(signal.SIGINT, lambda *_: stopping.set())
    last_reconcile = 0.0
    orphan_paths = iter(ensure_storage_root(get_settings().document_storage_path).iterdir())
    while not stopping.is_set():
        with SessionLocal.begin() as session:
            touch_worker(session, worker_id)
            recovered = recover_expired(session)
            claim = claim_next(session, worker_id)
        if recovered:
            logger.info("Recovered %d expired document tasks", recovered)
        if time.monotonic() - last_reconcile > 60:
            batch = list(islice(orphan_paths, 512))
            if not batch:
                orphan_paths = iter(ensure_storage_root(get_settings().document_storage_path).iterdir())
                batch = list(islice(orphan_paths, 512))
            reconcile_orphan_files(paths=batch)
            last_reconcile = time.monotonic()
        if claim is not None:
            execute_claim(claim)
        elif once:
            break
        else:
            stopping.wait(get_settings().document_job_poll_seconds)
        if once:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Claim at most one job, for isolated tests")
    args = parser.parse_args()
    logging.basicConfig(level=get_settings().log_level)
    run_worker(once=args.once)


if __name__ == "__main__":
    main()
