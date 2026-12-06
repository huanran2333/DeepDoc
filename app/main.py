"""FastAPI application entry point for DeepDoc."""

import asyncio
import logging
import os
import socket
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy import func, select, text

from app.api.auth import router as auth_router
from app.api.agent_evidence import router as agent_evidence_router
from app.api.agent_runs import router as agent_runs_router, model_info_router
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.document_management import router as document_management_router
from app.api.document_batches import router as document_batches_router
from app.api.document_search import router as document_search_router, direct_router as direct_document_search_router
from app.api.knowledge_bases import router as knowledge_bases_router
from app.api.memories import router as memories_router
from app.api.retrieval import router as retrieval_router
from app.config import get_settings
from app.agent.execution import RunManager
from app.agent.persistence import close_persistence_pools, prepare_persistence_schema
from app.logging_config import configure_logging, log_request, request_id_context
from app.db.session import engine
from app.db.models import DocumentProcessingAttempt, DocumentWorkerHeartbeat
from app.db.session import SessionLocal
from app.upload_limits import UploadBodyLimitMiddleware


settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger("ddrag.http")


def _request_id(value: str | None) -> str:
    """Preserve valid UUID request IDs and generate one for other values."""

    if value:
        try:
            return str(uuid.UUID(value))
        except ValueError:
            pass
    return str(uuid.uuid4())


class RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach a request ID to request state, logs, and response headers."""

    async def dispatch(self, request: Request, call_next):
        request_id = _request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        token = request_id_context.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            log_request(
                logger,
                request.method,
                request.url.path,
                response.status_code,
                round((time.perf_counter() - started) * 1000, 2),
            )
            return response
        finally:
            request_id_context.reset(token)


@asynccontextmanager
async def lifespan(application: FastAPI):
    manager = RunManager(settings)
    application.state.run_manager = manager
    try:
        started = time.perf_counter()
        try:
            await asyncio.to_thread(prepare_persistence_schema)
        except Exception as exc:
            from app.agent.execution import _safe_exception_detail
            logger.error("Agent persistence schema setup failed category=%s diagnostic=%s",
                         type(exc).__name__, _safe_exception_detail(exc))
            raise
        logger.info("Agent persistence schema ready in %.0f ms", (time.perf_counter() - started) * 1000)
        await manager.start()
        yield
    finally:
        await manager.stop()
        await asyncio.to_thread(close_persistence_pools)
        application.state.run_manager = None


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)
app.add_middleware(UploadBodyLimitMiddleware)
app.include_router(auth_router)
app.include_router(agent_evidence_router)
app.include_router(agent_runs_router)
app.include_router(model_info_router)
app.include_router(chat_router)
app.include_router(document_batches_router)
app.include_router(document_search_router)
app.include_router(direct_document_search_router)
app.include_router(document_management_router)
app.include_router(documents_router)
app.include_router(knowledge_bases_router)
app.include_router(memories_router)
app.include_router(retrieval_router)

STATIC_DIR = Path(os.environ.get("DEEPDOC_STATIC_DIR", Path(__file__).resolve().parent.parent / "static"))
if (STATIC_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="frontend-assets")


@app.middleware("http")
async def frontend_page_navigation(request: Request, call_next):
    """Serve React routes on direct browser navigation without shadowing JSON APIs."""
    if (request.method == "GET" and request.url.path == "/artifacts"
            and "text/html" in request.headers.get("accept", "")):
        return RedirectResponse("/", status_code=308, headers={"Cache-Control": "no-store"})
    if (request.method == "GET" and request.url.path in {"/files", "/search"}
            and "text/html" in request.headers.get("accept", "")):
        index = STATIC_DIR / "index.html"
        if index.is_file():
            return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-store"})
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report application availability without checking external services."""

    return {"status": "ok"}


def _readiness_checks() -> dict[str, bool]:
    """Bounded local checks. TCP reachability is not a paid model capability call."""
    checks = {
        "model_configuration": all((settings.chat_model, settings.chat_api_base_url,
                                    settings.chat_api_key, settings.embedding_model,
                                    settings.embedding_api_base_url, settings.embedding_api_key)),
        "static_ui": (STATIC_DIR / "index.html").is_file(),
        "document_storage": Path(settings.document_storage_path).is_dir(),
        "database": False, "migrations": False, "agent_persistence": False,
        "chat_transport": False, "embedding_transport": False,
    }
    try:
        from alembic.config import Config
        from alembic.script import ScriptDirectory
        from langgraph.checkpoint.postgres import PostgresSaver
        from langgraph.store.postgres import PostgresStore

        expected = ScriptDirectory.from_config(Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))).get_current_head()
        with engine.connect() as connection:
            checks["database"] = connection.execute(text("SELECT 1")).scalar_one() == 1
            checks["migrations"] = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == expected
            checkpoint_version = connection.execute(text("SELECT MAX(v) FROM checkpoint_migrations")).scalar_one()
            store_version = connection.execute(text("SELECT MAX(v) FROM store_migrations")).scalar_one()
            task_path_present = connection.execute(text(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'checkpoint_writes' "
                "AND column_name = 'task_path')"
            )).scalar_one()
            checks["agent_persistence"] = (
                checkpoint_version == len(PostgresSaver.MIGRATIONS) - 1
                and store_version == len(PostgresStore.MIGRATIONS) - 1
                and task_path_present
            )
    except Exception:
        pass
    for name, url in (("chat_transport", settings.chat_api_base_url),
                      ("embedding_transport", settings.embedding_api_base_url)):
        if not url:
            continue
        parsed = urlparse(url)
        try:
            with socket.create_connection((parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)),
                                          timeout=2):
                checks[name] = True
        except (OSError, ValueError, TypeError):
            pass
    return checks


@app.get("/ready")
async def ready() -> dict:
    checks = await asyncio.to_thread(_readiness_checks)
    if not all(checks.values()):
        raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": checks})
    return {"status": "ready", "checks": checks}


def _document_worker_health() -> dict:
    with SessionLocal() as session:
        threshold = func.clock_timestamp() - text(f"INTERVAL '{settings.document_job_lease_seconds * 2} seconds'")
        active_workers = session.scalar(select(func.count()).select_from(DocumentWorkerHeartbeat).where(
            DocumentWorkerHeartbeat.heartbeat_at >= threshold,
        ))
        queued = session.scalar(select(func.count()).select_from(DocumentProcessingAttempt).where(
            DocumentProcessingAttempt.status.in_(("queued", "retry_wait")),
        ))
    return {"status": "ready" if active_workers else "worker_unavailable",
            "active_workers": active_workers, "queued_tasks": queued}


@app.get("/health/document-worker")
async def document_worker_health() -> dict:
    """Report file-processing capacity separately from API readiness."""
    try:
        result = await asyncio.to_thread(_document_worker_health)
    except Exception:
        raise HTTPException(status_code=503, detail={"status": "worker_health_unavailable"}) from None
    if result["status"] != "ready":
        raise HTTPException(status_code=503, detail=result)
    return result


@app.get("/", include_in_schema=False)
async def frontend_index():
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Frontend build unavailable")
    return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-store"})
