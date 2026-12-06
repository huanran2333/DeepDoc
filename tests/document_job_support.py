"""Process a queued upload explicitly in isolated legacy regression tests."""

from app.db.session import SessionLocal
from app.document_jobs import claim_next
from app.document_worker import execute_claim
from app.api import documents as documents_module
from app.config import get_settings
import httpx


def process_one_document_job(worker_id: str = "regression-test-worker") -> None:
    with SessionLocal.begin() as session:
        claim = claim_next(session, worker_id)
    assert claim is not None, "expected one queued document task"
    # Older tests replace the API's cached Settings instance. The independent
    # worker normally reads the same configured shared path from its own env.
    worker_settings = get_settings()
    original_path = worker_settings.document_storage_path
    worker_settings.document_storage_path = documents_module.settings.document_storage_path
    try:
        execute_claim(claim)
    finally:
        worker_settings.document_storage_path = original_path


def upload_then_run_worker(client, path: str, **kwargs) -> httpx.Response:
    """Preserve old downstream tests while asserting the new async HTTP boundary."""
    submitted = client.post(path, **kwargs)
    if submitted.status_code != 202:
        return submitted
    process_one_document_job()
    headers = kwargs.get("headers", {})
    refreshed = client.get(f"/documents/{submitted.json()['id']}", headers=headers)
    assert refreshed.status_code == 200
    return httpx.Response(status_code=202, json=refreshed.json())
