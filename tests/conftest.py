"""Test-only environment and database isolation."""

import os

import pytest
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import text
from sqlalchemy.engine import make_url


class _TestSettings(BaseSettings):
	"""Load the explicit database URL reserved for tests."""

	test_database_url: str

	model_config = SettingsConfigDict(
		env_file=".env",
		env_file_encoding="utf-8",
		extra="ignore",
	)


def _validated_test_database_url() -> str:
	"""Reject missing, non-PostgreSQL, or suspiciously named test databases."""

	try:
		candidate = _TestSettings().test_database_url
	except Exception as exc:
		raise pytest.UsageError(
			"Tests require TEST_DATABASE_URL to point to a dedicated PostgreSQL test "
			"database (for example, a database named ddrag_test)."
		) from exc

	try:
		url = make_url(candidate)
	except Exception as exc:
		raise pytest.UsageError("TEST_DATABASE_URL is not a valid SQLAlchemy database URL.") from exc
	if not url.drivername.startswith("postgresql"):
		raise pytest.UsageError("TEST_DATABASE_URL must use PostgreSQL so pgvector behavior is tested.")
	if not url.database or "test" not in url.database.lower():
		raise pytest.UsageError(
			"Refusing to run tests: the TEST_DATABASE_URL database name must contain 'test'."
		)
	return candidate


TEST_DATABASE_URL = _validated_test_database_url()
os.environ["DATABASE_URL"] = TEST_DATABASE_URL

os.environ.setdefault("JWT_SECRET", "test-only-secret-not-for-production-32")
os.environ["EMBEDDING_MODEL_REVISION"] = "test-fixture-revision-v1"
os.environ["EMBEDDING_MODEL"] = "test-embedding-model"
os.environ["EMBEDDING_API_BASE_URL"] = "https://embedding.test.invalid/v1"
os.environ["EMBEDDING_API_KEY"] = "test-only-not-a-real-key"
os.environ["EMBEDDING_DIMENSION"] = "1024"

from app.api import documents as documents_module  # noqa: E402
from app.db.session import engine  # noqa: E402


APPLICATION_TABLES = (
    "agent_run_events",
    "agent_runs",
    "agent_evidence",
    "document_content_versions",
    "document_processing_attempts",
    "document_batch_items",
    "document_batches",
    "document_tag_links",
    "document_tags",
    "document_categories",
    "document_worker_heartbeats",
    "knowledge_bases",
	"query_sources",
	"chat_queries",
	"chat_messages",
	"chat_sessions",
	"chunks",
	"documents",
	"users",
)
LANGGRAPH_DATA_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "store")


def _clear_test_database() -> None:
	"""Remove all application records and reset generated identifiers."""

	with engine.begin() as connection:
		existing = set(connection.execute(text(
			"SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
		)).scalars())
		tables = [*APPLICATION_TABLES, *(name for name in LANGGRAPH_DATA_TABLES if name in existing)]
		quoted_tables = ", ".join(f'"{table}"' for table in tables)
		connection.execute(text(f"TRUNCATE TABLE {quoted_tables} RESTART IDENTITY CASCADE"))


@pytest.fixture(autouse=True)
def clean_test_database() -> None:
	"""Guarantee that committed test records never survive a test boundary."""

	_clear_test_database()
	try:
		yield
	finally:
		_clear_test_database()


@pytest.fixture(autouse=True)
def mock_document_embedding_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
	"""Keep non-embedding tests independent of a local Ollama service."""

	from app.db.models import Chunk

	def fake_embed(session, document):
		chunks = session.query(Chunk).filter_by(document_id=document.id, content_version=document.content_version).all()
		for chunk in chunks:
			chunk.embedding = [0.1] * 1024
		return chunks

	monkeypatch.setattr(documents_module, "embed_document_chunks", fake_embed, raising=False)
	def fake_generate(texts):
		return [[0.1] * 1024 for _ in texts]
	monkeypatch.setattr("app.document_processing.generate_embeddings", fake_generate)
