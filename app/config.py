"""Application settings loaded from environment variables."""

from functools import lru_cache
from urllib.parse import urlparse

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.chunking import DEFAULT_CHUNKING_VERSION, validate_chunking_config

EMBEDDING_DIMENSION = 1024


class DatabaseSettings(BaseSettings):
    """Settings required by database tooling and sessions."""

    database_url: str = "postgresql+psycopg://ddrag:ddrag_dev_password@127.0.0.1:55432/ddrag"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


class Settings(DatabaseSettings):
    """Settings required by the application."""

    app_name: str = "DeepDoc"
    app_env: str = "development"
    log_level: str = "INFO"
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    document_storage_path: str = "storage/documents"
    max_upload_size_bytes: int = 10 * 1024 * 1024
    max_batch_files: int = 10
    max_batch_total_bytes: int = 50 * 1024 * 1024
    chunk_size_chars: int = 1000
    chunk_overlap_chars: int = 200
    chunking_version: str = DEFAULT_CHUNKING_VERSION
    embedding_model: str = ""
    embedding_api_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_model_revision: str | None = None
    chat_model: str | None = None
    chat_api_base_url: str | None = None
    chat_api_key: str | None = None
    chat_backup_model: str | None = None
    chat_backup_api_base_url: str | None = None
    chat_backup_api_key: str | None = None
    e3_judge_provider: str | None = None
    e3_judge_model: str | None = None
    e3_judge_base_url: str | None = None
    e3_judge_api_key: str | None = None
    embedding_dimension: int = EMBEDDING_DIMENSION
    retrieval_default_top_k: int = 5
    agent_max_concurrent_runs: int = 2
    agent_max_concurrent_per_user: int = 1
    agent_max_queued_runs: int = 8
    agent_queue_timeout_seconds: int = 60
    agent_run_timeout_seconds: int | None = None
    agent_model_timeout_seconds: int = 90
    agent_max_model_calls: int = 16
    agent_max_tool_calls: int = 40
    agent_max_tokens: int | None = None
    agent_orphan_grace_seconds: int = 10
    agent_orphan_sweep_seconds: int = 10
    document_job_lease_seconds: int = 30
    document_job_heartbeat_seconds: int = 5
    document_job_poll_seconds: int = 2
    document_job_max_attempts: int = 3

    @field_validator(
        "embedding_api_base_url", "embedding_api_key", "embedding_model_revision",
        "chat_model", "chat_api_base_url", "chat_api_key", "chat_backup_model",
        "chat_backup_api_base_url", "chat_backup_api_key", "e3_judge_provider",
        "e3_judge_model", "e3_judge_base_url", "e3_judge_api_key",
        "agent_max_tokens", "agent_run_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _empty_optional_value(cls, value: str | None) -> str | None:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _validate_chunking_settings(self) -> "Settings":
        validate_chunking_config(self.chunk_size_chars, self.chunk_overlap_chars)
        if not self.chunking_version.strip():
            raise ValueError("chunking_version must not be blank")
        if not 1 <= self.max_batch_files <= 50:
            raise ValueError("max_batch_files must be between 1 and 50")
        if not self.max_upload_size_bytes <= self.max_batch_total_bytes <= 512 * 1024 * 1024:
            raise ValueError("max_batch_total_bytes must be between one file and 512 MiB")
        for name in ("embedding_api_base_url", "chat_api_base_url", "chat_backup_api_base_url",
                     "e3_judge_base_url"):
            value = getattr(self, name)
            if value is not None:
                parsed = urlparse(value.strip())
                if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password:
                    raise ValueError(f"{name} must be an HTTP(S) URL without credentials")
        for name in ("embedding_api_key", "chat_model", "chat_api_key", "chat_backup_model",
                     "chat_backup_api_key", "e3_judge_provider", "e3_judge_model", "e3_judge_api_key"):
            value = getattr(self, name)
            if value is not None and not value.strip():
                raise ValueError(f"{name} must not be blank when set")
        if not 1 <= self.embedding_dimension <= 16000:
            raise ValueError("embedding_dimension must be between 1 and 16000")
        if self.embedding_model_revision is not None and not self.embedding_model_revision.strip():
            raise ValueError("embedding_model_revision must not be blank")
        backup = (self.chat_backup_model, self.chat_backup_api_base_url, self.chat_backup_api_key)
        if any(backup) and not all(backup):
            raise ValueError("All CHAT_BACKUP_* fields must be set together")
        if not 1 <= self.retrieval_default_top_k <= 50:
            raise ValueError("retrieval_default_top_k must be between 1 and 50")
        if not 1 <= self.agent_max_concurrent_runs <= 16:
            raise ValueError("agent_max_concurrent_runs must be between 1 and 16")
        if not 1 <= self.agent_max_concurrent_per_user <= self.agent_max_concurrent_runs:
            raise ValueError("agent_max_concurrent_per_user must be between 1 and the global limit")
        if not 0 <= self.agent_max_queued_runs <= 100:
            raise ValueError("agent_max_queued_runs must be between 0 and 100")
        for name in ("agent_queue_timeout_seconds",
                     "agent_model_timeout_seconds", "agent_orphan_grace_seconds",
                     "agent_orphan_sweep_seconds"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.agent_run_timeout_seconds is not None and self.agent_run_timeout_seconds < 1:
            raise ValueError("agent_run_timeout_seconds must be positive when set")
        if not 1 <= self.agent_max_model_calls <= 100:
            raise ValueError("agent_max_model_calls must be between 1 and 100")
        if not 1 <= self.agent_max_tool_calls <= 200:
            raise ValueError("agent_max_tool_calls must be between 1 and 200")
        if self.agent_max_tokens is not None and not 1 <= self.agent_max_tokens <= 10_000_000:
            raise ValueError("agent_max_tokens must be between 1 and 10000000")
        if not 5 <= self.document_job_lease_seconds <= 3600:
            raise ValueError("document_job_lease_seconds must be between 5 and 3600")
        if not 1 <= self.document_job_heartbeat_seconds * 2 < self.document_job_lease_seconds:
            raise ValueError("document_job_heartbeat_seconds must be less than half the lease")
        if not 1 <= self.document_job_poll_seconds <= 60:
            raise ValueError("document_job_poll_seconds must be between 1 and 60")
        if not 1 <= self.document_job_max_attempts <= 10:
            raise ValueError("document_job_max_attempts must be between 1 and 10")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings."""

    return Settings()
