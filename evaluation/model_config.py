"""Resolve Evaluation providers from the application's existing Settings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings


ROOT = Path(__file__).resolve().parents[1]

_E2_FIELDS = (
    "chat_model", "chat_api_base_url", "chat_api_key",
    "chat_backup_model", "chat_backup_api_base_url", "chat_backup_api_key",
    "embedding_model", "embedding_api_base_url", "embedding_api_key",
    "embedding_dimension",
    "chunk_size_chars", "chunk_overlap_chars",
    "chunking_version", "retrieval_default_top_k", "max_upload_size_bytes",
    "max_batch_files", "max_batch_total_bytes", "agent_max_concurrent_runs",
    "agent_max_concurrent_per_user", "agent_max_queued_runs",
    "agent_queue_timeout_seconds", "agent_run_timeout_seconds",
    "agent_model_timeout_seconds", "agent_max_model_calls",
    "agent_max_tool_calls", "agent_max_tokens",
    "agent_orphan_grace_seconds", "agent_orphan_sweep_seconds",
    "document_job_lease_seconds", "document_job_heartbeat_seconds",
    "document_job_poll_seconds", "document_job_max_attempts",
)

_REQUIRED_CHAT = ("CHAT_MODEL", "CHAT_API_BASE_URL", "CHAT_API_KEY")
_REQUIRED_EMBEDDING = ("EMBEDDING_MODEL", "EMBEDDING_API_BASE_URL", "EMBEDDING_API_KEY")


def project_settings() -> Settings:
    """Use the same Settings model and root .env as normal DeepDoc processes."""
    return Settings(_env_file=ROOT / ".env")


def _fingerprint(value: str | None) -> str | None:
    return hashlib.sha256(value.rstrip("/").encode("utf-8")).hexdigest() if value else None


def e2_configuration_status(settings: Settings | None = None) -> dict:
    settings = settings or project_settings()
    values = {name.upper(): getattr(settings, name) for name in _E2_FIELDS}
    missing_chat = [name for name in _REQUIRED_CHAT if not values[name]]
    missing_embedding = [name for name in _REQUIRED_EMBEDDING if not values[name]]
    missing_formal = [*missing_chat, *missing_embedding]
    return {
        "chat_configured": not missing_chat,
        "embedding_configured": not missing_embedding,
        "formal_provider_configured": not missing_formal,
        "missing_formal_config_names": missing_formal,
        "effective_model": {
            "provider": "openai-compatible",
            "chat_model": settings.chat_model,
            "chat_backup_model": settings.chat_backup_model,
            "chat_endpoint_sha256": _fingerprint(settings.chat_api_base_url),
            "chat_backup_endpoint_sha256": _fingerprint(settings.chat_backup_api_base_url),
            "embedding_model": settings.embedding_model,
            "embedding_dimension": settings.embedding_dimension,
            "embedding_endpoint_sha256": _fingerprint(settings.embedding_api_base_url),
            "agent_model_timeout_seconds": settings.agent_model_timeout_seconds,
        },
    }


def e2_compose_environment(settings: Settings | None = None) -> dict[str, str]:
    """Pass effective project settings to isolated containers, never to Raw Result."""
    settings = settings or project_settings()
    status = e2_configuration_status(settings)
    if status["missing_formal_config_names"]:
        raise ValueError("Formal E2 model configuration incomplete: " +
                         ", ".join(status["missing_formal_config_names"]))
    return {name.upper(): "" if (value := getattr(settings, name)) is None else str(value)
            for name in _E2_FIELDS}


@dataclass(frozen=True)
class JudgeConfiguration:
    provider: str
    model: str
    base_url: str
    api_key: str
    credential_source: str


def judge_configuration(settings: Settings | None = None) -> JudgeConfiguration:
    """A named Judge model may reuse Chat transport or use its own endpoint."""
    settings = settings or project_settings()
    provider = (settings.e3_judge_provider or "").strip()
    model = (settings.e3_judge_model or "").strip()
    if not provider or not model:
        raise ValueError("E3_JUDGE_PROVIDER and E3_JUDGE_MODEL must be configured")
    if provider == "chat":
        base_url = settings.e3_judge_base_url or settings.chat_api_base_url
        api_key = settings.e3_judge_api_key or settings.chat_api_key
        if (settings.e3_judge_base_url and settings.chat_api_base_url and
                settings.e3_judge_base_url.rstrip("/") != settings.chat_api_base_url.rstrip("/") and
                not settings.e3_judge_api_key):
            raise ValueError("E3_JUDGE_API_KEY is required for a different Judge endpoint")
        source = "project_chat" if not settings.e3_judge_api_key else "judge_override"
    else:
        base_url = settings.e3_judge_base_url
        api_key = settings.e3_judge_api_key
        source = "independent_judge"
    if not base_url or not api_key:
        raise ValueError("Judge API configuration incomplete: E3_JUDGE_BASE_URL and "
                         "E3_JUDGE_API_KEY, or project CHAT_API_BASE_URL and CHAT_API_KEY "
                         "when E3_JUDGE_PROVIDER=chat")
    return JudgeConfiguration(provider, model, base_url, api_key, source)
