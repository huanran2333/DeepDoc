"""Alembic environment configured from application settings."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.config import DatabaseSettings
from app.db.base import Base
from app.db.models import AgentRun, AgentRunEvent, ChatMessage, ChatQuery, ChatSession, Chunk, Document, DocumentBatch, DocumentBatchItem, DocumentContentVersion, DocumentProcessingAttempt, DocumentWorkerHeartbeat, KnowledgeBase, QuerySource, User  # noqa: F401


config = context.config
config.set_main_option(
    "sqlalchemy.url", DatabaseSettings().database_url.replace("%", "%%")
)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# These tables belong to the official LangGraph PostgreSQL saver/store. Their
# own setup() migrations manage them; Alembic must not propose dropping them.
LANGGRAPH_TABLES = frozenset({
    "checkpoint_migrations", "checkpoints", "checkpoint_blobs", "checkpoint_writes",
    "store_migrations", "store",
})


def include_name(name, type_, _parent_names):
    return not (type_ == "table" and name in LANGGRAPH_TABLES)


def run_migrations_offline() -> None:
    """Run migrations without creating an Engine."""

    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        include_name=include_name,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations using a SQLAlchemy connection."""

    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata,
                          include_name=include_name)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
