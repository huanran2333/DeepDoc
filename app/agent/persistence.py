"""Official PostgreSQL checkpoint and user-scoped Deep Agents memory backends."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from threading import Lock

from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlalchemy.engine import make_url

from app.agent.factory import build_document_agent
from app.agent.runtime import DocumentAccessError, DocumentRuntime
from app.agent.skills import ReadOnlySkillBackend, SKILL_SOURCE
from app.config import get_settings
from app.db.models import ChatSession


@dataclass
class _Pools:
    checkpoints: ConnectionPool
    memories: ConnectionPool
    borrowers: int = 0
    closing: bool = False


_setup_lock = Lock()
_pool_lock = Lock()
_pools: _Pools | None = None


def _close_pools(pools: _Pools) -> None:
    pools.checkpoints.close()
    pools.memories.close()


def close_persistence_pools() -> None:
    """Retire pools at shutdown, after any surviving sync worker releases them."""
    global _pools
    with _pool_lock:
        pools, _pools = _pools, None
        if pools is None:
            return
        pools.closing = True
        active = pools.borrowers
    if not active:
        _close_pools(pools)


def _open_pools(uri: str) -> _Pools:
    size = max(2, get_settings().agent_max_concurrent_runs + 1)
    kwargs = {"autocommit": True, "prepare_threshold": 0,
              "row_factory": dict_row, "connect_timeout": 10}
    settings = get_settings()
    if not (settings.app_env == "evaluation" and
            os.getenv("E4_UNBOUNDED_EXECUTION") == "true"):
        kwargs["options"] = "-c statement_timeout=30000 -c lock_timeout=5000"
    checkpoints = ConnectionPool(uri, min_size=1, max_size=size,
                                 kwargs=kwargs, open=False, name="agent-checkpoints")
    memories = ConnectionPool(uri, min_size=1, max_size=size,
                              kwargs=kwargs, open=False, name="agent-memories")
    try:
        checkpoints.open(wait=True, timeout=15)
        memories.open(wait=True, timeout=15)
    except Exception:
        checkpoints.close()
        memories.close()
        raise
    return _Pools(checkpoints, memories)


@contextmanager
def persistence_connections():
    """Give each graph independent cursors from shared, bounded sync pools."""
    global _pools
    with _pool_lock:
        ready = _pools is not None
    if not ready:
        # Direct CLI/test usage has no FastAPI startup. It initializes once;
        # ordinary application Runs have already passed startup setup.
        prepare_persistence_schema()
    with _pool_lock:
        pools = _pools
        if pools is None:
            raise RuntimeError("Agent persistence pools are unavailable")
        pools.borrowers += 1
    try:
        yield PostgresSaver(pools.checkpoints), PostgresStore(pools.memories)
    finally:
        with _pool_lock:
            pools.borrowers -= 1
            close = pools.closing and pools.borrowers == 0
        if close:
            _close_pools(pools)


def _postgres_uri() -> str:
    """Translate SQLAlchemy's psycopg URL for official LangGraph components."""
    return make_url(get_settings().database_url).set(drivername="postgresql").render_as_string(hide_password=False)


def _memory_namespace(user_id: int) -> tuple[str, str]:
    return ("ddrag-user", str(user_id))


def _trusted_memory_namespace(user_id: int) -> tuple[str, str]:
    # Keep existing files visible to their owner without changing or deleting them.
    # The native per-user namespace above remains the active Agent memory.
    return ("ddrag-user-preferences-v2", str(user_id))


def prepare_persistence_schema() -> None:
    """Apply official LangGraph migrations before accepting long-lived SSE traffic."""
    global _pools
    with _setup_lock:
        uri = _postgres_uri()
        setup_options = "-c lock_timeout=5000 -c statement_timeout=15000"
        with (Connection.connect(uri, autocommit=True, prepare_threshold=0,
                                 row_factory=dict_row, connect_timeout=10,
                                 options=setup_options) as checkpoint_conn,
              Connection.connect(uri, autocommit=True, prepare_threshold=0,
                                 row_factory=dict_row, connect_timeout=10,
                                 options=setup_options) as store_conn):
            PostgresSaver(checkpoint_conn).setup()
            PostgresStore(store_conn).setup()
        with _pool_lock:
            if _pools is not None:
                return
        opened = _open_pools(uri)
        with _pool_lock:
            _pools = opened


@contextmanager
def persistent_document_agent(runtime: DocumentRuntime, chat_session_id: int):
    """Keep one native Deep Agents checkpoint thread per visible ChatSession."""
    with runtime.sessions() as db:
        if (db.query(ChatSession).filter_by(id=chat_session_id,
                                            user_id=runtime.user_id).one_or_none() is None):
            raise DocumentAccessError("Chat session is unavailable")
        runtime._check(db)
    with persistence_connections() as (checkpointer, store):
        namespace = _memory_namespace(runtime.user_id)
        if store.get(namespace, "/AGENTS.md") is None:
            store.put(namespace, "/AGENTS.md", {"content": "# User memory\n", "encoding": "utf-8"})
        backend = CompositeBackend(
            default=StateBackend(),
            routes={
                "/memories/": StoreBackend(namespace=lambda _rt: namespace, store=store),
                SKILL_SOURCE: ReadOnlySkillBackend(),
            },
        )
        agent = build_document_agent(
            runtime, checkpointer=checkpointer, store=store,
            backend=backend, memory=["/memories/AGENTS.md"],
        )
        yield agent, {"configurable": {"thread_id": f"user-{runtime.user_id}-chat-{chat_session_id}"}}


def list_user_memories(store: PostgresStore, user_id: int) -> list[dict]:
    """Return only the authenticated user's memory files for management UI."""
    result = []
    for namespace, active in ((_memory_namespace(user_id), True),
                              (_trusted_memory_namespace(user_id), False)):
        result.extend({"path": item.key, "content": item.value.get("content", ""),
                       "active_for_agent": active}
                      for item in store.search(namespace, limit=100))
    return result


def clear_user_memories(store: PostgresStore, user_id: int) -> int:
    total = 0
    for namespace in (_memory_namespace(user_id), _trusted_memory_namespace(user_id)):
        while items := store.search(namespace, limit=100):
            for item in items:
                store.delete(namespace, item.key)
                total += 1
    return total
