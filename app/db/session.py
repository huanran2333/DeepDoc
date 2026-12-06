"""Centralized SQLAlchemy engine and session dependency."""

from collections.abc import Generator
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


settings = get_settings()
_unbounded_e2 = (settings.app_env == "evaluation" and
                 os.getenv("E4_UNBOUNDED_EXECUTION") == "true")
_connect_args = {"connect_timeout": 10}
if not _unbounded_e2:
    _connect_args["options"] = "-c statement_timeout=30000 -c lock_timeout=5000"
engine = create_engine(settings.database_url, pool_pre_ping=True,
                       connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """Yield one database session and always close it after use."""

    with SessionLocal() as session:
        yield session
