"""Local filesystem storage helper for document uploads."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from uuid import uuid4


def ensure_storage_root(directory: str | Path) -> Path:
    """Create the configured storage directory if it does not exist and return it."""

    storage_root = Path(directory).expanduser().resolve()
    storage_root.mkdir(parents=True, exist_ok=True)
    return storage_root


def generate_storage_filename(original_name: str) -> str:
    """Return a UUID-based filename that preserves only a safe extension."""

    suffix = Path(original_name).suffix.lower()
    return f"{uuid4()}{suffix}"


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 digest for the provided bytes."""

    return hashlib.sha256(data).hexdigest()


def save_document_file(storage_root: str | Path, original_name: str, data: bytes) -> str:
    """Durably write an upload through a private temporary file and atomic rename."""

    root = ensure_storage_root(storage_root)
    filename = generate_storage_filename(original_name)
    target = (root / filename).resolve()

    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError("Storage path escapes the configured storage root")

    temporary = root / f".{filename}.{uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        if os.name != "nt":
            descriptor = os.open(root, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)
    return filename


def delete_document_file(storage_root: str | Path, storage_filename: str) -> None:
    """Delete a stored document file if it exists."""

    root = ensure_storage_root(storage_root)
    target = (root / storage_filename).resolve()

    try:
        relative_target = target.relative_to(root)
    except ValueError:
        raise ValueError("Storage path escapes the configured storage root")
    if relative_target == Path():
        raise ValueError("Storage path must identify a file inside the configured storage root")

    if target.exists():
        target.unlink()


def stored_document_path(storage_root: str | Path, storage_filename: str) -> Path:
    """Resolve an existing regular file without allowing traversal or symlink escape."""

    root = Path(storage_root).expanduser().resolve()
    target = (root / storage_filename).resolve()
    try:
        relative_target = target.relative_to(root)
    except ValueError as exc:
        raise ValueError("Storage path escapes the configured storage root") from exc
    if relative_target == Path() or not target.is_file():
        raise FileNotFoundError("Stored document file is unavailable")
    return target
