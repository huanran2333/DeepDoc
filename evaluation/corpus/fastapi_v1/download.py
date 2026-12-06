"""Fetch the pinned, MIT-licensed FastAPI documentation benchmark corpus."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


COMMIT = "05e6df7e906c3decba377c37548019973f40bf15"
BASE = f"https://raw.githubusercontent.com/fastapi/fastapi/{COMMIT}/"
SOURCES = {
    "first_steps.md": "docs/en/docs/tutorial/first-steps.md",
    "path_params.md": "docs/en/docs/tutorial/path-params.md",
    "query_params.md": "docs/en/docs/tutorial/query-params.md",
    "request_body.md": "docs/en/docs/tutorial/body.md",
    "oauth2_jwt.md": "docs/en/docs/tutorial/security/oauth2-jwt.md",
    "sql_databases.md": "docs/en/docs/tutorial/sql-databases.md",
    "LICENSE.fastapi.txt": "LICENSE",
}


def main() -> None:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != COMMIT or set(manifest["files"]) != set(SOURCES):
        raise ValueError("Pinned corpus manifest does not match downloader")
    for filename, source in SOURCES.items():
        with urlopen(BASE + source, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != manifest["files"][filename]["sha256"]:
            raise ValueError(f"Upstream bytes differ from pinned corpus: {filename}")
        (root / filename).write_bytes(content)
    print(f"Verified source download: {len(SOURCES) - 1} Markdown documents plus MIT license")


if __name__ == "__main__":
    main()
