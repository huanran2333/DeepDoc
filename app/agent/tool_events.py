"""Bounded, replayable tool activity metadata; source text stays behind Evidence API."""

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage

from app.agent.runtime import DocumentRuntime
from app.agent.e2_trace import RunTrace

DOCUMENT_TOOLS = frozenset({
    "list_documents", "search_chunks", "read_document", "find_in_document",
})
NUMERIC_INPUTS = frozenset({
    "document_id", "offset", "limit", "top_k", "start_line",
    "max_lines", "start_char", "max_chars",
})
_PUBLIC_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _number(value, *, maximum: int = 1_000_000) -> int | None:
    return value if type(value) is int and 0 <= value <= maximum else None


def _safe_args(tool: str, args: dict, question: str) -> dict:
    if tool not in DOCUMENT_TOOLS:
        return {}
    result = {key: number for key in NUMERIC_INPUTS
              if (number := _number(args.get(key))) is not None}
    # A model may copy source text into a tool argument. Persist free text only
    # when it already appears in the user message, which remains in conversation history.
    for key in ("query", "text"):
        value = args.get(key)
        if isinstance(value, str) and 0 < len(value) <= 120 and value in question:
            result[key] = value
    return result


def _result_summary(tool: str, content: str, runtime: DocumentRuntime) -> dict:
    try:
        result = json.loads(content)
    except (TypeError, ValueError):
        return {}
    if not isinstance(result, dict) or tool not in DOCUMENT_TOOLS:
        return {}
    summary: dict = {}
    for key in ("document_id", "count", "total_lines", "lines_read",
                "start_line", "end_line", "start_char", "end_char", "next_start_char",
                "next_offset", "content_version", "total_chars"):
        number = _number(result.get(key))
        if number is not None:
            summary[key] = number
    for key in ("has_more", "truncated", "partial_line", "repeat_blocked"):
        if type(result.get(key)) is bool:
            summary[key] = result[key]
    if tool == "list_documents":
        documents = result.get("documents")
        if isinstance(documents, list):
            summary["count"] = min(len(documents), 100)
            summary["document_ids"] = [value for item in documents[:5]
                                        if isinstance(item, dict)
                                        if (value := _number(item.get("document_id"))) is not None]
    for key in ("results", "matches", "evidence"):
        rows = result.get(key)
        if isinstance(rows, list):
            summary.setdefault("count", min(len(rows), 100))
            evidence_ids = []
            preview_items = []
            for row in rows[:5]:
                if not isinstance(row, dict):
                    continue
                marker = row.get("citation_ref")
                evidence_id = runtime.resolve_reference(marker) if isinstance(marker, str) else None
                if evidence_id:
                    evidence_ids.append(evidence_id)
                    item = {"evidence_id": evidence_id}
                    if (document_id := _number(row.get("document_id"))) is not None:
                        item["document_id"] = document_id
                    for page_key in ("start_page", "end_page"):
                        if (page := _number(row.get(page_key))) is not None and page > 0:
                            item[page_key] = page
                    distance = row.get("distance")
                    if isinstance(distance, (float, int)) and not isinstance(distance, bool) and math.isfinite(distance):
                        item["distance"] = round(distance, 4)
                    preview_items.append(item)
            if evidence_ids:
                summary["evidence_ids"] = evidence_ids
                summary["preview_items"] = preview_items
            break
    if isinstance(result.get("error"), str):
        summary["error"] = "tool_error"
    return summary


class ToolEventRecorder:
    """Match complete LangGraph call/update messages by tool_call_id."""

    def __init__(self, runtime: DocumentRuntime, question: str, run_id: str):
        self.runtime = runtime
        self.question = question
        self.run_id = run_id
        self.calls: dict[str, tuple[str, str, float]] = {}
        self.seen: set[str] = set()
        self.completed: set[str] = set()
        self.trace = RunTrace.for_runtime(runtime)

    def _trace(self, operation: str, *args, **kwargs) -> None:
        if self.trace is None:
            return
        try:
            getattr(self.trace, operation)(*args, **kwargs)
        except Exception as exc:
            self.trace.failures["tool_outputs" if operation == "tool_end" else "tool_inputs"] = type(exc).__name__
            try:
                self.trace._manifest()
            except Exception:
                pass

    def _delivered_evidence(self, content: str) -> list[dict]:
        """Inspect the actual ToolMessage, not the five-row UI preview.

        An offloaded result without citation labels in the graph message does
        not establish delivery. No source text is copied into RunEvent.
        """
        if not all(hasattr(self.runtime, field) for field in
                   ("_registry_lock", "citation_ids", "evidence")):
            return []
        with self.runtime._registry_lock:
            entries = [(marker, evidence_id, self.runtime.evidence.get(evidence_id))
                       for marker, evidence_id in self.runtime.citation_ids.items()]
        try:
            result = json.loads(content)
        except (TypeError, ValueError):
            result = {}
        delivered_rows = {}
        if isinstance(result, dict):
            for key in ("evidence", "results", "matches"):
                for row in result.get(key) or []:
                    if isinstance(row, dict) and isinstance(row.get("citation_ref"), str):
                        delivered_rows[row["citation_ref"]] = row
        found = []
        for marker, evidence_id, entry in entries:
            if entry is None or marker not in content:
                continue
            delivered_quote = (delivered_rows.get(marker) or {}).get("quote")
            if not isinstance(delivered_quote, str) or delivered_quote != entry.quote:
                continue
            found.append({
                "evidence_id": evidence_id, "citation_ref": marker,
                "document_id": entry.document_id, "content_version": entry.content_version,
                "start_char": entry.start_char, "end_char": entry.end_char,
                "start_page": entry.start_page, "end_page": entry.end_page,
                "locator": entry.locator,
                "delivered_quote": delivered_quote,
            })
        return found

    def _save_delivery_snapshots(self, items: list[dict], call_ref: str) -> None:
        """Stage exact ToolMessage quotes outside public RunEvent payloads."""
        if (os.environ.get("APP_ENV") != "evaluation" or
                os.environ.get("E2_RAW_SCHEMA_VERSION") != "deepdoc-e2-raw-v2"):
            return
        path = Path(os.environ.get("E2_TRACE_ROOT", "/app/e2-results")) / "delivery_snapshots" / f"{self.run_id}.jsonl"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n") as stream:
                for item in items:
                    quote = item.get("delivered_quote")
                    if not isinstance(quote, str):
                        continue
                    stream.write(json.dumps({
                        "schema_version": "deepdoc-e2-raw-v2", "run_id": self.run_id,
                        "call_ref": call_ref, "evidence_id": item["evidence_id"],
                        "citation_ref": item["citation_ref"], "quote": quote,
                        "document_id": item["document_id"],
                        "content_version": item["content_version"],
                        "locator": item.get("locator"),
                        "start_char": item.get("start_char"),
                        "end_char": item.get("end_char"),
                        "start_page": item.get("start_page"),
                        "end_page": item.get("end_page"),
                        "quote_sha256": hashlib.sha256(quote.encode("utf-8")).hexdigest(),
                        "snapshot_boundary": "tool_message", "recorded_at": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            # The Runner records the missing direct snapshot and may collect a
            # separately labelled post-delivery API snapshot.
            return

    def message(self, message: AIMessage | ToolMessage) -> list[dict]:
        events: list[dict] = []
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                raw_id = call.get("id")
                tool = call.get("name")
                if not isinstance(raw_id, str) or not raw_id or raw_id in self.seen:
                    continue
                # Native structured-output tools are an internal transport for
                # the final result, not a document operation or public progress.
                if not isinstance(tool, str) or not _PUBLIC_TOOL_NAME.fullmatch(tool) or len(tool) > 80:
                    continue
                self.seen.add(raw_id)
                call_ref = hashlib.sha256(f"{self.run_id}:{raw_id}".encode()).hexdigest()[:16]
                self.calls[raw_id] = (call_ref, tool, monotonic())
                args = call.get("args")
                self._trace("tool_start", call_ref, raw_id, tool, args)
                events.append({"phase": "tool_started", "tool": tool, "call_ref": call_ref,
                               "input": _safe_args(tool, args if isinstance(args, dict) else {}, self.question)})
        elif isinstance(message, ToolMessage):
            if message.name and not _PUBLIC_TOOL_NAME.fullmatch(message.name):
                return events
            raw_id = message.tool_call_id
            if raw_id and raw_id in self.completed:
                return events
            matched = self.calls.pop(raw_id, None) if raw_id else None
            call_ref, tool, start = matched or (uuid4().hex[:16], message.name or "unknown_tool", monotonic())
            if not isinstance(tool, str) or not tool.isidentifier() or len(tool) > 80:
                tool = "unknown_tool"
            summary = _result_summary(tool, message.content if isinstance(message.content, str) else "", self.runtime)
            failed = message.status == "error" or "error" in summary
            if raw_id:
                self.completed.add(raw_id)
            self._trace("tool_end", call_ref, message, failed=failed)
            events.append({"phase": "tool_failed" if failed else "tool_completed",
                           "tool": tool, "call_ref": call_ref,
                           "elapsed_ms": round((monotonic() - start) * 1000) if matched else None,
                           "output": summary})
            if not failed and isinstance(message.content, str):
                delivered = self._delivered_evidence(message.content)
                if tool == "search_chunks":
                    try:
                        self.runtime.confirm_search_delivery(json.loads(message.content))
                    except (TypeError, ValueError):
                        pass
                if delivered:
                    self._save_delivery_snapshots(delivered, call_ref)
                    if self.trace is not None:
                        self.trace._v3("evidence", "tool_message_delivered", {
                            "call_ref": call_ref, "tool_call_id": raw_id,
                            "evidence": delivered,
                            "delivery_boundary": "langchain_tool_message"})
                    events.append({"phase": "evidence_delivered", "tool": tool,
                                   "call_ref": call_ref,
                                   "tool_call_id": hashlib.sha256(
                                       f"{self.run_id}:{raw_id}".encode()).hexdigest(),
                                   "items": delivered, "delivery_state": "tool_message"})
        return events
