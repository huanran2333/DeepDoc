"""Server-owned document scope and verified evidence for one Agent invocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from bisect import bisect_right
from contextlib import contextmanager
import hashlib
import json
from threading import RLock
from typing import Any, Callable
from uuid import uuid4

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session, sessionmaker

from app.api.knowledge_bases import owned_knowledge_base
from app.db.models import AgentEvidence, Chunk, Document, DocumentContentVersion, User
from app.agent.session_aliases import load_and_backfill, register
from app.retrieval import retrieve_chunks
from app.extraction import locator_for_range


class DocumentAccessError(ValueError):
    """The requested source is outside the current authorized, ready scope."""


class ToolInputError(DocumentAccessError):
    """A document-tool parameter is outside its published bounds."""


MAX_READ_CHARS = 32_000
MAX_LIST_DOCUMENTS = 100
MAX_FIND_MATCHES = 20
MAX_SEARCH_QUERIES = 5


def _model_locator(locator: dict | None) -> dict | None:
    """Keep model-facing location hints short; Evidence retains the full locator."""
    if not locator or locator.get("status") != "available":
        return locator
    keys = {"page_number", "slide_number", "sheet_name", "cell", "row",
            "column_label", "paragraph_index", "kind"}
    locations = locator.get("locations") or []
    return {"status": "available", "source_unit_count": locator.get("source_unit_count"),
            "locations": [{key: value for key, value in item.items() if key in keys}
                          for item in locations[:3]],
            "more_locations": len(locations) > 3}


@dataclass(frozen=True)
class Evidence:
    id: str
    document_id: int
    content_version: int
    title: str
    quote: str
    start_char: int
    end_char: int
    start_page: int | None
    end_page: int | None
    locator: dict | None = None


@dataclass
class DocumentRuntime:
    """Trusted identity and KB are captured by the server, never model arguments."""

    sessions: sessionmaker[Session]
    user_id: int
    knowledge_base_id: int
    run_id: str = ""
    session_id: int | None = None
    legacy_citation_map: dict[str, str] = field(default_factory=dict)
    selected_document_versions: dict[int, int] | None = None
    result_kind: str = "answer"
    selected_skill: str | None = None
    task_spec: dict | None = None
    evidence: dict[str, Evidence] = field(default_factory=dict)
    citation_ids: dict[str, str] = field(default_factory=dict)
    delivered_ids: set[str] = field(default_factory=set)
    read_document_ids: set[int] = field(default_factory=set)
    read_ranges: dict[tuple[int, int], list[tuple[int, int]]] = field(default_factory=dict)
    _evidence_keys: dict[tuple[int, int, int, int, str], str] = field(default_factory=dict)
    _references: dict[str, str] = field(default_factory=dict)
    _search_delivered_chunks: dict[tuple[int, int, int], str] = field(default_factory=dict)
    _registry_lock: RLock = field(default_factory=RLock, repr=False)
    cancelled: bool = False
    diagnostic_emit: Callable[[str, dict], None] | None = field(default=None, repr=False)
    diagnostics: Any = field(default=None, repr=False)
    _last_tool_key: str | None = field(default=None, repr=False)
    _last_tool_result: str | None = field(default=None, repr=False)
    _last_scope_digest: str | None = field(default=None, repr=False)
    _same_tool_results: int = field(default=0, repr=False)

    @contextmanager
    def _evidence_session(self):
        """Serialize one Run's Evidence transactions with its registry lock.

        An Evidence transaction locks the ChatSession row while assigning an
        alias. Parallel tool calls must not acquire the registry lock in the
        opposite order while an earlier transaction still owns that row lock.
        """
        with self._registry_lock:
            with self.sessions() as db:
                yield db

    def begin_invocation(self) -> None:
        """Reset Run state while retaining the persistent Session citation namespace."""
        with self._registry_lock:
            self.citation_ids.clear()
            self.delivered_ids.clear()
            self.read_document_ids.clear()
            self.read_ranges.clear()
            self._evidence_keys.clear()
            self._references.clear()
            self._search_delivered_chunks.clear()
            self.evidence.clear()
            self._last_tool_key = None
            self._last_tool_result = None
            self._last_scope_digest = None
            self._same_tool_results = 0
        if self.session_id is not None:
            with self.sessions() as db:
                aliases, legacy = load_and_backfill(db, session_id=self.session_id,
                                                   user_id=self.user_id)
                db.commit()
            with self._registry_lock:
                self.citation_ids.update(aliases)
                self._references.update({eid: marker for marker, eid in aliases.items()})
                self.legacy_citation_map = legacy

    @staticmethod
    def _tool_digest(value: object) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                         default=str).encode("utf-8")).hexdigest()

    def repeated_without_new_information(self, tool: str, args: tuple) -> bool:
        """Block only a third consecutive identical call with identical results."""
        key = self._tool_digest([self.user_id, self.knowledge_base_id, tool, args])
        with self._registry_lock:
            candidate = self._last_tool_key == key and self._same_tool_results >= 2
            previous_scope = self._last_scope_digest
        if not candidate or previous_scope is None:
            return False
        try:
            return self._scope_digest(tool, args) == previous_scope
        except DocumentAccessError:
            return False  # Let the ordinary service boundary report changed ownership.

    def _scope_digest(self, tool: str, args: tuple) -> str:
        with self.sessions() as db:
            self._check(db)
            query = db.query(Document.id, Document.content_version, Document.status).filter_by(
                user_id=self.user_id, knowledge_base_id=self.knowledge_base_id)
            if self.selected_document_versions is not None:
                query = query.filter(Document.id.in_(self.selected_document_versions))
            if tool in {"read_document", "find_in_document"} and args:
                query = query.filter(Document.id == args[0])
            return self._tool_digest([tuple(row) for row in query.order_by(Document.id).all()])

    def note_tool_result(self, tool: str, args: tuple, result: dict) -> None:
        key = self._tool_digest([self.user_id, self.knowledge_base_id, tool, args])
        result_digest = self._tool_digest(result)
        with self._registry_lock:
            if key == self._last_tool_key and result_digest == self._last_tool_result:
                self._same_tool_results += 1
            else:
                self._same_tool_results = 1
            self._last_tool_key = key
            self._last_tool_result = result_digest
            repeated = self._same_tool_results >= 2
            if not repeated:
                self._last_scope_digest = None
        if repeated:
            try:
                scope = self._scope_digest(tool, args)
            except DocumentAccessError:
                scope = None
            with self._registry_lock:
                if self._last_tool_key == key and self._last_tool_result == result_digest:
                    self._last_scope_digest = scope

    def _reference(self, evidence_id: str, db: Session | None = None) -> str:
        with self._registry_lock:
            if self.session_id is None:
                # Unit-only runtimes without a persisted ChatSession.
                marker = self._references.setdefault(evidence_id, f"[{len(self._references) + 1}]")
            elif db is not None:
                marker = f"[{register(db, session_id=self.session_id, user_id=self.user_id, evidence_id=evidence_id)}]"
            else:
                with self.sessions() as session:
                    marker = f"[{register(session, session_id=self.session_id, user_id=self.user_id, evidence_id=evidence_id)}]"
                    session.commit()
            self._references[evidence_id] = marker
            self.citation_ids[marker] = evidence_id
            return marker

    def publish_tool_result(self, result: dict, *, read_document: bool = False) -> dict:
        """Expose only this turn's short labels after a successful tool response."""
        if "error" in result:
            return result

        def expose(value):
            if isinstance(value, list):
                return [expose(item) for item in value]
            if isinstance(value, dict):
                evidence_id = value.get("evidence_id")
                if evidence_id is not None:
                    with self._registry_lock:
                        self.delivered_ids.add(evidence_id)
                        if read_document:
                            self.read_document_ids.add(value["document_id"])
                return {key: expose(item) for key, item in value.items() if key != "evidence_id"}
            return value

        published = expose(result)
        trace = getattr(self, "trace_v3", None)
        if trace is not None:
            try:
                trace.evidence("published_by_tool", {
                    "result": published, "delivered_candidate_ids": sorted(self.delivered_ids),
                    "delivery_boundary": "tool_function_return_not_yet_ToolMessage"})
            except Exception:
                trace.failures.append({"operation": "evidence_published", "error": "write_failed"})
        return published

    def confirm_search_delivery(self, result: dict) -> None:
        """Remember only full Chunk quotes present in a successful ToolMessage."""
        rows = result.get("results") if isinstance(result, dict) else None
        if not isinstance(rows, list):
            return
        with self._registry_lock:
            for row in rows:
                if not isinstance(row, dict) or row.get("already_delivered"):
                    continue
                marker, quote, chunk_id = row.get("citation_ref"), row.get("quote"), row.get("chunk_id")
                if not isinstance(marker, str) or not isinstance(quote, str) or type(chunk_id) is not int:
                    continue
                evidence_id = self.citation_ids.get(marker)
                entry = self.evidence.get(evidence_id) if evidence_id else None
                if entry is not None and entry.quote == quote and row.get("document_id") == entry.document_id:
                    self._search_delivered_chunks[(entry.document_id, entry.content_version, chunk_id)] = entry.id

    def resolve_reference(self, reference: str) -> str | None:
        import re
        if re.fullmatch(r"\[[1-9][0-9]*\]", reference) is None:
            return None
        if self.session_id is None:
            return self.citation_ids.get(reference)
        # PostgreSQL remains authoritative even if an earlier transaction failed.
        from app.db.models import AgentEvidenceAlias
        with self.sessions() as db:
            row = db.query(AgentEvidenceAlias).filter_by(
                session_id=self.session_id, citation_no=int(reference[1:-1])
            ).one_or_none()
            return row.evidence_id if row is not None else None

    def reconcile_graph_delivery(self, messages: list) -> None:
        """Require a successful ToolMessage to contain a marker actually seen by the model.

        Deep Agents can offload a large tool return after the tool function has
        run. A result registered by the function is not necessarily delivered
        in the graph message. A later read_file may recover that offload.
        """
        from langchain_core.messages import ToolMessage

        content = "\n".join(message.content for message in messages
                            if isinstance(message, ToolMessage)
                            and message.status != "error"
                            and isinstance(message.content, str))
        with self._registry_lock:
            before = set(self.delivered_ids)
            self.delivered_ids.intersection_update(
                evidence_id for evidence_id, marker in self._references.items()
                if marker in content
            )
            self.read_document_ids.intersection_update(
                entry.document_id for evidence_id in self.delivered_ids
                if (entry := self.evidence.get(evidence_id)) is not None
            )
            trace = getattr(self, "trace_v3", None)
            if trace is not None:
                try:
                    trace.evidence("graph_delivery_reconciled", {
                        "delivered_ids": sorted(self.delivered_ids),
                        "removed_ids": sorted(before - self.delivered_ids)})
                except Exception:
                    trace.failures.append({"operation": "evidence_reconcile", "error": "write_failed"})

    def restore_historical_evidence(self, evidence_id: str) -> str:
        """Compatibility helper; the numeric citation path does not use it."""
        entry = self.verify_evidence(evidence_id)
        with self._registry_lock:
            self.evidence[entry.id] = entry
            reference = self._reference(entry.id)
            self.delivered_ids.add(entry.id)
            return reference

    def _check(self, db: Session) -> None:
        if self.cancelled:
            raise DocumentAccessError("Agent work was cancelled")
        owned_knowledge_base(db, self.user_id, self.knowledge_base_id)

    def _document(self, db: Session, document_id: int) -> tuple[Document, DocumentContentVersion]:
        self._check(db)
        if (self.selected_document_versions is not None
                and document_id not in self.selected_document_versions):
            raise DocumentAccessError("Document is outside this Run's selected scope")
        document = (db.query(Document)
                    .filter_by(id=document_id, user_id=self.user_id,
                               knowledge_base_id=self.knowledge_base_id, status="ready")
                    .one_or_none())
        if document is None:
            raise DocumentAccessError("Document is unavailable in the current knowledge base")
        if (self.selected_document_versions is not None
                and document.content_version != self.selected_document_versions[document_id]):
            raise DocumentAccessError("Selected document version changed during this Run")
        target_versions = (self.task_spec or {}).get("target_versions", {})
        if str(document_id) in target_versions and document.content_version != target_versions[str(document_id)]:
            raise DocumentAccessError("Analysis target version changed during this Run")
        version = (db.query(DocumentContentVersion)
                   .filter_by(document_id=document.id, version=document.content_version)
                   .one_or_none())
        if version is None or not version.extracted_text:
            raise DocumentAccessError("Current document body is unavailable")
        return document, version

    def _evidence(self, db: Session, document: Document, version: DocumentContentVersion,
                  start: int, end: int) -> dict:
        body = version.extracted_text or ""
        if not 0 <= start < end <= len(body):
            raise DocumentAccessError("Evidence range is invalid")
        pages = [unit["page_number"] for unit in version.source_units or []
                 if unit.get("page_number") is not None and
                 start < unit["end_char"] and end > unit["start_char"]]
        quote = body[start:end]
        key = (document.id, version.version, start, end, quote)
        with self._registry_lock:
            evidence_id = self._evidence_keys.get(key)
            create_row = False
            if evidence_id is None:
                existing = (db.query(AgentEvidence)
                            .filter_by(user_id=self.user_id, knowledge_base_id=self.knowledge_base_id,
                                       document_id=document.id, content_version=version.version,
                                       start_char=start, end_char=end, quote=quote)
                            .order_by(AgentEvidence.created_at, AgentEvidence.id).first())
                evidence_id = existing.id if existing is not None else str(uuid4())
                create_row = existing is None
                self._evidence_keys[key] = evidence_id
            elif db.get(AgentEvidence, evidence_id) is None:
                # A prior tool transaction may have rolled back after caching the ID.
                create_row = True
            entry = Evidence(evidence_id, document.id, version.version,
                             document.display_name or document.original_filename, quote, start, end,
                             min(pages) if pages else None, max(pages) if pages else None,
                             locator_for_range(version.source_units, start, end))
            self.evidence[entry.id] = entry
            trace = getattr(self, "trace_v3", None)
            if trace is not None:
                try:
                    trace.evidence("created", {
                        "evidence_id": entry.id, "document_id": entry.document_id,
                        "content_version": entry.content_version, "quote": entry.quote,
                        "start_char": entry.start_char, "end_char": entry.end_char,
                        "start_page": entry.start_page, "end_page": entry.end_page,
                        "locator": entry.locator})
                except Exception:
                    trace.failures.append({"operation": "evidence_created", "error": "write_failed"})
            if create_row:
                db.add(AgentEvidence(
                    id=entry.id, user_id=self.user_id, knowledge_base_id=self.knowledge_base_id,
                    document_id=entry.document_id, content_version=entry.content_version,
                    title=entry.title, quote=entry.quote, start_char=start, end_char=end,
                    start_page=entry.start_page, end_page=entry.end_page,
                ))
            return {"evidence_id": entry.id, "document_id": document.id,
                    "citation_ref": self._reference(entry.id, db),
                    "title": entry.title, "quote": entry.quote,
                    "start_char": start, "end_char": end,
                    "start_page": entry.start_page, "end_page": entry.end_page,
                    "locator": _model_locator(entry.locator)}

    def verify_evidence(self, evidence_id: str) -> Evidence:
        with self.sessions() as db:
            row = db.query(AgentEvidence).filter_by(id=evidence_id, user_id=self.user_id,
                                                     knowledge_base_id=self.knowledge_base_id).one_or_none()
            if row is None:
                raise DocumentAccessError("Unknown evidence ID")
            document, version = self._document(db, row.document_id)
            if (document.content_version != row.content_version or
                    version.extracted_text[row.start_char:row.end_char] != row.quote):
                raise DocumentAccessError("Evidence is no longer verifiable")
            entry = Evidence(row.id, row.document_id, row.content_version, row.title,
                             row.quote, row.start_char, row.end_char, row.start_page, row.end_page,
                             locator_for_range(version.source_units, row.start_char, row.end_char))
        return entry

    def coverage_report(self) -> list[dict]:
        """Report body-read ranges separately from documents with delivered sources."""
        with self._registry_lock:
            raw_ranges = {}
            source_document_ids = set()
            for evidence_id in self.delivered_ids:
                entry = self.evidence.get(evidence_id)
                if entry is None:
                    continue
                source_document_ids.add(entry.document_id)
                key = (entry.document_id, entry.content_version)
                span = (entry.start_char, entry.end_char)
                if span in self.read_ranges.get(key, []):
                    raw_ranges.setdefault(key, []).append(span)
            ranges = {key: list(value) for key, value in raw_ranges.items()}
        document_ids = source_document_ids
        # Only an explicit server-owned specification may add unread targets.
        # selected_document_versions is an access ceiling, not a work list.
        document_ids.update((self.task_spec or {}).get("targets", []))
        report = []
        with self.sessions() as db:
            for document_id in sorted(document_ids):
                try:
                    document, version = self._document(db, document_id)
                except DocumentAccessError:
                    report.append({"document_id": document_id, "status": "unverifiable",
                                   "content_version": (self.selected_document_versions or {}).get(document_id),
                                   "total_chars": None, "covered": [], "uncovered": []})
                    continue
                total = len(version.extracted_text)
                merged: list[list[int]] = []
                for start, end in sorted(ranges.get((document_id, version.version), [])):
                    if not 0 <= start < end <= total:
                        continue
                    if merged and start <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                uncovered = []
                cursor = 0
                for start, end in merged:
                    if cursor < start:
                        uncovered.append([cursor, start])
                    cursor = end
                if cursor < total:
                    uncovered.append([cursor, total])
                report.append({"document_id": document_id, "content_version": version.version,
                               "total_chars": total, "covered": merged, "uncovered": uncovered,
                               "status": "complete" if not uncovered else "partial"})
        return report

    def delivered_read_references(self, document_id: int) -> dict[str, str]:
        """Only citations for body ranges read and delivered in this invocation."""
        with self._registry_lock:
            ranges = {key: set(value) for key, value in self.read_ranges.items()}
            return {reference: evidence_id for evidence_id, reference in self._references.items()
                    if evidence_id in self.delivered_ids
                    and (entry := self.evidence.get(evidence_id)) is not None
                    and entry.document_id == document_id
                    and (entry.start_char, entry.end_char) in ranges.get(
                        (document_id, entry.content_version), set())}

    def list_documents(self, offset: int = 0, limit: int = 25) -> dict:
        if offset < 0 or not 1 <= limit <= MAX_LIST_DOCUMENTS:
            raise ToolInputError("offset must be >= 0 and limit must be 1-100")
        with self.sessions() as db:
            self._check(db)
            query = (db.query(Document).filter_by(user_id=self.user_id,
                                                  knowledge_base_id=self.knowledge_base_id,
                                                  status="ready")
                     .order_by(Document.id))
            if self.selected_document_versions is not None:
                query = query.filter(or_(*(
                    and_(Document.id == document_id, Document.content_version == version)
                    for document_id, version in sorted(self.selected_document_versions.items())
                )))
            rows = query.offset(offset).limit(limit + 1).all()
            has_more = len(rows) > limit
            return {"documents": [{"document_id": d.id, "title": d.display_name or d.original_filename,
                                     "content_version": d.content_version} for d in rows[:limit]],
                    "offset": offset, "limit": limit, "has_more": has_more,
                    "next_offset": offset + limit if has_more else None}

    def search_chunks(self, query: str | list[str], top_k: int = 5,
                      document_ids: list[int] | None = None,
                      group_by_document: bool = False) -> dict:
        queries = [query] if isinstance(query, str) else query
        if (not isinstance(queries, list) or not 1 <= len(queries) <= MAX_SEARCH_QUERIES or
                any(not isinstance(item, str) or not item.strip() for item in queries) or
                type(top_k) is not int or not 1 <= top_k <= 50):
            raise ToolInputError("query must contain 1-5 nonblank strings; top_k must be 1-50 total results")
        queries = list(dict.fromkeys(item.strip() for item in queries))
        if document_ids is not None and (not isinstance(document_ids, list) or
                                         any(type(item) is not int or item <= 0 for item in document_ids)):
            raise ToolInputError("document_ids must be positive document IDs")
        document_ids = list(dict.fromkeys(document_ids)) if document_ids is not None else None
        if group_by_document and (not document_ids or len(document_ids) > top_k):
            raise ToolInputError("grouped search needs document_ids and top_k >= document count")
        with self.sessions() as db:
            self._check(db)
            user = db.get(User, self.user_id)
            for document_id in document_ids or []:
                self._document(db, document_id)
            from app.agent.trace_v3_embedding import embedding_scope
            ranked: dict[int, float] = {}
            hits = {}
            groups = document_ids if group_by_document else [None]
            for term in queries:
                for group in groups:
                    params = {"top_k": top_k, "knowledge_base_id": self.knowledge_base_id,
                              "allowed_document_versions": self.selected_document_versions}
                    if group is not None:
                        params["document_ids"] = (group,)
                    elif document_ids is not None:
                        params["document_ids"] = tuple(document_ids)
                    with embedding_scope(run_id=self.run_id, query=term,
                                         knowledge_base_id=self.knowledge_base_id):
                        response = retrieve_chunks(db, user, term, **params)
                    for rank, hit in enumerate(response.results, 1):
                        hits[hit.chunk_id] = hit
                        ranked[hit.chunk_id] = ranked.get(hit.chunk_id, 0.0) + 1 / (60 + rank)
            ordered = sorted(ranked, key=lambda chunk_id: (-ranked[chunk_id], chunk_id))
            selected = []
            if group_by_document:
                for document_id in document_ids or []:
                    first = next((chunk_id for chunk_id in ordered
                                  if hits[chunk_id].document_id == document_id), None)
                    if first is not None:
                        selected.append(first)
            selected.extend(chunk_id for chunk_id in ordered if chunk_id not in selected)
            selected = selected[:top_k]
            trace = getattr(self, "trace_v3", None)
            if trace is not None:
                try:
                    trace.retrieval({"queries": queries, "top_k": top_k,
                                     "hits_before_evidence_filter": [
                                         {"chunk_id": hits[chunk_id].chunk_id,
                                          "document_id": hits[chunk_id].document_id,
                                          "rrf_score": ranked[chunk_id]}
                                         for chunk_id in selected]})
                except Exception:
                    trace.failures.append({"operation": "retrieval", "error": "write_failed"})
        # Embedding and retrieval can be slow. Acquire the Evidence/alias lock
        # only for registration, after the search transaction has closed.
        with self._evidence_session() as db:
            results = []
            for chunk_id in selected:
                hit = hits[chunk_id]
                document, version = self._document(db, hit.document_id)
                chunk = db.get(Chunk, hit.chunk_id)
                if (chunk is None or chunk.content_version != version.version or
                        chunk.start_char is None or chunk.end_char is None or
                        version.extracted_text[chunk.start_char:chunk.end_char] != chunk.chunk_text):
                    continue
                evidence = self._evidence(db, document, version, chunk.start_char, chunk.end_char)
                key = (document.id, version.version, chunk.id)
                with self._registry_lock:
                    delivered = self._search_delivered_chunks.get(key) == evidence["evidence_id"]
                if delivered:
                    results.append({"document_id": document.id, "content_version": version.version,
                                    "chunk_id": chunk.id, "citation_ref": evidence["citation_ref"],
                                    "already_delivered": True})
                else:
                    results.append({**evidence, "chunk_id": chunk.id,
                                    "distance": hit.distance, "rrf_score": ranked[chunk_id],
                                    "bm25_score": getattr(hit, "bm25_score", 0.0)})
            db.commit()
            return {"results": results, "count": len(results), "top_k": top_k,
                    "query_count": len(queries), "group_by_document": group_by_document,
                    "message": ("No eligible indexed chunks returned in this knowledge base; try other terms or read a ready document."
                                if not results else None)}

    def read_document(self, document_id: int, start_line: int = 1, max_lines: int = 100,
                      start_char: int | None = None, max_chars: int = MAX_READ_CHARS) -> dict:
        if (start_line < 1 or not 1 <= max_lines <= 500 or not 1 <= max_chars <= MAX_READ_CHARS
                or (start_char is not None and start_char < 0)):
            raise ToolInputError("start_line must be >= 1, max_lines 1-500, max_chars 1-32000, start_char >= 0")
        with self._evidence_session() as db:
            document, version = self._document(db, document_id)
            body = version.extracted_text
            lines = body.splitlines(keepends=True)
            total = len(lines)
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            if start_char is not None and start_char > len(body):
                raise ToolInputError("start_char is beyond document end")
            if (start_char is None and start_line > total) or start_char == len(body):
                cursor = len(body)
                return {"document_id": document_id, "content_version": version.version,
                        "total_lines": total,
                        "lines_read": 0, "start_line": start_line,
                        "end_line": total, "start_char": cursor, "end_char": cursor,
                        "partial_line": False,
                        "has_more": False, "truncated": False, "evidence": [],
                        "next_start_char": None}
            start_index = (bisect_right(offsets, start_char) - 1
                           if start_char is not None else start_line - 1)
            actual_start = start_char if start_char is not None else offsets[start_index]
            end_index = min(start_index + max_lines, total)
            end_char = min(offsets[end_index], actual_start + max_chars)
            complete_end_index = bisect_right(offsets, end_char) - 1
            evidence = self._evidence(db, document, version, actual_start, end_char)
            db.commit()
            with self._registry_lock:
                self.read_ranges.setdefault((document.id, version.version), []).append((actual_start, end_char))
            return {"document_id": document_id, "content_version": version.version,
                    "total_lines": total,
                    "lines_read": complete_end_index - start_index,
                    "start_line": start_index + 1, "end_line": complete_end_index,
                    "start_char": actual_start, "end_char": end_char,
                    "next_start_char": end_char if end_char < len(body) else None,
                    "partial_line": end_char != offsets[complete_end_index],
                    "has_more": end_char < len(body),
                    "truncated": end_char < len(body) or actual_start > 0,
                    "evidence": [evidence]}

    def find_in_document(self, document_id: int, text: str, limit: int = 5,
                         start_char: int = 0) -> dict:
        if not text.strip() or not 1 <= limit <= MAX_FIND_MATCHES or start_char < 0:
            raise ToolInputError("text must be nonblank, limit 1-20, start_char >= 0")
        with self._evidence_session() as db:
            document, version = self._document(db, document_id)
            body = version.extracted_text
            if start_char > len(body):
                raise ToolInputError("start_char is beyond document end")
            matches = []
            cursor = start_char
            while len(matches) < limit:
                at = body.find(text, cursor)
                if at < 0:
                    break
                start = max(0, at - 120)
                end = min(len(body), at + len(text) + 120)
                matches.append(self._evidence(db, document, version, start, end))
                cursor = at + max(1, len(text))
            db.commit()
            has_more = body.find(text, cursor) >= 0
            return {"document_id": document_id, "matches": matches,
                    "count": len(matches), "start_char": start_char,
                    "has_more": has_more, "next_start_char": cursor if has_more else None,
                    "not_found_in_current_text": not matches}
