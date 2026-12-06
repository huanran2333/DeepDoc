"""Authorized direct search of published document text, independent of Agent runs."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from app.api.knowledge_bases import owned_knowledge_base
from app.auth.dependencies import get_current_user
from app.config import get_settings
from app.db.models import User
from app.db.models.document_metadata import DocumentCategory, DocumentTag
from app.db.session import get_db
from app.embeddings import EmbeddingServiceError, EmbeddingValidationError, OllamaEmbeddingError, resolve_embedding_profile
from app.extraction import locator_for_range
from app.retrieval import SearchVectorChanged, retrieve_chunks_page

router = APIRouter(prefix="/knowledge-bases", tags=["document-search"])
direct_router = APIRouter(tags=["document-search"])
MAX_OFFSET = 1000


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    mode: Literal["keyword", "semantic"] = "keyword"
    limit: int = Field(default=20, ge=1, le=50)
    cursor: str | None = Field(default=None, max_length=2048)


class ScopedSearchRequest(SearchRequest):
    scope: Literal["current", "all"] = "current"
    knowledge_base_id: int | None = Field(default=None, ge=1)
    category_id: int | None = Field(default=None, ge=1)
    tag_ids: list[int] = Field(default_factory=list, max_length=10)


class SearchHit(BaseModel):
    document_id: int
    knowledge_base_id: int
    knowledge_base_name: str
    title: str
    content_type: str
    content_version: int
    snippet: str
    start_char: int
    end_char: int
    locator: dict | None
    score: float | None
    preview_available: bool


class SearchResponse(BaseModel):
    results: list[SearchHit]
    query_mode: Literal["keyword", "semantic"]
    score_kind: str | None
    has_more: bool
    next_cursor: str | None
    window_exhausted: bool = False


def _snapshot(db: Session, user_id: int, kb_id: int | None) -> str:
    return db.scalar(text("""
        SELECT md5(coalesce(string_agg(jsonb_build_array(d.id, d.knowledge_base_id, k.name,
                    d.content_version, d.display_name, d.category_id,
                    (SELECT coalesce(jsonb_agg(l.tag_id ORDER BY l.tag_id), '[]'::jsonb)
                     FROM document_tag_links l WHERE l.document_id = d.id))::text,
                   ',' ORDER BY d.id), ''))
        FROM documents d JOIN knowledge_bases k ON k.id = d.knowledge_base_id AND k.user_id = :user_id
          JOIN document_content_versions v
          ON v.document_id = d.id AND v.version = d.content_version
        WHERE d.user_id = :user_id AND (CAST(:kb_id AS integer) IS NULL OR d.knowledge_base_id = :kb_id)
          AND d.status = 'ready' AND v.extracted_text IS NOT NULL
    """), {"user_id": user_id, "kb_id": kb_id})


def _tag_filter_sql(tag_ids: tuple[int, ...]) -> str:
    # Identifiers are generated from bounded indexes; tag values remain bound parameters.
    return "".join(f" AND EXISTS (SELECT 1 FROM document_tag_links l{i} "
                   f"WHERE l{i}.document_id = d.id AND l{i}.user_id = :user_id "
                   f"AND l{i}.tag_id = :tag_{i})" for i in range(len(tag_ids)))


def _filter_params(tag_ids: tuple[int, ...]) -> dict:
    return {f"tag_{i}": value for i, value in enumerate(tag_ids)}


def _encode_cursor(payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(get_settings().jwt_secret.encode(), body, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(body + signature).decode().rstrip("=")


def _cursor_context(*, user_id: int, kb_id: int | None, query: str, mode: str,
                    category_id: int | None, tag_ids: tuple[int, ...],
                    snapshot: str, profile_key: str | None) -> dict:
    """Use one signed protocol for both routes; never store raw Unicode query text."""
    return {"cursor_version": 2, "user": user_id,
            "scope": "current" if kb_id is not None else "all", "kb": kb_id,
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "mode": mode, "category": category_id, "tags": list(tag_ids),
            "snapshot": snapshot, "profile": profile_key}


def _decode_cursor(raw: str, expected: dict) -> dict:
    try:
        packed = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
        body, signature = packed[:-32], packed[-32:]
        if len(signature) != 32 or not hmac.compare_digest(
            signature, hmac.new(get_settings().jwt_secret.encode(), body, hashlib.sha256).digest()
        ):
            raise ValueError("signature")
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("payload")
        if set(payload) != set(expected) | {"offset", "expires", "vector_hash"}:
            raise ValueError("fields")
        if any(payload[key] != value for key, value in expected.items()):
            raise ValueError("context")
        offset = payload["offset"]
        if (type(offset) is not int or not 0 <= offset < MAX_OFFSET
                or type(payload["expires"]) is not int or payload["expires"] < time.time()):
            raise ValueError("offset or expiration")
        vector_hash = payload["vector_hash"]
        if expected["mode"] == "semantic":
            if not isinstance(vector_hash, str) or len(vector_hash) != 64:
                raise ValueError("vector hash")
        elif vector_hash is not None:
            raise ValueError("unexpected vector hash")
        return payload
    except (ValueError, KeyError, TypeError, OverflowError, binascii.Error) as exc:
        raise HTTPException(status_code=409, detail="Search cursor is invalid or expired") from exc


def _keyword_page(db: Session, user_id: int, kb_id: int | None, query: str,
                  offset: int, limit: int, category_id: int | None = None,
                  tag_ids: tuple[int, ...] = ()):
    # Recursive strpos enumerates exact, case-sensitive Unicode matches inside
    # PostgreSQL. The recursion and returned page are both bounded.
    sql = """
        WITH RECURSIVE matches AS (
          SELECT d.id AS document_id, v.id AS version_id,
                 strpos(v.extracted_text, :needle) AS pos, 1 AS occurrence
          FROM documents d JOIN knowledge_bases k ON k.id = d.knowledge_base_id AND k.user_id = :user_id
            JOIN document_content_versions v
            ON v.document_id = d.id AND v.version = d.content_version
          WHERE d.user_id = :user_id AND (CAST(:kb_id AS integer) IS NULL OR d.knowledge_base_id = :kb_id)
            AND (CAST(:category_id AS integer) IS NULL OR d.category_id = :category_id)
            AND d.status = 'ready' AND v.extracted_text IS NOT NULL
            AND strpos(v.extracted_text, :needle) > 0
    """ + _tag_filter_sql(tag_ids) + """
          UNION ALL
          SELECT m.document_id, m.version_id,
                 m.pos + strpos(substring(v.extracted_text FROM m.pos + 1), :needle),
                 m.occurrence + 1
          FROM matches m JOIN document_content_versions v ON v.id = m.version_id
          WHERE m.occurrence <= :max_occurrence
            AND strpos(substring(v.extracted_text FROM m.pos + 1), :needle) > 0
        ), page AS (
          SELECT document_id, version_id, pos FROM matches
          ORDER BY document_id, pos LIMIT :take OFFSET :offset
        )
        SELECT m.document_id, d.knowledge_base_id, k.name AS knowledge_base_name,
               COALESCE(d.display_name, d.original_filename) AS title, d.content_type,
               d.content_version, units.matched_units AS source_units,
               m.pos - 1 AS start_char, m.pos - 1 + char_length(:needle) AS end_char,
               substring(v.extracted_text FROM greatest(1, m.pos - 80)
                         FOR char_length(:needle) + 160) AS snippet
        FROM page m JOIN documents d ON d.id = m.document_id
          JOIN knowledge_bases k ON k.id = d.knowledge_base_id AND k.user_id = :user_id
          JOIN document_content_versions v ON v.id = m.version_id
          LEFT JOIN LATERAL (
            SELECT jsonb_agg(x.item ORDER BY x.ordinal) AS matched_units FROM (
              SELECT u.item, u.ordinal
              FROM jsonb_array_elements(coalesce(v.source_units, '[]'::jsonb))
                   WITH ORDINALITY AS u(item, ordinal)
              WHERE (u.item->>'start_char')::int < m.pos - 1 + char_length(:needle)
                AND (u.item->>'end_char')::int > m.pos - 1
              ORDER BY u.ordinal LIMIT 101
            ) x
          ) units ON TRUE
        ORDER BY m.document_id, m.pos
    """
    return db.execute(text(sql), {"user_id": user_id, "kb_id": kb_id,
                              "category_id": category_id, "needle": query,
                              "max_occurrence": MAX_OFFSET, "take": limit + 1,
                              "offset": offset, **_filter_params(tag_ids)}).all()


def _locator(units: list[dict] | None, start: int, end: int) -> dict | None:
    locator = locator_for_range(units, start, end)
    if locator is None:
        pages = list(dict.fromkeys(unit["page_number"] for unit in units or []
                                   if unit.get("page_number") is not None
                                   and start < unit["end_char"] and end > unit["start_char"]))
        if pages:
            return {"status": "available", "source_unit_count": len(pages),
                    "locations": [{"kind": "pdf_page", "page_number": page} for page in pages[:100]]}
    if locator is not None and locator.get("status") == "available":
        matching = next((unit for unit in units or [] if unit.get("locator") is not None
                         and start < unit["end_char"] and end > unit["start_char"]), None)
        if matching is not None:
            locator["source_unit_order"] = matching.get("order")
    return locator


def _semantic_units(db: Session, user_id: int, kb_id: int | None, hits: list) -> dict[int, list[dict] | None]:
    """Fetch only intersecting source units for one bounded page, never full bodies."""
    if not hits:
        return {}
    targets = [{"idx": index, "document_id": hit.document_id,
                "knowledge_base_id": hit.knowledge_base_id,
                "content_version": hit.content_version, "start_char": hit.start_char,
                "end_char": hit.end_char} for index, hit in enumerate(hits)]
    rows = db.execute(text("""
        SELECT h.idx, matched.units
        FROM jsonb_to_recordset(CAST(:targets AS jsonb))
          AS h(idx int, document_id int, knowledge_base_id int, content_version int, start_char int, end_char int)
        JOIN documents d ON d.id = h.document_id AND d.user_id = :user_id
          AND d.knowledge_base_id = h.knowledge_base_id
          AND (CAST(:kb_id AS integer) IS NULL OR d.knowledge_base_id = :kb_id) AND d.status = 'ready'
          AND d.content_version = h.content_version
        JOIN document_content_versions v ON v.document_id = d.id AND v.version = d.content_version
        LEFT JOIN LATERAL (
          SELECT jsonb_agg(x.item ORDER BY x.ordinal) AS units FROM (
            SELECT u.item, u.ordinal
            FROM jsonb_array_elements(coalesce(v.source_units, '[]'::jsonb))
              WITH ORDINALITY AS u(item, ordinal)
            WHERE (u.item->>'start_char')::int < h.end_char
              AND (u.item->>'end_char')::int > h.start_char
            ORDER BY u.ordinal LIMIT 101
          ) x
        ) matched ON TRUE
    """), {"targets": json.dumps(targets), "user_id": user_id, "kb_id": kb_id}).all()
    if len(rows) != len(hits):
        raise HTTPException(status_code=409, detail="Document version changed; search again")
    return {row.idx: row.units for row in rows}


@router.post("/{kb_id}/search", response_model=SearchResponse)
def search_documents(kb_id: int, request: SearchRequest,
                     current_user: Annotated[User, Depends(get_current_user)],
                     db: Annotated[Session, Depends(get_db)]) -> SearchResponse:
    return _search_with_errors(kb_id, request, current_user, db)


@direct_router.post("/document-search", response_model=SearchResponse)
def search_documents_scoped(request: ScopedSearchRequest,
                            current_user: Annotated[User, Depends(get_current_user)],
                            db: Annotated[Session, Depends(get_db)]) -> SearchResponse:
    if request.scope == "current" and request.knowledge_base_id is None:
        raise HTTPException(status_code=422, detail="Current scope requires a knowledge base")
    if request.scope == "all" and request.knowledge_base_id is not None:
        raise HTTPException(status_code=422, detail="All scope cannot specify a knowledge base")
    return _search_with_errors(request.knowledge_base_id, request, current_user, db)


def _search_with_errors(kb_id: int | None, request: SearchRequest, current_user: User,
                        db: Session) -> SearchResponse:
    try:
        return _search_documents(kb_id, request, current_user, db)
    except DBAPIError as exc:
        code = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
        try:
            db.rollback()
        except DBAPIError:
            pass
        if code == "57014":
            raise HTTPException(status_code=504, detail="Search database query timed out") from None
        if code in {"55P03", "40P01", "40001"} or (code and code.startswith("08")):
            raise HTTPException(status_code=503, detail="Search database is temporarily unavailable") from None
        raise HTTPException(status_code=503, detail="Search database query failed") from None


def _search_documents(kb_id: int | None, request: SearchRequest, current_user: User,
                      db: Session) -> SearchResponse:
    # Transaction-local, per-statement limit covers both the snapshot and search SQL.
    # It does not claim to bound external embedding HTTP time or the whole request.
    db.execute(text("SELECT set_config('statement_timeout', '5000', true)"))
    if kb_id is not None:
        owned_knowledge_base(db, current_user.id, kb_id)
    category_id = request.category_id if isinstance(request, ScopedSearchRequest) else None
    tag_ids = tuple(sorted(set(request.tag_ids))) if isinstance(request, ScopedSearchRequest) else ()
    if category_id is not None:
        category = db.get(DocumentCategory, category_id)
        if category is None or category.user_id != current_user.id:
            raise HTTPException(status_code=404, detail="Category not found")
    for tag_id in tag_ids:
        tag = db.get(DocumentTag, tag_id)
        if tag is None or tag.user_id != current_user.id:
            raise HTTPException(status_code=404, detail="Tag not found")
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query must contain non-whitespace text")
    snapshot = _snapshot(db, current_user.id, kb_id)
    profile_key = resolve_embedding_profile().key if request.mode == "semantic" else None
    context = _cursor_context(user_id=current_user.id, kb_id=kb_id, query=query,
                              mode=request.mode, category_id=category_id,
                              tag_ids=tag_ids, snapshot=snapshot, profile_key=profile_key)
    cursor_payload = _decode_cursor(request.cursor, context) if request.cursor else None
    offset = cursor_payload["offset"] if cursor_payload else 0
    page_limit = min(request.limit, MAX_OFFSET - offset)
    vector_hash = None
    if request.mode == "keyword":
        rows = _keyword_page(db, current_user.id, kb_id, query, offset, page_limit,
                             category_id, tag_ids)
        hits = [SearchHit(document_id=row.document_id,
                          knowledge_base_id=row.knowledge_base_id,
                          knowledge_base_name=row.knowledge_base_name, title=row.title,
                          content_type=row.content_type, content_version=row.content_version,
                          snippet=row.snippet, start_char=row.start_char, end_char=row.end_char,
                          locator=_locator(row.source_units, row.start_char, row.end_char),
                          score=None, preview_available=True) for row in rows[:page_limit]]
    else:
        try:
            rows, vector_hash = retrieve_chunks_page(
                db, current_user, query, knowledge_base_id=kb_id, offset=offset,
                limit=page_limit, category_id=category_id, tag_ids=tag_ids,
                expected_vector_hash=cursor_payload.get("vector_hash") if cursor_payload else None)
        except SearchVectorChanged as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (EmbeddingServiceError, EmbeddingValidationError, OllamaEmbeddingError) as exc:
            raise HTTPException(status_code=502, detail="Query embedding failed") from exc
        units = _semantic_units(db, current_user.id, kb_id, rows[:page_limit])
        hits = [SearchHit(document_id=hit.document_id,
                          knowledge_base_id=hit.knowledge_base_id,
                          knowledge_base_name=hit.knowledge_base_name, title=hit.title,
                          content_type=hit.content_type, content_version=hit.content_version,
                          snippet=hit.chunk_text[:240], start_char=hit.start_char,
                          end_char=hit.end_char,
                          locator=_locator(units[index], hit.start_char, hit.end_char),
                          score=hit.distance, preview_available=True)
                for index, hit in enumerate(rows[:page_limit])]
    more_rows = len(rows) > page_limit
    # READ COMMITTED may see a Worker publish between the initial version digest
    # and the page query. Reject that page instead of signing an obsolete digest.
    if _snapshot(db, current_user.id, kb_id) != snapshot:
        raise HTTPException(status_code=409, detail="Knowledge base versions changed; search again")
    next_offset = offset + page_limit
    window_exhausted = more_rows and next_offset >= MAX_OFFSET
    has_more = more_rows and not window_exhausted
    cursor = _encode_cursor({**context, "offset": next_offset, "expires": int(time.time()) + 900,
                             "vector_hash": vector_hash}) if has_more else None
    return SearchResponse(results=hits, query_mode=request.mode,
                          score_kind="cosine_distance" if request.mode == "semantic" else None,
                          has_more=has_more, next_cursor=cursor,
                          window_exhausted=window_exhausted)
