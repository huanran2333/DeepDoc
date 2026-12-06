"""PostgreSQL contracts for BM25, RRF and Agent search delivery."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from app.agent.runtime import DocumentAccessError, DocumentRuntime
from app.agent.tool_events import ToolEventRecorder
from app.db.models import (AgentEvidenceAlias, ChatSession, Chunk, ChunkSearchIndex,
                           ChunkSearchTerm, Document, DocumentContentVersion, KnowledgeBase, User)
from app.db.session import SessionLocal
from app.embeddings import resolve_embedding_profile
from app.lexical_index import index_chunks, tokenize_v1
from app.retrieval import retrieve_chunks
from evaluation.offline.observation import _final_citations


def _vector(first: float, second: float = 0) -> list[float]:
    return [first, second] + [0.0] * 1022


def _scope() -> tuple[int, int, int]:
    with SessionLocal() as db:
        user = User(email=f"bm25-{uuid4()}@example.com")
        db.add(user)
        db.flush()
        kb = KnowledgeBase(user_id=user.id, name="Search", is_default=True)
        chat = ChatSession(user_id=user.id)
        db.add_all([kb, chat])
        db.commit()
        return user.id, kb.id, chat.id


def _document(user_id: int, kb_id: int, texts: list[str], *,
              source_units: list[dict] | None = None, vector: list[float] | None = None) -> int:
    body = "\n".join(texts)
    with SessionLocal() as db:
        doc = Document(user_id=user_id, knowledge_base_id=kb_id,
                       original_filename=f"{uuid4()}.txt", storage_path="test-only",
                       content_type="text/plain", file_size_bytes=len(body),
                       sha256_digest=uuid4().hex, status="ready", extracted_text=body)
        db.add(doc)
        db.flush()
        db.add(DocumentContentVersion(document_id=doc.id, version=1, extracted_text=body,
                                      source_units=source_units or [], parser_version="test"))
        profile = resolve_embedding_profile()
        records = []
        cursor = 0
        for order, text in enumerate(texts):
            records.append(Chunk(document_id=doc.id, content_version=1,
                                 chunk_order=order, chunk_text=text,
                                 start_char=cursor, end_char=cursor + len(text),
                                 chunk_size_chars=1000, chunk_overlap_chars=0,
                                 embedding=vector, embedding_profile=profile.key if vector else None,
                                 embedding_dimension=profile.dimension if vector else None))
            cursor += len(text) + 1
        db.add_all(records)
        index_chunks(db, records)
        db.commit()
        return doc.id


def test_tokenizer_covers_chinese_words_numbers_and_identifiers():
    tokens = tokenize_v1("合同没有迟交罚款。HOVER 2-hop v1.2")
    assert {"合同", "迟交", "罚款", "hover", "2-hop", "2", "hop", "v1.2"} <= set(tokens)


def test_bm25_and_vector_rrf_fuse_without_ts_rank(monkeypatch):
    user_id, kb_id, _ = _scope()
    both = _document(user_id, kb_id, ["PostgreSQL pgvector stores document vectors"], vector=_vector(1))
    _document(user_id, kb_id, ["unrelated semantic neighbour"], vector=_vector(1))
    _document(user_id, kb_id, ["PostgreSQL PostgreSQL lexical match"], vector=_vector(0, 1))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: _vector(1))
    with SessionLocal() as db:
        result = retrieve_chunks(db, db.get(User, user_id), "PostgreSQL", top_k=3,
                                 knowledge_base_id=kb_id)
    assert len(result.results) == 3
    assert result.results[0].document_id == both
    assert result.results[0].bm25_score > 0
    assert result.results[0].rrf_score > 1 / 61
    assert any(row.bm25_score == 0 for row in result.results)


def test_bm25_only_and_document_scope_enforced():
    user_id, kb_id, _ = _scope()
    chosen = _document(user_id, kb_id, ["采购延迟未量化 204 units"])
    other = _document(user_id, kb_id, ["采购延迟未量化 300 units"])
    foreign_user, foreign_kb, _ = _scope()
    _document(foreign_user, foreign_kb, ["采购延迟未量化 secret"])
    with SessionLocal() as db:
        user = db.get(User, user_id)
        rows = retrieve_chunks(db, user, "采购延迟", top_k=5,
                               knowledge_base_id=kb_id, document_ids=(chosen,))
        assert [row.document_id for row in rows.results] == [chosen]
        all_rows = retrieve_chunks(db, user, "采购延迟", top_k=5, knowledge_base_id=kb_id)
        assert {row.document_id for row in all_rows.results} == {chosen, other}
        assert all(row.distance == 1.0 for row in all_rows.results)


def test_multi_query_grouping_deduplicates_and_respects_total_top_k(monkeypatch):
    user_id, kb_id, chat_id = _scope()
    first = _document(user_id, kb_id, ["Northstar budget 1.2 million"], vector=_vector(1))
    second = _document(user_id, kb_id, ["Meridian budget 1.5 million"], vector=_vector(1))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: _vector(1))
    runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=chat_id)
    runtime.begin_invocation()
    result = runtime.search_chunks(["budget", "budget", "million"], 2, [first, second], True)
    assert result["query_count"] == 2
    assert result["count"] == 2
    assert {row["document_id"] for row in result["results"]} == {first, second}
    assert len({row["chunk_id"] for row in result["results"]}) == 2
    assert all("quote" in row for row in result["results"])


def test_repeated_chunk_is_short_only_after_real_tool_message(monkeypatch):
    user_id, kb_id, chat_id = _scope()
    doc_id = _document(user_id, kb_id, ["Alpha source content"], vector=_vector(1))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: _vector(1))
    runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=chat_id)
    runtime.begin_invocation()
    first = runtime.search_chunks("Alpha")
    marker = first["results"][0]["citation_ref"]
    evidence_id = first["results"][0]["evidence_id"]
    assert "quote" in runtime.search_chunks("Alpha")["results"][0]  # not yet delivered
    offloaded = ToolEventRecorder(runtime, "Alpha", "run-offloaded")
    assert not any(row["phase"] == "evidence_delivered" for row in offloaded.message(
        ToolMessage(name="search_chunks", tool_call_id="offloaded",
                    content=json.dumps({"results": [{"citation_ref": marker,
                                                   "chunk_id": first["results"][0]["chunk_id"]}]}))))
    assert "quote" in runtime.search_chunks("Alpha")["results"][0]
    published = runtime.publish_tool_result(first)
    recorder = ToolEventRecorder(runtime, "Alpha", "run-1")
    events = recorder.message(ToolMessage(name="search_chunks", tool_call_id="call-1",
                                          content=json.dumps(published)))
    assert any(row["phase"] == "evidence_delivered" for row in events)
    repeated = runtime.publish_tool_result(runtime.search_chunks("Alpha"))["results"][0]
    assert repeated == {"document_id": doc_id, "content_version": 1,
                        "chunk_id": first["results"][0]["chunk_id"],
                        "citation_ref": marker, "already_delivered": True}
    assert not any(row["phase"] == "evidence_delivered" for row in recorder.message(
        ToolMessage(name="search_chunks", tool_call_id="call-2",
                    content=json.dumps({"results": [repeated]}))))
    restarted = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=chat_id)
    restarted.begin_invocation()
    later = restarted.search_chunks("Alpha")["results"][0]
    assert later["citation_ref"] == marker and later["evidence_id"] == evidence_id
    assert later["quote"] == "Alpha source content"  # another Run must see the quote
    with SessionLocal() as db:
        assert db.query(AgentEvidenceAlias).filter_by(session_id=chat_id).count() == 1


def test_locator_is_compact_for_model_but_full_in_evidence_and_e3(monkeypatch):
    user_id, kb_id, chat_id = _scope()
    body = "Slide budget table"
    units = [{"order": n, "kind": "pptx_table_cell", "start_char": 0,
              "end_char": len(body), "page_number": None,
              "locator": {"slide_number": 2, "shape_index": n,
                          "row": n, "column": 1, "group_path": [1, 2, 3]}}
             for n in range(5)]
    _document(user_id, kb_id, [body], source_units=units, vector=_vector(1))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: _vector(1))
    runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=chat_id)
    runtime.begin_invocation()
    result = runtime.search_chunks("budget")["results"][0]
    assert len(result["locator"]["locations"]) == 3
    assert result["locator"]["more_locations"] is True
    full = runtime.verify_evidence(result["evidence_id"])
    assert len(full.locator["locations"]) == 5
    published = runtime.publish_tool_result({"results": [result]})
    recorder = ToolEventRecorder(runtime, "budget", "run-locator")
    events = recorder.message(ToolMessage(name="search_chunks", tool_call_id="locator-call",
                                          content=json.dumps(published)))
    delivered = next(row for row in events if row["phase"] == "evidence_delivered")
    assert len(delivered["items"][0]["locator"]["locations"]) == 5
    assert delivered["items"][0]["delivered_quote"] == body
    detail = {"session_id": chat_id, "answer": f"Budget {result['citation_ref']}",
              "citation_refs": {result["citation_ref"]: result["evidence_id"]},
              "source_evidence_ids": [result["evidence_id"]]}
    observed = _final_citations(detail, [{"evidence_id": result["evidence_id"]}], session_id=chat_id)
    assert observed[0]["evidence_id"] == result["evidence_id"]


def test_foreign_document_filter_rejected_and_version_update_excludes_old(monkeypatch):
    user_id, kb_id, chat_id = _scope()
    old = _document(user_id, kb_id, ["old keyword"], vector=_vector(1))
    foreign_user, foreign_kb, _ = _scope()
    foreign = _document(foreign_user, foreign_kb, ["foreign keyword"], vector=_vector(1))
    with SessionLocal() as db:
        other_kb = KnowledgeBase(user_id=user_id, name="Other", is_default=False)
        db.add(other_kb)
        db.commit()
        other_kb_id = other_kb.id
    different_kb = _document(user_id, other_kb_id, ["other knowledge base keyword"], vector=_vector(1))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: _vector(1))
    runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=chat_id)
    with pytest.raises(DocumentAccessError):
        runtime.search_chunks("keyword", document_ids=[foreign])
    with pytest.raises(DocumentAccessError):
        runtime.search_chunks("keyword", document_ids=[different_kb])
    with SessionLocal() as db:
        doc = db.get(Document, old)
        doc.content_version = 2
        doc.extracted_text = "new keyword"
        db.add(DocumentContentVersion(document_id=old, version=2, extracted_text="new keyword",
                                      source_units=[], parser_version="test"))
        profile = resolve_embedding_profile()
        chunk = Chunk(document_id=old, content_version=2, chunk_order=0,
                      chunk_text="new keyword", start_char=0, end_char=11,
                      chunk_size_chars=100, chunk_overlap_chars=0,
                      embedding=_vector(1), embedding_profile=profile.key,
                      embedding_dimension=profile.dimension)
        db.add(chunk)
        index_chunks(db, [chunk])
        db.commit()
        results = retrieve_chunks(db, db.get(User, user_id), "old keyword", top_k=5,
                                  knowledge_base_id=kb_id)
        assert all(row.chunk_text != "old keyword" for row in results.results)
        assert all(row.chunk_text == "new keyword" for row in results.results)
        db.delete(doc)
        db.commit()
        assert (db.query(ChunkSearchIndex).join(Chunk).filter(Chunk.document_id == old).count() == 0)
        assert (db.query(ChunkSearchTerm).join(Chunk).filter(Chunk.document_id == old).count() == 0)
