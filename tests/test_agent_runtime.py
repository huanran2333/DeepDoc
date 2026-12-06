"""Owner-scoped document tools and persisted evidence on the isolated test DB."""

import io
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.citations import resolve_answer_citations, validate_answer_citations
from app.agent.runtime import DocumentAccessError, DocumentRuntime
from app.api import documents as documents_api
from app.db.session import SessionLocal
from app.db.models import AgentEvidence, Document
from tests.document_job_support import upload_then_run_worker
from app.main import app


def _account(client):
    email = f"agent-runtime-{uuid4()}@example.com"
    password = "test-only-password"
    assert client.post("/auth/register", json={"email": email, "password": password}).status_code == 201
    token = client.post("/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_parallel_short_reference_allocation_is_unique():
    runtime = DocumentRuntime(SessionLocal, user_id=1, knowledge_base_id=1)
    ids = [str(uuid4()) for _ in range(40)]
    with ThreadPoolExecutor(max_workers=8) as workers:
        refs = list(workers.map(runtime._reference, ids))
    assert len(set(refs)) == len(ids)
    assert all(runtime.citation_ids[ref] == evidence_id for ref, evidence_id in zip(refs, ids))


def test_five_tools_evidence_and_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    monkeypatch.setattr("app.retrieval.generate_embedding", lambda _query: [0.1] * 1024)
    client = TestClient(app)
    owner = _account(client)
    other = _account(client)
    kb = client.post("/knowledge-bases", json={"name": "Agent test KB"}, headers=owner).json()["id"]
    other_kb = client.post("/knowledge-bases", json={"name": "Other KB"}, headers=owner).json()["id"]
    response = upload_then_run_worker(client, "/documents", headers=owner, data={"knowledge_base_id": str(kb)},
                           files={"file": ("notes.txt", io.BytesIO(b"alpha evidence\nbeta comparison"), "text/plain")})
    assert response.status_code == 202 and response.json()["status"] == "ready"
    doc_id = response.json()["id"]
    user_id = response.json()["user_id"]
    runtime = DocumentRuntime(SessionLocal, user_id, kb)
    assert [d["document_id"] for d in runtime.list_documents()["documents"]] == [doc_id]
    read = runtime.read_document(doc_id, 1, 1)
    assert read["total_lines"] == 2 and read["has_more"] and read["truncated"]
    evidence_id = read["evidence"][0]["evidence_id"]
    visible = runtime.publish_tool_result(read, read_document=True)
    reference = visible["evidence"][0]["citation_ref"]
    assert "evidence_id" not in visible["evidence"][0]
    assert runtime.resolve_reference(reference) == evidence_id
    assert resolve_answer_citations(f"answer {reference}", runtime,
                                    target_document_ids={doc_id})["all_valid"]
    repeat = runtime.read_document(doc_id, 1, 1)
    assert repeat["evidence"][0]["evidence_id"] == evidence_id
    assert repeat["evidence"][0]["citation_ref"] == reference
    different = runtime.read_document(doc_id, 2, 1)
    assert different["evidence"][0]["evidence_id"] != evidence_id
    assert different["evidence"][0]["citation_ref"] != reference
    other_turn = DocumentRuntime(SessionLocal, user_id, kb)
    same_range = other_turn.read_document(doc_id, 1, 1)
    assert same_range["evidence"][0]["evidence_id"] == evidence_id
    assert same_range["evidence"][0]["citation_ref"] == reference
    assert resolve_answer_citations(reference, other_turn)["all_valid"]
    new_visible = other_turn.publish_tool_result(same_range, read_document=True)
    new_ref = new_visible["evidence"][0]["citation_ref"]
    historical = resolve_answer_citations(f"earlier {reference}; current {new_ref}", other_turn,
                                          target_document_ids={doc_id})
    assert historical["all_valid"] and historical["historical_refs"] == []
    assert {item["citation_ref"] for item in historical["sources"]} == {new_ref}
    assert not resolve_answer_citations(f"[evidence:{evidence_id}]", runtime)["all_valid"]
    runtime.begin_invocation()
    assert not resolve_answer_citations(reference, runtime)["all_valid"]
    assert runtime.verify_evidence(evidence_id).document_id == doc_id
    assert runtime.find_in_document(doc_id, "beta")["count"] == 1
    assert runtime.search_chunks("alpha")["count"] > 0
    assert validate_answer_citations(f"answer [evidence:{evidence_id}]", runtime)["all_valid"]
    assert not validate_answer_citations("[evidence:invented]", runtime)["all_valid"]
    assert not validate_answer_citations("uncited answer", runtime)["has_citations"]
    assert not validate_answer_citations("uncited document answer", runtime,
                                         require_citation=True)["all_valid"]
    assert client.get(f"/agent/evidence/{evidence_id}", headers=owner).json()["status"] == "available"
    assert client.get(f"/agent/evidence/{evidence_id}", headers=other).status_code == 404
    with pytest.raises(DocumentAccessError):
        DocumentRuntime(SessionLocal, user_id, other_kb).read_document(doc_id)
    assert client.delete(f"/documents/{doc_id}", headers=owner).status_code == 204
    assert client.get(f"/agent/evidence/{evidence_id}", headers=owner).json()["status"] == "source_deleted"
    with SessionLocal() as db:
        assert db.get(AgentEvidence, evidence_id).quote == ""
    with pytest.raises(DocumentAccessError):
        runtime.verify_evidence(evidence_id)


def test_document_tool_pagination_and_reference_coverage(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    owner = _account(client)
    kb = client.post("/knowledge-bases", json={"name": "Paged KB"}, headers=owner).json()["id"]
    ids = []
    for name in ("a.txt", "b.txt"):
        body = b"alpha alpha\nbeta a" if name == "a.txt" else b"alpha alpha\nbeta b"
        response = upload_then_run_worker(client, "/documents", headers=owner, data={"knowledge_base_id": str(kb)},
                               files={"file": (name, io.BytesIO(body), "text/plain")})
        assert response.status_code == 202
        ids.append(response.json()["id"])
    runtime = DocumentRuntime(SessionLocal, response.json()["user_id"], kb)
    first = runtime.list_documents(limit=1)
    assert len(first["documents"]) == 1 and first["has_more"] and first["next_offset"] == 1
    assert runtime.list_documents(offset=first["next_offset"], limit=1)["documents"][0]["document_id"] == ids[1]
    found = runtime.find_in_document(ids[0], "alpha", limit=1)
    assert found["count"] == 1 and found["has_more"] and found["next_start_char"] == 5
    assert runtime.find_in_document(ids[0], "alpha", limit=1,
                                    start_char=found["next_start_char"])["count"] == 1
    empty = runtime.read_document(ids[0], start_line=99)
    assert empty["evidence"] == [] and empty["start_char"] == empty["end_char"]
    assert empty["partial_line"] is False and empty["next_start_char"] is None
    read = runtime.read_document(ids[0], max_lines=1)
    visible = runtime.publish_tool_result(read, read_document=True)
    ref = visible["evidence"][0]["citation_ref"]
    incomplete = resolve_answer_citations(f"Only A {ref}", runtime, target_document_ids=set(ids))
    assert incomplete["comparison_coverage"]["missing_read_document_ids"] == [ids[1]]
    assert incomplete["comparison_coverage"]["missing_cited_document_ids"] == [ids[1]]
    assert not incomplete["all_valid"] and not incomplete["semantic_support_checked"]


def test_version_readiness_cancellation_and_invalid_citations(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    owner = _account(client)
    kb = client.post("/knowledge-bases", json={"name": "Version KB"}, headers=owner).json()["id"]
    response = upload_then_run_worker(client, "/documents", headers=owner, data={"knowledge_base_id": str(kb)},
                           files={"file": ("notes.txt", io.BytesIO(b"first fact\nsecond fact"), "text/plain")})
    assert response.status_code == 202
    doc_id, user_id = response.json()["id"], response.json()["user_id"]
    runtime = DocumentRuntime(SessionLocal, user_id, kb)
    evidence_id = runtime.read_document(doc_id, 1, 1)["evidence"][0]["evidence_id"]
    assert not validate_answer_citations(f"[evidence:{uuid4()}]", runtime)["all_valid"]
    assert not validate_answer_citations(f"[evidence:{evidence_id}]", DocumentRuntime(SessionLocal, user_id, kb + 999))["all_valid"]
    with pytest.raises(DocumentAccessError):
        runtime.read_document(doc_id, 0, 1)
    with pytest.raises(DocumentAccessError):
        runtime.find_in_document(doc_id, "", 1)
    runtime.cancelled = True
    with pytest.raises(DocumentAccessError):
        runtime.list_documents()
    runtime.cancelled = False
    with SessionLocal() as db:
        document = db.get(Document, doc_id)
        document.status = "processing"
        db.commit()
    with pytest.raises(DocumentAccessError):
        runtime.verify_evidence(evidence_id)
    with SessionLocal() as db:
        document = db.get(Document, doc_id)
        document.status = "ready"
        document.content_version += 1
        db.commit()
    with pytest.raises(DocumentAccessError):
        runtime.verify_evidence(evidence_id)
    assert client.get(f"/agent/evidence/{evidence_id}", headers=owner).json()["status"] == "unverifiable"


def test_long_document_read_reports_actual_coverage(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    owner = _account(client)
    kb = client.post("/knowledge-bases", json={"name": "Long KB"}, headers=owner).json()["id"]
    body = "".join(f"line {line}\n" for line in range(1, 602)).encode()
    response = upload_then_run_worker(client, "/documents", headers=owner, data={"knowledge_base_id": str(kb)},
                           files={"file": ("long.txt", io.BytesIO(body), "text/plain")})
    assert response.status_code == 202
    runtime = DocumentRuntime(SessionLocal, response.json()["user_id"], kb)
    first = runtime.read_document(response.json()["id"], 1, 500)
    assert first["total_lines"] == 601 and first["lines_read"] == 500
    assert first["has_more"] and first["truncated"] and first["end_line"] == 500
    assert first["evidence"][0]["quote"].endswith("line 500\n")
    second = runtime.read_document(response.json()["id"], 501, 101)
    assert second["lines_read"] == 101 and not second["has_more"]
    assert first["evidence"][0]["end_char"] == second["evidence"][0]["start_char"]


def test_single_long_line_is_bounded_and_resumable(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    owner = _account(client)
    kb = client.post("/knowledge-bases", json={"name": "Cursor KB"}, headers=owner).json()["id"]
    response = upload_then_run_worker(client, "/documents", headers=owner, data={"knowledge_base_id": str(kb)},
                           files={"file": ("long-line.txt", io.BytesIO(b"A" * 40_000), "text/plain")})
    assert response.status_code == 202
    runtime = DocumentRuntime(SessionLocal, response.json()["user_id"], kb)
    first = runtime.read_document(response.json()["id"], 1, 1)
    assert len(first["evidence"][0]["quote"]) == 32_000
    assert first["partial_line"] and first["has_more"] and first["next_start_char"] == 32_000
    second = runtime.read_document(response.json()["id"], 1, 1, start_char=first["next_start_char"])
    assert second["evidence"][0]["start_char"] == 32_000
    assert len(second["evidence"][0]["quote"]) == 8_000
    assert not second["has_more"] and second["next_start_char"] is None
    comparison_input = runtime.read_document(response.json()["id"], 1, 1, max_chars=3_000)
    assert len(comparison_input["evidence"][0]["quote"]) == 3_000
    with pytest.raises(DocumentAccessError):
        runtime.read_document(response.json()["id"], 1, 1, max_chars=32_001)
