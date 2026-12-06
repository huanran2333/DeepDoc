"""PostgreSQL integration checks for durable session citation allocation."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
from threading import Barrier
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from sqlalchemy.exc import IntegrityError
from fastapi.testclient import TestClient

from app.agent import execution, runs
from app.agent.citations import resolve_answer_citations
from app.agent.runtime import DocumentRuntime
from app.agent.session_aliases import register
from app.api import documents as documents_api
from app.db.models import AgentEvidence, AgentEvidenceAlias, ChatSession, User
from app.db.session import SessionLocal
from app.main import app
from tests.document_job_support import upload_then_run_worker


def _session() -> tuple[int, int]:
    with SessionLocal() as db:
        user = User(email=f"alias-{uuid4()}@example.test")
        db.add(user)
        db.flush()
        chat = ChatSession(user_id=user.id)
        db.add(chat)
        db.commit()
        return user.id, chat.id


def _register(session_id: int, user_id: int, evidence_id: str) -> int:
    with SessionLocal() as db:
        number = register(db, session_id=session_id, user_id=user_id,
                          evidence_id=evidence_id)
        db.commit()
        return number


def test_concurrent_registration_is_unique_and_restart_stable():
    user_id, session_id = _session()
    evidence_ids = [str(uuid4()) for _ in range(12)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        numbers = list(pool.map(lambda evidence_id: _register(session_id, user_id, evidence_id),
                                evidence_ids))
    assert sorted(numbers) == list(range(1, 13))
    assert [_register(session_id, user_id, evidence_id) for evidence_id in evidence_ids] == numbers
    with SessionLocal() as db:
        assert db.query(AgentEvidenceAlias).filter_by(session_id=session_id).count() == 12


def test_parallel_document_tools_finish_and_keep_aliases_unique(monkeypatch, tmp_path):
    """Multiple Evidence transactions in one Run cannot invert database and registry locks."""
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    with TestClient(app) as client:
        credentials = {"email": f"parallel-{uuid4()}@example.test",
                       "password": "test-only-password"}
        user_id = client.post("/auth/register", json=credentials).json()["id"]
        token = client.post("/auth/login", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        kb_id = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
        session_id = client.post("/chat/sessions", headers=headers).json()["id"]
        body = "\n".join(f"Alpha Beta Gamma configuration line {n}" for n in range(12))
        uploaded = upload_then_run_worker(client, "/documents", headers=headers,
            data={"knowledge_base_id": str(kb_id)},
            files={"file": ("parallel.txt", io.BytesIO(body.encode()), "text/plain")})
        assert uploaded.status_code == 202 and uploaded.json()["status"] == "ready"
        document_id = uploaded.json()["id"]
        runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=session_id)
        runtime.begin_invocation()
        existing = runtime.read_document(document_id)["evidence"][0]
        assert existing["citation_ref"] == "[1]"
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(runtime.find_in_document, document_id, term)
                       for term in ("Alpha", "Beta", "Gamma")]
            futures.append(pool.submit(runtime.read_document, document_id))
            results = [future.result(timeout=10) for future in futures]
        evidence = [row for result in results
                    for row in result.get("matches", result.get("evidence", []))]
        assert len({row["evidence_id"] for row in evidence}) >= 4
        assert any(row["evidence_id"] == existing["evidence_id"] and
                   row["citation_ref"] == "[1]" for row in evidence)
        markers = {row["evidence_id"]: row["citation_ref"] for row in evidence}
        assert all(runtime.resolve_reference(marker) == evidence_id
                   for evidence_id, marker in markers.items())
        with ThreadPoolExecutor(max_workers=4) as pool:
            reversed_results = [future.result(timeout=10) for future in [
                pool.submit(runtime.read_document, document_id),
                *(pool.submit(runtime.find_in_document, document_id, term)
                  for term in ("Gamma", "Beta", "Alpha")),
            ]]
        assert all(markers[row["evidence_id"]] == row["citation_ref"]
                   for result in reversed_results
                   for row in result.get("matches", result.get("evidence", [])))
        with SessionLocal() as db:
            aliases = db.query(AgentEvidenceAlias).filter_by(session_id=session_id).all()
            assert len({row.citation_no for row in aliases}) == len(aliases)
            assert len({row.evidence_id for row in aliases}) == len(aliases)
            assert len(aliases) == len(markers)


def test_agent_graph_completes_four_parallel_evidence_tools(monkeypatch, tmp_path):
    """Controlled model requests four real tools through the production Agent graph."""
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    with TestClient(app) as client:
        credentials = {"email": f"graph-parallel-{uuid4()}@example.test",
                       "password": "test-only-password"}
        user_id = client.post("/auth/register", json=credentials).json()["id"]
        token = client.post("/auth/login", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        kb_id = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
        session_id = client.post("/chat/sessions", headers=headers).json()["id"]
        body = "\n".join(f"loadSidebar auto2top docsify configuration {n}"
                         for n in range(10))
        uploaded = upload_then_run_worker(client, "/documents", headers=headers,
            data={"knowledge_base_id": str(kb_id)},
            files={"file": ("config.txt", io.BytesIO(body.encode()), "text/plain")})
        assert uploaded.status_code == 202 and uploaded.json()["status"] == "ready"
        document_id = uploaded.json()["id"]
        runtime = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=session_id)
        runtime.begin_invocation()
        barrier = Barrier(4)
        original_find = runtime.find_in_document
        original_read = runtime.read_document

        def find(*args, **kwargs):
            barrier.wait(timeout=5)
            return original_find(*args, **kwargs)

        def read(*args, **kwargs):
            barrier.wait(timeout=5)
            return original_read(*args, **kwargs)

        monkeypatch.setattr(runtime, "find_in_document", find)
        monkeypatch.setattr(runtime, "read_document", read)
        observed = []

        def bind_tools(self, _tools, **_kwargs):
            def respond(messages):
                tools = [message for message in messages if isinstance(message, ToolMessage)
                         and message.name in {"find_in_document", "read_document"}]
                if not tools:
                    return AIMessage(content="", tool_calls=[
                        {"name": "find_in_document", "id": f"parallel-{term}",
                         "args": {"document_id": document_id, "text": term}}
                        for term in ("loadSidebar", "auto2top", "docsify")
                    ] + [{"name": "read_document", "id": "parallel-read",
                          "args": {"document_id": document_id}}])
                observed.extend(tools)
                assert len(tools) == 4 and all(message.status == "success"
                                               for message in tools)
                read_result = json.loads(next(message.content for message in tools
                                              if message.name == "read_document"))
                marker = read_result["evidence"][0]["citation_ref"]
                return AIMessage(content="", tool_calls=[{"name": "_ExtractionResult",
                    "id": "parallel-result", "args": {"kind": "extraction", "documents": [{
                        "document_id": document_id, "fields": [{"name": "loadSidebar",
                            "status": "found", "value": "configured",
                            "citation_refs": [int(marker[1:-1])]}]}]}}])

            return RunnableLambda(respond)

        monkeypatch.setattr(ChatOpenAI, "bind_tools", bind_tools)
        result = execution._invoke_existing_agent(runtime, session_id, "Extract loadSidebar")
        assert result.status == "completed" and len(observed) == 4
        assert result.citation_refs and all(marker.startswith("[")
                                            for marker in result.citation_refs)
        with SessionLocal() as db:
            aliases = db.query(AgentEvidenceAlias).filter_by(session_id=session_id).all()
            assert len({row.citation_no for row in aliases}) == len(aliases)


def test_different_sessions_have_independent_numbers_and_owner_checks():
    first_user, first_session = _session()
    second_user, second_session = _session()
    assert _register(first_session, first_user, str(uuid4())) == 1
    assert _register(second_session, second_user, str(uuid4())) == 1
    with SessionLocal() as db:
        with pytest.raises(ValueError, match="Unknown or unowned"):
            register(db, session_id=first_session, user_id=second_user,
                     evidence_id=str(uuid4()))


def test_deleted_evidence_does_not_free_its_number():
    user_id, session_id = _session()
    evidence_id = str(uuid4())
    with SessionLocal() as db:
        db.add(AgentEvidence(id=evidence_id, user_id=user_id, knowledge_base_id=1,
                             document_id=1, content_version=1, title="test",
                             quote="source", start_char=0, end_char=6))
        db.commit()
    assert _register(session_id, user_id, evidence_id) == 1
    with SessionLocal() as db:
        db.delete(db.get(AgentEvidence, evidence_id))
        db.commit()
    assert _register(session_id, user_id, str(uuid4())) == 2
    with SessionLocal() as db:
        assert db.query(AgentEvidenceAlias).filter_by(
            session_id=session_id, citation_no=1).one().evidence_id == evidence_id


def test_rolled_back_allocation_is_not_visible_or_bound():
    user_id, session_id = _session()
    abandoned = str(uuid4())
    with SessionLocal() as db:
        assert register(db, session_id=session_id, user_id=user_id,
                        evidence_id=abandoned) == 1
        db.rollback()
    replacement = str(uuid4())
    assert _register(session_id, user_id, replacement) == 1
    with SessionLocal() as db:
        assert db.query(AgentEvidenceAlias).filter_by(
            session_id=session_id, evidence_id=abandoned).count() == 0
        assert db.query(AgentEvidenceAlias).filter_by(
            session_id=session_id, citation_no=1).one().evidence_id == replacement


def test_database_enforces_positive_and_unique_aliases():
    user_id, session_id = _session()
    first = str(uuid4())
    assert _register(session_id, user_id, first) == 1
    for number, evidence_id in ((0, str(uuid4())), (1, str(uuid4())), (2, first)):
        with SessionLocal() as db:
            db.add(AgentEvidenceAlias(session_id=session_id, citation_no=number,
                                      evidence_id=evidence_id))
            with pytest.raises(IntegrityError):
                db.commit()


def test_old_session_backfills_only_verified_final_legacy_mapping(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    with TestClient(app) as client:
        credentials = {"email": f"legacy-{uuid4()}@example.test",
                       "password": "test-only-password"}
        user_id = client.post("/auth/register", json=credentials).json()["id"]
        token = client.post("/auth/login", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        kb_id = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
        session_id = client.post("/chat/sessions", headers=headers).json()["id"]
        upload = upload_then_run_worker(client, "/documents", headers=headers,
            data={"knowledge_base_id": str(kb_id)},
            files={"file": ("legacy.txt", io.BytesIO(b"Historically verified source.\n"),
                            "text/plain")})
        document_id = upload.json()["id"]
        evidence_id = DocumentRuntime(SessionLocal, user_id, kb_id).read_document(
            document_id)["evidence"][0]["evidence_id"]
        legacy_ref = "[aaaaaaaaaaaaaaaa:1]"
        with SessionLocal() as db:
            run, _ = runs.create_run(db, user_id=user_id, session_id=session_id,
                                     knowledge_base_id=kb_id, content="old question",
                                     idempotency_key=str(uuid4()))
            assert runs.claim_run(db, run_id=run.id)
            assert runs.transition_run(db, run_id=run.id, target="completed",
                assistant_content=f"Old answer {legacy_ref}",
                source_evidence_ids=[evidence_id],
                citation_refs={legacy_ref: evidence_id})
        restored = DocumentRuntime(SessionLocal, user_id, kb_id, session_id=session_id)
        restored.begin_invocation()
        assert restored.legacy_citation_map == {legacy_ref: "[1]"}
        checked = resolve_answer_citations(f"Current answer {legacy_ref}", restored)
        assert checked["all_valid"] and checked["answer_text"] == "Current answer [1]"
        restored.begin_invocation()
        with SessionLocal() as db:
            assert db.query(AgentEvidenceAlias).filter_by(session_id=session_id).count() == 1
