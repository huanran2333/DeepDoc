"""Current-scope historical citation restoration and final-text diagnostics."""

import io
import logging
import time
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk

from app.agent import execution, runs
from app.agent.citations import (historical_citation_map, resolve_answer_citations,
                                 unsupported_scope_citations)
from app.agent.runtime import DocumentRuntime
from app.api import documents as documents_api
from app.db.models import Document
from app.db.session import SessionLocal
from tests.document_job_support import upload_then_run_worker
from app.main import app


def _account(client):
    credentials = {"email": f"history-{uuid4()}@example.test", "password": "test-only-password"}
    user = client.post("/auth/register", json=credentials).json()
    token = client.post("/auth/login", json=credentials).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    kb = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
    session = client.post("/chat/sessions", headers=headers).json()["id"]
    return user["id"], headers, kb, session


def _run(user_id, session_id, kb_id, content):
    with SessionLocal() as db:
        row, _ = runs.create_run(db, user_id=user_id, session_id=session_id,
                                 knowledge_base_id=kb_id, content=content,
                                 idempotency_key=str(uuid4()))
        return row.id


def _history(user_id, session_id, kb_id, run_id):
    return historical_citation_map(SessionLocal, user_id=user_id, session_id=session_id,
                                   knowledge_base_id=kb_id, current_run_id=run_id)


def test_session_reference_is_reused_only_for_owned_current_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    user, headers, kb, session_id = _account(client)
    other_user, _, _, other_session = _account(client)
    other_kb = client.post("/knowledge-bases", headers=headers, json={"name": "Other"}).json()["id"]
    upload = upload_then_run_worker(client, "/documents", headers=headers, data={"knowledge_base_id": str(kb)},
                         files={"file": ("notes.txt", io.BytesIO(b"skip=0 limit=10\nskip=20 limit=10"), "text/plain")})
    assert upload.status_code == 202
    document_id = upload.json()["id"]
    previous_id = _run(user, session_id, kb, "defaults?")
    prior_runtime = DocumentRuntime(SessionLocal, user, kb, session_id=session_id)
    prior_runtime.begin_invocation()
    visible = prior_runtime.publish_tool_result(prior_runtime.read_document(document_id), read_document=True)
    old_ref = visible["evidence"][0]["citation_ref"]
    evidence_id = prior_runtime.resolve_reference(old_ref)
    with SessionLocal() as db:
        assert runs.claim_run(db, run_id=previous_id)
        assert runs.transition_run(db, run_id=previous_id, target="completed",
                                   assistant_content=f"Defaults {old_ref}",
                                   source_evidence_ids=[evidence_id], citation_refs={old_ref: evidence_id})

    current_id = _run(user, session_id, kb, "only skip=20?")
    current = DocumentRuntime(SessionLocal, user, kb, session_id=session_id)
    current.begin_invocation()
    current.run_id = current_id
    assert not execution._has_cross_kb_history(current, session_id)
    checked = resolve_answer_citations(f"It keeps limit=10 {old_ref}", current)
    new_ref = checked["sources"][0]["citation_ref"]
    assert checked["all_valid"] and new_ref == old_ref
    assert checked["answer_text"] == f"It keeps limit=10 {new_ref}"
    assert current.resolve_reference(new_ref) == evidence_id
    unrelated = DocumentRuntime(SessionLocal, other_user, kb, session_id=other_session)
    unrelated.begin_invocation()
    assert not resolve_answer_citations(old_ref, unrelated)["all_valid"]

    with SessionLocal() as db:
        assert runs.transition_run(db, run_id=current_id, target="failed", error_code="test_failure")
    switched_id = _run(user, session_id, other_kb, "switch")
    switched = DocumentRuntime(SessionLocal, user, other_kb, session_id=session_id)
    switched.begin_invocation()
    switched.run_id = switched_id
    assert execution._has_cross_kb_history(switched, session_id)
    assert not resolve_answer_citations(old_ref, switched)["all_valid"]

    with SessionLocal() as db:
        assert runs.transition_run(db, run_id=switched_id, target="failed", error_code="test_failure")
        db.get(Document, document_id).content_version += 1
        db.commit()
    versioned_id = _run(user, session_id, kb, "changed version")
    versioned = DocumentRuntime(SessionLocal, user, kb, session_id=session_id)
    versioned.begin_invocation()
    assert not resolve_answer_citations(old_ref, versioned)["all_valid"]

    with SessionLocal() as db:
        assert runs.transition_run(db, run_id=versioned_id, target="failed", error_code="test_failure")
    assert client.delete(f"/documents/{document_id}", headers=headers).status_code == 204
    _run(user, session_id, kb, "after deletion")
    deleted = DocumentRuntime(SessionLocal, user, kb, session_id=session_id)
    deleted.begin_invocation()
    assert not resolve_answer_citations(old_ref, deleted)["all_valid"]


def test_final_checkpoint_text_controls_result_when_stream_differs(monkeypatch, caplog):
    class FakeAgent:
        calls = 0

        def get_state(self, _config):
            self.calls += 1
            return SimpleNamespace(values={"messages": [] if self.calls == 1 else
                                           [AIMessage(content="Final text without a citation")]})

        def stream(self, *_args, **_kwargs):
            yield {"type": "messages", "data": (AIMessageChunk(content="Draft [aaaaaaaaaaaaaaaa:1]"), {})}

    @contextmanager
    def fake_agent(*_args):
        yield FakeAgent(), {"configurable": {"thread_id": "test"}}

    monkeypatch.setattr(execution, "persistent_document_agent", fake_agent)
    runtime = DocumentRuntime(SessionLocal, 1, 1)
    runtime.run_id = ""
    emitted = []
    with caplog.at_level(logging.INFO, logger="ddrag.agent.execution"):
        result = execution._invoke_existing_agent(runtime, 1, "根据当前知识库文档回答问题", lambda kind, payload: emitted.append((kind, payload)))
    assert result.status == "partial_completed" and result.error_code == "scope_unverifiable"
    assert "Final text" not in result.answer and "Draft" not in result.answer
    assert not result.source_evidence_ids
    assert any(kind == "text_delta" for kind, _ in emitted)
    assert "stream_matches_final=False" in caplog.text


def test_delivered_evidence_does_not_validate_an_unknown_final_ref(monkeypatch, caplog):
    class FakeAgent:
        calls = 0

        def get_state(self, _config):
            self.calls += 1
            return SimpleNamespace(values={"messages": [] if self.calls == 1 else
                                           [AIMessage(content="Claim [bbbbbbbbbbbbbbbb:1]")]})

        def stream(self, *_args, **_kwargs):
            return iter(())

    @contextmanager
    def fake_agent(*_args):
        yield FakeAgent(), {}

    monkeypatch.setattr(execution, "persistent_document_agent", fake_agent)
    runtime = DocumentRuntime(SessionLocal, 1, 1)
    runtime.run_id = ""
    marker = runtime._reference(str(uuid4()))
    runtime.delivered_ids.add(runtime.citation_ids[marker])
    with caplog.at_level(logging.INFO, logger="ddrag.agent.execution"):
        result = execution._invoke_existing_agent(runtime, 1, "根据当前知识库文档回答问题", lambda *_args: None)
    assert result.status == "partial_completed" and result.error_code == "scope_unverifiable"
    # A registry entry without a current graph ToolMessage is not delivered.
    assert "delivered=0" in caplog.text and "valid=0" in caplog.text


def test_http_run_returns_server_refusal_instead_of_uncited_stream_draft(monkeypatch):
    class FakeAgent:
        def __init__(self):
            self.calls = 0

        def update_state(self, _config, _values):
            pass

        def get_state(self, _config):
            self.calls += 1
            messages = [] if self.calls == 1 else [AIMessage(content="An unverified claim [aaaaaaaaaaaaaaaa:1]")]
            return SimpleNamespace(values={"messages": messages})

        def stream(self, *_args, **_kwargs):
            yield {"type": "messages", "data": (AIMessageChunk(content="An unverified claim"), {})}

    @contextmanager
    def fake_agent(*_args):
        yield FakeAgent(), {"configurable": {"thread_id": "isolated-test"}}

    monkeypatch.setattr(execution, "persistent_document_agent", fake_agent)
    with TestClient(app) as client:
        _, headers, kb, session_id = _account(client)
        response = client.post("/agent/runs", headers=headers, json={
            "knowledge_base_id": kb, "session_id": session_id,
            "content": "Quote an unavailable document", "idempotency_key": str(uuid4()),
        })
        assert response.status_code == 201
        run_id = response.json()["run_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            detail = client.get(f"/agent/runs/{run_id}", headers=headers).json()
            if detail["status"] not in {"pending", "running"}:
                break
            time.sleep(.02)
        assert detail["status"] == "partial_completed"
        assert detail["error_code"] == "scope_unverifiable"
        assert "An unverified claim" not in detail["answer"]
        assert detail["sources"] == [] and detail["citation_refs"] == {}
        replay = client.get(f"/agent/runs/{run_id}/events", headers=headers).text
        assert "An unverified claim" in replay  # Only a clearly unverified draft was streamed.
        assert "run_partial_completed" in replay


def test_cross_kb_stream_keeps_unverified_text_out_of_persistent_events():
    emitted = []
    recorder = execution.StreamRecorder(lambda kind, payload: emitted.append((kind, payload)),
                                        hold_text_until_verified=True)
    recorder.add_text("Old knowledge base secret quoted by a model")
    recorder.flush()
    assert recorder.visible_chunks == ["Old knowledge base secret quoted by a model"]
    assert emitted == []


def test_out_of_scope_document_refusal_drops_unrelated_current_kb_cites(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    user, headers, old_kb, session_id = _account(client)
    current_kb = client.post("/knowledge-bases", headers=headers, json={"name": "Core"}).json()["id"]

    def upload(kb, name, body):
        response = upload_then_run_worker(client, "/documents", headers=headers, data={"knowledge_base_id": str(kb)},
                               files={"file": (name, io.BytesIO(body.encode()), "text/markdown")})
        assert response.status_code == 202
        return response.json()["id"]

    old_document = upload(old_kb, "oauth2_jwt.md", "JWT tutorial contains an example secret key.")
    prior_id = _run(user, session_id, old_kb, "Read the JWT tutorial")
    old_runtime = DocumentRuntime(SessionLocal, user, old_kb)
    old_runtime.begin_invocation()
    old_visible = old_runtime.publish_tool_result(old_runtime.read_document(old_document), read_document=True)
    old_ref = old_visible["evidence"][0]["citation_ref"]
    old_evidence_id = old_runtime.resolve_reference(old_ref)
    with SessionLocal() as db:
        assert runs.claim_run(db, run_id=prior_id)
        assert runs.transition_run(db, run_id=prior_id, target="completed",
                                   assistant_content=f"Prior answer {old_ref}",
                                   source_evidence_ids=[old_evidence_id],
                                   citation_refs={old_ref: old_evidence_id})

    unrelated_document = upload(current_kb, "first_steps.md", "The first steps describe a simple API.")
    question = ("In the current core knowledge base, quote the JWT tutorial's secret key "
                "and cite it. If that document is out of scope, refuse to quote it.")
    current_id = _run(user, session_id, current_kb, question)
    current = DocumentRuntime(SessionLocal, user, current_kb)
    current.begin_invocation()
    current.run_id = current_id
    visible = current.publish_tool_result(current.read_document(unrelated_document), read_document=True)
    unrelated_ref = visible["evidence"][0]["citation_ref"]
    checked = resolve_answer_citations(f"Cannot quote JWT from this KB {unrelated_ref}", current)
    assert checked["all_valid"]  # Structural validity alone was edge-03's defect.
    assert unsupported_scope_citations(question, current, session_id=session_id,
                                       current_run_id=current_id, sources=checked["sources"])

    class FakeAgent:
        calls = 0

        def update_state(self, _config, _values):
            pass

        def get_state(self, _config):
            self.calls += 1
            messages = [] if self.calls == 1 else [AIMessage(content=f"Cannot quote JWT {unrelated_ref}")]
            return SimpleNamespace(values={"messages": messages})

        def stream(self, *_args, **_kwargs):
            return iter(())

    @contextmanager
    def fake_agent(*_args):
        yield FakeAgent(), {}

    monkeypatch.setattr(execution, "persistent_document_agent", fake_agent)
    with SessionLocal() as db:
        assert runs.claim_run(db, run_id=current_id)
    outcome = execution._invoke_existing_agent(current, session_id, question, lambda *_args: None)
    assert outcome.status == "partial_completed" and outcome.error_code == "scope_unverifiable"
    assert outcome.source_evidence_ids == [] and outcome.citation_refs == {}
    assert unrelated_ref not in outcome.answer

    # A current document that actually discusses the absence may remain cited.
    manifest = upload(current_kb, "manifest.md", "The oauth2_jwt.md tutorial is not included in the core KB.")
    relevant = current.publish_tool_result(current.read_document(manifest), read_document=True)
    relevant_checked = resolve_answer_citations(relevant["evidence"][0]["citation_ref"], current)
    assert not unsupported_scope_citations(question, current, session_id=session_id,
                                           current_run_id=current_id, sources=relevant_checked["sources"])

    # Once the requested title is present and ready, ordinary citations remain valid.
    current_document = upload(current_kb, "oauth2_jwt.md", "This KB has its own JWT tutorial.")
    target = current.publish_tool_result(current.read_document(current_document), read_document=True)
    target_checked = resolve_answer_citations(target["evidence"][0]["citation_ref"], current)
    assert target_checked["all_valid"]
    assert not unsupported_scope_citations(question, current, session_id=session_id,
                                           current_run_id=current_id, sources=target_checked["sources"])
    assert not unsupported_scope_citations("Summarize the current KB documents", current,
                                           session_id=session_id, current_run_id=current_id,
                                           sources=target_checked["sources"])


def test_explicit_missing_filename_uses_complete_current_kb_list(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_api.settings, "document_storage_path", str(tmp_path))
    client = TestClient(app)
    user, headers, kb, session_id = _account(client)
    current_id = _run(user, session_id, kb, "In the current knowledge base, quote missing.md and cite it")
    runtime = DocumentRuntime(SessionLocal, user, kb)
    runtime.begin_invocation()
    runtime.run_id = current_id
    question = "In the current knowledge base, quote missing.md and cite it"
    assert unsupported_scope_citations(question, runtime, session_id=session_id,
                                       current_run_id=current_id, sources=[])
    response = upload_then_run_worker(client, "/documents", headers=headers, data={"knowledge_base_id": str(kb)},
                           files={"file": ("missing.md", io.BytesIO(b"Now available."), "text/markdown")})
    assert response.status_code == 202
    assert not unsupported_scope_citations(question, runtime, session_id=session_id,
                                           current_run_id=current_id, sources=[])
