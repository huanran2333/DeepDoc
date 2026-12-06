"""Real PostgreSQL Run lifecycle with a bounded fake model boundary."""

import time
from threading import Event
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from psycopg.errors import UndefinedColumn

from app.agent import execution, runs
from app.db.models import AgentRun, AgentRunEvent, ChatMessage
from app.db.session import SessionLocal
from app.main import app


def account(client):
    credentials = {"email": f"t14-{uuid4()}@example.com", "password": "test-only-password"}
    assert client.post("/auth/register", json=credentials).status_code == 201
    token = client.post("/auth/login", json=credentials).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    kb_id = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
    session_id = client.post("/chat/sessions", headers=headers).json()["id"]
    return headers, kb_id, session_id


def submit(client, headers, kb_id, session_id, *, key="first", content="请总结文档"):
    return client.post("/agent/runs", headers=headers, json={
        "knowledge_base_id": kb_id, "session_id": session_id,
        "idempotency_key": key, "content": content,
    })


def wait_status(run_id, expected, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with SessionLocal() as db:
            current = db.get(AgentRun, run_id).status
        if current in expected:
            return current
        time.sleep(0.02)
    raise AssertionError(f"Run did not reach {expected}; last status={current}")


def events(run_id):
    with SessionLocal() as db:
        return [row.event_type for row in db.query(AgentRunEvent).filter_by(run_id=run_id)
                .order_by(AgentRunEvent.seq)]


def test_public_failure_categories_and_stage_messages_are_safe():
    assert execution._public_error_code(UndefinedColumn("missing column")) == "database_error"
    assert execution._public_error_code(httpx.ConnectError("offline")) == "model_unavailable"
    assert execution._public_error_code(httpx.ReadTimeout("slow")) == "model_timeout"
    assert execution._safe_exception_detail(UndefinedColumn("private SQL details")) == "SQLSTATE 42703"
    database_message = execution._public_error_message(
        "failed", "database_error", "checkpoint_loaded", "SQLSTATE 42703",
    )
    assert "SQLSTATE 42703" in database_message and "private SQL details" not in database_message
    message = execution._public_error_message("failed", "run_timeout", "model_waiting")
    assert "等待模型首个响应" in message and "Chat API" in message and "run_timeout" not in message
    persistence_message = execution._public_error_message("failed", "run_timeout", "persistence_initializing")
    assert "连接池" in persistence_message and "锁等待" in persistence_message
    partial_message = execution._public_error_message("partial_completed", "partial_input", "finalizing")
    assert "截断" in partial_message and "已送达" in partial_message


def test_submit_executes_once_and_persists_answer(monkeypatch):
    calls = []

    def invoke(runtime, session_id, question, _emit=None):
        calls.append((runtime.user_id, runtime.knowledge_base_id, session_id, question))
        return execution.InvocationResult("verified answer", "completed", None, [],
                                          [("tool_started", "read_document"),
                                           ("tool_completed", "read_document")])

    monkeypatch.setattr(execution, "_invoke_existing_agent", invoke)
    with TestClient(app) as client:
        headers, kb_id, session_id = account(client)
        response = submit(client, headers, kb_id, session_id)
        assert response.status_code == 201
        run_id = response.json()["run_id"]
        assert wait_status(run_id, {"completed"}) == "completed"
        replay = submit(client, headers, kb_id, session_id)
        assert replay.status_code == 200 and replay.json()["run_id"] == run_id
        assert replay.json()["deduplicated"] is True
        other_kb = client.post("/knowledge-bases", headers=headers, json={"name": "Another"}).json()["id"]
        assert other_kb != kb_id
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.knowledge_base_id == kb_id
            assert db.get(ChatMessage, row.assistant_message_id).content == "verified answer"
            assert db.query(ChatMessage).filter_by(session_id=session_id, role="user").count() == 1
        assert len(calls) == 1 and calls[0][1:] == (kb_id, session_id, "请总结文档")
        assert events(run_id) == ["run_created", "run_running", "progress", "progress",
                                  "progress", "progress", "progress", "run_completed"]


def test_failure_and_cancel_are_terminal_and_user_scoped(monkeypatch):
    def fail(*_):
        raise RuntimeError("fake provider failure")

    monkeypatch.setattr(execution, "_invoke_existing_agent", fail)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        other, _, _ = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        wait_status(run_id, {"failed"})
        assert client.post(f"/agent/runs/{run_id}/cancel", headers=other).status_code == 404
        assert client.post(f"/agent/runs/{run_id}/cancel", headers=headers).json()["cancel_requested"] is False
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.error_code == "agent_error" and row.assistant_message_id is None
        assert events(run_id)[-1] == "run_failed"


def test_external_model_timeout_has_public_error_category(monkeypatch):
    def fail(*_):
        raise TimeoutError("private provider detail")

    monkeypatch.setattr(execution, "_invoke_existing_agent", fail)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        wait_status(run_id, {"failed"})
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.error_code == "model_timeout"
            assert "private" not in (row.error_message or "")


def test_partial_result_keeps_answer_and_reason(monkeypatch):
    monkeypatch.setattr(execution, "_invoke_existing_agent", lambda *_:
                        execution.InvocationResult("limited answer", "partial_completed",
                                                   "partial_input", [], []))
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        wait_status(run_id, {"partial_completed"})
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.error_code == "partial_input"
            assert "截断" in row.error_message
            assert db.get(ChatMessage, row.assistant_message_id).content == "limited answer"
        assert events(run_id)[-1] == "run_partial_completed"


def test_final_event_failure_rolls_back_assistant_message(monkeypatch):
    monkeypatch.setattr(execution, "_invoke_existing_agent", lambda *_:
                        execution.InvocationResult("should roll back", "completed", None, [], []))
    original = runs._append_locked

    def reject_completed(db, run, event_type, payload=None):
        if event_type == "run_completed":
            raise RuntimeError("injected final event failure")
        return original(db, run, event_type, payload)

    monkeypatch.setattr(runs, "_append_locked", reject_completed)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        wait_status(run_id, {"failed"})
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.assistant_message_id is None
            assert db.query(ChatMessage).filter_by(session_id=session, role="assistant").count() == 0
        assert events(run_id)[-1] == "run_failed"


def test_running_cancel_wins_over_slow_completion(monkeypatch):
    entered, release = Event(), Event()

    def slow(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("too late", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", slow)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        assert entered.wait(timeout=3)
        assert wait_status(run_id, {"running"}) == "running"
        cancelled = client.post(f"/agent/runs/{run_id}/cancel", headers=headers)
        assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
        assert client.post(f"/agent/runs/{run_id}/cancel", headers=headers).json()["cancel_requested"] is False
        release.set()
        time.sleep(0.1)
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.assistant_message_id is None and row.cancel_requested_at is not None
            assert row.status == "cancelled"
        assert events(run_id).count("run_cancelled") == 1
        assert "run_completed" not in events(run_id)


def test_pending_cancel_and_queue_capacity(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={
        "agent_max_concurrent_runs": 1, "agent_max_concurrent_per_user": 1,
        "agent_max_queued_runs": 1, "agent_queue_timeout_seconds": 2,
    }))
    entered, release = Event(), Event()

    def slow(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("ok", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", slow)
    with TestClient(app) as client:
        h1, k1, s1 = account(client)
        h2, k2, s2 = account(client)
        h3, k3, s3 = account(client)
        first = submit(client, h1, k1, s1).json()["run_id"]
        assert entered.wait(timeout=3)
        second = submit(client, h2, k2, s2).json()["run_id"]
        third = submit(client, h3, k3, s3)
        assert third.status_code == 201 and third.json()["status"] == "failed"
        assert client.post(f"/agent/runs/{second}/cancel", headers=h2).json()["status"] == "cancelled"
        assert wait_status(second, {"cancelled"}) == "cancelled"
        release.set()
        assert wait_status(first, {"completed"}) == "completed"
        with SessionLocal() as db:
            assert db.get(AgentRun, third.json()["run_id"]).error_code == "queue_full"


def test_startup_interrupts_orphans_but_not_registered_runs(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={
        "agent_orphan_grace_seconds": 1, "agent_orphan_sweep_seconds": 1,
    }))
    entered, release = Event(), Event()

    def slow(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("ok", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", slow)
    # Persist two abandoned records without a live Task, then start the app.
    with TestClient(app) as client:
        h1, k1, s1 = account(client)
        h2, k2, s2 = account(client)
        with SessionLocal() as db:
            from app.db.models import ChatSession
            u1 = db.get(ChatSession, s1).user_id
            u2 = db.get(ChatSession, s2).user_id
            pending, _ = runs.create_run(db, user_id=u1, session_id=s1,
                                         knowledge_base_id=k1, content="orphan pending",
                                         idempotency_key="orphan-pending")
            running, _ = runs.create_run(db, user_id=u2, session_id=s2,
                                         knowledge_base_id=k2, content="orphan running",
                                         idempotency_key="orphan-running")
            assert runs.claim_run(db, run_id=running.id)
            pending_id, running_id = pending.id, running.id
    with TestClient(app) as client:
        assert wait_status(pending_id, {"interrupted"}) == "interrupted"
        assert wait_status(running_id, {"interrupted"}) == "interrupted"
        live = submit(client, h1, k1, s1, key="live").json()["run_id"]
        assert entered.wait(timeout=3)
        time.sleep(1.1)
        assert wait_status(live, {"running"}) == "running"
        release.set()
        assert wait_status(live, {"completed"}) == "completed"


def test_synchronous_model_work_does_not_block_event_loop(monkeypatch):
    entered, release = Event(), Event()

    def blocking(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("ok", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", blocking)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        assert entered.wait(timeout=3)
        started = time.monotonic()
        assert client.get("/health").status_code == 200
        assert time.monotonic() - started < 1
        release.set()
        wait_status(run_id, {"completed"})


def test_run_timeout_never_writes_late_success(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={
        "agent_run_timeout_seconds": 1,
    }))
    entered, release = Event(), Event()

    def blocking(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("late answer", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", blocking)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        assert entered.wait(timeout=3)
        assert wait_status(run_id, {"failed"}, timeout=3) == "failed"
        release.set()
        time.sleep(0.1)
        with SessionLocal() as db:
            row = db.get(AgentRun, run_id)
            assert row.error_code == "run_timeout" and row.assistant_message_id is None
            assert "最后阶段：准备 Agent" in row.error_message
        assert "最后阶段：准备 Agent" in client.get(f"/agent/runs/{run_id}", headers=headers).json()["error_message"]
        history = client.get(f"/chat/sessions/{session}/history", headers=headers).json()
        assert "最后阶段：准备 Agent" in history["runs"][0]["error_message"]
        assert events(run_id).count("run_failed") == 1


def test_queue_wait_timeout_is_persisted(monkeypatch):
    from app import main

    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={
        "agent_max_concurrent_runs": 1, "agent_max_concurrent_per_user": 1,
        "agent_max_queued_runs": 1, "agent_queue_timeout_seconds": 1,
    }))
    entered, release = Event(), Event()

    def blocking(*_):
        entered.set()
        assert release.wait(timeout=5)
        return execution.InvocationResult("done", "completed", None, [], [])

    monkeypatch.setattr(execution, "_invoke_existing_agent", blocking)
    with TestClient(app) as client:
        h1, k1, s1 = account(client)
        h2, k2, s2 = account(client)
        first = submit(client, h1, k1, s1).json()["run_id"]
        assert entered.wait(timeout=3)
        second = submit(client, h2, k2, s2).json()["run_id"]
        assert wait_status(second, {"failed"}, timeout=3) == "failed"
        with SessionLocal() as db:
            assert db.get(AgentRun, second).error_code == "queue_timeout"
        release.set()
        wait_status(first, {"completed"})


def test_scheduler_failure_terminalizes_created_run(monkeypatch):
    from app.agent.execution import RunManager

    def reject(*_args, **_kwargs):
        raise RuntimeError("scheduler unavailable")

    monkeypatch.setattr(RunManager, "schedule", reject)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        response = submit(client, headers, kb, session)
        assert response.status_code == 201 and response.json()["status"] == "failed"
        run_id = response.json()["run_id"]
        assert events(run_id) == ["run_created", "run_failed"]


def test_pending_cancel_before_scheduler_claim(monkeypatch):
    from app.agent.execution import RunManager

    def hold(*_args, **_kwargs):
        return True

    monkeypatch.setattr(RunManager, "schedule", hold)
    with TestClient(app) as client:
        headers, kb, session = account(client)
        run_id = submit(client, headers, kb, session).json()["run_id"]
        assert wait_status(run_id, {"pending"}) == "pending"
        assert client.post(f"/agent/runs/{run_id}/cancel", headers=headers).json()["status"] == "cancelled"
        with SessionLocal() as db:
            assert runs.claim_run(db, run_id=run_id) is False
        assert events(run_id) == ["run_created", "cancel_requested", "run_cancelled"]
        from app.api.agent_runs import _fail_schedule
        assert _fail_schedule(run_id, "queue_full") == "cancelled"
        assert events(run_id) == ["run_created", "cancel_requested", "run_cancelled"]


def test_runtime_sweep_interrupts_unregistered_stale_run(monkeypatch):
    from app import main
    from sqlalchemy import text

    monkeypatch.setattr(main, "settings", main.settings.model_copy(update={
        "agent_orphan_grace_seconds": 1, "agent_orphan_sweep_seconds": 1,
    }))
    with TestClient(app) as client:
        headers, kb, session = account(client)
        with SessionLocal() as db:
            from app.db.models import ChatSession
            user_id = db.get(ChatSession, session).user_id
            run, _ = runs.create_run(db, user_id=user_id, session_id=session,
                                     knowledge_base_id=kb, content="stale",
                                     idempotency_key="runtime-orphan")
            run_id = run.id
            db.execute(text("UPDATE agent_runs SET updated_at=now()-interval '60 seconds' WHERE id=:id"),
                       {"id": run_id})
            db.commit()
        assert wait_status(run_id, {"interrupted"}, timeout=4) == "interrupted"
        assert events(run_id) == ["run_created", "run_interrupted"]
