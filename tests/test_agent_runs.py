"""Run persistence, authorization, idempotency and real PostgreSQL races."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.agent import runs as run_store
from app.db.models import AgentRun, AgentRunEvent, ChatMessage
from app.db.session import SessionLocal
from app.main import app


client = TestClient(app)


@pytest.fixture(autouse=True)
def t13_storage_only_scheduler(monkeypatch):
    """Keep storage-contract tests independent of the Agent executor."""
    class StorageOnlyManager:
        def schedule(self, *, run_id: str, user_id: int) -> bool:
            return True

        def cancel(self, run_id: str) -> bool:
            return False

    monkeypatch.setattr(app.state, "run_manager", StorageOnlyManager(), raising=False)


def _account() -> tuple[dict[str, str], int, int]:
    data = {"email": f"run-{uuid4()}@example.com", "password": "test-only-password"}
    registered = client.post("/auth/register", json=data)
    assert registered.status_code == 201
    token = client.post("/auth/login", json=data).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    kb = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
    return headers, registered.json()["id"], kb


def _chat(headers: dict[str, str]) -> int:
    response = client.post("/chat/sessions", headers=headers)
    assert response.status_code == 201
    return response.json()["id"]


def _submit(headers: dict[str, str], chat_id: int, kb_id: int, *, key="one", content="请总结文档"):
    return client.post("/agent/runs", headers=headers, json={
        "session_id": chat_id, "knowledge_base_id": kb_id,
        "content": content, "idempotency_key": key,
    })


def _finish(run_id: str, target="completed") -> None:
    with SessionLocal() as db:
        assert run_store.transition_run(db, run_id=run_id, target="running")
        assert run_store.transition_run(db, run_id=run_id, target=target)


def test_submit_replay_scope_and_user_message_are_atomic():
    owner, user_id, kb_id = _account()
    other, other_id, other_kb = _account()
    chat_id = _chat(owner)
    assert _submit({}, chat_id, kb_id).status_code == 401
    assert _submit(other, chat_id, other_kb).status_code == 404
    assert _submit(owner, chat_id, other_kb).status_code == 404
    assert _submit(owner, _chat(other), kb_id).status_code == 404

    first = _submit(owner, chat_id, kb_id)
    assert first.status_code == 201
    body = first.json()
    assert body["status"] == "pending" and body["knowledge_base_id"] == kb_id
    assert body["deduplicated"] is False
    replay = _submit(owner, chat_id, kb_id)
    assert replay.status_code == 200 and replay.json()["run_id"] == body["run_id"]
    assert replay.json()["deduplicated"] is True
    assert _submit(owner, chat_id, kb_id, content="不同内容").status_code == 409
    assert _submit(owner, chat_id, kb_id, key="other").status_code == 409

    with SessionLocal() as db:
        run = run_store.get_owned_run(db, user_id=user_id, run_id=body["run_id"])
        assert run.user_message_id == body["user_message_id"]
        assert db.get(ChatMessage, run.user_message_id).content == "请总结文档"
        assert [e.seq for e in run_store.list_owned_events(db, user_id=user_id, run_id=run.id)] == [1]
        assert db.query(AgentRun).count() == 1
        assert db.query(ChatMessage).filter_by(session_id=chat_id).count() == 1
        with pytest.raises(run_store.RunNotFound):
            run_store.get_owned_run(db, user_id=other_id, run_id=run.id)
        with pytest.raises(run_store.RunNotFound):
            run_store.list_owned_events(db, user_id=other_id, run_id=run.id)


def test_key_conflicts_on_changed_knowledge_base_even_after_terminal():
    owner, _, kb_a = _account()
    chat_id = _chat(owner)
    kb_b = client.post("/knowledge-bases", headers=owner, json={"name": "Second"}).json()["id"]
    first = _submit(owner, chat_id, kb_a, key="switch")
    _finish(first.json()["run_id"])
    assert _submit(owner, chat_id, kb_b, key="switch").status_code == 409
    second = _submit(owner, chat_id, kb_b, key="second")
    assert second.status_code == 201
    replay = _submit(owner, chat_id, kb_a, key="switch")
    assert replay.status_code == 200 and replay.json()["run_id"] == first.json()["run_id"]
    with SessionLocal() as db:
        assert db.get(AgentRun, first.json()["run_id"]).knowledge_base_id == kb_a
        assert db.get(AgentRun, second.json()["run_id"]).knowledge_base_id == kb_b
        assert db.get(AgentRun, second.json()["run_id"]).session_id == chat_id
    assert client.delete(f"/knowledge-bases/{kb_a}", headers=owner).status_code == 409
    assert client.delete(f"/knowledge-bases/{kb_b}", headers=owner).status_code == 409


def test_database_unique_indexes_are_the_final_guard():
    owner, user_id, kb_id = _account()
    chat_id = _chat(owner)
    original_id = _submit(owner, chat_id, kb_id, key="unique").json()["run_id"]

    def conflicting_insert(key: str, state: str):
        with SessionLocal() as db:
            message = ChatMessage(session_id=chat_id, role="user", content="database guard")
            db.add(message)
            db.flush()
            db.add(AgentRun(
                id=str(uuid4()), user_id=user_id, session_id=chat_id,
                knowledge_base_id=kb_id, user_message_id=message.id,
                idempotency_key=key, request_hash="a" * 64,
                status=state, last_event_seq=0,
            ))
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

    conflicting_insert("new-key", "pending")  # partial unique active-Run index
    _finish(original_id)
    conflicting_insert("unique", "failed")  # unique session/idempotency key
    with SessionLocal() as db:
        assert db.query(AgentRun).count() == 1
        assert db.query(ChatMessage).filter_by(session_id=chat_id).count() == 1


def test_concurrent_identical_submissions_return_one_run():
    owner, user_id, kb_id = _account()
    chat_id = _chat(owner)
    barrier = Barrier(6)

    def submit(_):
        barrier.wait(timeout=10)
        with SessionLocal() as db:
            run, replay = run_store.create_run(
                db, user_id=user_id, session_id=chat_id, knowledge_base_id=kb_id,
                content="same concurrent request", idempotency_key="racing-key",
            )
            return run.id, replay

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(submit, range(6)))
    assert len({run_id for run_id, _ in results}) == 1
    assert sum(not replay for _, replay in results) == 1
    with SessionLocal() as db:
        assert db.query(AgentRun).count() == 1
        assert db.query(AgentRunEvent).count() == 1
        assert db.query(ChatMessage).filter_by(session_id=chat_id).count() == 1


def test_initial_event_failure_rolls_back_message_and_run(monkeypatch):
    owner, user_id, kb_id = _account()
    chat_id = _chat(owner)
    original = run_store._append_locked

    def fail_first(db, run, event_type, payload=None):
        if event_type == "run_created":
            raise RuntimeError("simulated event insert failure")
        return original(db, run, event_type, payload)

    monkeypatch.setattr(run_store, "_append_locked", fail_first)
    with SessionLocal() as db, pytest.raises(RuntimeError):
        run_store.create_run(db, user_id=user_id, session_id=chat_id,
                             knowledge_base_id=kb_id, content="rollback", idempotency_key="rollback")
    with SessionLocal() as db:
        assert db.query(AgentRun).count() == 0
        assert db.query(ChatMessage).filter_by(session_id=chat_id).count() == 0


@pytest.mark.parametrize("target", ["completed", "partial_completed", "failed", "cancelled", "interrupted"])
def test_state_machine_terminal_is_irreversible(target):
    owner, _, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        with pytest.raises(run_store.InvalidRunTransition):
            run_store.transition_run(db, run_id=run_id, target="completed")
        assert run_store.transition_run(db, run_id=run_id, target="running")
        assert run_store.transition_run(db, run_id=run_id, target=target)
        assert run_store.transition_run(db, run_id=run_id, target=target) is False
        with pytest.raises(run_store.InvalidRunTransition):
            run_store.transition_run(db, run_id=run_id, target="failed" if target != "failed" else "completed")
        with pytest.raises(run_store.InvalidRunTransition):
            run_store.append_event(db, run_id=run_id, event_type="progress", payload={"phase": "late"})
        assert [e.event_type for e in db.query(AgentRunEvent).filter_by(run_id=run_id).order_by(AgentRunEvent.seq)] == [
            "run_created", "run_running", f"run_{target}",
        ]


def test_pending_can_fail_or_be_interrupted_without_running():
    owner, _, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        assert run_store.transition_run(db, run_id=run_id, target="interrupted")
        assert db.get(AgentRun, run_id).finished_at is not None


def test_cancel_completion_race_has_one_terminal_outcome():
    owner, user_id, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        run_store.transition_run(db, run_id=run_id, target="running")
    barrier = Barrier(2)

    def cancel():
        barrier.wait(timeout=10)
        with SessionLocal() as db:
            return run_store.request_cancel(db, user_id=user_id, run_id=run_id)

    def complete():
        barrier.wait(timeout=10)
        with SessionLocal() as db:
            try:
                return run_store.transition_run(db, run_id=run_id, target="completed")
            except run_store.InvalidRunTransition:
                return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        cancelled, completed = list(pool.map(lambda fn: fn(), (cancel, complete)))
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        if completed:
            assert run.status == "completed" and not cancelled
        else:
            assert cancelled and run.cancel_requested_at is not None
            assert run_store.transition_run(db, run_id=run_id, target="cancelled")
        terminal = [e for e in run_store.list_owned_events(db, user_id=user_id, run_id=run_id)
                    if e.event_type in {"run_completed", "run_cancelled"}]
        assert len(terminal) == 1


def test_concurrent_terminal_updates_only_one_wins():
    owner, user_id, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        run_store.transition_run(db, run_id=run_id, target="running")
    barrier = Barrier(2)

    def finish(target):
        barrier.wait(timeout=10)
        with SessionLocal() as db:
            try:
                return run_store.transition_run(db, run_id=run_id, target=target)
            except run_store.InvalidRunTransition:
                return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(finish, ("completed", "failed")))
    assert results.count(True) == 1
    with SessionLocal() as db:
        assert db.get(AgentRun, run_id).status in {"completed", "failed"}
        assert len(run_store.list_owned_events(db, user_id=user_id, run_id=run_id)) == 3


def test_concurrent_event_sequence_has_no_gaps_or_duplicates():
    owner, user_id, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        run_store.transition_run(db, run_id=run_id, target="running")

    def emit(number):
        with SessionLocal() as db:
            return run_store.append_event(db, run_id=run_id, event_type="progress", payload={"count": number}).seq

    with ThreadPoolExecutor(max_workers=8) as pool:
        allocated = list(pool.map(emit, range(24)))
    assert len(set(allocated)) == 24
    with SessionLocal() as db:
        assert [e.seq for e in run_store.list_owned_events(db, user_id=user_id, run_id=run_id, after_seq=2)] == list(range(3, 27))
        assert db.get(AgentRun, run_id).last_event_seq == 26
        with pytest.raises(ValueError):
            run_store.append_event(db, run_id=run_id, event_type="progress", payload={"reasoning": "hidden"})


def test_terminal_event_failure_rolls_back_state(monkeypatch):
    owner, _, kb_id = _account()
    run_id = _submit(owner, _chat(owner), kb_id).json()["run_id"]
    with SessionLocal() as db:
        run_store.transition_run(db, run_id=run_id, target="running")
    original = run_store._append_locked

    def fail_final(db, run, event_type, payload=None):
        if event_type == "run_completed":
            raise RuntimeError("simulated terminal event failure")
        return original(db, run, event_type, payload)

    monkeypatch.setattr(run_store, "_append_locked", fail_final)
    with SessionLocal() as db, pytest.raises(RuntimeError):
        run_store.transition_run(db, run_id=run_id, target="completed")
    with SessionLocal() as db:
        assert db.get(AgentRun, run_id).status == "running"
        assert [e.event_type for e in db.query(AgentRunEvent).filter_by(run_id=run_id).order_by(AgentRunEvent.seq)] == [
            "run_created", "run_running",
        ]
