"""Public-corpus Agent evaluation with isolated run records.

The CLI imports production modules only after validating an isolated test DB.
Raw public-corpus run records live under evaluation/runs/ (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sqlalchemy.engine import make_url

from evaluation.agent_dataset import CORPUS, KNOWLEDGE_BASES, AgentCase, dataset_identity, load_cases
from evaluation.agent_scoring import semantic_judge, score_case


ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {"completed", "partial_completed", "failed", "cancelled", "interrupted"}


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _safe_test_database() -> str:
    value = os.environ.get("TEST_DATABASE_URL", "")
    if not value:
        raise ValueError("TEST_DATABASE_URL is required for evaluation")
    url = make_url(value)
    if (url.host not in {"127.0.0.1", "localhost"} or url.port != 55450
            or not (url.database or "").endswith("_test")
            or url.database in {"ddrag", "deepdoc"}):
        raise ValueError("Evaluation requires a dedicated localhost:55450 *_test database")
    return value


def _git_identity() -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _git_dirty() -> bool | None:
    result = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def _url_fingerprint(value: str | None) -> str | None:
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else None


def _request(client, method: str, url: str, *, headers: dict | None = None, **kwargs) -> dict:
    response = client.request(method, url, headers=headers, **kwargs)
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code} at {method} {url}")
    return response.json()


def _prepare(client) -> tuple[dict[str, int], dict[str, int], dict, dict]:
    """Register a disposable user and upload each pinned public document once."""
    email = f"benchmark-{uuid4().hex}@example.invalid"
    password = secrets.token_urlsafe(28)
    _request(client, "POST", "/auth/register", json={"email": email, "password": password})
    token = _request(client, "POST", "/auth/login", json={"email": email, "password": password})["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    user = _request(client, "GET", "/auth/me", headers=headers)
    default = _request(client, "GET", "/knowledge-bases", headers=headers)[0]
    kb_ids = {"core": default["id"]}
    kb_ids["advanced"] = _request(client, "POST", "/knowledge-bases", headers=headers,
                                  json={"name": "Advanced"})["id"]
    document_ids: dict[str, int] = {}
    index: dict[str, dict] = {}
    for kb, names in KNOWLEDGE_BASES.items():
        for name in sorted(names):
            with (CORPUS / name).open("rb") as stream:
                document = _request(client, "POST", "/documents", headers=headers,
                                    data={"knowledge_base_id": kb_ids[kb]},
                                    files={"file": (name, stream, "text/markdown")})
            if document["status"] != "ready":
                raise RuntimeError(f"Corpus indexing did not reach ready: {name}")
            document_ids[name] = document["id"]
            index[name] = {"document_id": document["id"], "knowledge_base_id": kb_ids[kb],
                           "content_version": document["content_version"],
                           "sha256": document["sha256_digest"]}
    return kb_ids, document_ids, {"headers": headers, "user_id": user["id"]}, index


def _run_turn(client, headers: dict, kb_id: int, session_id: int, question: str,
              *, case_id: str, turn: int, timeout: int = 360) -> dict:
    started = time.monotonic()
    submitted = _request(client, "POST", "/agent/runs", headers=headers, json={
        "session_id": session_id, "knowledge_base_id": kb_id, "content": question,
        "idempotency_key": f"eval-{case_id}-{turn}-{uuid4().hex}",
    })
    run_id = submitted["run_id"]
    while True:
        detail = _request(client, "GET", f"/agent/runs/{run_id}", headers=headers)
        if detail["status"] in TERMINAL:
            detail["elapsed_wall_ms"] = round((time.monotonic() - started) * 1000)
            return detail
        if time.monotonic() - started > timeout:
            _request(client, "POST", f"/agent/runs/{run_id}/cancel", headers=headers)
            raise TimeoutError(f"Run timed out: {case_id} turn {turn}")
        time.sleep(0.5)


def _telemetry(run_id: str, user_id: int, session_id: int, kb_id: int, question: str) -> dict:
    """Read durable events and checkpoint messages; unknown usage stays null."""
    from langchain_core.messages import AIMessage, HumanMessage

    from app.agent.persistence import persistent_document_agent
    from app.agent.runtime import DocumentRuntime
    from app.db.models import AgentRunEvent
    from app.db.session import SessionLocal

    with SessionLocal() as db:
        rows = (db.query(AgentRunEvent).filter_by(run_id=run_id)
                .order_by(AgentRunEvent.seq).all())
        events = [{"seq": row.seq, "type": row.event_type, "payload": row.payload,
                   "created_at": row.created_at.isoformat()} for row in rows]
    messages = []
    try:
        with persistent_document_agent(DocumentRuntime(SessionLocal, user_id, kb_id), session_id) as (agent, config):
            messages = (agent.get_state(config).values or {}).get("messages", [])
    except Exception:
        pass  # Event log and Run detail remain authoritative if checkpoint reading fails.
    previous = max((i for i, message in enumerate(messages)
                    if isinstance(message, HumanMessage) and message.content == question), default=-1)
    assistant = [message for message in messages[previous + 1:] if isinstance(message, AIMessage)] if previous >= 0 else []
    usage_rows = [message.usage_metadata for message in assistant
                  if isinstance(getattr(message, "usage_metadata", None), dict)]
    tokens = ({"input": sum(row.get("input_tokens", 0) for row in usage_rows),
               "output": sum(row.get("output_tokens", 0) for row in usage_rows),
               "total": sum(row.get("total_tokens", 0) for row in usage_rows)}
              if usage_rows else None)
    return {"events": events, "model_calls_observed": len(assistant) if previous >= 0 else None,
            "token_usage_observed": tokens,
            "usage_scope": "checkpoint AIMessage only; provider usage may be incomplete"}


def _capture(client, headers: dict, case: AgentCase, kb_ids: dict[str, int],
             document_ids: dict[str, int], user_id: int) -> dict:
    session_id = _request(client, "POST", "/chat/sessions", headers=headers)["id"]
    prior = []
    for number, turn in enumerate(case.turns, start=1):
        detail = _run_turn(client, headers, kb_ids[turn["kb"]], session_id,
                           turn["question"], case_id=case.id, turn=number)
        prior.append({"run_id": detail["run_id"], "kb": turn["kb"],
                      "status": detail["status"], "answer": detail.get("answer")})
    detail = _run_turn(client, headers, kb_ids[case.kb], session_id, case.question,
                       case_id=case.id, turn=len(case.turns) + 1)
    detail.update(_telemetry(detail["run_id"], user_id, session_id, kb_ids[case.kb], case.question))
    evidence = []
    for evidence_id in detail.get("source_evidence_ids") or []:
        try:
            item = _request(client, "GET", f"/agent/evidence/{evidence_id}", headers=headers)
        except RuntimeError:
            item = {"evidence_id": evidence_id, "status": "unverifiable"}
        evidence.append(item)
    detail["evidence"] = evidence
    detail["prior_turns"] = prior
    detail["case_id"] = case.id
    detail["document_ids"] = document_ids
    return detail


def _judge_client():
    from langchain_openai import ChatOpenAI

    from app.config import get_settings

    settings = get_settings()
    if not all((settings.chat_model, settings.chat_api_base_url, settings.chat_api_key)):
        raise ValueError("Chat model configuration is incomplete")
    model = ChatOpenAI(model=settings.chat_model, base_url=settings.chat_api_base_url,
                       api_key=settings.chat_api_key, timeout=45, max_retries=0)
    totals = {"calls": 0, "tokens": None}

    def invoke(prompt: str) -> str:
        result = model.invoke(prompt)
        totals["calls"] += 1
        usage = getattr(result, "usage_metadata", None)
        if isinstance(usage, dict):
            if totals["tokens"] is None:
                totals["tokens"] = {"input": 0, "output": 0, "total": 0}
            for key, name in (("input_tokens", "input"), ("output_tokens", "output"), ("total_tokens", "total")):
                totals["tokens"][name] += usage.get(key, 0)
        content = result.content
        return content if isinstance(content, str) else str(content)

    return invoke, totals


def _aggregate(records: list[dict]) -> dict:
    scored = [row for row in records if row.get("score", {}).get("pass") is not None]
    answerable = [row["score"] for row in scored if row.get("answerability") == "answerable"]
    def mean(values):
        available = [value for value in values if isinstance(value, (int, float))]
        return round(sum(available) / len(available), 4) if available else None
    return {
        "cases": len(records), "judged_cases": len(scored),
        "judge_errors": sum(row.get("score", {}).get("judge", {}).get("status") == "judge_error"
                            for row in records),
        "execution_errors": sum(row.get("observation", {}).get("status") == "execution_error"
                                for row in records),
        "needs_review": sum(row.get("score", {}).get("needs_review", False) for row in records),
        "pass_rate": mean([row["score"]["pass"] for row in scored]),
        "partial_coverage": mean([score.get("partial_coverage") for score in answerable]),
        "citation_precision": mean([score.get("citation_precision") for score in answerable]),
        "citation_recall": mean([score.get("citation_recall") for score in answerable]),
        "atomic_fact_recall": mean([score.get("atomic_fact_recall") for score in answerable]),
        "correctness": mean([row["score"].get("correctness") for row in scored]),
        "abstention_accuracy": mean([row["score"].get("abstention_accuracy") for row in scored]),
        "completion_rate": mean([row.get("observation", {}).get("status") in {"completed", "partial_completed"}
                                 for row in records]),
        "by_category": {category: {"cases": len(group), "pass_rate":
                         mean([row["score"]["pass"] for row in group
                               if row.get("score", {}).get("pass") is not None])}
                        for category in sorted({row["category"] for row in records})
                        for group in [[row for row in records if row["category"] == category]]},
        "status_counts": dict(Counter(row.get("observation", {}).get("status", "execution_error") for row in records)),
        "tool_calls": sum(row.get("score", {}).get("oracle", {}).get("tool_calls", 0) for row in records),
        "model_calls_observed": sum(row.get("observation", {}).get("model_calls_observed") or 0 for row in records),
        "model_calls_missing": sum(row.get("observation", {}).get("model_calls_observed") is None for row in records),
        "token_usage_observed": {
            key: sum((row.get("observation", {}).get("token_usage_observed") or {}).get(key, 0)
                     for row in records)
            for key in ("input", "output", "total")},
        "token_usage_missing": sum(row.get("observation", {}).get("token_usage_observed") is None for row in records),
        "elapsed_wall_ms": sum(row.get("observation", {}).get("elapsed_wall_ms", 0) for row in records),
    }


def _write_report(directory: Path, meta: dict, records: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(directory / "results.jsonl",
                  "".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in records))
    summary = _aggregate(records)
    _atomic_write(directory / "report.json",
                  json.dumps({"identity": meta, "metrics": summary}, ensure_ascii=False, indent=2, default=str) + "\n")
    rows = ["# DeepDoc public Agent Benchmark", "", f"Dataset: `{meta['dataset']['dataset_sha256']}`",
            f"Code: `{meta['code_commit']}`", f"Model: `{meta.get('chat_model')}`", "",
            "## Fixed scoring rule", "",
            "Partial Coverage = (supported facts + 0.5 × partial facts) / gold facts. "
            "Pass = execution completed, authorized target citations and consistent mapping, "
            "coverage ≥ 0.8, correctness ≥ 0.8, citation precision ≥ 0.8. "
            "For unanswerable tasks, Pass = correct explicit abstention with no invalid or out-of-scope source. "
            "Judge errors are excluded from the Pass denominator and counted separately.", "",
            "## Results", "", "| Metric | Value |", "|---|---:|"]
    for key, value in summary.items():
        if not isinstance(value, dict):
            rows.append(f"| {key} | {value} |")
    rows += ["", "## Cases", "", "| ID | Category | Status | Pass | Coverage | Reason |",
             "|---|---|---|---:|---:|---|"]
    for row in records:
        score = row.get("score") or {}
        obs = row.get("observation") or {}
        reason = (obs.get("error_code") or score.get("judge", {}).get("error_type") or "").replace("|", "/")
        rows.append(f"| {row['id']} | {row['category']} | {obs.get('status', 'execution_error')} | "
                    f"{score.get('pass')} | {score.get('partial_coverage')} | {reason} |")
    _atomic_write(directory / "report.md", "\n".join(rows) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pinned public DeepDoc Agent Benchmark")
    parser.add_argument("--validate", action="store_true", help="validate corpus and gold without model calls")
    parser.add_argument("--execute", action="store_true", help="run real Agent and Judge in an isolated DB")
    parser.add_argument("--category", choices=sorted({"qa", "summary", "compare", "followup", "edge"}))
    parser.add_argument("--case", action="append", help="case ID; repeat to run several cases on one indexed corpus")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cases = load_cases(category=args.category)
    if args.case:
        requested = set(args.case)
        cases = [case for case in cases if case.id in requested]
        if {case.id for case in cases} != requested:
            parser.error("One or more selected case IDs do not exist in this category")
    if args.validate:
        print(f"Validated {len(cases)} human-authored cases; corpus SHA-256 values match.")
        return 0
    if not args.execute:
        parser.error("Choose --validate or --execute")
    test_url = _safe_test_database()
    os.environ["DATABASE_URL"] = test_url
    os.environ["APP_ENV"] = "evaluation"
    os.environ.setdefault("LOG_LEVEL", "WARNING")
    from app.config import get_settings

    settings = get_settings()
    if not all((settings.chat_model, settings.chat_api_base_url, settings.chat_api_key)):
        raise ValueError("Chat model configuration must be complete")
    if not all((settings.embedding_model, settings.embedding_api_base_url,
                settings.embedding_api_key)):
        raise ValueError("Embedding model configuration must be complete")
    invoke, judge_usage = _judge_client()
    from app.agent.factory import SYSTEM_PROMPT

    identity = {"dataset": dataset_identity(), "code_commit": _git_identity(),
                "git_dirty": _git_dirty(),
                "chat_model": settings.chat_model, "embedding_model": settings.embedding_model,
                "chat_endpoint_sha256": _url_fingerprint(settings.chat_api_base_url),
                "embedding_endpoint_sha256": _url_fingerprint(settings.embedding_api_base_url),
                "embedding_model_revision": settings.embedding_model_revision,
                "embedding_dimension": settings.embedding_dimension,
                "chunk_size_chars": settings.chunk_size_chars,
                "chunk_overlap_chars": settings.chunk_overlap_chars,
                "chunking_version": settings.chunking_version,
                "agent_system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
                "retrieval_top_k": settings.retrieval_default_top_k,
                "started_at": datetime.now(UTC).isoformat(),
                "execution_mode": "real_external_models"}
    directory = args.output or ROOT / "evaluation" / "runs" / f"fastapi_agent_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    records = []
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory(prefix="deepdoc-eval-") as storage:
        os.environ["DOCUMENT_STORAGE_PATH"] = storage
        from app.main import app

        with TestClient(app) as client:
            kb_ids, document_ids, auth, index = _prepare(client)
            identity["index"] = index
            for case in cases:
                print(f"Running {case.id} ({case.category})", flush=True)
                try:
                    observation = _capture(client, auth["headers"], case, kb_ids,
                                           document_ids, auth["user_id"])
                    judged = semantic_judge(case, observation, invoke)
                    score = score_case(case, observation, document_ids, judged)
                except Exception as exc:
                    observation = {"status": "execution_error", "error_type": type(exc).__name__}
                    score = {"pass": False, "needs_review": True,
                             "judge": {"status": "not_run"}, "oracle": {}}
                records.append({"id": case.id, "category": case.category,
                                "answerability": case.answerability,
                                "observation": observation, "score": score})
                _write_report(directory, identity, records)
    identity["judge_usage"] = judge_usage
    _write_report(directory, identity, records)
    print(f"Saved {len(records)} case results to {directory / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
