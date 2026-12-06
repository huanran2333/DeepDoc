"""Trace V3 capture tests at real callback, HTTPX, validator and archive boundaries."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import diagnostics
from app.agent.e2_trace import RunTrace
from app.agent.trace_v3 import TraceV3
from app.agent.trace_v3_embedding import begin, embedding_scope, finish
from app.agent.trace_v3_http import clients, set_model_call
from evaluation.runner import read, verify_v3_trace


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _trace(tmp_path: Path, monkeypatch) -> tuple[SimpleNamespace, RunTrace]:
    monkeypatch.setenv("APP_ENV", "evaluation")
    monkeypatch.setenv("E2_MODEL_TRACE_ENABLED", "true")
    monkeypatch.setenv("E2_TRACE_V3_ENABLED", "true")
    monkeypatch.setenv("E2_TRACE_ROOT", str(tmp_path))
    runtime = SimpleNamespace(run_id=str(uuid4()), cancelled=False)
    trace = RunTrace.for_runtime(runtime)
    assert trace is not None and trace.v3 is runtime.trace_v3
    return runtime, trace


def test_model_callback_request_response_and_stream_are_separate(tmp_path, monkeypatch):
    runtime, trace = _trace(tmp_path, monkeypatch)
    handler = diagnostics.RunDiagnostics(None, runtime=runtime)
    call = uuid4()
    handler.on_chat_model_start({"id": ["ChatOpenAI"]},
                                [[HumanMessage(content="hello")]], run_id=call)
    handler.on_llm_new_token("A", run_id=call)
    handler.on_llm_new_token("B", run_id=call)
    response = SimpleNamespace(generations=[[SimpleNamespace(message=AIMessage(
        content="AB", tool_calls=[{"id": "t", "name": "read_document",
                                    "args": {"document_id": 1}}]))]], llm_output={})
    handler.on_llm_end(response, run_id=call)
    folder = trace.v3.directory / "model_calls" / trace.v3._call_key(str(call))
    assert read(folder / "callback_request.json")["capture_boundary"] == "langchain_model_start"
    assert read(folder / "callback_response.json")["generations"][0][0]["tool_calls"][0]["name"] == "read_document"
    batches = _rows(folder / "stream.jsonl")
    assert [item["chunk"] for row in batches for item in row["chunks"]] == ["A", "B"]
    trace.v3.manifest(force=True)
    assert read(trace.v3.directory / "capture_manifest.json")["dimensions"]["model_calls"]["status"] == "complete"


def test_model_failure_preserves_partial_stream_and_error(tmp_path, monkeypatch):
    runtime, trace = _trace(tmp_path, monkeypatch)
    handler = diagnostics.RunDiagnostics(None, runtime=runtime)
    call = uuid4()
    handler.on_chat_model_start({}, [[HumanMessage(content="question")]], run_id=call)
    handler.on_llm_new_token("first", run_id=call)
    handler.on_llm_error(RuntimeError("interrupted"), run_id=call)
    folder = trace.v3.directory / "model_calls" / trace.v3._call_key(str(call))
    assert _rows(folder / "stream.jsonl")[0]["chunks"][0]["chunk"] == "first"
    assert read(folder / "callback_response.json")["error"]["type"] == "RuntimeError"


class _Server(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = b'{"id":"response-1","choices":[{"message":{"content":"hello"}}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def test_client_boundary_records_actual_http_and_redacts_secret(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), _Server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        trace = TraceV3(str(uuid4()), tmp_path)
        sync, async_client = clients(trace)
        set_model_call("callback-1")
        response = sync.post(
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
            json={"model": "test", "messages": [{"role": "user", "content": "hello"}]},
            headers={"Authorization": "Bearer not-for-archive"},
        )
        assert response.json()["id"] == "response-1"
        provider_id = next(iter(trace.provider_calls))
        folder = trace.directory / "model_calls" / f"http-{provider_id}"
        assert read(folder / "request.json")["callback_run_id"] == "callback-1"
        assert read(folder / "response.json")["state"] == "completed"
        assert read(folder / "response.json")["response_size_bytes"] > 0
        assert "not-for-archive" not in (folder / "request.json").read_text(encoding="utf-8")
        sync.close()
        import asyncio
        asyncio.run(async_client.aclose())
    finally:
        server.shutdown()
        thread.join(timeout=3)
        set_model_call(None)


def test_tool_terminal_and_large_payload_are_preserved_in_v3(tmp_path, monkeypatch):
    runtime, trace = _trace(tmp_path, monkeypatch)
    trace.tool_start("ref", "call-1", "read_document", {"document_id": 7})
    message = ToolMessage(content="X" * (8 * 1024 * 1024 + 1),
                          name="read_document", tool_call_id="call-1")
    trace.tool_end("ref", message, failed=False)
    assert read(trace.directory / "tool_payloads" / "ref.json")["capture_status"] == "complete"
    assert len(read(trace.directory / "tool_payloads" / "ref.json")["tool_message"]["content"]) == len(message.content)
    assert len(read(trace.v3.directory / "tool_calls" / "ref" / "response.json")
               ["tool_message"]["content"]) == len(message.content)
    assert [row["phase"] for row in _rows(trace.directory / "tool_calls.jsonl")] == [
        "start", "completed"]
    assert trace.v3.tools["ref"]["state"] == "completed"


def test_graph_callback_snapshots_and_failure(tmp_path, monkeypatch):
    runtime, trace = _trace(tmp_path, monkeypatch)
    handler = diagnostics.RunDiagnostics(None, runtime=runtime)
    node = uuid4()
    handler.on_chain_start({"id": ["Runnable", "node"]}, {"messages": ["input"]},
                           run_id=node, metadata={"langgraph_node": "agent"})
    handler.on_chain_error(RuntimeError("node failed"), run_id=node)
    assert trace.v3.nodes[str(node)]["state"] == "node_failed"
    payload = read(trace.v3.directory / "state_snapshots" / f"{node}-output.json")
    assert payload["error"]["type"] == "RuntimeError"


def test_validation_diagnostic_has_field_and_rule(tmp_path, monkeypatch):
    runtime, trace = _trace(tmp_path, monkeypatch)
    draft = {"kind": "comparison", "dimensions": [{"cells": [{"status": "uncovered",
             "value": "invented"}]}]}
    trace.structured(draft, kind="comparison")
    from app.agent.analysis import AnalysisValidationError
    error = AnalysisValidationError(
        "Missing or uncovered field cannot claim a value",
        field_path="dimensions[0].cells[0].value", actual="invented",
        expected=None, rule="non_found_value_must_be_null")
    trace.structured_verdict(accepted=False, validator="verify_analysis",
                             error=error, code="structured_invalid")
    row = _rows(trace.v3.directory / "structured_results" / "validation.jsonl")[0]
    assert row["field_path"] == "dimensions[0].cells[0].value"
    assert row["field_value"] == "invented"
    assert row["rule"] == "non_found_value_must_be_null"


def test_embedding_vectors_and_task_identity_are_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "evaluation")
    monkeypatch.setenv("E2_TRACE_V3_ENABLED", "true")
    monkeypatch.setenv("E2_TRACE_ROOT", str(tmp_path))
    with embedding_scope(task_id="task-1", document_id=7, chunk_orders=[0, 1]):
        call, started = begin(["first", "second"], "embedding-model", 2, "http://localhost")
        finish(call, started, vectors=[[0.1, 0.2], [0.3, 0.4]])
    assert call is not None
    assert read(call / "request.json")["context"]["chunk_orders"] == [0, 1]
    assert read(call / "response.json")["vectors_file"]["sha256"]
    import gzip
    assert json.loads(gzip.decompress((call / "vectors.json.gz").read_bytes())) == [
        [0.1, 0.2], [0.3, 0.4]]


def test_v3_manifest_detects_unresolved_and_tampered_files(tmp_path):
    trace = TraceV3(str(uuid4()), tmp_path)
    trace.model_start("call", None, {"messages": ["hello"]}, boundary="langchain_model_start")
    trace.manifest(force=True)
    assert read(trace.directory / "capture_manifest.json")["dimensions"]["model_calls"]["status"] == "unresolved"
    trace.model_end("call", SimpleNamespace(generations=[[SimpleNamespace(message=AIMessage(
        content="answer"))]], llm_output={}))
    trace.finish("worker_finished")
    turn = tmp_path / "attempts" / "a" / "turn-1"
    turn.mkdir(parents=True)
    relative = verify_v3_trace(tmp_path, turn, trace.run_id, wait_seconds=0)
    assert relative and read(tmp_path / relative)["status"] == "complete"
    manifest = read(trace.directory / "capture_manifest.json")
    assert manifest["dimensions"]["provider_calls"]["status"] == "unverifiable"
    assert manifest["capture_boundaries"]["client_http_payload"] == "not_observed"
    (trace.directory / "runtime" / "extra.txt").parent.mkdir(parents=True, exist_ok=True)
    (trace.directory / "model_calls" / trace._call_key("call") / "callback_request.json").write_text("{}")
    relative = verify_v3_trace(tmp_path, turn, trace.run_id, wait_seconds=0)
    assert "file_integrity_mismatch:model_calls/" + trace._call_key("call") + "/callback_request.json" in read(
        tmp_path / relative)["issues"]


def test_v3_archive_is_per_run_and_preserves_first_error(tmp_path):
    first, second = TraceV3(str(uuid4()), tmp_path), TraceV3(str(uuid4()), tmp_path)
    first.structured({"kind": "answer", "answer": "first"}, kind="answer")
    assert not (second.directory / "structured_results" / "raw_draft.json").exists()
    with pytest.raises(FileExistsError):
        first.structured({"kind": "answer", "answer": "replacement"}, kind="answer")
    assert read(first.directory / "structured_results" / "raw_draft.json")["value"]["answer"] == "first"


class _Delivered:
    task_spec = None
    summary_input_ids: set[str] = set()
    summary_output_truncated_ids: set[str] = set()

    def __init__(self, trace=None):
        self.trace_v3 = trace

    def coverage_report(self):
        return [{"document_id": 1, "status": "partial", "content_version": 1,
                 "total_chars": 100, "covered": [[0, 10]], "uncovered": [[10, 100]]},
                {"document_id": 2, "status": "partial", "content_version": 1,
                 "total_chars": 100, "covered": [[0, 10]], "uncovered": [[10, 100]]}]

    def resolve_reference(self, marker):
        return {"[scope:1]": "evidence-1", "[scope:2]": "evidence-2"}.get(marker)

    def verify_evidence(self, evidence_id):
        return SimpleNamespace(document_id=1 if evidence_id == "evidence-1" else 2)

    def delivered_read_references(self, _document_id):
        return {}


def test_actual_invalid_fact_exposes_index_and_value():
    from app.agent.analysis import AnalysisValidationError, verify_analysis
    with pytest.raises(AnalysisValidationError) as caught:
        verify_analysis(json.dumps({"kind": "analysis", "facts": ["bad"],
                                    "inferences": [], "unknowns": []}),
                        "analysis", _Delivered())
    assert caught.value.diagnostic["field_path"] == "facts[0]"
    assert caught.value.diagnostic["actual"] == "bad"
    assert caught.value.diagnostic["rule"] == "fact_shape"


def test_actual_missing_cell_exposes_path_and_value():
    from app.agent.analysis import AnalysisValidationError, verify_analysis
    payload = {"kind": "comparison", "dimensions": [{"name": "amount", "cells": [
        {"document_id": 1, "status": "uncovered", "value": "invented"},
        {"document_id": 2, "status": "found", "value": "100", "citation_refs": ["[scope:2]"]}]}],
        "conclusion": "difference"}
    with pytest.raises(AnalysisValidationError) as caught:
        verify_analysis(json.dumps(payload), "comparison", _Delivered())
    assert caught.value.diagnostic["field_path"] == "dimensions[0].cells[0].value"
    assert caught.value.diagnostic["actual"] == "invented"




def test_cancelled_tool_stays_distinct_from_completion(tmp_path):
    trace = TraceV3(str(uuid4()), tmp_path)
    trace.tool_start("ref", "tool-1", "search_chunks", {"query": "q"})
    trace.tool_cancel_open("run_timeout")
    assert trace.tools["ref"]["state"] == "cancelled"
    assert _rows(trace.directory / "run_events.jsonl")[-1]["phase"] == "cancelled"


def test_v3_integrity_reports_missing_provider_without_fake_payload(tmp_path):
    trace = TraceV3(str(uuid4()), tmp_path)
    trace.model_start("callback", None, {"messages": ["q"]}, boundary="langchain_model_start")
    trace.model_end("callback", SimpleNamespace(generations=[[SimpleNamespace(message=AIMessage(
        content="a"))]], llm_output={}))
    trace.finish("worker_finished")
    turn = tmp_path / "attempts" / "a" / "turn-1"
    turn.mkdir(parents=True)
    output = verify_v3_trace(tmp_path, turn, trace.run_id, wait_seconds=0)
    assert output
    assert read(tmp_path / output)["status"] == "complete"
    manifest = read(trace.directory / "capture_manifest.json")
    assert manifest["dimensions"]["provider_calls"]["status"] == "unverifiable"
    assert manifest["capture_boundaries"]["client_http_payload"] == "not_observed"


def test_sse_done_marker_counts_as_complete_even_when_sdk_closes_early(tmp_path):
    from app.agent.trace_v3_http import _chunk, _end
    trace = TraceV3(str(uuid4()), tmp_path)
    call_id = "http-done"
    trace.provider_calls[call_id] = {"state": "running", "callback_run_id": "cb",
                                     "expects_sse": True}
    _chunk(trace, call_id, b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
    _chunk(trace, call_id, b"data: [DO")
    _chunk(trace, call_id, b"NE]\n\n")
    _end(trace, call_id, complete=False)
    assert read(trace.directory / "model_calls" / f"http-{call_id}" / "response.json")[
        "state"] == "completed"
    assert read(trace.directory / "model_calls" / f"http-{call_id}" / "response.json")[
        "saw_sse_done_marker"] is True


def test_finished_flag_is_published_only_after_terminal_events_and_hashes(tmp_path):
    trace = TraceV3(str(uuid4()), tmp_path)
    trace.tool_start("ref", "tool-1", "search_chunks", {"query": "q"})
    snapshots = []
    original_manifest = trace.manifest

    def observe_manifest(*, force=False):
        original_manifest(force=force)
        snapshots.append(read(trace.directory / "capture_manifest.json"))

    trace.manifest = observe_manifest
    trace.last_manifest_mono = 0
    trace.finish("worker_finished")
    assert snapshots
    assert all(not row["finished"] for row in snapshots[:-1])
    assert snapshots[-1]["finished"]
    events = _rows(trace.directory / "run_events.jsonl")
    assert events[-1]["phase"] == "terminal"
    assert snapshots[-1]["last_seq"] == len(events)
    from hashlib import sha256
    indexed = {item["path"]: item for item in snapshots[-1]["files"]}
    assert indexed["run_events.jsonl"]["sha256"] == sha256(
        (trace.directory / "run_events.jsonl").read_bytes()).hexdigest()


def test_v4_binary_artifact_is_lossless_and_hashed(tmp_path):
    import base64
    import hashlib
    from app.agent.trace_v3 import safe
    raw = b"\x00\xff\x10artifact" * 1024
    record = safe(raw)
    assert record["capture_state"] == "complete"
    assert base64.b64decode(record["base64"]) == raw
    assert record["original_sha256"] == hashlib.sha256(raw).hexdigest()
    assert record["original_size_bytes"] == len(raw)


def test_v4_error_sidecar_retains_exception_chain_and_call_identity(tmp_path):
    from app.agent.trace_v3 import atomic, encoded
    trace = TraceV3(str(uuid4()), tmp_path)
    assert read(trace.directory / "capture_manifest.json")["dimensions"]["errors"][
        "status"] == "not_applicable"
    context_path = tmp_path / "run_context" / f"{trace.run_id}.json"
    atomic(context_path, encoded({"attempt_id": "case-r1", "turn_index": 2,
                                  "thread_id": "thread-1"}))
    trace.model_start("model-one", None, {"messages": []}, boundary="langchain_model_start")
    try:
        try:
            raise ValueError("root cause")
        except ValueError as cause:
            raise RuntimeError("graph failed") from cause
    except RuntimeError as exc:
        trace.error(exc, stage="graph_execution",
                    context={"graph_node": "agent", "graph_step": 3})
    assert read(trace.directory / "capture_manifest.json")["dimensions"]["errors"][
        "status"] == "complete"
    error_file = next((trace.directory / "errors").glob("*.json"))
    record = read(error_file)
    assert record["exception_type"] == "RuntimeError"
    assert record["exception_cause"] == "root cause"
    assert record["attempt_id"] == "case-r1"
    assert record["turn_id"] == 2
    assert record["thread_id"] == "thread-1"
    assert record["last_model_call_id"] == "model-one"
    assert "ValueError: root cause" in record["traceback"]
    assert "RuntimeError: graph failed" in record["traceback"]
