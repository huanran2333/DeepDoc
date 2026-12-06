"""Current-turn document evidence requirement and non-document answers."""

from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langgraph.store.postgres import PostgresStore

from app.agent import execution
from app.agent.persistence import _memory_namespace, _postgres_uri
from app.agent.runtime import DocumentRuntime
from app.db.session import SessionLocal
from app.main import app


def _runtime():
    return DocumentRuntime(SessionLocal, 1, 1)


def _call(name: str, call_id: str, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}])


@pytest.mark.parametrize("question", [
    "你好", "解释一下 HTTP 和 TCP 的区别", "帮我写一段 Python 代码",
    "什么是知识库？", "什么是文档分析？", "什么是 Memory 机制？",
    "请解释虚拟文件的概念", "帮我写一份技术文档", "请记住：以后回答要简短",
    "读取 Memory 文件 /memories/AGENTS.md", "编辑虚拟工作文件 /draft.md",
])
def test_non_document_request_does_not_require_kb_evidence(question):
    assert not execution.document_evidence_required(question, [])


@pytest.mark.parametrize("question", [
    "总结当前知识库中的文档", "根据上传的 PDF 回答问题", "从文档中提取关键字段",
    "比较知识库中的两份文档", "搜索知识库中有关某个主题的内容",
    "根据文档原文提供证据", "分析这份上传文档的内容", "请读取 Memory 并与当前知识库文档比较",
    "根据 report.pdf 总结结论",
])
def test_explicit_document_request_requires_evidence(question):
    assert execution.document_evidence_required(question, [])


@pytest.mark.parametrize("tool", [
    "search_chunks", "read_document", "find_in_document",
])
@pytest.mark.parametrize("status,content", [("error", "unavailable"), ("success", "{}")])
def test_attempted_document_tool_requires_evidence_even_if_it_fails(tool, status, content):
    messages = [_call(tool, "current", document_id=1),
                ToolMessage(name=tool, tool_call_id="current", content=content, status=status)]
    assert execution.document_evidence_required("你好", messages)
    assert execution.document_evidence_required("总结当前知识库中的文档", messages)


def test_navigation_scope_and_historical_tools_do_not_require_body_evidence():
    assert not execution.document_evidence_required(
        "列出知识库文件", [_call("list_documents", "current")])
    assert not execution.document_evidence_required("你好", [])
    assert not execution.document_evidence_required(
        "读取 Memory 文件", [_call("read_file", "offload", file_path="/large_tool_results/old.txt")])
    assert not execution.document_evidence_required("记住我的偏好", [
        _call("edit_file", "memory", file_path="/memories/AGENTS.md")])


def _fake_agent(monkeypatch, messages, previous=None):
    previous = previous or []

    class FakeAgent:
        calls = 0

        def get_state(self, _config):
            self.calls += 1
            return SimpleNamespace(values={
                "messages": previous if self.calls == 1 else previous + messages,
            })

        def stream(self, *_args, **_kwargs):
            return iter(())

    @contextmanager
    def agent(*_args):
        yield FakeAgent(), {}

    monkeypatch.setattr(execution, "persistent_document_agent", agent)


@pytest.mark.parametrize("question", ["你好", "解释一下 HTTP 和 TCP 的区别", "帮我写一段 Python 代码"])
def test_plain_answer_completes_without_sources(monkeypatch, question):
    _fake_agent(monkeypatch, [AIMessage(content="这是普通回答。")])
    result = execution._invoke_existing_agent(_runtime(), 1, question)
    assert result.status == "completed" and result.error_code is None
    assert result.answer == "这是普通回答。" and result.source_evidence_ids == []


def test_prior_checkpoint_tool_and_selected_scope_do_not_force_evidence(monkeypatch):
    previous = [_call("read_document", "old", document_id=1),
                ToolMessage(name="read_document", tool_call_id="old", status="success", content="{}")]
    _fake_agent(monkeypatch, [AIMessage(content="你好。")], previous=previous)
    runtime = _runtime()
    runtime.selected_document_versions = {1: 1}
    result = execution._invoke_existing_agent(runtime, 1, "你好")
    assert result.status == "completed" and result.source_evidence_ids == []


def test_document_question_without_tool_or_citation_is_still_refused(monkeypatch):
    _fake_agent(monkeypatch, [AIMessage(content="未经核验的文档事实")])
    result = execution._invoke_existing_agent(_runtime(), 1, "总结当前知识库中的文档")
    assert result.status == "partial_completed" and result.error_code == "scope_unverifiable"
    assert "未经核验" not in result.answer


def test_current_document_tool_call_requires_evidence_without_document_intent(monkeypatch):
    _fake_agent(monkeypatch, [_call("search_chunks", "current", query="topic"),
                            ToolMessage(name="search_chunks", tool_call_id="current",
                                        status="success", content="{}"),
                            AIMessage(content="未经核验的内容")])
    result = execution._invoke_existing_agent(_runtime(), 1, "你好")
    assert result.status == "partial_completed" and result.error_code == "scope_unverifiable"


def test_failed_document_tool_still_requires_evidence(monkeypatch):
    _fake_agent(monkeypatch, [_call("read_document", "current", document_id=1),
                            ToolMessage(name="read_document", tool_call_id="current",
                                        status="error", content="unavailable"),
                            AIMessage(content="未经核验的内容")])
    result = execution._invoke_existing_agent(_runtime(), 1, "你好")
    assert result.status == "failed" and result.error_code == "citation_missing"


@pytest.mark.parametrize("question,tool,path", [
    ("请读取 Memory 文件", "read_file", "/memories/AGENTS.md"),
    ("请记住回答要简短", "edit_file", "/memories/AGENTS.md"),
    ("请编辑虚拟工作文件", "write_file", "/draft.md"),
])
def test_virtual_tool_success_does_not_require_kb_evidence(monkeypatch, question, tool, path):
    _fake_agent(monkeypatch, [_call(tool, "virtual", file_path=path),
                            ToolMessage(name=tool, tool_call_id="virtual", status="success",
                                        content="native tool result"),
                            AIMessage(content="已处理。")])
    result = execution._invoke_existing_agent(_runtime(), 1, question)
    assert result.status == "completed" and result.source_evidence_ids == []


def test_virtual_tool_failure_uses_existing_tool_error_handling(monkeypatch):
    _fake_agent(monkeypatch, [_call("read_file", "read", file_path="/memories/missing.txt"),
                           ToolMessage(name="read_file", tool_call_id="read", status="error",
                                       content="File not found"),
                           AIMessage(content="我读到了并不存在的内容")])
    result = execution._invoke_existing_agent(_runtime(), 1,
                                              "请读取 Memory 文件 /memories/missing.txt")
    assert result.status == "partial_completed" and result.error_code == "tool_failure"


def test_unrequested_invalid_citation_is_still_rejected(monkeypatch):
    _fake_agent(monkeypatch, [AIMessage(content="回答 [aaaaaaaaaaaaaaaa:1]")])
    result = execution._invoke_existing_agent(_runtime(), 1, "你好")
    assert result.status == "partial_completed" and result.error_code == "citation_incomplete"


def test_native_memory_edit_completes_and_persists_without_document_evidence(monkeypatch):
    with TestClient(app) as client:
        credentials = {"email": f"preference-{uuid4()}@example.test", "password": "test-only-password"}
        assert client.post("/auth/register", json=credentials).status_code == 201
        token = client.post("/auth/login", json=credentials).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        user_id = client.get("/auth/me", headers=headers).json()["id"]
        kb_id = client.get("/knowledge-bases", headers=headers).json()[0]["id"]
        session_id = client.post("/chat/sessions", headers=headers).json()["id"]

    def bind_tools(self, _tools, **_kwargs):
        def respond(messages):
            results = [message for message in messages if isinstance(message, ToolMessage)]
            if not any(item.tool_call_id == "read" for item in results):
                return _call("read_file", "read", file_path="/memories/AGENTS.md")
            if not any(item.tool_call_id == "edit" for item in results):
                return _call("edit_file", "edit", file_path="/memories/AGENTS.md",
                             old_string="# User memory", new_string="# User memory\n- 回答简短")
            return AIMessage(content="已记住：以后回答简短。")
        return RunnableLambda(respond)

    monkeypatch.setattr(ChatOpenAI, "bind_tools", bind_tools)
    runtime = DocumentRuntime(SessionLocal, user_id, kb_id)
    outcome = execution._invoke_existing_agent(runtime, session_id,
                                                "我希望你记住，回答时要尽量精练简短")
    assert outcome.status == "completed" and outcome.source_evidence_ids == []
    assert outcome.answer == "已记住：以后回答简短。"
    with PostgresStore.from_conn_string(_postgres_uri()) as store:
        memory = store.get(_memory_namespace(user_id), "/AGENTS.md")
        assert memory is not None and "回答简短" in memory.value["content"]
