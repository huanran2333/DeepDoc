"""Single-process, bounded execution of the existing persistent Deep Agent."""

import asyncio
import hashlib
import json
import logging
import re
from contextlib import suppress
from dataclasses import dataclass, field
from time import monotonic
from typing import Callable

import httpx
import os
import sys
import threading
import traceback
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, RemoveMessage, ToolMessage
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from psycopg import Error as PsycopgError
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from langgraph.types import Overwrite

from app.agent.analysis import AnalysisValidationError, verify_analysis
from app.agent.citations import (SHORT_REF,
                                 DOCUMENT_NAME, resolve_answer_citations, unsupported_scope_citations)
from app.agent.diagnostics import (ModelCallBudgetExceeded, RunDiagnostics,
                                   TokenBudgetExceeded, ToolCallBudgetExceeded)
from app.agent.persistence import persistent_document_agent
from app.agent.runs import (InvalidRunTransition, RunNotFound, append_event, claim_run,
                            transition_run)
from app.agent.runtime import DocumentRuntime
from app.agent.reasoning_budget import budget_extra_body, reasoning_budget
from deepagents.backends.utils import validate_path
from app.agent.tool_events import ToolEventRecorder
from app.agent.e2_trace import RunTrace
from app.config import Settings, get_settings
from app.db.models import AgentRun, ChatMessage
from app.db.models.agent_run import ACTIVE_RUN_STATUSES
from app.db.session import SessionLocal


logger = logging.getLogger("ddrag.agent.execution")
SCOPE_REFUSAL = ("本轮没有获得可核验的当前知识库证据，因此无法引用或提供所请求的文档原文。"
                 "请检索当前知识库，或切换到包含该文档的知识库后重试。")
_STAGE_LABELS = {
    "queued": "等待执行名额", "run_claimed": "已领取任务", "agent_started": "准备 Agent",
    "persistence_initializing": "获取持久化连接", "persistence_ready": "持久化连接已就绪",
    "checkpoint_loading": "读取历史上下文", "checkpoint_loaded": "历史上下文已读取",
    "stream_started": "等待 Agent 图事件", "model_started": "等待模型首个响应",
    "model_first_response": "处理模型响应", "model_completed": "等待后续执行",
    "model_waiting": "等待模型首个响应", "model_responding": "处理模型响应",
    "model_failed": "模型调用失败", "tool_execution_started": "执行工具",
    "tool_execution_completed": "工具执行结束", "tool_execution_failed": "工具执行失败",
    "answer_validating": "核验引用", "answer_validated": "引用核验结束",
    "finalizing": "保存最终结果", "tool_started": "执行文档工具",
    "tool_completed": "等待模型继续回答", "tool_failed": "文档工具返回错误",
}
_ERROR_HINTS = {
    "source_version_changed": "最终保存前文档版本或权限发生变化；本轮结果未发布。",
    "model_timeout": "Chat API 请求超时；请检查模型服务的响应时间和流式输出。",
    "model_rate_limited": "Chat API 返回限流；请检查服务商额度，稍后重试。",
    "model_authentication": "Chat API 拒绝认证；请检查后端的 Chat API Key 与服务地址。",
    "model_not_found": "Chat API 找不到所配置模型；请核对 CHAT_MODEL 和服务地址。",
    "model_request_rejected": "Chat API 拒绝请求；请核对模型的 Tool Calling 与流式输出兼容性。",
    "model_unavailable": "Chat API 连接或服务响应失败；请检查服务地址、网络与服务商状态。",
    "model_configuration": "Chat 模型配置不完整；请检查后端环境变量。",
    "database_error": "数据库操作失败；请查看后端日志中的异常类别。",
    "queue_timeout": "等待执行名额超时；请待当前任务结束后重试。",
    "queue_full": "执行队列已满；请待当前任务结束后重试。",
    "scheduler_unavailable": "Run 执行器不可用；请检查后端容器状态。",
    "citation_missing": "最终回答缺少可核验引用；未将草稿当作正式回答。",
    "citation_incomplete": "部分引用无法核验；请检查来源是否已删除或版本变化。",
    "structured_invalid": "结构化结果未通过来源或格式校验；未将模型草稿保存为正式结果。",
    "partial_coverage": "部分目标字段、比较单元格或任务目标未覆盖；结果只反映已核验内容。",
    "partial_input": "部分工具内容或摘要输出被截断；回答只依据已送达的可核验内容。",
    "scope_unverifiable": "当前知识库没有足够的可核验来源。",
    "model_call_budget": "本轮模型调用次数已达上限；请缩小问题范围后重新提交。",
    "tool_call_budget": "本轮工具调用次数已达上限；请缩小问题范围后重新提交。",
    "token_budget": "本轮已知 Token 用量达到上限；请缩小问题范围后重新提交。",
}
_TIMEOUT_HINTS = {
    "persistence_initializing": "获取持久化连接未完成；请检查数据库连接池和锁等待。",
    "persistence_ready": "读取历史上下文前超时；请检查数据库连接。",
    "checkpoint_loading": "读取历史上下文未完成；请检查 Checkpointer 和数据库。",
    "stream_started": "Agent 图未报告模型请求开始；请检查图调用与持久化状态。",
    "model_started": "Chat API 在时限内没有返回首个响应；请检查模型服务。",
    "model_first_response": "Chat API 的后续生成未在时限内完成；请检查模型服务。",
    "model_waiting": "Chat API 在时限内没有返回首个响应；请检查模型服务。",
    "model_responding": "Chat API 的后续生成未在时限内完成；请检查模型服务。",
    "tool_started": "文档工具未在时限内完成；请检查后端日志中的工具及数据库操作。",
    "tool_execution_started": "工具调用未在时限内结束；请检查后端日志。",
    "answer_validating": "引用核验未在时限内完成；请检查证据存储与数据库。",
    "finalizing": "最终结果持久化未在时限内完成；请检查数据库。",
}


def _safe_exception_detail(exc: Exception) -> str | None:
    """Keep only protocol error codes; provider bodies and SQL parameters may be private."""
    if isinstance(exc, APIStatusError):
        return f"HTTP {exc.status_code}"
    database_error = getattr(exc, "orig", exc)
    sqlstate = getattr(database_error, "sqlstate", None)
    if isinstance(sqlstate, str) and re.fullmatch(r"[A-Z0-9]{5}", sqlstate):
        return f"SQLSTATE {sqlstate}"
    return None


def _public_error_message(target: str, code: str | None, stage: str | None,
                          detail: str | None = None) -> str | None:
    diagnostic = f"（{detail}）" if detail else ""
    if target == "interrupted":
        return "后端进程中断了本次执行；请重新提交问题。"
    if code == "run_timeout":
        label = _STAGE_LABELS.get(stage or "", "执行阶段未知")
        hint = _TIMEOUT_HINTS.get(stage or "", "请用 Run ID 查看后端日志。")
        return f"执行超过时间上限；最后阶段：{label}。{hint}"
    if code in _ERROR_HINTS:
        label = _STAGE_LABELS.get(stage or "", "执行阶段未知")
        return f"{_ERROR_HINTS[code]}{diagnostic}最后阶段：{label}。"
    if target == "failed":
        label = _STAGE_LABELS.get(stage or "", "执行阶段未知")
        return f"Agent 在“{label}”阶段失败{diagnostic}；请使用 Run ID 查看后端日志。"
    return None


class RunQueueFull(Exception):
    pass


def _public_error_code(exc: Exception) -> str:
    """Expose a useful failure category without storing provider payloads."""
    if isinstance(exc, ModelCallBudgetExceeded):
        return "model_call_budget"
    if isinstance(exc, ToolCallBudgetExceeded):
        return "tool_call_budget"
    if isinstance(exc, TokenBudgetExceeded):
        return "token_budget"
    if isinstance(exc, (APITimeoutError, httpx.TimeoutException, TimeoutError)):
        return "model_timeout"
    if isinstance(exc, RateLimitError):
        return "model_rate_limited"
    if isinstance(exc, APIStatusError):
        if exc.status_code in (401, 403):
            return "model_authentication"
        if exc.status_code == 404:
            return "model_not_found"
        if exc.status_code in (400, 422):
            return "model_request_rejected"
    if isinstance(exc, (APIConnectionError, APIStatusError, httpx.ConnectError)):
        return "model_unavailable"
    if isinstance(exc, (SQLAlchemyError, PsycopgError)):
        return "database_error"
    if isinstance(exc, ValueError) and "Chat model configuration" in str(exc):
        return "model_configuration"
    return "agent_error"


@dataclass(frozen=True)
class InvocationResult:
    answer: str
    status: str
    error_code: str | None
    source_evidence_ids: list[str]
    tool_activity: list[tuple[str, str]]
    citation_refs: dict[str, str] = field(default_factory=dict)
    result_kind: str = "answer"
    result_data: dict | None = None


class StreamRecorder:
    """Coalesce actual model chunks before durable writes; flush before tools."""

    def __init__(self, emit: Callable[[str, dict], None] | None,
                 runtime: DocumentRuntime | None = None, question: str = "", run_id: str = "",
                 hold_text_until_verified: bool = False):
        self.emit = emit
        self.hold_text_until_verified = hold_text_until_verified
        self.tracer = ToolEventRecorder(runtime, question, run_id) if runtime is not None else None
        self.parts: list[str] = []
        self.visible_chunks: list[str] = []
        self.size = 0
        self.last_flush = monotonic()

    def add_text(self, value: str) -> None:
        if self.emit is None or not value:
            return
        self.visible_chunks.append(value)
        if self.hold_text_until_verified:
            return
        self.parts.append(value)
        self.size += len(value)
        if self.size >= 96 or monotonic() - self.last_flush >= 0.15:
            self.flush()

    def flush(self) -> None:
        if self.emit is None or not self.parts:
            return
        text = "".join(self.parts)
        self.parts.clear()
        self.size = 0
        for offset in range(0, len(text), 2048):
            self.emit("text_delta", {"text": text[offset:offset + 2048]})
        self.last_flush = monotonic()

    def publish_verified_final(self, answer: str) -> None:
        """Publish a checked final answer when no visible draft was sent."""
        if self.emit is None or not answer or not (self.hold_text_until_verified or not self.visible_chunks):
            return
        for offset in range(0, len(answer), 2048):
            self.emit("text_delta", {"text": answer[offset:offset + 2048]})

    def tool(self, message: AIMessage | ToolMessage) -> None:
        if self.emit is None:
            return
        if self.tracer is not None:
            events = self.tracer.message(message)
        elif isinstance(message, AIMessage):
            events = [{"phase": "tool_started", "tool": call["name"]}
                      for call in message.tool_calls if isinstance(call.get("name"), str)]
        else:
            try:
                failed = message.status == "error" or bool(json.loads(message.content).get("error"))
            except (TypeError, ValueError, AttributeError):
                failed = message.status == "error"
            events = [{"phase": "tool_failed" if failed else "tool_completed",
                       "tool": message.name or "unknown_tool"}]
        if events:
            self.flush()
        for payload in events:
            if payload.get("phase") == "evidence_delivered":
                for item in payload["items"]:
                    self.emit("evidence_delivered", {
                        "call_ref": payload["call_ref"],
                        "tool_call_id": payload["tool_call_id"],
                        **{key: item.get(key) for key in (
                            "evidence_id", "citation_ref", "document_id",
                            "content_version", "start_char", "end_char",
                            "start_page", "end_page")},
                    })
            else:
                self.emit("progress", payload)


def _visible_text(content) -> str:
    """Only ordinary assistant text, never reasoning or tool-call arguments."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content
                       if isinstance(block, dict) and block.get("type") == "text"
                       and isinstance(block.get("text"), str))
    return ""


def _db_call(operation, **kwargs):
    with SessionLocal() as db:
        return operation(db, **kwargs)


def _snapshot(run_id: str) -> tuple[int, int, int, str, dict[int, int] | None, str, str | None]:
    with SessionLocal() as db:
        run = db.get(AgentRun, run_id)
        if run is None:
            raise RunNotFound("Run not found")
        message = db.get(ChatMessage, run.user_message_id)
        if message is None or message.session_id != run.session_id or message.role != "user":
            raise RunNotFound("Run input message unavailable")
        versions = ({int(document_id): version for document_id, version in
                     run.selected_document_versions.items()}
                    if run.selected_document_versions is not None else None)
        return (run.user_id, run.session_id, run.knowledge_base_id, message.content,
                versions, run.result_kind or "answer", run.selected_skill)


def _has_cross_kb_history(runtime: DocumentRuntime, session_id: int) -> bool:
    """A previous Run in this Thread may contain out-of-scope text in context.

    Such text must not reach durable SSE as an unverified model draft. The final
    answer still undergoes the ordinary citation and authorization checks.
    """
    if not runtime.run_id:
        return False
    with runtime.sessions() as db:
        current = db.get(AgentRun, runtime.run_id)
        if current is None or current.user_id != runtime.user_id or current.session_id != session_id:
            return False
        return db.query(AgentRun.id).filter(
            AgentRun.user_id == runtime.user_id,
            AgentRun.session_id == session_id,
            AgentRun.user_message_id < current.user_message_id,
            AgentRun.knowledge_base_id != runtime.knowledge_base_id,
        ).first() is not None


_STRUCTURED_KIND_BY_TOOL = {
    "_AnswerResult": "answer",
    "_ExtractionResult": "extraction",
    "_ComparisonResult": "comparison",
    "_AnalysisResult": "analysis",
}


def _trusted_structured_kind(messages: list, previous_count: int) -> str | None:
    """Derive the result kind from the accepted framework tool call, not model JSON."""
    current = messages[previous_count:]
    for index in range(len(current) - 1, -1, -1):
        feedback = current[index]
        if not isinstance(feedback, ToolMessage) or feedback.status == "error":
            continue
        kind = _STRUCTURED_KIND_BY_TOOL.get(feedback.name or "")
        if kind is None:
            continue
        for candidate in reversed(current[:index]):
            if not isinstance(candidate, AIMessage):
                continue
            for call in candidate.tool_calls:
                if call.get("id") != feedback.tool_call_id or call.get("name") != feedback.name:
                    continue
                args = call.get("args")
                if not isinstance(args, dict) or args.get("kind", kind) != kind:
                    return None
                return kind
        return None
    return None


def _tool_activity(messages: list, *, result_kind: str = "answer") -> tuple[list[tuple[str, str]], bool, bool]:
    activity: list[tuple[str, str]] = []
    truncated = False
    failed = False
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                name = call.get("name", "")
                if name in {"_AnswerResult", "_ExtractionResult",
                            "_ComparisonResult", "_AnalysisResult"}:
                    continue
                if isinstance(name, str) and name.isidentifier() and len(name) <= 80:
                    activity.append(("tool_started", name))
        elif isinstance(message, ToolMessage):
            name = message.name or "unknown_tool"
            if name in {"_AnswerResult", "_ExtractionResult",
                        "_ComparisonResult", "_AnalysisResult"}:
                continue
            tool_error = message.status == "error"
            if isinstance(message.content, str):
                try:
                    result = json.loads(message.content)
                except (ValueError, TypeError):
                    result = None
                if isinstance(result, dict):
                    # These tools use "truncated" for a normal bounded page.
                    # Unread pages belong in coverage, not transport loss.
                    paged = (name == "read_document"
                             and isinstance(result.get("has_more"), bool))
                    if result.get("truncated") is True and not paged:
                        truncated = True
                    tool_error |= bool(result.get("error"))
            if isinstance(name, str) and name.isidentifier() and len(name) <= 80:
                activity.append(("tool_failed" if tool_error else "tool_completed", name))
            failed |= tool_error
    return activity, truncated, failed


def _unrecovered_tool_failure(messages: list, valid_sources: list[dict]) -> bool:
    """Only forgive an error after a later tool round supplies cited evidence.

    A successful sibling in the same parallel batch is not recovery: the agent
    has not observed the error yet. Targeted failures also require a later
    successful read of that same document. The original failed ToolMessage
    and its progress event remain.
    """
    cited_refs = {source["citation_ref"] for source in valid_sources}
    cited_documents = {source["document_id"] for source in valid_sources}
    calls: dict[str, tuple[str, int | None, int]] = {}
    failures: list[tuple[str, int | None, int]] = []
    successes: list[tuple[str, int | None, int]] = []
    round_number = 0
    for message in messages:
        if isinstance(message, AIMessage):
            round_number += 1
            for call in message.tool_calls:
                args = call.get("args")
                target = args.get("document_id") if isinstance(args, dict) else None
                calls[call.get("id")] = (call.get("name", ""),
                                         target if type(target) is int else None, round_number)
        elif isinstance(message, ToolMessage):
            if message.name in {"_AnswerResult", "_ExtractionResult",
                                    "_ComparisonResult", "_AnalysisResult"}:
                continue
            name, target, call_round = calls.get(
                message.tool_call_id, (message.name or "", None, round_number))
            try:
                result = json.loads(message.content) if isinstance(message.content, str) else None
            except ValueError:
                result = None
            failed = message.status == "error" or (isinstance(result, dict) and bool(result.get("error")))
            if failed:
                failures.append((name, target, call_round))
                continue
            if not isinstance(result, dict):
                continue
            rows = [result]
            for key in ("evidence", "results", "matches"):
                if isinstance(result.get(key), list):
                    rows.extend(row for row in result[key] if isinstance(row, dict))
            for row in rows:
                if row.get("citation_ref") in cited_refs:
                    document_id = row.get("document_id", result.get("document_id"))
                    successes.append((name, document_id, call_round))
    for name, target, failed_round in failures:
        if not any(
            success_round > failed_round
            and (target is None or document_id == target)
            and (target is None or target in cited_documents)
            and (name not in {"read_document", "find_in_document"}
                 or success_name in {"read_document", "find_in_document"})
            for success_name, document_id, success_round in successes
        ):
            return True
    return False


_VIRTUAL_PATH = re.compile(r"(?<![\w])/(?:[\w.-]+/)*[\w.-]+")
_VIRTUAL_INTENT = re.compile(r"虚拟|记忆|工作文件|转存|\b(?:memory|memories|virtual|work\s*file|offload)\b", re.I)
_DOCUMENT_INTENT = re.compile(r"知识库|上传|文档|引用|证据|来源|\b(?:knowledge\s*base|uploaded|document|citation|evidence|source)\b", re.I)
_MIXED_INTENT = re.compile(r"对比|比较|\b(?:compare|versus|vs\.?)(?:\b|$)", re.I)
_DOCUMENT_CONTENT_TOOLS = frozenset({
    "search_chunks", "read_document", "find_in_document",
})
_DOCUMENT_SOURCE_REQUEST = re.compile(
    r"当前知识库|知识库(?:中|里|内|的)|上传(?:的)?(?:文档|文件|PDF)|文档原文|"
    r"(?:这|那|上)(?:份|篇)(?:文档|文件|PDF)|"
    r"(?:从|根据|依据|结合|总结|概括|提取|分析|比较|对比|阅读|读取|搜索|检索|查找|引用)"
    r"(?:这|那|当前|已选|选定|上传的)?(?:份|篇)?文档|文档(?:中|里|内|的内容)|"
    r"\b(?:pdf|docx|xlsx|pptx|knowledge\s*base|uploaded\s+(?:file|document)|"
    r"(?:a|an|the|this|that)\s+(?:[\w-]+\s+){0,2}document)\b", re.I,
)
_DOCUMENT_CONTENT_REQUEST = re.compile(
    r"搜索|检索|查找|读取|阅读|查看|总结|概括|摘要|提取|分析|比较|对比|引用|摘录|"
    r"根据|依据|结合|\b(?:search|retrieve|read|summari[sz]e|extract|analy[sz]e|"
    r"compare|quote|cite|based\s+on)\b", re.I,
)


def document_evidence_required(question: str, messages: list) -> bool:
    """Require KB evidence for this turn's document request or document-tool call."""
    document_request = bool(_DOCUMENT_SOURCE_REQUEST.search(question)
                            and _DOCUMENT_CONTENT_REQUEST.search(question))
    # A filename alone is navigation, but a request to read/analyze it is not.
    without_virtual_paths = question
    for path in _VIRTUAL_PATH.findall(question):
        without_virtual_paths = without_virtual_paths.replace(path, "")
    document_request |= bool(DOCUMENT_NAME.search(without_virtual_paths)
                             and _DOCUMENT_CONTENT_REQUEST.search(question))
    document_calls = any(
        call.get("name") in _DOCUMENT_CONTENT_TOOLS
        for message in messages if isinstance(message, AIMessage)
        for call in message.tool_calls
    )
    return document_request or document_calls


def _trusted_virtual_read(question: str, messages: list, runtime: DocumentRuntime) -> bool:
    """Grant a citation exception only for an explicit, actually read virtual file.

    Model assertions and old checkpoint messages never authorize this exception.
    Any document intent, delivered document evidence, or document-tool use keeps
    the normal document citation requirement, including mixed-source requests.
    """
    if (not _VIRTUAL_INTENT.search(question) or _DOCUMENT_INTENT.search(question)
            or _MIXED_INTENT.search(question)):
        return False
    requested_paths = set(_VIRTUAL_PATH.findall(question))
    remainder = question
    for path in requested_paths:
        remainder = remainder.replace(path, "")
    if DOCUMENT_NAME.search(remainder) or runtime.delivered_ids or runtime.read_document_ids:
        return False
    calls: dict[str, str] = {}
    written_paths: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("name") not in {"write_file", "edit_file"}:
                    continue
                args = call.get("args")
                raw_path = args.get("file_path") if isinstance(args, dict) else None
                if isinstance(raw_path, str):
                    try:
                        written_paths.add(validate_path(raw_path))
                    except ValueError:
                        continue
    success = False
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                name, args = call.get("name"), call.get("args")
                if name == "read_file" and isinstance(args, dict):
                    raw_path = args.get("file_path")
                    call_id = call.get("id")
                    if isinstance(raw_path, str) and isinstance(call_id, str) and call_id:
                        try:
                            calls[call_id] = validate_path(raw_path)
                        except ValueError:
                            continue
                elif name in {"read_document", "search_chunks", "find_in_document"}:
                    return False
        elif (isinstance(message, ToolMessage) and message.name == "read_file"
              and message.tool_call_id in calls):
            path = calls[message.tool_call_id]
            if message.status == "error" or not isinstance(message.content, str):
                continue
            # Native read_file returns a status header even for an empty
            # offset page. Only lines after that header count as content.
            header = re.search(r"(?m)^@@ [^\n]+ @@\n", message.content)
            usable = header is not None and bool(message.content[header.end():].strip())
            path_requested = path in requested_paths
            memory_requested = not requested_paths and path.startswith("/memories/") and bool(
                re.search(r"记忆|\bmemor(?:y|ies)\b", question, re.I))
            work_requested = not requested_paths and not path.startswith(
                ("/memories/", "/large_tool_results/")) and bool(re.search(
                    r"工作文件|\b(?:virtual|agent)\s+work\s+file\b", question, re.I))
            # Offloaded tool results may contain KB document text from an older
            # scope. They remain readable as virtual files, but never exempt a
            # final answer from document citation validation.
            if (usable and not path.startswith(("/large_tool_results/", "/skills/"))
                    and path not in written_paths
                    and (path_requested or memory_requested or work_requested)):
                success = True
    return success


def _prior_skill_read_ids(messages: list) -> set[str]:
    """Identify native Skill reads using the same virtual path rules as the backend."""
    call_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call.get("name") != "read_file" or not isinstance(call.get("args"), dict):
                continue
            call_id, raw_path = call.get("id"), call["args"].get("file_path")
            if not isinstance(call_id, str) or not call_id or not isinstance(raw_path, str):
                continue
            try:
                path = validate_path(raw_path)
            except ValueError:
                continue
            if path.startswith("/skills/"):
                call_ids.add(call_id)
    return call_ids


def _graph_recursion_limit(settings: object) -> int:
    """Let the existing model/tool budgets, not LangGraph's step cap, end a Run."""
    model_calls = getattr(settings, "agent_max_model_calls", 0) or 0
    tool_calls = getattr(settings, "agent_max_tool_calls", 0) or 0
    return max(24, 3 * (model_calls + tool_calls) + 8)


def _record_e2_trace(runtime: DocumentRuntime, operation: str, *args, **kwargs) -> None:
    """Evaluation diagnostics must never change an Agent decision."""
    trace = RunTrace.for_runtime(runtime)
    if trace is None:
        return
    try:
        getattr(trace, operation)(*args, **kwargs)
    except Exception as exc:
        logger.warning("E2 execution trace unavailable operation=%s category=%s",
                       operation, type(exc).__name__)


def _invoke_existing_agent(
    runtime: DocumentRuntime, session_id: int, question: str,
    emit: Callable[[str, dict], None] | None = None,
) -> InvocationResult:
    """All synchronous checkpoint, model, tool and database I/O stays off-loop."""
    if runtime.cancelled:
        raise asyncio.CancelledError
    diagnostic_emit = runtime.diagnostic_emit or emit
    settings = get_settings()
    diagnostics = RunDiagnostics(
        diagnostic_emit, runtime=runtime,
        max_model_calls=settings.agent_max_model_calls,
        max_tool_calls=settings.agent_max_tool_calls,
        max_tokens=settings.agent_max_tokens,
    )
    runtime.diagnostics = diagnostics
    runtime.worker_thread_id = threading.get_ident()
    trace_v3 = getattr(runtime, "trace_v3", None)
    if trace_v3 is not None:
        try:
            trace_v3.runtime({
                "run_id": runtime.run_id, "session_id": session_id,
                "user_id": runtime.user_id, "knowledge_base_id": runtime.knowledge_base_id,
                "selected_document_versions": runtime.selected_document_versions,
                "selected_skill": runtime.selected_skill, "task_spec": runtime.task_spec,
                "reasoning_budget": {
                    "task_mode": runtime.selected_skill or "default",
                    "tokens_per_model_call": reasoning_budget(runtime.selected_skill),
                    "parameter": "thinking_token_budget",
                    "primary_applied": bool(budget_extra_body(settings.chat_model, runtime.selected_skill)),
                    "backup_applied": False,
                },
                "chat_model": settings.chat_model, "embedding_model": settings.embedding_model,
                "embedding_dimension": settings.embedding_dimension,
                "model_call_budget": settings.agent_max_model_calls,
                "tool_call_budget": settings.agent_max_tool_calls,
                "recursion_limit": _graph_recursion_limit(settings),
                "run_timeout_seconds": None if (
                    settings.app_env == "evaluation" and os.getenv("E4_UNBOUNDED_EXECUTION") == "true"
                ) else settings.agent_run_timeout_seconds,
                "model_timeout_seconds": None if (
                    settings.app_env == "evaluation" and os.getenv("E4_UNBOUNDED_EXECUTION") == "true"
                ) else settings.agent_model_timeout_seconds,
                "registered_document_tools": [
                    "list_documents", "search_chunks", "read_document", "find_in_document"],
                "container_hostname": os.environ.get("HOSTNAME"),
                "app_environment": os.environ.get("APP_ENV"),
            })
        except Exception as exc:
            trace_v3.failures.append({"operation": "runtime", "error": type(exc).__name__})
    persistence_started = monotonic()
    if emit is not None:
        diagnostic_emit("progress", {"phase": "persistence_initializing"})
    with persistent_document_agent(runtime, session_id) as (agent, config):
        if diagnostic_emit is not None:
            diagnostic_emit("progress", {"phase": "persistence_ready",
                                         "elapsed_ms": round((monotonic() - persistence_started) * 1000)})
            diagnostic_emit("progress", {"phase": "checkpoint_loading"})
        checkpoint_started = monotonic()
        # Keep the shared conversation messages/files while preventing a
        # structured result from the previous Run from becoming this Run's result.
        if runtime.run_id:
            agent.update_state(config, {"structured_response": None, "pinned_skills": Overwrite([])})
        previous = agent.get_state(config).values or {}
        if trace_v3 is not None:
            _record_e2_trace(runtime, "_v3", "context", "checkpoint_before",
                             {"state": previous, "boundary": "persisted_checkpoint_not_model_request"})
        # Retire only prior Skill instructions, not conversation, work files or
        # Memory. Native Skill reads are ToolMessages in the shared checkpoint.
        prior_skill_reads = _prior_skill_read_ids(previous.get("messages", []))
        old_pins = [RemoveMessage(id=message.id) for message in previous.get("messages", [])
                    if isinstance(message, HumanMessage) and message.id
                    and isinstance(message.additional_kwargs.get("skill"), dict)]
        old_skill_reads = [message.model_copy(update={
            "content": "[Skill instructions from a previous Run are inactive.]"})
            for message in previous.get("messages", []) if isinstance(message, ToolMessage)
            and message.id and message.name == "read_file"
            and message.tool_call_id in prior_skill_reads
            and message.content != "[Skill instructions from a previous Run are inactive.]"
        ]
        if old_pins or old_skill_reads:
            agent.update_state(config, {"messages": old_pins + old_skill_reads})
            previous = agent.get_state(config).values or {}
        if diagnostic_emit is not None:
            diagnostic_emit("progress", {"phase": "checkpoint_loaded",
                                         "elapsed_ms": round((monotonic() - checkpoint_started) * 1000)})
        previous_count = len(previous.get("messages", []))
        if runtime.cancelled:
            raise asyncio.CancelledError
        recorder = StreamRecorder(
            emit, runtime, question, runtime.run_id,
            hold_text_until_verified=(bool(runtime.legacy_citation_map) or
                                      runtime.selected_document_versions is not None or
                                      _has_cross_kb_history(runtime, session_id)),
        )
        if diagnostic_emit is not None:
            diagnostic_emit("progress", {"phase": "stream_started"})
        try:
            for part in agent.stream(
                {"messages": [("user", question)],
                 "pinned_skills": [runtime.selected_skill] if runtime.selected_skill else []},
                config={**config, "recursion_limit": _graph_recursion_limit(settings),
                        "callbacks": [diagnostics]},
                stream_mode=["messages", "updates"], version="v2",
            ):
                if runtime.cancelled:
                    raise asyncio.CancelledError
                if part.get("type") == "messages":
                    message = part["data"][0]
                    if isinstance(message, (AIMessageChunk, AIMessage)):
                        recorder.add_text(_visible_text(message.content))
                elif part.get("type") == "updates":
                    if trace_v3 is not None:
                        for node_name, node_update in part["data"].items():
                            _record_e2_trace(runtime, "_v3", "graph_update", node_name, node_update)
                    for update in part["data"].values():
                        if isinstance(update, dict):
                            for message in update.get("messages", []):
                                if isinstance(message, (AIMessage, ToolMessage)):
                                    recorder.tool(message)
        except BaseException as exc:
            _record_e2_trace(runtime, "flush_open_streams")
            _record_e2_trace(runtime, "exception", exc, stage="graph_execution",
                             recursion_limit=_graph_recursion_limit(settings))
            raise
        finally:
            if not runtime.cancelled:
                recorder.flush()
        if diagnostic_emit is not None:
            diagnostic_emit("progress", {"phase": "checkpoint_loading"})
        checkpoint_started = monotonic()
        result = agent.get_state(config).values or {}
        if trace_v3 is not None:
            _record_e2_trace(runtime, "_v3", "context", "checkpoint_after",
                             {"state": result, "boundary": "persisted_checkpoint_not_model_request"})
        if diagnostic_emit is not None:
            diagnostic_emit("progress", {"phase": "checkpoint_loaded",
                                         "elapsed_ms": round((monotonic() - checkpoint_started) * 1000)})
    messages = result.get("messages", [])
    structured_response = result.get("structured_response")
    if structured_response is not None:
        _record_e2_trace(runtime, "structured", structured_response,
                         kind=(structured_response.get("kind") if isinstance(
                             structured_response, dict) else getattr(structured_response, "kind", None)))
    runtime.reconcile_graph_delivery(messages[previous_count:])
    if hasattr(structured_response, "model_dump"):
        structured_response = structured_response.model_dump()
    if structured_response is not None and not isinstance(structured_response, dict):
        _record_e2_trace(runtime, "structured_verdict", accepted=False,
                         validator="structured_response_type", code="structured_invalid",
                         field_path="$", field_value=structured_response)
        return InvocationResult("", "failed", "structured_invalid", [], [], result_kind="answer")
    kind = "answer"
    if structured_response is not None:
        kind = _trusted_structured_kind(messages, previous_count)
        if kind is not None and structured_response.get("kind", kind) == kind:
            structured_response = {"kind": kind, **{
                key: value for key, value in structured_response.items() if key != "kind"
            }}
        else:
            kind = None
    if kind not in {"answer", "extraction", "comparison", "analysis"}:
        _record_e2_trace(runtime, "structured_verdict", accepted=False,
                         validator="result_kind", code="structured_invalid",
                         field_path="kind", field_value=kind)
        return InvocationResult("", "failed", "structured_invalid", [], [], result_kind="answer")
    runtime.result_kind = kind
    if kind == "answer" and structured_response is not None:
        answer = structured_response.get("answer")
    elif structured_response is not None:
        answer = json.dumps(structured_response, ensure_ascii=False)
    else:
        answer = messages[-1].content if messages and isinstance(messages[-1], AIMessage) else None
    if not isinstance(answer, str) or not answer.strip():
        if structured_response is not None:
            _record_e2_trace(runtime, "structured_verdict", accepted=False,
                             validator="nonempty_answer", code="empty_answer",
                             field_path="answer", field_value=answer)
        return InvocationResult("", "failed", "empty_answer", [], [])
    activity, truncated, tool_failed = _tool_activity(
        messages[previous_count:], result_kind=kind)
    if emit is not None:
        activity = []  # Tool events were persisted while the graph was running.
    verified = None
    if runtime.result_kind != "answer":
        try:
            verified = verify_analysis(answer, runtime.result_kind, runtime)
        except AnalysisValidationError as exc:
            _record_e2_trace(runtime, "structured_verdict", accepted=False,
                             validator="verify_analysis", error=exc, code="structured_invalid")
            logger.info("Structured result rejected run=%s reason=%s", runtime.run_id, str(exc))
            return InvocationResult("", "failed", "structured_invalid", [], activity,
                                    result_kind=runtime.result_kind)
        answer = verified.answer
    if structured_response is not None:
        _record_e2_trace(runtime, "structured_verdict", accepted=True,
                         validator="verify_analysis" if kind != "answer" else "answer_type")
    if diagnostic_emit is not None:
        diagnostic_emit("progress", {"phase": "answer_validating"})
    validation_started = monotonic()
    current_messages = messages[previous_count:]
    document_required = document_evidence_required(question, current_messages)
    checked = resolve_answer_citations(answer, runtime, require_citation=document_required)
    if trace_v3 is not None:
        _record_e2_trace(runtime, "_v3", "evidence", "final_citations",
                         {"answer": answer, "citation_check": checked,
                          "delivered_evidence_ids": sorted(runtime.delivered_ids)})
    if diagnostic_emit is not None:
        diagnostic_emit("progress", {"phase": "answer_validated",
                                     "elapsed_ms": round((monotonic() - validation_started) * 1000)})
    streamed = "".join(recorder.visible_chunks)
    parsed_refs = list(dict.fromkeys(match.group(0) for match in SHORT_REF.finditer(answer)))[:100]
    malformed_refs = list(dict.fromkeys(re.findall(r"\[[0-9a-fA-F]{8,20}:[0-9]+\]", answer)))[:100]
    malformed_refs = [marker for marker in malformed_refs if not SHORT_REF.fullmatch(marker)]
    logger.info(
        "Citation validation run=%s stream_held=%s stream_matches_final=%s stream_sha256=%s "
        "final_sha256=%s parsed=%s malformed=%s registered=%s "
        "delivered=%d valid=%d invalid=%s restored=%d missing=%s document_required=%s",
        runtime.run_id, recorder.hold_text_until_verified, streamed == answer,
        hashlib.sha256(streamed.encode("utf-8")).hexdigest()[:16],
        hashlib.sha256(answer.encode("utf-8")).hexdigest()[:16],
        parsed_refs, malformed_refs,
        list(runtime.citation_ids)[:100], len(runtime.delivered_ids), len(checked["sources"]),
        checked["invalid"][:100], len(checked["historical_refs"]), checked["missing_citation"],
        document_required,
    )
    answer = checked["answer_text"]
    sources = [item["evidence_id"] for item in checked["sources"]]
    citation_refs = {item["citation_ref"]: item["evidence_id"] for item in checked["sources"]}
    if document_required and runtime.run_id and unsupported_scope_citations(
        question, runtime, session_id=session_id, current_run_id=runtime.run_id,
        sources=checked["sources"],
    ):
        return InvocationResult(SCOPE_REFUSAL, "partial_completed", "scope_unverifiable", [], activity,
                                result_kind=runtime.result_kind)
    if checked["missing_citation"]:
        if not runtime.delivered_ids and not tool_failed and not truncated:
            # No current, authorized source reached the model. Never promote its
            # draft (including any remembered out-of-scope quote) to an answer.
            return InvocationResult(SCOPE_REFUSAL, "partial_completed", "scope_unverifiable", [], activity,
                                    result_kind=runtime.result_kind)
        return InvocationResult("", "failed", "citation_missing", [], activity,
                                result_kind=runtime.result_kind)
    unresolved_tool_failure = tool_failed and _unrecovered_tool_failure(
        messages[previous_count:], checked["sources"])
    if unresolved_tool_failure:
        logger.info("Run had an unrecovered tool error run=%s", runtime.run_id)
    # A bounded page is accounted for in coverage; actual transport truncation
    # remains a partial input even if cited cells are valid.
    effective_truncated = truncated
    # A failed side query does not invalidate an answer backed by verified
    # sources. A failed tool with no usable source still leaves the requested
    # work unfulfilled (for example, a missing virtual file).
    blocking_tool_failure = unresolved_tool_failure and not checked["sources"]
    if checked["invalid"] or blocking_tool_failure or effective_truncated or (verified and verified.partial):
        code = ("citation_incomplete" if checked["invalid"] else
                "tool_failure" if blocking_tool_failure else
                "partial_input" if effective_truncated else "partial_coverage")
        if not checked["invalid"]:
            recorder.publish_verified_final(answer)
        return InvocationResult(answer, "partial_completed", code, sources, activity, citation_refs,
                                runtime.result_kind, verified.data if verified else None)
    recorder.publish_verified_final(answer)
    return InvocationResult(answer, "completed", None, sources, activity, citation_refs,
                            runtime.result_kind, verified.data if verified else None)


def _active_ids(*, older_than_seconds: int | None = None) -> list[str]:
    with SessionLocal() as db:
        query = db.query(AgentRun.id).filter(AgentRun.status.in_(ACTIVE_RUN_STATUSES))
        if older_than_seconds is not None:
            query = query.filter(AgentRun.updated_at < func.now() -
                                 func.make_interval(0, 0, 0, 0, 0, 0, older_than_seconds))
        return [row[0] for row in query.all()]


class RunManager:
    """One Uvicorn process owns the Task registry; PostgreSQL owns Run truth."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.tasks: dict[str, asyncio.Task] = {}
        self.runtimes: dict[str, DocumentRuntime] = {}
        self.stages: dict[str, str] = {}
        self.queued_at: dict[str, float] = {}
        self.global_slots = asyncio.Semaphore(settings.agent_max_concurrent_runs)
        self.user_slots: dict[int, asyncio.Semaphore] = {}
        self.thread_slots: dict[int, asyncio.Lock] = {}
        self.thread_waiters: dict[int, int] = {}
        self.sweeper: asyncio.Task | None = None
        self.subscribers: dict[str, set[asyncio.Queue[None]]] = {}
        self.started = False
        self.closing = False

    async def start(self) -> None:
        # In the approved single-worker deployment, no old in-memory Task survives restart.
        await self.sweep_once(startup=True)
        self.started = True
        self.sweeper = asyncio.create_task(self._sweep_loop(), name="agent-run-orphan-sweep")

    async def stop(self) -> None:
        self.closing = True
        if self.sweeper is not None:
            self.sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await self.sweeper
        for task in list(self.tasks.values()):
            task.cancel()
        if self.tasks:
            done, pending = await asyncio.wait(list(self.tasks.values()), timeout=5)
            for task in pending:
                task.cancel()
            # Any still-active record is interrupted before this process exits.
            for run_id in list(self.tasks):
                await self._terminal(run_id, "interrupted", "process_stopped")
        self.started = False

    def schedule(self, *, run_id: str, user_id: int) -> bool:
        if not self.started or self.closing:
            raise RuntimeError("Run executor is unavailable")
        if run_id in self.tasks:
            return False
        if len(self.tasks) >= self.settings.agent_max_concurrent_runs + self.settings.agent_max_queued_runs:
            raise RunQueueFull("Run queue is full")
        task = asyncio.create_task(self._execute(run_id, user_id), name=f"agent-run:{run_id}")
        self.tasks[run_id] = task
        self.stages[run_id] = "queued"
        self.queued_at[run_id] = monotonic()

        def forget(completed: asyncio.Task) -> None:
            if self.tasks.get(run_id) is completed:
                self.tasks.pop(run_id, None)
            if not completed.cancelled() and completed.exception() is not None:
                logger.error("Run task ended unexpectedly: %s", type(completed.exception()).__name__)

        task.add_done_callback(forget)
        return True

    def subscribe(self, run_id: str) -> asyncio.Queue[None]:
        queue: asyncio.Queue[None] = asyncio.Queue(maxsize=1)
        self.subscribers.setdefault(run_id, set()).add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[None]) -> None:
        listeners = self.subscribers.get(run_id)
        if listeners is not None:
            listeners.discard(queue)
            if not listeners:
                self.subscribers.pop(run_id, None)

    def notify(self, run_id: str) -> None:
        """Wake listeners only after a committed row exists; DB remains authoritative."""
        for queue in self.subscribers.get(run_id, ()):
            if not queue.full():
                queue.put_nowait(None)

    def cancel(self, run_id: str) -> bool:
        runtime = self.runtimes.get(run_id)
        if runtime is not None:
            runtime.cancelled = True
        task = self.tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def _terminal(self, run_id: str, target: str, code: str | None = None,
                        *, result: InvocationResult | None = None,
                        diagnostic: str | None = None) -> None:
        try:
            await asyncio.to_thread(
                _db_call, transition_run, run_id=run_id, target=target,
                error_code=code,
                error_message=_public_error_message(target, code, self.stages.get(run_id), diagnostic),
                assistant_content=result.answer if result and result.answer else None,
                source_evidence_ids=result.source_evidence_ids if result and result.answer else None,
                citation_refs=result.citation_refs if result and result.answer else None,
                result_kind=result.result_kind if result and target in {"completed", "partial_completed"} else None,
                result_data=result.result_data if result and result.answer and target in {"completed", "partial_completed"} else None,
            )
        except (InvalidRunTransition, RunNotFound):
            # A concurrent cancel/completion already committed the only terminal state.
            pass
        self.notify(run_id)

    async def _execute(self, run_id: str, user_id: int) -> None:
        user_slot = self.user_slots.setdefault(
            user_id, asyncio.Semaphore(self.settings.agent_max_concurrent_per_user),
        )
        user_acquired = global_acquired = False
        thread_acquired = False
        thread_slot: asyncio.Lock | None = None
        thread_session_id: int | None = None
        worker: asyncio.Task | None = None
        runtime: DocumentRuntime | None = None
        unbounded = (self.settings.app_env == "evaluation"
                     and os.getenv("E4_UNBOUNDED_EXECUTION") == "true")
        try:
            try:
                async with asyncio.timeout(
                    None if unbounded else self.settings.agent_queue_timeout_seconds):
                    await user_slot.acquire()
                    user_acquired = True
                    await self.global_slots.acquire()
                    global_acquired = True
            except TimeoutError:
                await self._terminal(run_id, "failed", "queue_timeout")
                return
            if not await asyncio.to_thread(_db_call, claim_run, run_id=run_id):
                return
            queue_ms = round((monotonic() - self.queued_at.get(run_id, monotonic())) * 1000)
            logger.info("Run claimed run=%s queue_ms=%d", run_id, queue_ms)
            try:
                await asyncio.to_thread(_db_call, append_event, run_id=run_id,
                                        event_type="progress",
                                        payload={"phase": "run_claimed", "elapsed_ms": queue_ms})
                self.stages[run_id] = "run_claimed"
            except Exception as exc:
                logger.warning("Run queue timing unavailable run=%s category=%s",
                               run_id, type(exc).__name__)
            self.notify(run_id)
            user, session_id, kb_id, question, selected_versions, result_kind, selected_skill = await asyncio.to_thread(_snapshot, run_id)
            if user != user_id:
                raise RunNotFound("Run owner changed")
            thread_slot = self.thread_slots.setdefault(session_id, asyncio.Lock())
            thread_session_id = session_id
            self.thread_waiters[session_id] = self.thread_waiters.get(session_id, 0) + 1
            try:
                async with asyncio.timeout(
                    None if unbounded else self.settings.agent_queue_timeout_seconds):
                    await thread_slot.acquire()
                    thread_acquired = True
            except TimeoutError:
                await self._terminal(run_id, "failed", "queue_timeout")
                return
            runtime = DocumentRuntime(SessionLocal, user, kb_id, session_id=session_id,
                                      selected_document_versions=selected_versions)
            runtime.run_id = run_id
            runtime.result_kind = result_kind
            runtime.selected_skill = selected_skill
            self.runtimes[run_id] = runtime
            await asyncio.to_thread(_db_call, append_event, run_id=run_id,
                                    event_type="progress", payload={"phase": "agent_started"})
            self.stages[run_id] = "agent_started"
            self.notify(run_id)
            loop = asyncio.get_running_loop()

            def record(event_type: str, payload: dict) -> None:
                _db_call(append_event, run_id=run_id, event_type=event_type, payload=payload)
                if event_type == "progress" and isinstance(payload.get("phase"), str):
                    self.stages[run_id] = payload["phase"]
                loop.call_soon_threadsafe(self.notify, run_id)

            def record_diagnostic(event_type: str, payload: dict) -> None:
                if event_type == "progress" and isinstance(payload.get("phase"), str):
                    self.stages[run_id] = payload["phase"]
                try:
                    record(event_type, payload)
                except (InvalidRunTransition, RunNotFound):
                    pass  # A cancellation may have committed the terminal event.
                except Exception as exc:
                    logger.warning("Run diagnostic write failed run=%s category=%s",
                                   run_id, type(exc).__name__)

            runtime.diagnostic_emit = record_diagnostic

            worker = asyncio.create_task(asyncio.to_thread(
                _invoke_existing_agent, runtime, session_id, question, record,
            ))
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(worker),
                    timeout=None if unbounded else self.settings.agent_run_timeout_seconds)
            except TimeoutError:
                if worker.done():
                    # A provider TimeoutError belongs to the worker, not the Run budget.
                    raise
                if getattr(runtime, "trace_v3", None) is not None:
                    frame = sys._current_frames().get(getattr(runtime, "worker_thread_id", None))
                    _record_e2_trace(runtime, "_v3", "timeout", {
                        "stage": self.stages.get(run_id),
                        "worker_thread_stack": "".join(traceback.format_stack(frame)) if frame else None,
                        "async_worker_stack": [
                            "".join(traceback.format_stack(item)) for item in worker.get_stack()],
                        "active_async_tasks": [
                            {"name": task.get_name(), "done": task.done()}
                            for task in asyncio.all_tasks() if not task.done()],
                        "run_timeout_seconds": self.settings.agent_run_timeout_seconds,
                        "model_timeout_seconds": self.settings.agent_model_timeout_seconds,
                        "cancel_initiator": "run_manager_timeout"})
                runtime.cancelled = True
                _record_e2_trace(runtime, "exception", TimeoutError("Agent Run timed out"),
                                 stage=self.stages.get(run_id),
                                 recursion_limit=_graph_recursion_limit(self.settings))
                logger.warning("Run timed out run=%s stage=%s", run_id, self.stages.get(run_id))
                await self._terminal(run_id, "failed", "run_timeout")
                return
            if runtime.cancelled:
                await self._terminal(run_id, "cancelled")
                return
            for phase, name in result.tool_activity:
                await asyncio.to_thread(_db_call, append_event, run_id=run_id,
                                        event_type="progress", payload={"phase": phase, "tool": name})
                self.notify(run_id)
            self.stages[run_id] = "finalizing"
            await asyncio.to_thread(record_diagnostic, "progress", {"phase": "finalizing"})
            await self._terminal(run_id, result.status, result.error_code, result=result)
        except asyncio.CancelledError as exc:
            if runtime is not None:
                runtime.cancelled = True
                _record_e2_trace(runtime, "exception", exc,
                                 stage=self.stages.get(run_id),
                                 recursion_limit=_graph_recursion_limit(self.settings))
            await self._terminal(run_id, "interrupted" if self.closing else "cancelled",
                                 "process_stopped" if self.closing else None)
        except Exception as exc:
            if runtime is not None:
                _record_e2_trace(runtime, "exception", exc, stage=self.stages.get(run_id),
                                 recursion_limit=_graph_recursion_limit(self.settings))
            diagnostic = _safe_exception_detail(exc)
            logger.error("Run execution failed run=%s stage=%s category=%s diagnostic=%s",
                         run_id, self.stages.get(run_id), type(exc).__name__, diagnostic,
                         exc_info=True)
            await self._terminal(run_id, "failed", _public_error_code(exc), diagnostic=diagnostic)
        finally:
            # A cancelled/expired synchronous call cannot be stopped mid-I/O.
            # Keep its concurrency slot and same-Thread turn occupied until it exits.
            if worker is not None and not worker.done():
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(worker)
            if runtime is not None and getattr(runtime, "trace_v3", None) is not None:
                _record_e2_trace(runtime, "_v3", "finish", "worker_finished")
            self.runtimes.pop(run_id, None)
            self.stages.pop(run_id, None)
            self.queued_at.pop(run_id, None)
            if global_acquired:
                self.global_slots.release()
            if user_acquired:
                user_slot.release()
            if thread_acquired and thread_slot is not None:
                thread_slot.release()
            if thread_session_id is not None:
                remaining = self.thread_waiters[thread_session_id] - 1
                if remaining:
                    self.thread_waiters[thread_session_id] = remaining
                else:
                    self.thread_waiters.pop(thread_session_id, None)
                    self.thread_slots.pop(thread_session_id, None)

    async def sweep_once(self, *, startup: bool = False) -> list[str]:
        ids = await asyncio.to_thread(_active_ids, older_than_seconds=None if startup else
                                      self.settings.agent_orphan_grace_seconds)
        interrupted: list[str] = []
        for run_id in ids:
            if run_id in self.tasks and not self.tasks[run_id].done():
                continue
            await self._terminal(run_id, "interrupted", "process_stopped")
            interrupted.append(run_id)
        return interrupted

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.agent_orphan_sweep_seconds)
            try:
                await self.sweep_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Run orphan sweep failed: %s", type(exc).__name__)
