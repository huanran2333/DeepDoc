"""Deterministic OpenAI-compatible transport for E2's isolated Docker project.

Only synthetic documents may be sent here. This is not an answer-quality oracle.
"""

from __future__ import annotations

import hashlib
import json
import re
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI(title="E2 local model substitute")


@app.post("/v1/embeddings")
async def embeddings(request: Request) -> dict:
    data = await request.json()
    values = data.get("input", [])
    if isinstance(values, str):
        values = [values]
    vectors = []
    for index, value in enumerate(values):
        digest = hashlib.sha256(str(value).encode()).digest()
        vector = [((digest[position % 32] / 255) - 0.5) for position in range(1024)]
        vectors.append({"object": "embedding", "index": index, "embedding": vector})
    return {"object": "list", "model": "e2-deterministic-embedding", "data": vectors,
            "usage": {"prompt_tokens": 0, "total_tokens": 0}}


def _completion(body: dict) -> dict:
    messages = body.get("messages", [])
    available = {tool.get("function", {}).get("name"): tool for tool in body.get("tools", [])}
    last_user = max((index for index, message in enumerate(messages)
                     if message.get("role") == "user"), default=-1)
    tool_messages = [message for message in messages[last_user + 1:]
                     if message.get("role") == "tool"]
    if not tool_messages and "list_documents" in available:
        call = {"id": "call_" + uuid4().hex[:16], "type": "function",
                "function": {"name": "list_documents", "arguments": "{}"}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}
    if tool_messages and "read_document" in available:
        source = "\n".join(str(message.get("content", "")) for message in tool_messages)
        if not re.search(r"\[[0-9a-f]{16}:\d+\]", source):
            ids = [int(value) for value in re.findall(r'"document_id"\s*:\s*(\d+)', source)]
            if ids:
                call = {"id": "call_" + uuid4().hex[:16], "type": "function",
                        "function": {"name": "read_document",
                                     "arguments": json.dumps({"document_id": ids[0], "max_chars": 2000})}}
                return {"role": "assistant", "content": None, "tool_calls": [call]}
    marker = None
    for message in reversed(tool_messages):
        text = message.get("content", "")
        if isinstance(text, str):
            match = re.search(r"\[[0-9a-f]{16}:\d+\]", text)
            if match:
                marker = match.group(0)
                break
    # The mock exercises HTTP/SSE/persistence, not semantic correctness.
    answer = "合成文件记录：蓝鲸样本为 42。" + (f" {marker}" if marker else "")
    if "_AnswerResult" in available:
        call = {"id": "call_" + uuid4().hex[:16], "type": "function",
                "function": {"name": "_AnswerResult",
                             "arguments": json.dumps({"kind": "answer", "answer": answer},
                                                     ensure_ascii=False)}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}
    return {"role": "assistant", "content": answer}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    message = _completion(body)
    identifier = "chatcmpl-" + uuid4().hex
    base = {"id": identifier, "object": "chat.completion", "created": 0,
            "model": "e2-deterministic"}
    if not body.get("stream"):
        return {**base, "choices": [{"index": 0, "message": message, "finish_reason":
                                    "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

    def chunks():
        delta = {key: value for key, value in message.items() if key in {"content", "tool_calls"}}
        if delta.get("tool_calls"):
            for index, call in enumerate(delta["tool_calls"]):
                call["index"] = index
        for payload in (
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}]},
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {}, "finish_reason":
                          "tool_calls" if message.get("tool_calls") else "stop"}],
             "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        ):
            yield "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")
