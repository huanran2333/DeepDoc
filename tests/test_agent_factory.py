"""The model sees only bounded tools and the backend cannot execute host code."""

from deepagents.backends import StateBackend
from deepagents.middleware.filesystem import supports_execution
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.agent.factory import build_document_agent
from app.agent.runtime import DocumentRuntime
from app.db.session import SessionLocal
from app.embeddings import EmbeddingServiceError


def test_agent_model_tool_inventory_excludes_host_execution_and_subagents(monkeypatch):
    from langchain_openai import ChatOpenAI

    exposed = []
    descriptions = {}
    schemas = {}

    def fake_bind_tools(self, tools, **_kwargs):
        exposed.append({tool.name if hasattr(tool, "name") else tool["name"] for tool in tools})
        for candidate in tools:
            name = candidate.name if hasattr(candidate, "name") else candidate["name"]
            descriptions[name] = candidate.description if hasattr(candidate, "description") else candidate["description"]
            schema = candidate.args_schema if hasattr(candidate, "args_schema") else candidate.get("parameters", {})
            schemas[name] = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema
        return RunnableLambda(lambda _input: AIMessage(content="ok"))

    monkeypatch.setattr(ChatOpenAI, "bind_tools", fake_bind_tools)
    runtime = DocumentRuntime(SessionLocal, user_id=1, knowledge_base_id=1)
    agent = build_document_agent(runtime)
    result = agent.invoke({"messages": [("user", "test")]})
    assert result["messages"][-1].content == "ok"
    assert exposed and exposed[0] == {
        "list_documents", "search_chunks", "read_document",
        "find_in_document", "_AnswerResult",
        "_ExtractionResult", "_ComparisonResult", "_AnalysisResult",
        "read_file", "write_file", "edit_file",
    }
    assert not supports_execution(StateBackend())
    assert len(exposed[0]) == len(descriptions) == len(schemas)
    assert "virtual filesystem" in descriptions["read_file"]
    assert "never invent /<filename>" in descriptions["read_file"]
    assert "knowledge base" in descriptions["read_document"]
    assert "document_id" in descriptions["list_documents"]
    assert {"file_path", "offset", "limit"} <= set(schemas["read_file"]["properties"])
    assert set(schemas["read_document"]["properties"]) == {
        "document_id", "start_line", "max_lines", "start_char", "max_chars",
    }


def test_document_tool_schemas_explain_bounds_and_continuation():
    agent = build_document_agent(DocumentRuntime(SessionLocal, user_id=1, knowledge_base_id=1))
    tools = agent.nodes["tools"].bound.tools_by_name
    expected = {
        "list_documents": {"offset", "limit"},
        "search_chunks": {"query", "top_k", "document_ids", "group_by_document"},
        "read_document": {"document_id", "start_line", "max_lines", "start_char", "max_chars"},
        "find_in_document": {"document_id", "text", "limit", "start_char"},
    }
    for name, fields in expected.items():
        schema = tools[name].args_schema.model_json_schema()
        assert set(schema["properties"]) == fields
        assert all(value.get("description") for value in schema["properties"].values())
    assert tools["search_chunks"].args_schema.model_json_schema()["properties"]["top_k"]["maximum"] == 50
    assert "get_document_outline" not in tools
    assert "BM25" in tools["search_chunks"].description


def test_search_tool_reports_safe_input_and_embedding_errors(monkeypatch):
    runtime = DocumentRuntime(SessionLocal, user_id=1, knowledge_base_id=1)
    agent = build_document_agent(runtime)
    search = agent.nodes["tools"].bound.tools_by_name["search_chunks"]

    def invalid(*_args):
        from app.retrieval import RetrievalValidationError
        raise RetrievalValidationError("query must not be blank")

    monkeypatch.setattr(runtime, "search_chunks", invalid)
    assert search.invoke({"query": " "}) == {"error": "Invalid tool input", "hint": "query must not be blank"}

    def outage(*_args):
        raise EmbeddingServiceError("private provider details must not escape")

    monkeypatch.setattr(runtime, "search_chunks", outage)
    assert search.invoke({"query": "fact"}) == {"error": "Embedding service unavailable", "retryable": True}
