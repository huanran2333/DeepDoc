"""Database-free checks of native result choice and result-local completeness.

Run with ``python -m unittest tests.test_task_choice_unit``. The database-backed
graph tests remain in test_agent_m4.py.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.agent.analysis import (AnalysisValidationError, analysis_response_format,
                                verify_analysis_legacy as verify_analysis)
from app.agent.factory import build_document_agent
from app.agent.runtime import DocumentRuntime
from app.db.session import SessionLocal
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from app.agent.execution import _tool_activity


class _DeliveredRuntime:
    task_spec = None
    summary_input_ids = set()
    summary_output_truncated_ids = set()

    def __init__(self, documents):
        self.documents = documents
        self.delivered_ids = {f"[{document_id:016x}:1]" for document_id in documents}

    def coverage_report(self):
        return [{"document_id": document_id, "content_version": 1,
                 "status": "complete", "total_chars": len(quote),
                 "covered": [[0, len(quote)]], "uncovered": []}
                for document_id, quote in self.documents.items()]

    def resolve_reference(self, marker):
        return marker if marker in {f"[{document_id:016x}:1]"
                                     for document_id in self.documents} else None

    def verify_evidence(self, evidence_id):
        document_id = int(evidence_id[1:17], 16)
        return SimpleNamespace(document_id=document_id, quote=self.documents[document_id])

    def delivered_read_references(self, document_id):
        marker = f"[{document_id:016x}:1]"
        return {marker: marker}


class TaskChoiceUnitTests(unittest.TestCase):
    def test_real_graph_can_choose_answer_without_planner(self):
        runtime = DocumentRuntime(SessionLocal, 1, 1)
        with (patch.object(runtime, "list_documents", return_value={"documents": [], "has_more": False}),
              patch.object(ChatOpenAI, "invoke", side_effect=AssertionError("pre-graph call")),
              patch.object(ChatOpenAI, "bind_tools", return_value=RunnableLambda(
                  lambda _messages: AIMessage(content="", tool_calls=[{
                      "name": "_AnswerResult", "id": "answer-choice",
                      "args": {"kind": "answer", "answer": "No document source is available."}}])))):
            result = build_document_agent(runtime).invoke({"messages": [("user", "What is available?")]})
        self.assertEqual(result["structured_response"]["kind"], "answer")

    def test_one_agent_exposes_all_result_shapes(self):
        names = {schema.name for schema in analysis_response_format().schema_specs}
        self.assertEqual(names, {"_AnswerResult", "_ExtractionResult",
                                 "_ComparisonResult", "_AnalysisResult"})

    def test_structured_transport_is_not_document_tool_activity(self):
        call = AIMessage(content="", tool_calls=[{"name": "_ExtractionResult",
            "id": "structured", "args": {"kind": "extraction", "documents": []}}])
        reply = ToolMessage(name="_ExtractionResult", tool_call_id="structured",
                            content="Returning structured response", status="success")
        self.assertEqual(_tool_activity([call, reply]), ([], False, False))

    def test_selected_ceiling_does_not_become_expected_comparison_targets(self):
        # Document 3 is allowed but was not read or chosen for this comparison.
        runtime = _DeliveredRuntime({1: "Amount 100", 2: "Amount 200"})
        payload = {"kind": "comparison", "dimensions": [{"name": "Amount", "cells": [
            {"document_id": 1, "status": "found", "value": "100",
             "citation_refs": ["[0000000000000001:1]"]},
            {"document_id": 2, "status": "found", "value": "200",
             "citation_refs": ["[0000000000000002:1]"]}]}], "conclusion": "Different amounts"}
        result = verify_analysis(json.dumps(payload), "comparison", runtime)
        self.assertFalse(result.partial)
        self.assertEqual({cell["document_id"] for cell in result.data["dimensions"][0]["cells"]}, {1, 2})

    def test_missing_matrix_cell_is_not_silently_complete(self):
        runtime = _DeliveredRuntime({1: "Amount 100", 2: "Amount 200"})
        payload = {"kind": "comparison", "dimensions": [
            {"name": "Amount", "cells": [
                {"document_id": 1, "status": "found", "value": "100",
                 "citation_refs": ["[0000000000000001:1]"]},
                {"document_id": 2, "status": "found", "value": "200",
                 "citation_refs": ["[0000000000000002:1]"]}]},
            {"name": "Term", "cells": [
                {"document_id": 1, "status": "not_found"}]}],
            "conclusion": "One term is unknown"}
        result = verify_analysis(json.dumps(payload), "comparison", runtime)
        self.assertTrue(result.partial)
        self.assertEqual(result.data["dimensions"][1]["cells"][1]["status"], "uncovered")

    def test_duplicate_dimension_stays_rejected(self):
        runtime = _DeliveredRuntime({1: "Amount 100", 2: "Amount 200"})
        cells = [{"document_id": 1, "status": "not_found"},
                 {"document_id": 2, "status": "not_found"}]
        payload = {"kind": "comparison", "dimensions": [
            {"name": "Amount", "cells": cells}, {"name": "Amount", "cells": cells}],
            "conclusion": "No values found"}
        with self.assertRaisesRegex(AnalysisValidationError, "Duplicate"):
            verify_analysis(json.dumps(payload), "comparison", runtime)


if __name__ == "__main__":
    unittest.main()
