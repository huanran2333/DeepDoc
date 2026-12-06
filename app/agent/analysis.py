"""One bounded, source-checked result contract for the existing Deep Agent."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Annotated, Literal

from langchain.agents.structured_output import ToolStrategy
from pydantic import ConfigDict, Field
from typing_extensions import NotRequired, TypedDict

from app.agent.runtime import DocumentAccessError, DocumentRuntime
from app.agent.citations import LEGACY_SHORT_REF, SHORT_REF

KINDS = frozenset({"answer", "extraction", "comparison", "analysis"})
STATUSES = frozenset({"found", "not_found", "conflict", "uncovered"})
CitationNumber = Annotated[int, Field(strict=True, gt=0,
                                      description="Positive Session citation number, without brackets")]


class _Candidate(TypedDict):
    value: str
    citation_refs: list[CitationNumber]


class _Field(TypedDict):
    name: str
    status: Literal["found", "not_found", "conflict", "uncovered"]
    value: NotRequired[str | None]
    citation_refs: NotRequired[list[CitationNumber]]
    candidates: NotRequired[list[_Candidate]]


class _ExtractionDocument(TypedDict):
    document_id: int
    fields: list[_Field]


class _ExtractionResult(TypedDict):
    documents: list[_ExtractionDocument]


class _DimensionCell(TypedDict):
    document_id: int
    status: Literal["found", "not_found", "conflict", "uncovered"]
    value: NotRequired[Annotated[str | None, Field(
        description="For found, provide a concise value supported by this document's cited source. Put cross-document reasoning in conclusion.")]]
    citation_refs: NotRequired[list[CitationNumber]]
    candidates: NotRequired[list[_Candidate]]


class _Dimension(TypedDict):
    name: str
    cells: Annotated[list[_DimensionCell], Field(min_length=2)]


class _ComparisonResult(TypedDict):
    dimensions: Annotated[list[_Dimension], Field(min_length=1)]
    conclusion: str


class _Fact(TypedDict):
    document_id: int
    text: Annotated[str, Field(description=(
        "One concise, independently checkable source assertion fully backed by "
        "this document's citation_refs. Split separate sentences, experimental "
        "results, and claims needing different passages into separate facts."))]
    citation_refs: list[CitationNumber]


class _Inference(TypedDict):
    text: Annotated[str, Field(description=(
        "One independently checkable analytical judgment, normally one sentence. "
        "Put another judgment or sentence with different premises in a separate "
        "item. Do not repeat fact citations in text; the server appends them."))]
    fact_indexes: Annotated[list[int], Field(description=(
        "Indexes of only the verified facts needed for this judgment, not every "
        "related fact. The server derives citations from these indexes."))]


class _Unknown(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")
    text: str


class _AnalysisResult(TypedDict):
    facts: list[_Fact]
    inferences: NotRequired[list[_Inference]]
    unknowns: NotRequired[list[str | _Unknown]]


class _AnswerResult(TypedDict):
    answer: str


def analysis_response_format():
    """Let the same Deep Agent choose one native structured result schema."""
    return ToolStrategy(
        _AnswerResult | _ExtractionResult | _ComparisonResult | _AnalysisResult
    )


class AnalysisValidationError(ValueError):
    """A model result cannot be promoted to trusted structured output."""

    def __init__(self, message: str, *, field_path: str | None = None,
                 actual: object = None, expected: object = None,
                 rule: str | None = None, evidence: object = None):
        super().__init__(message)
        self.diagnostic = {"field_path": field_path, "actual": actual,
                           "expected": expected, "rule": rule, "evidence": evidence}


def _trace_rule(runtime: DocumentRuntime, rule: str, field_path: str,
                accepted: bool, *, actual: object = None, expected: object = None) -> None:
    trace = getattr(runtime, "trace_v3", None)
    if trace is not None:
        try:
            trace.validation_rule(rule, field_path, accepted,
                                  actual=actual, expected=expected)
        except Exception:
            trace.failures.append({"operation": "validation_rule", "rule": rule,
                                   "field_path": field_path, "error": "write_failed"})


def analysis_prompt() -> str:
    return (
        "\n按请求的最终交付形式选择最简单的完整结果结构：普通问答、总结、计算、趋势判断和具体问题的解释用 answer；"
        "提取指定字段用 extraction，按维度系统比较用 comparison，明确区分事实、推断和未知的系统性报告用 analysis。"
        "多文档、多跳和推断本身不要求 analysis；遵守用户显式选择的 Skill，不为使用 Skill 扩大任务范围。"
        "结构化工具名称已决定结果类型，提交时不要重复填写 kind。analysis 没有推断或未知事项时可省略 inferences 或 unknowns；有未知事项时写文本列表。"
        "结构化 citation_refs 只提交严格正整数编号，如 [5, 11]，不要在编号字符串里写方括号；普通正文仍用 [5] [11] 行内引用。"
        "found 提交非空 value 和对应文档的 citation_refs；conflict 提交至少两个不同且各有来源的 candidates；"
        "not_found 仅用于已按请求范围充分核验仍未找到；单次局部搜索无命中用 uncovered。"
        "不适用字段可省略，无须填写 null、空列表或占位说明；不得给 uncovered 填具体值。"
        "比较矩阵只含请求的维度，每个维度覆盖至少两份参与文档；单元格只陈述本文件事实，"
        "跨文件判断放在 conclusion，不重复整张矩阵。"
        "综合分析的每条 fact 只写引文完整支持的独立事实；每条 inference 只写一个独立判断，通常一句话，通过 fact_indexes 绑定事实前提，"
        "不同事实前提的独立判断分开提交，每条只绑定真正支持它的 facts；"
        "无需在推断 text 中重复抄写事实引用，服务端会派生并展示。"
        "服务端独立验证结果结构、来源、版本和本轮交付覆盖。"
    )


def _bounded_text(value: object, label: str, maximum: int | None = None,
                  *, path: str | None = None) -> str:
    if not isinstance(value, str) or not value.strip() or (maximum is not None and len(value) > maximum):
        raise AnalysisValidationError(f"Invalid {label}", field_path=path,
                                      actual=value, expected=(f"nonblank string <= {maximum} chars" if maximum is not None else "nonblank string"),
                                      rule="bounded_nonblank_text" if maximum is not None else "nonblank_text")
    return value.strip()


def _list(value: object, label: str, maximum: int) -> list:
    if not isinstance(value, list) or len(value) > maximum:
        raise AnalysisValidationError(f"Invalid {label}")
    return value


def _document_id(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise AnalysisValidationError("Invalid document ID")
    return value


def _citation_marker(value: object, *, legacy_string_citations: bool = False) -> str:
    if type(value) is int and value > 0:
        return f"[{value}]"
    if legacy_string_citations and isinstance(value, str) and (
        SHORT_REF.fullmatch(value) or LEGACY_SHORT_REF.fullmatch(value)
    ):
        return value
    raise AnalysisValidationError("Invalid citation number")


def _refs(value: object, document_id: int, runtime: DocumentRuntime,
          *, max_refs: int = 5, legacy_string_citations: bool = False) -> tuple[list[str], list[str]]:
    numbers = _list(value, "citation_refs", max_refs)
    if not numbers:
        raise AnalysisValidationError("Document fact has no citations")
    markers = [_citation_marker(number, legacy_string_citations=legacy_string_citations)
               for number in numbers]
    evidence_ids: list[str] = []
    for marker in markers:
        evidence_id = runtime.resolve_reference(marker)
        if evidence_id is None:
            raise AnalysisValidationError("Citation number is not registered in this Session")
        if evidence_id not in runtime.delivered_ids:
            raise AnalysisValidationError("Citation was not delivered in this Run")
        try:
            evidence = runtime.verify_evidence(evidence_id)
        except DocumentAccessError as exc:
            raise AnalysisValidationError("Citation is no longer verifiable") from exc
        if evidence.document_id != document_id:
            raise AnalysisValidationError("Citation belongs to a different document")
        evidence_ids.append(evidence_id)
        _trace_rule(runtime, "citation_current_document", "citation_refs", True,
                    actual={"citation_ref": marker, "evidence_id": evidence_id,
                            "document_id": evidence.document_id},
                    expected={"document_id": document_id})
    return list(dict.fromkeys(markers)), list(dict.fromkeys(evidence_ids))


def _cell(value: object, document_id: int, runtime: DocumentRuntime,
          *, path: str = "cell",
          legacy_string_citations: bool = False) -> dict:
    if not isinstance(value, dict) or value.get("status") not in STATUSES:
        raise AnalysisValidationError("Invalid field state")
    status = value["status"]
    _trace_rule(runtime, "field_status_allowed", f"{path}.status", True,
                actual=status, expected=sorted(STATUSES))
    if status == "found":
        if value.get("candidates") not in (None, []):
            raise AnalysisValidationError("Found field cannot claim conflict candidates")
        text = _bounded_text(value.get("value"), "field value",
                             path=f"{path}.value")
        markers, ids = _refs(value.get("citation_refs"), document_id, runtime,
                             legacy_string_citations=legacy_string_citations)
        _trace_rule(runtime, "found_has_value_and_citations", path, True,
                    actual={"value": text, "citation_refs": markers},
                    expected="nonblank value with current-document citations")
        return {"status": status, "value": text, "citation_refs": markers, "evidence_ids": ids}
    if status == "conflict":
        if value.get("value") is not None or value.get("citation_refs") not in (None, []):
            raise AnalysisValidationError("Conflict field must use cited candidates")
        candidates = []
        for item in _list(value.get("candidates"), "conflict candidates", 5):
            if not isinstance(item, dict):
                raise AnalysisValidationError("Invalid conflict candidate")
            text = _bounded_text(item.get("value"), "candidate value")
            markers, ids = _refs(item.get("citation_refs"), document_id, runtime,
                                 legacy_string_citations=legacy_string_citations)
            candidates.append({"value": text, "citation_refs": markers, "evidence_ids": ids})
        if len({item["value"] for item in candidates}) < 2:
            raise AnalysisValidationError("Conflict requires distinct cited values")
        return {"status": status, "value": None, "citation_refs": [],
                "evidence_ids": [], "candidates": candidates}
    if status == "not_found" and value.get("value") is not None:
        return {"status": "uncovered", "value": None, "citation_refs": [],
                "evidence_ids": [], "validation_issue": "not_found_with_value"}
    if value.get("value") is not None:
        raise AnalysisValidationError(
            "Missing or uncovered field cannot claim a value",
            field_path=f"{path}.value", actual=value.get("value"),
            expected=None, rule="non_found_value_must_be_null",
            evidence=value.get("citation_refs"))
    if value.get("candidates") not in (None, []):
        raise AnalysisValidationError("Missing or uncovered field cannot claim candidates")
    if status == "not_found":
        numbers = value.get("citation_refs", [])
        if numbers is None:
            numbers = []
        markers = [_citation_marker(number, legacy_string_citations=legacy_string_citations)
                   for number in _list(numbers, "missing-field citations", 5)]
        cited_ids = []
        for marker in markers:
            evidence_id = runtime.resolve_reference(marker)
            if evidence_id is None or evidence_id not in runtime.delivered_ids:
                raise AnalysisValidationError("Missing field cites an undelivered source")
            try:
                evidence = runtime.verify_evidence(evidence_id)
            except DocumentAccessError as exc:
                raise AnalysisValidationError("Citation is no longer verifiable") from exc
            if evidence.document_id != document_id:
                raise AnalysisValidationError("Citation belongs to a different document")
            cited_ids.append(evidence_id)
        if markers:
            # These references identify checked source ranges, not proof that
            # an entire document lacks the requested fact.
            return {"status": status, "value": None, "citation_refs": markers,
                    "evidence_ids": cited_ids}
    elif value.get("citation_refs") not in (None, []):
        raise AnalysisValidationError("Uncovered field cannot claim citations")
    return {"status": status, "value": None, "citation_refs": [], "evidence_ids": []}


@dataclass(frozen=True)
class VerifiedAnalysis:
    answer: str
    kind: str
    data: dict
    evidence_ids: list[str]
    citation_refs: dict[str, str]
    partial: bool


def verify_analysis(raw: str, kind: str, runtime: DocumentRuntime, *,
                    legacy_string_citations: bool = False) -> VerifiedAnalysis:
    """Validate current-Run evidence and derive the only authoritative Markdown."""
    if kind not in KINDS - {"answer"}:
        raise AnalysisValidationError("Invalid structured output kind")
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise AnalysisValidationError("Model returned invalid structured JSON") from exc
    trace = getattr(runtime, "trace_v3", None)
    if trace is not None:
        trace.parsed_result(parsed, validator="verify_analysis", expected_kind=kind)
    if not isinstance(parsed, dict) or parsed.get("kind") != kind:
        raise AnalysisValidationError(
            "Structured result kind does not match this Run",
            field_path="kind", actual=parsed.get("kind") if isinstance(parsed, dict) else parsed,
            expected=kind, rule="result_kind_matches_run")
    spec = runtime.task_spec or {}
    if spec and spec.get("kind") != kind:
        raise AnalysisValidationError("Task specification kind changed")
    expected_targets = set(spec.get("targets", [])) if spec else set()
    expected_fields = set(spec.get("fields", [])) if spec else set()
    expected_dimensions = set(spec.get("dimensions", [])) if spec else set()
    coverage = runtime.coverage_report()
    coverage_by_id = {row["document_id"]: row for row in coverage}
    complete = {row["document_id"] for row in coverage if row["status"] == "complete"}
    used: dict[str, str] = {}
    lines: list[str] = []
    omitted = False

    def remember(item: dict) -> str:
        for marker, evidence_id in zip(item.get("citation_refs", []), item.get("evidence_ids", [])):
            used[marker] = evidence_id
        return " ".join(item.get("citation_refs", []))

    data: dict = {"kind": kind, "coverage": coverage}
    if spec:
        data["task_spec"] = {key: spec.get(key) for key in
                             ("kind", "targets", "target_versions", "fields", "dimensions")}
    if kind == "extraction":
        documents = []
        raw_documents = _list(parsed.get("documents"), "documents", 20)
        if not raw_documents:
            raise AnalysisValidationError("No analyzed documents")
        seen: set[int] = set()
        for entry in raw_documents:
            if not isinstance(entry, dict):
                raise AnalysisValidationError("Invalid document result")
            document_id = _document_id(entry.get("document_id"))
            if document_id in seen or document_id not in coverage_by_id or (
                expected_targets and document_id not in expected_targets
            ):
                raise AnalysisValidationError("Document has no delivered source in this Run")
            seen.add(document_id)
            fields = []
            seen_fields: set[str] = set()
            for item in _list(entry.get("fields"), "fields", 30):
                if not isinstance(item, dict):
                    raise AnalysisValidationError("Invalid field")
                name = _bounded_text(item.get("name"), "field name", 80)
                if name in seen_fields or (expected_fields and name not in expected_fields):
                    raise AnalysisValidationError("Duplicate or unexpected extraction field")
                seen_fields.add(name)
                row = {"name": name, **_cell(
                    item, document_id, runtime,
                    path=f"documents[{len(documents)}].fields[{len(fields)}]",
                    legacy_string_citations=legacy_string_citations)}
                remember(row)
                fields.append(row)
            if not fields and not expected_fields:
                raise AnalysisValidationError("Empty extraction")
            for name in sorted(expected_fields - seen_fields):
                fields.append({"name": name, "status": "uncovered", "value": None,
                               "citation_refs": [], "evidence_ids": []})
                omitted = True
            documents.append({"document_id": document_id, "fields": fields})
            lines.append(f"### 文档 {document_id} 字段")
            for row in fields:
                shown = row["value"] or ("未找到" if row["status"] == "not_found" else
                                          "有冲突" if row["status"] == "conflict" else "未覆盖")
                lines.append(f"- {row['name']}：{shown} {remember(row)}")
                for candidate in row.get("candidates", []):
                    remember(candidate)
                    lines.append(f"  - 候选：{candidate['value']} {remember(candidate)}")
        for document_id in sorted(expected_targets - seen):
            omitted = True
            missing = [{"name": name, "status": "uncovered", "value": None,
                        "citation_refs": [], "evidence_ids": []}
                       for name in sorted(expected_fields)]
            documents.append({"document_id": document_id, "fields": missing})
            lines.append(f"### 文档 {document_id} 字段：未覆盖")
        data["documents"] = documents
    elif kind == "comparison":
        dimensions = []
        raw_dimensions = _list(parsed.get("dimensions"), "dimensions", 20)
        # Without a trusted expected set, require the matrix itself to have
        # one consistent participant set across every dimension.
        participants = set(expected_targets)
        if not expected_targets:
            for entry in raw_dimensions:
                if not isinstance(entry, dict):
                    raise AnalysisValidationError("Invalid comparison dimension")
                for item in _list(entry.get("cells"), "comparison cells", 20):
                    if not isinstance(item, dict):
                        raise AnalysisValidationError("Invalid comparison cell")
                    participants.add(_document_id(item.get("document_id")))
        if len(participants) < 2 or len(participants) > 20:
            raise AnalysisValidationError("Comparison requires two to twenty documents")
        seen_dimensions: set[str] = set()
        for entry in raw_dimensions:
            if not isinstance(entry, dict):
                raise AnalysisValidationError("Invalid comparison dimension")
            name = _bounded_text(entry.get("name"), "dimension name", 80)
            if name in seen_dimensions or (expected_dimensions and name not in expected_dimensions):
                raise AnalysisValidationError("Duplicate or unexpected comparison dimension")
            seen_dimensions.add(name)
            cells = []
            for item in _list(entry.get("cells"), "comparison cells", 20):
                if not isinstance(item, dict):
                    raise AnalysisValidationError("Invalid comparison cell")
                document_id = _document_id(item.get("document_id"))
                if document_id not in coverage_by_id or document_id in {row["document_id"] for row in cells}:
                    raise AnalysisValidationError("Invalid comparison document")
                row = {"document_id": document_id, **_cell(
                    item, document_id, runtime,
                    path=f"dimensions[{len(dimensions)}].cells[{len(cells)}]",
                    legacy_string_citations=legacy_string_citations)}
                remember(row)
                cells.append(row)
            if any(row["document_id"] not in participants for row in cells):
                raise AnalysisValidationError("Unexpected comparison document")
            for document_id in sorted(participants - {row["document_id"] for row in cells}):
                cells.append({"document_id": document_id, "status": "uncovered", "value": None,
                              "citation_refs": [], "evidence_ids": []})
                omitted = True
            dimensions.append({"name": name, "cells": cells})
        if not dimensions:
            raise AnalysisValidationError("Comparison must cover every target document")
        for name in sorted(expected_dimensions - seen_dimensions):
            dimensions.append({"name": name, "cells": [
                {"document_id": document_id, "status": "uncovered", "value": None,
                 "citation_refs": [], "evidence_ids": []} for document_id in sorted(participants)]})
            omitted = True
        conclusion = _bounded_text(parsed.get("conclusion"), "comparison conclusion")
        data.update({"dimensions": dimensions, "conclusion": conclusion})
        lines.append("### 多文件比较")
        for dimension in dimensions:
            lines.append(f"#### {dimension['name']}")
            for row in dimension["cells"]:
                shown = row["value"] or ("未找到" if row["status"] == "not_found" else
                                          "有冲突" if row["status"] == "conflict" else "未覆盖")
                lines.append(f"- 文档 {row['document_id']}：{shown} {remember(row)}")
        lines.append(f"综合结论：{conclusion}")
    else:
        facts = []
        for fact_index, item in enumerate(_list(parsed.get("facts"), "facts", 30)):
            if not isinstance(item, dict):
                raise AnalysisValidationError(
                    "Invalid fact", field_path=f"facts[{fact_index}]",
                    actual=item, expected="object with document_id, text and citation_refs",
                    rule="fact_shape")
            document_id = _document_id(item.get("document_id"))
            if document_id not in coverage_by_id:
                raise AnalysisValidationError("Fact document has no delivered source")
            statement = _bounded_text(item.get("text"), "fact", path=f"facts[{fact_index}].text")
            markers, ids = _refs(item.get("citation_refs"), document_id, runtime,
                                 legacy_string_citations=legacy_string_citations)
            row = {"document_id": document_id, "text": statement,
                   "citation_refs": markers, "evidence_ids": ids}
            remember(row)
            facts.append(row)
        if not facts:
            raise AnalysisValidationError("Analysis has no verified facts")
        inferences = []
        for inference_index, item in enumerate(_list(parsed.get("inferences", []), "inferences", 20)):
            if not isinstance(item, dict):
                raise AnalysisValidationError("Invalid inference")
            statement = _bounded_text(item.get("text"), "inference")
            indexes = _list(item.get("fact_indexes"), "fact indexes", 10)
            if not indexes or any(type(index) is not int or not 0 <= index < len(facts) for index in indexes):
                raise AnalysisValidationError("Inference has no verified fact basis")
            references = dict(
                (marker, evidence_id)
                for index in indexes
                for marker, evidence_id in zip(facts[index]["citation_refs"], facts[index]["evidence_ids"])
            )
            evidence_ids = set(references.values())
            # Older drafts may include inline citations. Check their identity
            # against the selected facts before removing duplicate rendering.
            inline = re.findall(r"\[[^\[\]\n]{1,80}\]", statement)
            for marker in inline:
                if not (SHORT_REF.fullmatch(marker) or LEGACY_SHORT_REF.fullmatch(marker)
                        or marker.startswith("[evidence:")):
                    continue
                if runtime.resolve_reference(marker) not in evidence_ids:
                    raise AnalysisValidationError(
                        "Inference citation is not supported by its fact indexes",
                        field_path=f"inferences[{inference_index}].text",
                        actual=marker, rule="inference_citation_matches_facts")
                statement = statement.replace(marker, "")
            manual_refs = item.get("citation_refs", [])
            if not isinstance(manual_refs, list) or any(
                not isinstance(marker, str) or runtime.resolve_reference(marker) not in evidence_ids
                for marker in manual_refs
            ):
                raise AnalysisValidationError("Inference citation is not supported by its fact indexes")
            statement = statement.strip()
            if not statement:
                raise AnalysisValidationError("Inference has no text after citation normalization")
            inferences.append({"text": statement, "fact_indexes": indexes,
                               "citation_refs": list(references),
                               "evidence_ids": list(references.values())})
        unknowns = []
        for item in _list(parsed.get("unknowns", []), "unknowns", 20):
            if isinstance(item, dict) and set(item) == {"text"}:
                item = item["text"]
            unknowns.append(_bounded_text(item, "unknown"))
        data.update({"facts": facts, "inferences": inferences, "unknowns": unknowns})
        lines.append("### 文件事实")
        lines.extend(f"- 文档 {row['document_id']}：{row['text']} {remember(row)}" for row in facts)
        lines.append("### 分析判断")
        lines.extend(f"- 推断（基于事实项 {', '.join(str(index + 1) for index in item['fact_indexes'])}）：{item['text']} {' '.join(item['citation_refs'])}"
                     for item in inferences)
        lines.extend(f"- 未知：{item}" for item in unknowns)
    if not used and kind in {"extraction", "comparison"}:
        # An entirely negative, fully read result has no model-provided fact
        # citations. Attach the actual delivered read ranges as provenance for
        # the checked scope, without claiming that one snippet proves absence.
        for document_id in sorted(complete):
            used.update(runtime.delivered_read_references(document_id))
        if used:
            lines.append("已检查正文范围的来源：" + " ".join(used))
    if not used:
        raise AnalysisValidationError("No verified source in the structured result")
    # Search and find citations establish a valid source, not a full-body read.
    # Only report coverage for documents participating in this result.
    if kind == "extraction":
        relevant_ids = {row["document_id"] for row in data["documents"]}
    elif kind == "comparison":
        relevant_ids = {cell["document_id"] for dimension in data["dimensions"]
                        for cell in dimension["cells"]}
    else:
        relevant_ids = {row["document_id"] for row in data["facts"]}
    coverage = [row for row in coverage if row["document_id"] in relevant_ids]
    data["coverage"] = coverage
    incomplete = omitted or any(row["status"] == "unverifiable" for row in coverage)
    if kind == "extraction":
        incomplete = incomplete or any(
            field.get("validation_issue") or
            (field["status"] == "uncovered" and field["name"] in expected_fields)
            for document in data["documents"] for field in document["fields"])
    elif kind == "comparison":
        incomplete = incomplete or any(
            cell.get("validation_issue") or
            (cell["status"] == "uncovered" and dimension["name"] in expected_dimensions)
            for dimension in data["dimensions"] for cell in dimension["cells"])
    if incomplete:
        lines.append("\n部分目标来源未完成核验；未覆盖内容不能视为不存在。")
    data["partial"] = incomplete
    if trace is not None:
        trace.normalized_result(data, validator="verify_analysis")
    return VerifiedAnalysis("\n".join(lines), kind, data, list(dict.fromkeys(used.values())),
                            used, incomplete)


def verify_analysis_legacy(raw: str, kind: str, runtime: DocumentRuntime) -> VerifiedAnalysis:
    """Read-only compatibility path for pre-integer structured submissions."""
    return verify_analysis(raw, kind, runtime, legacy_string_citations=True)
