"""Serialize a verified Run result without depending on the retired artifact model."""

import csv
import io
import json


def csv_cell(value: object) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")) else text


def csv_export(data: dict, mapping: dict[str, str], sources: list[dict], *, partial: bool = False) -> str:
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    run_status = "partial_completed" if partial else "completed"
    statuses = {source["evidence_id"]: source["status"] for source in sources}

    def source_status(item: dict) -> str:
        refs = [*(item.get("citation_refs") or []),
                *(ref for candidate in item.get("candidates") or []
                  for ref in candidate.get("citation_refs") or [])]
        if not refs:
            return "no_citation"
        return "available" if all(statuses.get(mapping.get(ref)) == "available" for ref in refs) else "unverifiable"

    if data.get("kind") == "extraction":
        writer.writerow(["document_id", "field", "status", "value", "citation_refs", "candidates", "source_status", "run_status"])
        for document in data.get("documents", []):
            for field in document.get("fields", []):
                writer.writerow([csv_cell(document.get("document_id")), csv_cell(field.get("name")),
                                 csv_cell(field.get("status")), csv_cell(field.get("value")),
                                 csv_cell(" ".join(field.get("citation_refs") or [])),
                                 csv_cell(json.dumps(field.get("candidates") or [], ensure_ascii=False)),
                                 source_status(field), run_status])
    elif data.get("kind") == "comparison":
        writer.writerow(["dimension", "document_id", "status", "value", "citation_refs", "candidates", "source_status", "run_status"])
        for dimension in data.get("dimensions", []):
            for cell in dimension.get("cells", []):
                writer.writerow([csv_cell(dimension.get("name")), csv_cell(cell.get("document_id")),
                                 csv_cell(cell.get("status")), csv_cell(cell.get("value")),
                                 csv_cell(" ".join(cell.get("citation_refs") or [])),
                                 csv_cell(json.dumps(cell.get("candidates") or [], ensure_ascii=False)),
                                 source_status(cell), run_status])
    else:
        raise ValueError("CSV requires an extraction or comparison result")
    return output.getvalue()


def markdown_body(body: str, data: dict | None) -> str:
    if not data or data.get("kind") == "answer":
        return body
    kind = data.get("kind")
    lines: list[str] = []
    if kind == "summary":
        for document in data.get("documents", []):
            lines.extend([f"## 文档 {document['document_id']} 摘要", ""])
            for item in document.get("items", []):
                lines.append(f"- {item['text']} {' '.join(item.get('citation_refs') or [])}".rstrip())
            lines.append("")
        if data.get("summary_truncated") or data.get("summary_output_truncated"):
            lines.extend(["本次摘要存在截断，仅反映已处理范围。", ""])
    elif kind == "extraction":
        for document in data.get("documents", []):
            lines.extend([f"## 文档 {document['document_id']} 字段", ""])
            for field in document.get("fields", []):
                value = field.get("value") if field.get("status") == "found" else field.get("status")
                lines.append(f"- {field['name']}：{value} {' '.join(field.get('citation_refs') or [])}".rstrip())
                for candidate in field.get("candidates") or []:
                    lines.append(f"  - 候选：{candidate['value']} {' '.join(candidate.get('citation_refs') or [])}".rstrip())
            lines.append("")
    elif kind == "comparison":
        for dimension in data.get("dimensions", []):
            lines.extend([f"## {dimension['name']}", ""])
            for cell in dimension.get("cells", []):
                value = cell.get("value") if cell.get("status") == "found" else cell.get("status")
                lines.append(f"- 文档 {cell['document_id']}：{value} {' '.join(cell.get('citation_refs') or [])}".rstrip())
                for candidate in cell.get("candidates") or []:
                    lines.append(f"  - 候选：{candidate['value']} {' '.join(candidate.get('citation_refs') or [])}".rstrip())
            lines.append("")
        if data.get("conclusion"):
            lines.extend(["## 综合结论", "", data["conclusion"], ""])
    elif kind == "analysis":
        lines.extend(["## 文件事实", ""])
        for fact in data.get("facts", []):
            lines.append(f"- 文档 {fact['document_id']}：{fact['text']} {' '.join(fact.get('citation_refs') or [])}".rstrip())
        lines.extend(["", "## 推断", ""])
        for inference in data.get("inferences", []):
            refs = [ref for ref in inference.get("citation_refs") or []
                    if ref not in inference["text"]]
            suffix = f" {' '.join(refs)}" if refs else ""
            lines.append(f"- 依据事实项 {', '.join(str(i + 1) for i in inference.get('fact_indexes') or [])}：{inference['text']}{suffix}")
        lines.extend(["", "## 未知项", ""])
        lines.extend(f"- {item}" for item in data.get("unknowns", []))
    return "\n".join(lines).strip()


def markdown_export(body: str, data: dict | None, mapping: dict[str, str],
                    sources: list[dict], *, partial: bool) -> str:
    lines = [markdown_body(body, data), ""]
    if partial:
        lines.extend(["> 部分完成：本次结果不完整，请核对已验证的内容和来源。", ""])
    lines.extend(["## 来源状态", ""])
    refs_by_evidence: dict[str, list[str]] = {}
    for ref, evidence_id in mapping.items():
        refs_by_evidence.setdefault(evidence_id, []).append(ref)
    for source in sources:
        start_page, end_page = source.get("start_page"), source.get("end_page")
        page = (f"，页码 {start_page}" if start_page == end_page else
                f"，页码 {start_page}–{end_page}") if start_page is not None and end_page is not None else ""
        title = str(source["title"] or "来源已删除").replace("\r", " ").replace("\n", " ")
        for ref in refs_by_evidence.get(source["evidence_id"], ["未关联引用编号"]):
            lines.append(f"- 引用 {ref}：{title}（文档 {source['document_id']}，版本 {source['content_version']}{page}）；来源状态：{source['status']}")
    return "\n".join(lines) + "\n"
