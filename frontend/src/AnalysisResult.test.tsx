// @vitest-environment jsdom
import { ChakraProvider } from "@chakra-ui/react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { AnalysisResult } from "./AnalysisResult";
import { AgentAnswer } from "./AgentAnswer";
import { system } from "./theme";

afterEach(cleanup);

it("shows verified extraction state and opens only mapped evidence", () => {
  const open = vi.fn();
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "extraction", partial: true,
    coverage: [{ document_id: 7, content_version: 2, total_chars: 200,
      covered: [[0, 80]], uncovered: [[80, 200]], status: "partial" }],
    documents: [{ document_id: 7, fields: [
      { name: "金额", status: "found", value: "100 units", citation_refs: ["[aaaaaaaaaaaaaaaa:1]"] },
      { name: "期限", status: "uncovered", value: null, citation_refs: [] },
    ] }],
  }} mapping={{ "[aaaaaaaaaaaaaaaa:1]": "evidence-one" }} onEvidence={open} /></ChakraProvider>);
  expect(screen.getByText("100 units")).toBeTruthy();
  expect(screen.getByText("未覆盖，无法判断")).toBeTruthy();
  expect(screen.getByText(/未读 \[80, 200\)/)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "[aaaaaaaaaaaaaaaa:1]" }));
  expect(open).toHaveBeenCalledWith("evidence-one");
});

it("shows per-document comparison cells and keeps unverified cells unlinked", () => {
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "comparison", partial: false,
    coverage: [], dimensions: [{ name: "预算", cells: [
      { document_id: 1, status: "found", value: "100", citation_refs: ["[bbbbbbbbbbbbbbbb:1]"] },
      { document_id: 2, status: "not_found", value: null, citation_refs: [] },
    ] }], conclusion: "预算信息不完整",
  }} mapping={{}} onEvidence={vi.fn()} /></ChakraProvider>);
  expect(screen.getByText("预算")).toBeTruthy();
  expect(screen.getByText("已检查，未找到")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "[bbbbbbbbbbbbbbbb:1]" })).toBeNull();
});

it("shows the actual bounded summary scope and truncation notice", () => {
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "summary", partial: false,
    coverage: [{ document_id: 1, content_version: 1, total_chars: 100,
      covered: [[0, 80]], uncovered: [[80, 100]], status: "partial" }],
    summary_truncated: true,
    documents: [{ document_id: 1, items: [{ text: "已核验摘要", citation_refs: [] }] }],
  }} mapping={{}} onEvidence={vi.fn()} /></ChakraProvider>);
  expect(screen.getByText(/仅读取部分正文/)).toBeTruthy();
  expect(screen.getByText(/其余内容未纳入摘要/)).toBeTruthy();
});

it("does not present a search-only source as a body read", () => {
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "extraction", partial: false,
    coverage: [{ document_id: 1, content_version: 1, total_chars: 100,
      covered: [], uncovered: [[0, 100]], status: "partial" }],
    documents: [{ document_id: 1, fields: [{ name: "金额", status: "found",
      value: "100", citation_refs: [] }] }],
  }} mapping={{}} onEvidence={vi.fn()} /></ChakraProvider>);
  expect(screen.getByText(/尚无已登记正文读取区间/)).toBeTruthy();
  expect(screen.queryByText(/已读取全部正文/)).toBeNull();
});

it("warns when the summary model output itself was clipped", () => {
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "summary", partial: true,
    coverage: [{ document_id: 1, content_version: 1, total_chars: 10,
      covered: [[0, 10]], uncovered: [], status: "complete" }],
    summary_truncated: false, summary_output_truncated: true,
    documents: [{ document_id: 1, items: [{ text: "有界摘要", citation_refs: [] }] }],
  }} mapping={{}} onEvidence={vi.fn()} /></ChakraProvider>);
  expect(screen.getByText(/摘要模型输出超过单次结果上限/)).toBeTruthy();
});

it("renders persisted comparison Markdown and only mapped inline citations", () => {
  const open = vi.fn();
  const valid = "[17dcbadecc83472f:1]";
  const invalid = "[17dcbadecc83472f:9]";
  render(<ChakraProvider value={system}><AnalysisResult data={{ kind: "comparison", partial: true,
    coverage: [], dimensions: [{ name: "方法", cells: [
      { document_id: 1, status: "found", value: "方案 A", citation_refs: [valid] },
      { document_id: 2, status: "uncovered", value: null, citation_refs: [] },
    ] }],
    conclusion: `## 综合结论\\n\\n1. **方案 A** 有明确依据 ${valid}\\n2. 尚需核查 ${invalid}`,
  }} mapping={{ [valid]: "source-one" }} onEvidence={open} /></ChakraProvider>);
  expect(screen.getByRole("heading", { name: "综合结论" })).toBeTruthy();
  expect(screen.getByText("方案 A", { selector: "strong" })).toBeTruthy();
  expect(screen.getByText(/尚需核查/)).toBeTruthy();
  expect(screen.getAllByRole("button", { name: "查看引用 1" })).toHaveLength(1);
  expect(screen.queryByRole("button", { name: "查看引用 9" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "查看引用 1" }));
  expect(open).toHaveBeenCalledWith("source-one");
});

it("renders summary, facts, inferences and unknowns as safe Markdown", () => {
  const ref = "[aaaaaaaaaaaaaaaa:2]";
  const mapping = { [ref]: "source-two" };
  const open = vi.fn();
  const summary = { kind: "summary" as const, partial: false, coverage: [],
    documents: [{ document_id: 1, items: [{ text: `**重点** ${ref}`, citation_refs: [ref] }] }] };
  const analysis = { kind: "analysis" as const, partial: false, coverage: [],
    facts: [{ document_id: 1, text: `**事实** ${ref}`, citation_refs: [ref] }],
    inferences: [{ text: "*推断*", fact_indexes: [0] }], unknowns: ["**未知项**"] };
  const { rerender } = render(<ChakraProvider value={system}><AnalysisResult data={summary}
    mapping={mapping} onEvidence={open} /></ChakraProvider>);
  expect(screen.getByText("重点", { selector: "strong" })).toBeTruthy();
  expect(screen.getAllByRole("button", { name: "查看引用 2" })).toHaveLength(1);
  rerender(<ChakraProvider value={system}><AnalysisResult data={analysis}
    mapping={mapping} onEvidence={open} /></ChakraProvider>);
  expect(screen.getByText("事实", { selector: "strong" })).toBeTruthy();
  expect(screen.getByText("推断", { selector: "em" })).toBeTruthy();
  expect(screen.getByText("未知项", { selector: "strong" })).toBeTruthy();
});

it("keeps ordinary answers and isolated literal backslashes intact", () => {
  const { container } = render(<ChakraProvider value={system}><AgentAnswer answer="**普通回答** `\\n`"
    citationRefs={{}} sources={[]} onEvidence={vi.fn()} /></ChakraProvider>);
  expect(screen.getByText("普通回答", { selector: "strong" })).toBeTruthy();
  expect(container.querySelector("code")?.textContent).toContain("\\n");
});
