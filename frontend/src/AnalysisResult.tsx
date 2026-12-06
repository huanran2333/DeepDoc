import { Box, Button, Flex, Text } from "@chakra-ui/react";
import type { AnalysisCell, AnalysisResultData } from "./api/types";
import { CitationMarkdown } from "./CitationMarkdown";

function References({ refs, mapping, onEvidence }: { refs: string[]; mapping: Record<string, string>; onEvidence: (id: string) => void }) {
  return <>{refs.map((ref) => mapping[ref] ? <Button key={ref} size="xs" variant="ghost" colorPalette="blue" onClick={() => onEvidence(mapping[ref])}>{ref}</Button> : null)}</>;
}

function Narrative({ text, refs = [], mapping, onEvidence }: {
  text: string; refs?: string[]; mapping: Record<string, string>; onEvidence: (id: string) => void;
}) {
  return <Box minW="0"><CitationMarkdown text={text} citationRefs={mapping} onEvidence={onEvidence} />
    <References refs={refs.filter((ref) => !text.includes(ref))} mapping={mapping} onEvidence={onEvidence} />
  </Box>;
}

function comparisonConclusion(text: string): string {
  // Older structured conclusions contain literal line escapes. Interpret them
  // only in this narrative field and leave inline/fenced code untouched.
  if (!text.includes("\\n\\n") && !/\\n(?=(?:\d+[.)]|[-*]|#)\s)/.test(text)) return text;
  return text.split(/(```[\s\S]*?```|`[^`]*`)/g).map((part) =>
    part.startsWith("`") ? part : part.replace(/\\n/g, "\n")).join("");
}

function Cell({ cell, mapping, onEvidence }: { cell: AnalysisCell; mapping: Record<string, string>; onEvidence: (id: string) => void }) {
  const label = cell.status === "not_found" ? "已检查，未找到" : cell.status === "uncovered" ? "未覆盖，无法判断" : cell.status === "conflict" ? "存在冲突" : cell.value;
  return <Box><Text>{label ?? "—"}</Text><References refs={cell.citation_refs} mapping={mapping} onEvidence={onEvidence} />
    {cell.candidates?.map((candidate, index) => <Flex key={index} gap="1" align="center"><Text>候选：{candidate.value}</Text><References refs={candidate.citation_refs} mapping={mapping} onEvidence={onEvidence} /></Flex>)}</Box>;
}

export function AnalysisResult({ data, mapping, onEvidence }: { data: AnalysisResultData; mapping: Record<string, string>; onEvidence: (id: string) => void }) {
  if (!data || data.kind === "answer") return null;
  return <Box mt="4" aria-label="已核验结构化结果" maxW="full">
    {data.coverage?.length > 0 && <Box mb="3" fontSize="sm" color="muted" aria-label="实际读取范围">
      {data.coverage.map((row) => <Text key={row.document_id}>文档 {row.document_id} · 版本 {row.content_version ?? "不可核验"} · {row.status === "complete" ? "已读取全部正文" : row.status === "partial" ? row.covered.length > 0 ? "仅读取部分正文" : "尚无已登记正文读取区间" : "来源失效"} · 已读 {row.covered.map(([start, end]) => `[${start}, ${end})`).join("、") || "无"}{row.uncovered.length > 0 ? ` · 未读 ${row.uncovered.map(([start, end]) => `[${start}, ${end})`).join("、")}` : ""}</Text>)}
    </Box>}
    {data.kind === "summary" && data.summary_truncated &&
      <Text color="orange.600" fontSize="sm" mb="2" role="status">本次摘要只基于已读取的正文范围；较长文档的其余内容未纳入摘要。</Text>}
    {data.kind === "summary" && data.summary_output_truncated &&
      <Text color="orange.600" fontSize="sm" mb="2" role="status">摘要模型输出超过单次结果上限，尾部已截断；本次摘要不完整。</Text>}
    {data.kind === "summary" && data.documents?.map((document) => <Box key={document.document_id} mb="3"><Text fontWeight="semibold">文档 {document.document_id} 摘要</Text>{document.items?.map((item, index) => <Flex key={index} gap="1" align="start"><Text>•</Text><Narrative text={item.text} refs={item.citation_refs} mapping={mapping} onEvidence={onEvidence} /></Flex>)}</Box>)}
    {data.kind === "extraction" && data.documents?.map((document) => <Box key={document.document_id} mb="4"><Text fontWeight="semibold">文档 {document.document_id} 字段</Text><Box overflowX="auto"><table className="dd-file-table"><thead><tr><th>字段</th><th>状态与值</th></tr></thead><tbody>{document.fields?.map((field, index) => <tr key={`${field.name}-${index}`}><td>{field.name}</td><td><Cell cell={field} mapping={mapping} onEvidence={onEvidence} /></td></tr>)}</tbody></table></Box></Box>)}
    {data.kind === "comparison" && <Box overflowX="auto" mb="3"><table className="dd-file-table"><thead><tr><th>维度</th>{data.dimensions?.[0]?.cells.map((cell) => <th key={cell.document_id}>文档 {cell.document_id}</th>)}</tr></thead><tbody>{data.dimensions?.map((dimension) => <tr key={dimension.name}><td>{dimension.name}</td>{dimension.cells.map((cell) => <td key={cell.document_id}><Cell cell={cell} mapping={mapping} onEvidence={onEvidence} /></td>)}</tr>)}</tbody></table>{data.conclusion && <Box mt="2"><Narrative text={comparisonConclusion(data.conclusion)} mapping={mapping} onEvidence={onEvidence} /></Box>}</Box>}
    {data.kind === "analysis" && <Box><Text fontWeight="semibold">文件事实</Text>{data.facts?.map((fact, index) => <Flex key={index} gap="1"><Text>文档 {fact.document_id}：</Text><Narrative text={fact.text} refs={fact.citation_refs} mapping={mapping} onEvidence={onEvidence} /></Flex>)}<Text fontWeight="semibold" mt="2">推断</Text>{data.inferences?.map((item, index) => <Box key={index}><Narrative text={item.text} refs={item.citation_refs} mapping={mapping} onEvidence={onEvidence} /><Text>依据事实项 {item.fact_indexes.map((value) => value + 1).join("、")}</Text></Box>)}{data.unknowns?.map((item, index) => <Flex key={index} gap="1"><Text>未知：</Text><Narrative text={item} mapping={mapping} onEvidence={onEvidence} /></Flex>)}</Box>}
  </Box>;
}
