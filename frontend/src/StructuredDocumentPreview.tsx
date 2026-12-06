import { Box, Button, Flex, Spinner, Text } from "@chakra-ui/react";
import { useEffect, useState } from "react";

import { getDocumentPreview } from "./api/documents";
import type { DocumentPreviewResponse, DocumentPreviewUnit, DocumentResponse } from "./api/types";

function position(unit: DocumentPreviewUnit): string {
  const locator = unit.locator;
  if (!locator) return `位置 ${unit.order + 1}`;
  if (unit.kind === "csv_cell") return `第 ${locator.row} 行 · ${locator.column_label} 列`;
  if (unit.kind === "xlsx_cell") return `${locator.sheet_name}!${locator.cell}`;
  if (unit.kind === "pptx_table_cell") return `第 ${locator.slide_number} 页 · 表格 ${locator.shape_index} · 行 ${locator.row} 列 ${locator.column}`;
  return `第 ${locator.slide_number} 页 · ${unit.kind === "pptx_title" ? "标题" : "文本"} ${locator.shape_index}`;
}

function StructuredTable({ units, isCsv }: { units: DocumentPreviewUnit[]; isCsv: boolean }) {
  const columns = new Map<number, string>();
  const rows = new Map<string, { label: string; cells: Map<number, DocumentPreviewUnit> }>();
  for (const unit of units) {
    const locator = unit.locator;
    const row = Number(locator?.row);
    const column = Number(locator?.column);
    if (!Number.isInteger(row) || !Number.isInteger(column)) continue;
    const sheet = isCsv ? "CSV" : String(locator?.sheet_name ?? "工作表");
    const key = `${sheet}:${row}`;
    if (!rows.has(key)) rows.set(key, { label: `${sheet} · ${row}`, cells: new Map() });
    rows.get(key)?.cells.set(column, unit);
    columns.set(column, String(locator?.column_label ?? column));
  }
  const orderedColumns = [...columns.entries()].sort(([left], [right]) => left - right);
  return <Box overflowX="auto"><table className="dd-file-table"><thead><tr><th>工作表 / 行</th>
    {orderedColumns.map(([column, label]) => <th key={column}>{label}</th>)}
  </tr></thead><tbody>{[...rows.entries()].map(([key, row]) => <tr key={key}><th scope="row">{row.label}</th>
    {orderedColumns.map(([column]) => {
      const cell = row.cells.get(column);
      return <td key={column} title={cell ? position(cell) : undefined} style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
        {cell ? cell.value_truncated ? `${cell.value}…（预览截断）` : cell.value || "（空）" : ""}
      </td>;
    })}
  </tr>)}</tbody></table></Box>;
}

function SlideGroups({ units }: { units: DocumentPreviewUnit[] }) {
  const groups = new Map<number, DocumentPreviewUnit[]>();
  for (const unit of units) {
    const slide = Number(unit.locator?.slide_number);
    if (!Number.isInteger(slide)) continue;
    if (!groups.has(slide)) groups.set(slide, []);
    groups.get(slide)?.push(unit);
  }
  return <Flex direction="column" gap="5">{[...groups.entries()].map(([slide, items]) => <Box key={slide}>
    <Text fontSize="sm" fontWeight="700" mb="2">第 {slide} 张幻灯片</Text>
    <Flex direction="column" gap="2">{items.map((unit) => <Box key={unit.order} p="3" borderWidth="1px" borderColor="border" borderRadius="md">
      <Text fontSize="xs" color="muted" mb="1">{position(unit)}{unit.kind === "pptx_unparsed_object" ? " · 图片/图表未解析" : ""}</Text>
      <Text whiteSpace="pre-wrap" overflowWrap="anywhere">{unit.value_truncated ? `${unit.value}…（预览截断）` : unit.value || "（无可提取文本）"}</Text>
    </Box>)}</Flex>
  </Box>)}</Flex>;
}

export function StructuredDocumentPreview({ document, token, initialOffset = 0 }: { document: DocumentResponse; token: string; initialOffset?: number }) {
  const [section, setSection] = useState<string | undefined>();
  const [offset, setOffset] = useState(initialOffset);
  const [page, setPage] = useState<DocumentPreviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    void getDocumentPreview(token, document.id, document.knowledge_base_id, offset, 60, section, controller.signal, document.content_version)
      .then((result) => { if (!controller.signal.aborted) { setPage(result); setError(null); } })
      .catch((failure: unknown) => { if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : "预览加载失败"); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [document.id, document.knowledge_base_id, document.content_version, offset, section, token]);

  if (error) return <Text role="alert" color="error">{error}</Text>;
  if (loading || (page !== null && page.content_version !== document.content_version)) return <Flex align="center" gap="2"><Spinner size="sm" />正在加载解析内容</Flex>;
  if (!page) return null;

  const isTable = document.content_type === "text/csv" || document.original_filename.toLowerCase().endsWith(".xlsx");
  return <Box>
    {page.sections.length > 0 && <Flex align="center" gap="2" wrap="wrap" mb="4">
      <Text fontSize="sm" fontWeight="600">{isTable ? "工作表" : "幻灯片"}</Text>
      <select aria-label={isTable ? "选择工作表" : "选择幻灯片"} value={section ?? ""} onChange={(event) => { setLoading(true); setSection(event.target.value || undefined); setOffset(0); }}>
        <option value="">全部</option>
        {page.sections.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
    </Flex>}
    <Text color="muted" fontSize="xs" mb="3">已解析内容 · 版本 {page.content_version} · 显示结构项 {page.total_units === 0 ? 0 : offset + 1}–{Math.min(offset + page.units.length, page.total_units)} / {page.total_units}。预览不等于 Agent 已核验的证据。</Text>
    {page.units.length === 0 ? <Text color="muted">此范围没有可提取内容。</Text> : isTable ?
      <StructuredTable units={page.units} isCsv={document.content_type === "text/csv"} /> :
      <SlideGroups units={page.units} />}
    <Flex gap="2" mt="4"><Button size="sm" variant="outline" disabled={offset === 0 || loading} onClick={() => { setLoading(true); setOffset(Math.max(0, offset - 60)); }}>上一页</Button>
      <Button size="sm" variant="outline" disabled={!page.has_more || loading || page.next_offset === null} onClick={() => { setLoading(true); setOffset(page.next_offset ?? offset); }}>下一页</Button></Flex>
  </Box>;
}
