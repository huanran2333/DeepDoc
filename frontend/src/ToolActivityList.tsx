import { Box, Button, Text, VStack } from "@chakra-ui/react";
import type { ToolActivity } from "./agent-events";

const LABELS: Record<string, string> = {
  list_documents: "列出文档",
  search_chunks: "语义检索",
  read_document: "阅读文档",
  find_in_document: "文内查找",
};
const STATUS_LABELS = { running: "执行中", completed: "成功", failed: "失败", interrupted: "已中断" };
const NUMBERS: Record<string, string> = {
  document_id: "文档 ID", count: "本次返回",
  total_lines: "总行数", lines_read: "实际读取行", start_line: "起始行",
  end_line: "结束行", start_char: "起始字符", end_char: "结束字符",
};
const INPUTS: Record<string, string> = {
  document_id: "文档 ID", query: "检索词", text: "字面查找",
  top_k: "最多命中", offset: "跳过", limit: "页大小", start_line: "起始行",
  max_lines: "最多读取行", start_char: "字符游标", max_chars: "最多字符",
};

export function ToolActivityList({ tools, onEvidence, historical = false }: {
  tools: ToolActivity[];
  onEvidence: (evidenceId: string) => void;
  historical?: boolean;
}) {
  if (!tools.length) return null;
  return <Box as="details" className="dd-tool-activity" mt="3" pt="2">
    <Box as="summary" cursor="pointer" fontSize="sm" fontWeight="600">工具过程 · {tools.length} 次{historical ? "（历史）" : ""}</Box>
    <VStack align="stretch" mt="2" gap="2">
      {tools.map((tool, index) => {
        const input = tool.input;
        const output = tool.output;
        const evidenceIds = Array.isArray(output.evidence_ids)
          ? output.evidence_ids.filter((id): id is string => typeof id === "string") : [];
        const previews = Array.isArray(output.preview_items)
          ? output.preview_items.filter((row): row is Record<string, unknown> =>
            !!row && typeof row === "object" && typeof (row as Record<string, unknown>).evidence_id === "string") : [];
        return <Box className="dd-tool-entry" key={`${tool.callRef}-${index}`} px="3" py="2">
          <Text fontSize="sm" fontWeight="600">{LABELS[tool.tool] ?? "内部工具"} · {STATUS_LABELS[tool.status]}{tool.status === "completed" && (output.truncated === true || output.has_more === true) ? "（仅返回部分范围）" : ""}</Text>
          <Text fontSize="xs" color="muted">{tool.tool}{tool.elapsedMs !== null ? ` · ${tool.elapsedMs} ms` : ""}</Text>
          {Object.keys(input).length > 0 && <Text fontSize="xs" mt="1" overflowWrap="anywhere">
            参数：{Object.entries(input).map(([key, value]) => `${INPUTS[key] ?? key}=${String(value)}`).join(" · ")}
          </Text>}
          {Object.keys(output).length > 0 && <Text fontSize="xs" mt="1" overflowWrap="anywhere">
            {Object.entries(output).filter(([key]) => key in NUMBERS).map(([key, value]) => `${NUMBERS[key]} ${value}`).join(" · ")}
            {output.has_more === true || output.truncated === true ? " · 尚有未读内容" : ""}
            {output.error ? " · 工具返回错误" : ""}
            {output.repeat_blocked === true ? " · 相同调用未产生新信息，已阻止重复读取" : ""}
          </Text>}
          {evidenceIds.length > 0 && <Box as="details" mt="2">
            <Box as="summary" cursor="pointer" fontSize="xs">查看前 {evidenceIds.length} 条真实证据</Box>
            <VStack align="start" mt="1" gap="1">{evidenceIds.map((id, at) => {
              const item = previews.find((row) => row.evidence_id === id);
              const location = item ? [typeof item.document_id === "number" ? `文档 ${item.document_id}` : null,
                typeof item.start_page === "number" ? `第 ${item.start_page} 页` : null,
                typeof item.distance === "number" ? `距离 ${item.distance}` : null].filter(Boolean).join(" · ") : "";
              return <Button key={id} size="xs" variant="plain" onClick={() => onEvidence(id)}>
                证据 {at + 1}{location ? ` · ${location}` : ""} · 鉴权加载预览
              </Button>;
            })}</VStack>
          </Box>}
        </Box>;
      })}
    </VStack>
  </Box>;
}
