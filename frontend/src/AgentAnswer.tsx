import { Box, Button, Text, VStack } from "@chakra-ui/react";
import type { SourceMeta } from "./api/types";
import { CitationMarkdown } from "./CitationMarkdown";

export function AgentAnswer({ answer, citationRefs, sources, onEvidence }: {
  answer: string;
  citationRefs: Record<string, string>;
  sources: SourceMeta[];
  onEvidence: (evidenceId: string) => void;
}) {
  return <Box>
    <CitationMarkdown text={answer} citationRefs={citationRefs} onEvidence={onEvidence} />
    {sources.length > 0 && <Box as="details" className="dd-sources" mt="3">
      <Box as="summary" cursor="pointer" fontSize="sm">来源文件 · {sources.length}</Box>
      <VStack align="start" mt="2" gap="1">{sources.map((source) =>
        <Button key={source.evidence_id} size="xs" variant="outline" onClick={() => onEvidence(source.evidence_id)}>
          {source.title ?? `文档 ${source.document_id ?? "未知"}`} · {source.status}
        </Button>)}</VStack>
    </Box>}
    {sources.length === 0 && Object.keys(citationRefs).length === 0 && <Text color="muted" fontSize="xs" mt="2">此历史回答没有可核验的行内引用映射。</Text>}
  </Box>;
}
