import { Box, Button } from "@chakra-ui/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export function CitationMarkdown({ text, citationRefs, onEvidence }: {
  text: string;
  citationRefs: Record<string, string>;
  onEvidence: (evidenceId: string) => void;
}) {
  const linked = text.replace(/(^\s*```[^\n]*\n[\s\S]*?^\s*```[^\n]*$|`[^`\n]+`|\[[^\]\n]+\]\([^\n)]*\)|\[(?:[1-9][0-9]*|[0-9a-f]{16}:[1-9][0-9]*)\])/gim,
    (piece) => citationRefs[piece] ? `[${piece}](#citation-${encodeURIComponent(piece)})` : piece);
  return <Box className="agent-markdown" overflowWrap="anywhere">
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
      a: ({ href, children }) => {
        if (href?.startsWith("#citation-")) {
          const marker = decodeURIComponent(href.slice("#citation-".length));
          const id = citationRefs[marker];
          const number = marker.match(/(?::|\[)(\d+)\]$/)?.[1] ?? "";
          return id ? <Button className="dd-citation-badge" size="xs" variant="subtle" colorPalette="blue" title={marker} aria-label={`查看引用 ${number}`} onClick={() => onEvidence(id)}>[{number || children}]</Button> : <>{children}</>;
        }
        return <a href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
      },
    }}>{linked}</ReactMarkdown>
  </Box>;
}
