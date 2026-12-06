import { Box, Button, Flex, IconButton, Spinner, Text } from "@chakra-ui/react";
import { ChevronLeft, ChevronRight, Minus, Plus, X } from "lucide-react";
import { Suspense, useEffect, useRef, useState } from "react";
import { Document as PdfDocument, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

import { getDocumentBlob, getEvidence } from "./api/agent";
import { getDocument, getDocumentText } from "./api/documents";
import type { EvidenceDetail } from "./api/types";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();

export function EvidencePreviewPanel({ evidenceId, token, onClose }: {
  evidenceId: string;
  token: string;
  onClose: () => void;
}) {
  const [evidence, setEvidence] = useState<EvidenceDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  const [text, setText] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [pageCount, setPageCount] = useState(0);
  const [scale, setScale] = useState(1);
  const [viewerWidth, setViewerWidth] = useState(360);
  const pdfViewport = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const viewport = pdfViewport.current;
    if (!objectUrl || !viewport) return;
    const measure = () => setViewerWidth(Math.max(240, Math.floor(viewport.clientWidth)));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(viewport);
    return () => observer.disconnect();
  }, [objectUrl]);

  useEffect(() => {
    const controller = new AbortController();
    let url: string | null = null;
    let documentId: number | null = null;
    let active = true;
    const invalidate = (status: "source_deleted" | "unverifiable") => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
      url = null;
      setObjectUrl(null);
      setText(null);
      setEvidence((current) => current ? { ...current, status, quote: null, start_page: null, end_page: null } : null);
    };
    void (async () => {
      try {
        const entry = await getEvidence(token, evidenceId);
        if (!active) return;
        setEvidence(entry);
        if (entry.status !== "available" || entry.document_id === null) return;
        documentId = entry.document_id;
        setPage(entry.start_page && entry.start_page > 0 ? entry.start_page : 1);
        const document = await getDocument(token, entry.document_id);
        if (!active) return;
        if (entry.content_version !== undefined && document.content_version !== entry.content_version) {
          invalidate("unverifiable");
          return;
        }
        if (document.content_type === "application/pdf") {
          const blob = await getDocumentBlob(token, entry.document_id, controller.signal);
          if (!active) return;
          const latest = await getEvidence(token, evidenceId);
          if (!active) return;
          if (latest.status !== "available" || latest.content_version !== entry.content_version) {
            invalidate("unverifiable"); return;
          }
          url = URL.createObjectURL(blob);
          setObjectUrl(url);
        } else {
          const body = await getDocumentText(token, entry.document_id);
          if (!active) return;
          if (entry.content_version !== undefined && body.content_version !== entry.content_version) {
            invalidate("unverifiable"); return;
          }
          const latest = await getEvidence(token, evidenceId);
          if (!active) return;
          if (latest.status !== "available" || latest.content_version !== entry.content_version) {
            invalidate("unverifiable"); return;
          }
          setText(body.extracted_text ?? "暂无可预览的解析正文。");
        }
      } catch {
        if (active) setError("来源或原文件不可访问，请重新打开引用核验。");
      } finally {
        if (active) setLoading(false);
      }
    })();
    const onDeleted = (event: Event) => {
      const deletedId = (event as CustomEvent<number>).detail;
      if (deletedId !== null && deletedId === documentId) {
        invalidate("source_deleted");
      }
    };
    const onFocus = () => {
      if (documentId === null || controller.signal.aborted) return;
      void getEvidence(token, evidenceId).then((latest) => {
        if (active && latest.status !== "available") invalidate(latest.status);
      }).catch(() => { if (active) invalidate("unverifiable"); });
    };
    window.addEventListener("deepdoc:document-deleted", onDeleted);
    window.addEventListener("focus", onFocus);
    return () => {
      active = false;
      controller.abort();
      window.removeEventListener("deepdoc:document-deleted", onDeleted);
      window.removeEventListener("focus", onFocus);
      if (url) URL.revokeObjectURL(url);
    };
  }, [evidenceId, token]);

  return <Flex as="aside" aria-label="Evidence preview" direction="column" flexShrink="0"
    w={{ base: "min(100vw, 34rem)", lg: "min(38vw, 34rem)" }} minH="0" h="full"
    position={{ base: "fixed", lg: "relative" }} right="0" top={{ base: "0", lg: "auto" }}
    zIndex={{ base: "20", lg: "auto" }} bg="surface" borderLeftWidth="1px" borderColor="border">
    <Flex px="4" py="3" align="center" justify="space-between" borderBottomWidth="1px">
      <Text fontWeight="700">证据预览</Text>
      <IconButton aria-label="关闭证据预览" variant="ghost" size="sm" onClick={onClose}><X size={18} /></IconButton>
    </Flex>
    <Box flex="1" minH="0" overflowY="auto" px="4" py="3">
      {loading && <Flex gap="2" align="center" role="status"><Spinner size="sm" /> 正在核验来源</Flex>}
      {error && <Text role="alert" color="error">{error}</Text>}
      {evidence && <>
        <Text fontWeight="700" overflowWrap="anywhere">{evidence.title ?? "未知文档"}</Text>
        <Text mt="1" fontSize="sm" color={evidence.status === "available" ? "muted" : "error"}>
          {evidence.status === "available" ? "来源已核验" : evidence.status === "source_deleted" ? "来源已删除" : "来源不可核验或不可访问"}
          {evidence.status === "available" && evidence.start_page ? ` · 物理页 ${evidence.start_page}` : ""}
        </Text>
        {evidence.status === "available" && evidence.moved && <Text mt="1" fontSize="xs" color="muted">此文档已移至「{evidence.current_knowledge_base_name ?? "其他知识库"}」；当前展示的是原回答的历史引用。</Text>}
        {evidence.status === "available" && evidence.quote && <Box mt="3" p="3" maxH="10rem" overflowY="auto" borderLeftWidth="3px" borderColor="primary" bg="background">
          <Text fontSize="sm" whiteSpace="pre-wrap" overflowWrap="anywhere">{evidence.quote}</Text>
        </Box>}
        {evidence.status === "available" && objectUrl && <Box mt="4">
          <Flex align="center" gap="2" mb="3" wrap="wrap">
            <IconButton aria-label="Previous PDF page" size="sm" variant="outline" disabled={page <= 1} onClick={() => setPage(page - 1)}><ChevronLeft size={16} /></IconButton>
            <Text fontSize="sm" whiteSpace="nowrap">页 {page}{pageCount ? ` / ${pageCount}` : ""}</Text>
            <IconButton aria-label="Next PDF page" size="sm" variant="outline" disabled={pageCount > 0 && page >= pageCount} onClick={() => setPage(page + 1)}><ChevronRight size={16} /></IconButton>
            <IconButton aria-label="Zoom out" size="sm" variant="outline" disabled={scale <= 0.6} onClick={() => setScale(Math.max(0.6, scale - 0.2))}><Minus size={16} /></IconButton>
            <IconButton aria-label="Zoom in" size="sm" variant="outline" disabled={scale >= 2} onClick={() => setScale(Math.min(2, scale + 0.2))}><Plus size={16} /></IconButton>
            <Button aria-label="Fit PDF width" size="sm" variant="outline" onClick={() => setScale(1)}>适合宽度</Button>
            <Text fontSize="xs" color="muted">{Math.round(scale * 100)}%</Text>
          </Flex>
          <Box ref={pdfViewport} className="dd-pdf-viewport" overflowX="auto"><Suspense fallback={<Text>正在渲染 PDF 页面</Text>}><PdfDocument file={objectUrl} onLoadSuccess={({ numPages }) => { setPageCount(numPages); setPage((current) => Math.min(Math.max(current, 1), numPages)); }} loading="正在加载 PDF" error="PDF 预览失败">
            <Page pageNumber={pageCount ? Math.min(page, pageCount) : page} scale={scale} width={viewerWidth} />
          </PdfDocument></Suspense></Box>
        </Box>}
        {evidence.status === "available" && text && <Box mt="4"><Text fontWeight="600" mb="2">解析正文</Text><Text whiteSpace="pre-wrap" overflowWrap="anywhere" fontSize="sm">{text}</Text></Box>}
      </>}
    </Box>
    <Flex p="3" borderTopWidth="1px"><Button variant="outline" size="sm" onClick={onClose}>关闭</Button></Flex>
  </Flex>;
}
