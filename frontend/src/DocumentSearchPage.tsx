import { Box, Button, Flex, Heading, Input, Spinner, Text } from "@chakra-ui/react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Document as PdfDocument, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";
import { getDocumentBlob } from "./api/agent";
import { getDocument } from "./api/documents";
import { readTextRange, searchDocuments, searchDocumentsScoped, type ScopedSearchOptions, type SearchHit, type SearchResponse } from "./api/document-search";
import { listCategories, listTags, type NamedResource } from "./api/document-management";
import { StructuredDocumentPreview } from "./StructuredDocumentPreview";
import type { DocumentResponse } from "./api/types";

pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();

function locationLabel(hit: SearchHit): string {
  if (hit.locator?.status !== "available") return `正文字符 ${hit.start_char}–${hit.end_char} · 精确结构位置不可用`;
  const locations = hit.locator.locations ?? [];
  return locations.map((item) => {
    if (item.page_number) return `PDF 物理页 ${item.page_number}`;
    if (item.sheet_name) return `${item.sheet_name} ${item.cell ?? ""}`;
    if (item.slide_number) return `幻灯片 ${item.slide_number}`;
    if (item.row) return `行 ${item.row} · 列 ${item.column_label ?? item.column ?? ""}`;
    return String(item.kind ?? "正文位置");
  }).join("、") || `正文字符 ${hit.start_char}–${hit.end_char}`;
}

export function DocumentSearchPage({ token, knowledgeBaseId, knowledgeBaseName }: {
  token: string; knowledgeBaseId: number | null; knowledgeBaseName: string | null;
}) {
  const [draft, setDraft] = useState("");
  const [mode, setMode] = useState<"keyword" | "semantic">("keyword");
  const [scope, setScope] = useState<"current" | "all">("current");
  const [categoryId, setCategoryId] = useState<number | null>(null);
  const [tagId, setTagId] = useState<number | null>(null);
  const [categories, setCategories] = useState<NamedResource[]>([]);
  const [tags, setTags] = useState<NamedResource[]>([]);
  const [categoryError, setCategoryError] = useState(false);
  const [tagError, setTagError] = useState(false);
  const [categoryRetry, setCategoryRetry] = useState(0);
  const [tagRetry, setTagRetry] = useState(0);
  const [activeOptions, setActiveOptions] = useState<ScopedSearchOptions | null>(null);
  const [query, setQuery] = useState("");
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<SearchHit | null>(null);
  const [document, setDocument] = useState<DocumentResponse | null>(null);
  const [previewText, setPreviewText] = useState("");
  const [nextStartChar, setNextStartChar] = useState<number | null>(null);
  const [readingMore, setReadingMore] = useState(false);
  const [validating, setValidating] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [pdfUrl, setPdfUrl] = useState<string | null>(null);
  const [pdfPage, setPdfPage] = useState(1);
  const [pdfPages, setPdfPages] = useState(0);
  const requestId = useRef(0);
  const previewId = useRef(0);
  const readingRef = useRef<number | null>(null);
  const resultRef = useRef<HTMLButtonElement>(null);

  useEffect(() => () => { if (pdfUrl) URL.revokeObjectURL(pdfUrl); }, [pdfUrl]);
  useEffect(() => () => { requestId.current += 1; previewId.current += 1; }, []);

  useEffect(() => {
    let active = true;
    queueMicrotask(() => {
      if (active) { setCategories([]); setTags([]); setCategoryId(null); setTagId(null); }
    });
    return () => { active = false; };
  }, [token]);
  useEffect(() => {
    let active = true;
    void listCategories(token).then((items) => {
      if (active) { setCategories(items); setCategoryError(false); }
    }).catch(() => { if (active) setCategoryError(true); });
    return () => { active = false; };
  }, [token, categoryRetry]);
  useEffect(() => {
    let active = true;
    void listTags(token).then((items) => {
      if (active) { setTags(items); setTagError(false); }
    }).catch(() => { if (active) setTagError(true); });
    return () => { active = false; };
  }, [token, tagRetry]);

  function resetSearch() {
    requestId.current += 1; previewId.current += 1;
    setResponse(null); setQuery(""); setActiveOptions(null); setSelected(null); setDocument(null);
    setPreviewText(""); setNextStartChar(null); setReadingMore(false); setPdfUrl(null);
    setPreviewError(null); setError(null); setLoading(false);
  }

  useEffect(() => {
    if (!selected || !document) return;
    const currentHit = selected;
    const currentId = previewId.current;
    const verify = async () => {
      if (window.document.visibilityState === "hidden") return;
      setValidating(true);
      try {
        const current = await getDocument(token, currentHit.document_id);
        if (currentId !== previewId.current) return;
        if (current.knowledge_base_id !== (currentHit.knowledge_base_id ?? knowledgeBaseId) || current.status !== "ready" ||
            current.content_version !== currentHit.content_version) {
          throw new Error("文件已删除、版本已变化或权限已失效，请重新检索");
        }
      } catch (failure) {
        if (currentId !== previewId.current) return;
        previewId.current += 1;
        setDocument(null); setPreviewText(""); setNextStartChar(null); setPdfUrl(null);
        setReadingMore(false);
        setPreviewError(failure instanceof Error && failure.message.includes("版本已变化")
          ? failure.message : "原文不可访问或无法重新核验，请重新检索");
        setValidating(false);
      } finally { if (currentId === previewId.current) setValidating(false); }
    };
    window.addEventListener("focus", verify);
    window.document.addEventListener("visibilitychange", verify);
    return () => { window.removeEventListener("focus", verify); window.document.removeEventListener("visibilitychange", verify); };
  }, [selected, document, token, knowledgeBaseId]);

  async function runSearch(nextQuery: string, nextMode: "keyword" | "semantic", cursor: string | null) {
    const options: ScopedSearchOptions = cursor && activeOptions ? activeOptions : {
      scope, knowledge_base_id: scope === "current" ? knowledgeBaseId : null,
      category_id: categoryId, tag_ids: tagId === null ? [] : [tagId],
    };
    if ((options.scope === "current" && !options.knowledge_base_id) || !nextQuery.trim()) return;
    const id = ++requestId.current;
    setLoading(true); setError(null);
    if (!cursor) {
      previewId.current += 1;
      setResponse(null); setSelected(null); setDocument(null); setPdfUrl(null);
      setPreviewText(""); setNextStartChar(null); setReadingMore(false);
      setPreviewError(null); setQuery(nextQuery.trim());
      setActiveOptions(options);
    }
    try {
      const result = options.scope === "current" && options.category_id === null && options.tag_ids.length === 0
        ? await searchDocuments(token, options.knowledge_base_id!, nextQuery.trim(), nextMode, cursor)
        : await searchDocumentsScoped(token, nextQuery.trim(), nextMode, cursor, options);
      if (id !== requestId.current) return;
      setResponse((old) => cursor && old ? { ...result, results: [...old.results, ...result.results] } : result);
    } catch (failure) {
      if (id === requestId.current) setError(failure instanceof Error ? failure.message : "检索失败");
    } finally { if (id === requestId.current) setLoading(false); }
  }

  function submit(event: FormEvent) { event.preventDefault(); void runSearch(draft, mode, null); }

  async function open(hit: SearchHit) {
    const hitKb = hit.knowledge_base_id ?? knowledgeBaseId;
    if (!hitKb) return;
    const id = ++previewId.current;
    setSelected(hit); setDocument(null); setPreviewText(""); setNextStartChar(null); setReadingMore(false);
    setPreviewError(null); setPdfUrl(null); setValidating(false);
    try {
      const current = await getDocument(token, hit.document_id);
      if (id !== previewId.current) return;
      if (current.knowledge_base_id !== hitKb || current.status !== "ready" || current.content_version !== hit.content_version)
        throw new Error("文件版本或权限已变化，请重新检索");
      setDocument(current);
      const page = hit.locator?.locations?.find((item) => typeof item.page_number === "number")?.page_number;
      setPdfPage(typeof page === "number" && page > 0 ? page : 1);
      if (current.content_type === "application/pdf") {
        const blob = await getDocumentBlob(token, hit.document_id, undefined,
          { knowledgeBaseId: hitKb, contentVersion: hit.content_version });
        if (id === previewId.current) setPdfUrl(URL.createObjectURL(blob));
      } else if (!/\.(csv|xlsx|pptx)$/i.test(current.original_filename)) {
        const range = await readTextRange(token, hitKb, hit, Math.max(0, hit.start_char - 400));
        if (id === previewId.current) { setPreviewText(range.text); setNextStartChar(range.next_start_char); }
      }
    } catch (failure) {
      if (id === previewId.current) setPreviewError(failure instanceof Error ? failure.message : "原文不可访问");
    }
  }

  async function continueReading() {
    const id = previewId.current;
    if (readingRef.current === id || !selected || nextStartChar === null) return;
    const hitKb = selected.knowledge_base_id ?? knowledgeBaseId;
    if (!hitKb) return;
    readingRef.current = id; setReadingMore(true); setPreviewError(null);
    const start = nextStartChar;
    try {
      const range = await readTextRange(token, hitKb, selected, start);
      if (id !== previewId.current) return;
      if (range.start_char !== start || (range.has_more &&
          (range.next_start_char === null || range.next_start_char <= start))) {
        throw new Error("续读位置无效，请重新打开原文");
      }
      setPreviewText((old) => old + range.text);
      setNextStartChar(range.next_start_char);
    } catch (failure) {
      if (id !== previewId.current) return;
      const status = (failure as { status?: number })?.status;
      if (status === 403 || status === 404 || status === 409) {
        previewId.current += 1; setDocument(null); setPreviewText(""); setReadingMore(false);
        setNextStartChar(null); setPdfUrl(null);
      }
      setPreviewError(failure instanceof Error ? failure.message : "续读失败，请重试");
    } finally {
      if (readingRef.current === id) readingRef.current = null;
      if (id === previewId.current) setReadingMore(false);
    }
  }

  return <Box h="full" overflowY="auto" px={{ base: "4", md: "8" }} py="7">
    <Box maxW="72rem" mx="auto">
      <Text className="dd-page-eyebrow">DEEPDOC / 工作台</Text>
      <Heading as="h1" fontSize="2xl" mt="2">文件检索</Heading>
      <Text color="muted" mt="2">当前知识库：{knowledgeBaseName ?? "未选择"}。可检索当前库或全部本人知识库；结果是原文命中，不是 Agent 已核验引用。</Text>
      <form onSubmit={submit}><Flex mt="6" gap="2" wrap="wrap">
        <Input aria-label="检索正文" value={draft} onChange={(event) => setDraft(event.target.value)} maxLength={200} placeholder="输入正文关键词或语义问题" flex="1" minW="12rem" />
        <select className="dd-workspace-select" aria-label="检索范围" value={scope} onChange={(event) => { setScope(event.target.value as "current" | "all"); resetSearch(); }}><option value="current">当前知识库</option><option value="all">全部知识库</option></select>
        <select className="dd-workspace-select" aria-label="检索模式" value={mode} onChange={(event) => { setMode(event.target.value as "keyword" | "semantic"); resetSearch(); }}><option value="keyword">关键词</option><option value="semantic">语义</option></select>
        <select className="dd-workspace-select" aria-label="分类筛选" value={categoryId ?? ""} onChange={(event) => { setCategoryId(event.target.value ? Number(event.target.value) : null); resetSearch(); }}><option value="">全部分类</option>{categories.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}</select>
        <select className="dd-workspace-select" aria-label="标签筛选" value={tagId ?? ""} onChange={(event) => { setTagId(event.target.value ? Number(event.target.value) : null); resetSearch(); }}><option value="">全部标签</option>{tags.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}</select>
        <Button type="submit" disabled={(scope === "current" && !knowledgeBaseId) || !draft.trim() || loading} colorPalette="blue">检索</Button>
      </Flex></form>
      {(categoryError || tagError) && <Flex mt="2" gap="3" wrap="wrap" align="center">
        {categoryError && <Flex gap="1" align="center"><Text role="alert" fontSize="xs" color="error">分类选项加载失败，仍可无筛选检索。</Text><Button size="xs" variant="ghost" onClick={() => setCategoryRetry((value) => value + 1)}>重试分类</Button></Flex>}
        {tagError && <Flex gap="1" align="center"><Text role="alert" fontSize="xs" color="error">标签选项加载失败，仍可无筛选检索。</Text><Button size="xs" variant="ghost" onClick={() => setTagRetry((value) => value + 1)}>重试标签</Button></Flex>}
      </Flex>}
      {loading && <Flex role="status" mt="5" gap="2"><Spinner size="sm" />正在检索</Flex>}
      {error && <Text role="alert" color="error" mt="4">{error}</Text>}
      {response && <Box mt="6">{response.results.length === 0 ? <Text color="muted">{scope === "current" ? "当前知识库" : "全部本人知识库"}没有匹配的已就绪正文。</Text> :
        <Flex direction="column" gap="3">{response.results.map((hit, index) => <Box key={`${hit.document_id}-${hit.start_char}-${index}`} p="4" bg="surface" borderWidth="1px" borderColor="border" borderRadius="lg">
          <Text fontWeight="700" overflowWrap="anywhere">{hit.title} · 文件 #{hit.document_id}</Text>
          <Text color="muted" fontSize="xs">所属知识库：{hit.knowledge_base_name ?? knowledgeBaseName ?? "当前知识库"}</Text>
          <Text color="muted" fontSize="xs" mt="1">{locationLabel(hit)}{hit.score !== null ? ` · cosine distance ${hit.score.toFixed(4)}（越小越近）` : ""}</Text>
          <Text mt="3" whiteSpace="pre-wrap" overflowWrap="anywhere">{hit.snippet}</Text>
          <Button ref={index === 0 ? resultRef : undefined} mt="3" size="sm" variant="outline" onClick={() => void open(hit)}>查看原文</Button>
        </Box>)}</Flex>}
        {response.has_more && <Button mt="5" variant="outline" disabled={loading} onClick={() => void runSearch(query, mode, response.next_cursor)}>加载更多</Button>}
        {response.window_exhausted && <Text role="status" mt="4" color="muted">已到本次检索的结果窗口上限，可能仍有其他命中。请缩小检索词或范围。</Text>}
      </Box>}
      {selected && <Box role="region" aria-label="检索原文预览" mt="7" p="4" borderWidth="1px" borderRadius="lg" bg="surface">
        <Flex justify="space-between" gap="2"><Text fontWeight="700">{selected.title} · {locationLabel(selected)}</Text><Button size="sm" variant="ghost" onClick={() => { previewId.current += 1; setSelected(null); setDocument(null); setPreviewText(""); setNextStartChar(null); setReadingMore(false); setPdfUrl(null); resultRef.current?.focus(); }}>关闭预览</Button></Flex>
        <Text fontSize="xs" color="muted" mt="1">{previewError ? "来源状态需重新检索" : `已发布版本 ${selected.content_version}`}；此预览不是 Agent Evidence。</Text>
        {previewError && <Text role="alert" color="error">{previewError}</Text>}
        {!document && !previewError && <Spinner size="sm" />}
        {validating && <Text role="status" fontSize="xs">正在重新核验文件版本…</Text>}
        {!validating && document && /\.(csv|xlsx|pptx)$/i.test(document.original_filename) && <Box mt="4"><StructuredDocumentPreview key={`${document.id}-${document.content_version}-${selected.start_char}`} document={document} token={token} initialOffset={selected.locator?.source_unit_order ?? 0} /></Box>}
        {!validating && previewText && <><Text mt="4" whiteSpace="pre-wrap" overflowWrap="anywhere">{previewText}</Text>{nextStartChar !== null && <Button mt="3" size="sm" variant="outline" disabled={readingMore} onClick={() => void continueReading()}>继续阅读</Button>}</>}
        {!validating && pdfUrl && <Box mt="4"><Flex gap="2" align="center" mb="2"><Button size="sm" onClick={() => setPdfPage(Math.max(1, pdfPage - 1))}>上一页</Button><Text>{pdfPage}{pdfPages ? ` / ${pdfPages}` : ""}</Text><Button size="sm" onClick={() => setPdfPage(Math.min(pdfPages || pdfPage + 1, pdfPage + 1))}>下一页</Button></Flex>
          <PdfDocument file={pdfUrl} onLoadSuccess={({ numPages }) => setPdfPages(numPages)}><Page pageNumber={pdfPage} width={Math.min(700, window.innerWidth - 80)} /></PdfDocument></Box>}
      </Box>}
    </Box>
  </Box>;
}
