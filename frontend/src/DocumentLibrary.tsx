import {
  Badge, Box, Button, Dialog, Flex, Heading, IconButton, Input, Menu, Spinner, Text,
} from "@chakra-ui/react";
import { Eye, FileText, FileUp, MoreHorizontal, Trash2, X } from "lucide-react";
import { useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent } from "react";

import { ApiError, isUnauthorized } from "./api/client";
import { deleteDocument, getDocumentBatch, getDocumentBatchByKey, getDocumentText, listDocuments, reindexDocument, retryDocument, uploadDocument, uploadDocumentBatch } from "./api/documents";
import type { DocumentBatchResponse, DocumentResponse, DocumentTextResponse, KnowledgeBaseResponse } from "./api/types";
import { useAuth } from "./use-auth";
import { StructuredDocumentPreview } from "./StructuredDocumentPreview";
import { DocumentManagementPanel } from "./DocumentManagementPanel";

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

function fileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024 * 1024) return `${Math.ceil(bytes / 1024)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

const STATUS_LABELS: Record<string, string> = { ready: "已就绪", failed: "处理失败", uploaded: "等待处理", pending: "等待处理", processing: "处理中", indexing: "索引中" };
const PHASE_LABELS: Record<string, string> = { queued: "排队中", parsing: "解析中", chunking: "切块中", embedding: "向量化中", finalizing: "发布中", completed: "处理完成", failed: "处理失败" };
const STRUCTURED_EXTENSIONS = [".csv", ".xlsx", ".pptx"];
const isStructured = (name: string) => STRUCTURED_EXTENSIONS.some((extension) => name.toLowerCase().endsWith(extension));
const batchKey = (userId: number, knowledgeBaseId: number) => `deepdoc:last-document-batch:${userId}:${knowledgeBaseId}`;
const pendingKey = (userId: number, knowledgeBaseId: number) => `deepdoc:pending-document-batches:${userId}:${knowledgeBaseId}`;

interface PendingBatch {
  key: string;
  files: { name: string; size: number; type: string }[];
  batchId?: string;
}

function readPending(userId: number, knowledgeBaseId: number): PendingBatch[] {
  try {
    const rows: unknown = JSON.parse(window.localStorage.getItem(pendingKey(userId, knowledgeBaseId)) ?? "[]");
    return Array.isArray(rows) ? rows.filter((row): row is PendingBatch =>
      typeof row?.key === "string" && Array.isArray(row.files) && row.files.every((file: PendingBatch["files"][number]) =>
        typeof file.name === "string" && typeof file.size === "number" && typeof file.type === "string")) : [];
  } catch { return []; }
}

function savePending(userId: number, knowledgeBaseId: number, rows: PendingBatch[]) {
  if (rows.length) window.localStorage.setItem(pendingKey(userId, knowledgeBaseId), JSON.stringify(rows));
  else window.localStorage.removeItem(pendingKey(userId, knowledgeBaseId));
}

function needsResume(batch: DocumentBatchResponse): boolean {
  return batch.items.some((item) => item.status === "pending" || item.error_code === "acceptance_interrupted");
}

function sameFiles(files: File[], expected: PendingBatch["files"]): boolean {
  return files.length === expected.length && files.every((file, index) =>
    file.name === expected[index].name && file.size === expected[index].size && file.type === expected[index].type);
}

function DocumentStatus({ document }: { document: DocumentResponse }) {
  const job = document.processing;
  return <Flex direction="column" align="start" gap="1">
    <Badge colorPalette={document.status === "ready" ? "green" : document.status === "failed" ? "red" : "orange"} variant="subtle">{STATUS_LABELS[document.status] ?? document.status}</Badge>
    {job && job.status !== "succeeded" && <Text fontSize="xs" color={job.status === "failed" ? "error" : "muted"}>
      {job.status === "retry_wait" ? "等待自动重试" : PHASE_LABELS[job.phase] ?? job.status}
      {job.error_code ? ` · ${job.error_code}` : ""}
      {document.status === "ready" ? " · 旧版本仍可用" : ""}
    </Text>}
  </Flex>;
}

function DocumentTextDialog({ document, content, error, isLoading, token, onClose }: {
  document: DocumentResponse | null;
  content: DocumentTextResponse | null;
  error: string | null;
  isLoading: boolean;
  token: string | null;
  onClose: () => void;
}) {
  return <Dialog.Root open={document !== null} onOpenChange={(details) => !details.open && onClose()} placement="center">
    <Dialog.Backdrop />
    <Dialog.Positioner px={{ base: "0.5rem", md: "2rem" }} py={{ base: "0.5rem", md: "2rem" }}>
      <Dialog.Content className="dd-document-preview" w="full" maxW="58rem" h={{ base: "calc(100dvh - 1rem)", md: "min(84dvh, 48rem)" }} bg="surface" borderColor="border" borderRadius={{ base: "lg", md: "panel" }} display="flex" flexDirection="column" overflow="hidden">
        <Dialog.Header className="dd-document-preview-header" borderBottomWidth="1px" borderColor="border" px={{ base: "4", md: "7" }} py="4">
          <Flex align="start" justify="space-between" gap="3" w="full" minW="0">
            <Box minW="0"><Text className="dd-page-eyebrow">文件正文预览</Text><Dialog.Title fontSize={{ base: "md", md: "lg" }} fontWeight="750" overflowWrap="anywhere" mt="1">{document?.display_name || document?.original_filename || "未选择文件"}</Dialog.Title>
              <Text color="muted" fontSize="xs" mt="1">已解析文本 · 版本 {content?.content_version ?? document?.content_version ?? "—"} · 保留原文顺序</Text></Box>
            <IconButton aria-label="关闭正文预览" title="关闭" size="sm" variant="ghost" onClick={onClose}><X size={18} /></IconButton>
          </Flex>
        </Dialog.Header>
        <Dialog.Body className="dd-document-preview-body" minH="0" flex="1" overflowY="auto" px={{ base: "4", md: "7" }} py={{ base: "5", md: "6" }}>
          {document && token && isStructured(document.original_filename) ? <StructuredDocumentPreview key={document.id} document={document} token={token} />
          : isLoading ? <Flex gap="2" align="center" role="status"><Spinner size="sm" /> 正在加载解析正文</Flex>
            : error ? <Text color="error" role="alert">{error}</Text>
              : content?.extracted_text ? <Box className="dd-extracted-text" whiteSpace="pre-wrap" overflowWrap="anywhere">{content.extracted_text}</Box>
                : <Box><Text fontWeight="600">暂无可预览的解析正文。</Text><Text color="muted" fontSize="sm">{content?.extraction_error ?? "此文件当前没有可显示的正文。"}</Text></Box>}
        </Dialog.Body>
        <Dialog.Footer borderTopWidth="1px" borderColor="border" px={{ base: "4", md: "7" }} py="3"><Button colorPalette="blue" variant="outline" onClick={onClose}>关闭预览</Button></Dialog.Footer>
      </Dialog.Content>
    </Dialog.Positioner>
  </Dialog.Root>;
}

function DeleteDocumentDialog({ document, isDeleting, error, onClose, onConfirm }: {
  document: DocumentResponse | null;
  isDeleting: boolean;
  error: string | null;
  onClose: () => void;
  onConfirm: () => void;
}) {
  return <Dialog.Root open={document !== null} onOpenChange={(details) => !details.open && !isDeleting && onClose()} placement="center">
    <Dialog.Backdrop />
    <Dialog.Positioner px="1rem">
      <Dialog.Content maxW="28rem" bg="surface" borderColor="border">
        <Dialog.Header><Dialog.Title>删除文件？</Dialog.Title></Dialog.Header>
        <Dialog.Body>
          <Text>确定删除 <Text as="span" fontWeight="700" overflowWrap="anywhere">{document?.original_filename}</Text>？</Text>
          <Text mt="2" color="muted" fontSize="sm">原文件和处理后的正文将被删除。历史回答可保留，但对应来源将无法核验。</Text>
          {error && <Text mt="3" color="error" role="alert">{error}</Text>}
        </Dialog.Body>
        <Dialog.Footer><Button variant="outline" disabled={isDeleting} onClick={onClose}>取消</Button><Button colorPalette="red" loading={isDeleting} onClick={onConfirm}><Trash2 size={16} /> 删除文件</Button></Dialog.Footer>
      </Dialog.Content>
    </Dialog.Positioner>
  </Dialog.Root>;
}

export function DocumentLibrary({ knowledgeBaseId, knowledgeBaseName, knowledgeBases = [], onCompare }: { knowledgeBaseId: number | null; knowledgeBaseName?: string | null; knowledgeBases?: KnowledgeBaseResponse[]; onCompare?: (documents: { id: number; name: string }[]) => void }) {
  const { token, user, logout } = useAuth();
  const handleUnauthorized = useEffectEvent(logout);
  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [metadataFilters, setMetadataFilters] = useState({ name: "", status: "all", categoryId: null as number | null, tagId: null as number | null });
  const currentScope = useRef({ knowledgeBaseId, token });
  const [isLoading, setIsLoading] = useState(knowledgeBaseId !== null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [selectedScope, setSelectedScope] = useState<number | null>(null);
  const uploadKey = useRef<string>(crypto.randomUUID());
  const [batch, setBatch] = useState<DocumentBatchResponse | null>(null);
  const [batchToken, setBatchToken] = useState<string | null>(null);
  const [pendingBatches, setPendingBatches] = useState<PendingBatch[]>([]);
  const [pendingScope, setPendingScope] = useState<number | null>(null);
  const [resumeKey, setResumeKey] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);
  const [viewedDocument, setViewedDocument] = useState<DocumentResponse | null>(null);
  const [documentText, setDocumentText] = useState<DocumentTextResponse | null>(null);
  const [documentTextError, setDocumentTextError] = useState<string | null>(null);
  const [isLoadingDocumentText, setIsLoadingDocumentText] = useState(false);
  const [documentPendingDeletion, setDocumentPendingDeletion] = useState<DocumentResponse | null>(null);
  const [isDeletingDocument, setIsDeletingDocument] = useState(false);
  const [busyDocumentId, setBusyDocumentId] = useState<number | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const viewRequest = useRef(0);

  useLayoutEffect(() => {
    currentScope.current = { knowledgeBaseId, token };
    viewRequest.current += 1;
    queueMicrotask(() => {
      if (currentScope.current.knowledgeBaseId === knowledgeBaseId && currentScope.current.token === token) {
        setViewedDocument(null); setDocumentText(null); setDocumentTextError(null);
        setSelectedIds([]);
        setMetadataFilters({ name: "", status: "all", categoryId: null, tagId: null });
      }
    });
  }, [knowledgeBaseId, token]);

  useEffect(() => {
    if (!viewedDocument || isLoading) return;
    const current = documents.find((row) => row.id === viewedDocument.id && row.knowledge_base_id === knowledgeBaseId);
    if (!current || current.content_version !== viewedDocument.content_version || current.status !== "ready") {
      viewRequest.current += 1;
      queueMicrotask(() => { setViewedDocument(null); setDocumentText(null); setDocumentTextError(null); });
    }
  }, [documents, isLoading, knowledgeBaseId, viewedDocument]);

  useEffect(() => {
    const controller = new AbortController();
    if (!token || knowledgeBaseId === null) {
      return () => controller.abort();
    }
    void listDocuments(token, knowledgeBaseId, controller.signal)
      .then((rows) => { if (!controller.signal.aborted) setDocuments(rows); })
      .catch((requestError: unknown) => {
        if (controller.signal.aborted) return;
        if (isUnauthorized(requestError)) handleUnauthorized();
        else setError(errorMessage(requestError, "Unable to load documents."));
      })
      .finally(() => { if (!controller.signal.aborted) setIsLoading(false); });
    return () => controller.abort();
  }, [knowledgeBaseId, token]);

  useEffect(() => {
    if (!token || !user || knowledgeBaseId === null) return;
    const controller = new AbortController();
    const pending = readPending(user.id, knowledgeBaseId);
    queueMicrotask(() => {
      if (!controller.signal.aborted) { setPendingBatches(pending); setPendingScope(knowledgeBaseId); setResumeKey(null); }
    });
    for (const record of pending) {
      void getDocumentBatchByKey(token, record.key, knowledgeBaseId, controller.signal).then((result) => {
        if (controller.signal.aborted || currentScope.current.knowledgeBaseId !== knowledgeBaseId || currentScope.current.token !== token) return;
        window.localStorage.setItem(batchKey(user.id, knowledgeBaseId), result.batch_id);
        setBatch(result);
        setBatchToken(token);
        const remaining = readPending(user.id, knowledgeBaseId).filter((item) => item.key !== record.key);
        if (needsResume(result)) remaining.push({ ...record, batchId: result.batch_id });
        savePending(user.id, knowledgeBaseId, remaining);
        setPendingBatches(remaining);
      }).catch((failure: unknown) => {
        if (isUnauthorized(failure)) handleUnauthorized();
      });
    }
    const batchId = window.localStorage.getItem(batchKey(user.id, knowledgeBaseId));
    if (!batchId) return () => controller.abort();
    void getDocumentBatch(token, batchId, knowledgeBaseId, controller.signal).then((result) => {
      if (!controller.signal.aborted && currentScope.current.knowledgeBaseId === knowledgeBaseId && currentScope.current.token === token) { setBatch(result); setBatchToken(token); }
    }).catch(() => undefined);
    return () => controller.abort();
  }, [knowledgeBaseId, token, user]);

  const hasActiveProcessing = documents.some((row) => row.knowledge_base_id === knowledgeBaseId &&
    row.processing && ["queued", "running", "retry_wait"].includes(row.processing.status)) ||
    Boolean(batchToken === token && batch?.knowledge_base_id === knowledgeBaseId && batch.items.some((item) => ["pending", "accepted", "queued", "running", "retry_wait"].includes(item.status)));
  useEffect(() => {
    if (!hasActiveProcessing || !token || !user || knowledgeBaseId === null) return;
    let stopped = false;
    const timer = window.setInterval(() => {
      void listDocuments(token, knowledgeBaseId).then((rows) => {
        if (!stopped && currentScope.current.knowledgeBaseId === knowledgeBaseId && currentScope.current.token === token) setDocuments(rows);
      }).catch((requestError: unknown) => {
        if (!stopped && isUnauthorized(requestError)) handleUnauthorized();
      });
      const batchId = window.localStorage.getItem(batchKey(user.id, knowledgeBaseId));
      if (batchId) void getDocumentBatch(token, batchId, knowledgeBaseId).then((result) => {
        if (!stopped && currentScope.current.knowledgeBaseId === knowledgeBaseId && currentScope.current.token === token) {
          setBatch(result); setBatchToken(token);
          if (!needsResume(result)) {
            const remaining = readPending(user.id, knowledgeBaseId).filter((row) => row.batchId !== result.batch_id);
            savePending(user.id, knowledgeBaseId, remaining);
            setPendingBatches(remaining);
          }
        }
      }).catch(() => undefined);
    }, 3000);
    return () => { stopped = true; window.clearInterval(timer); };
  }, [hasActiveProcessing, knowledgeBaseId, token, user]);

  function chooseFiles(files: File[]) {
    if (!resumeKey) uploadKey.current = crypto.randomUUID();
    setSelectedScope(knowledgeBaseId);
    setSelectedFiles((previous) => selectedScope === knowledgeBaseId ? [...previous, ...files] : files);
    setError(null);
    setSuccess(null);
  }

  function selectFile(event: ChangeEvent<HTMLInputElement>) {
    if (!resumeKey) uploadKey.current = crypto.randomUUID();
    setSelectedScope(knowledgeBaseId);
    setSelectedFiles(Array.from(event.target.files ?? []));
    setError(null);
    setSuccess(null);
    event.target.value = "";
  }

  function dropFile(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    if (!isUploading) chooseFiles(Array.from(event.dataTransfer.files));
  }

  async function submitUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!token || !user || selectedFiles.length === 0 || knowledgeBaseId === null || selectedScope !== knowledgeBaseId) return;
    const uploadKnowledgeBaseId = knowledgeBaseId;
    const recover = resumeKey ? readPending(user.id, uploadKnowledgeBaseId).find((row) => row.key === resumeKey) : null;
    if (resumeKey && (!recover || !sameFiles(selectedFiles, recover.files))) {
      setError("请重新选择与待恢复批次相同顺序、名称、大小和类型的文件。");
      return;
    }
    const submissionKey = resumeKey ?? uploadKey.current;
    setIsUploading(true);
    setError(null);
    setSuccess(null);
    try {
      if (selectedFiles.length === 1 && !resumeKey) {
        const document = await uploadDocument(token, selectedFiles[0], uploadKnowledgeBaseId, submissionKey);
        if (currentScope.current.knowledgeBaseId === uploadKnowledgeBaseId && currentScope.current.token === token) {
          setDocuments((rows) => [document, ...rows.filter((row) => row.id !== document.id)]);
          setSuccess(`${document.original_filename} 已接收，正在后台处理；完成后才可供检索。`);
        }
      } else {
        const pending = readPending(user.id, uploadKnowledgeBaseId);
        if (!pending.some((row) => row.key === submissionKey)) {
          pending.push({ key: submissionKey, files: selectedFiles.map((file) => ({ name: file.name, size: file.size, type: file.type })) });
          savePending(user.id, uploadKnowledgeBaseId, pending);
          setPendingBatches(pending);
          setPendingScope(uploadKnowledgeBaseId);
        }
        const result = await uploadDocumentBatch(token, selectedFiles, uploadKnowledgeBaseId, submissionKey);
        window.localStorage.setItem(batchKey(user.id, uploadKnowledgeBaseId), result.batch_id);
        const remaining = readPending(user.id, uploadKnowledgeBaseId).filter((row) => row.key !== submissionKey);
        if (needsResume(result)) remaining.push({ key: submissionKey, batchId: result.batch_id,
          files: selectedFiles.map((file) => ({ name: file.name, size: file.size, type: file.type })) });
        savePending(user.id, uploadKnowledgeBaseId, remaining);
        if (currentScope.current.knowledgeBaseId === uploadKnowledgeBaseId) setPendingBatches(remaining);
        if (currentScope.current.knowledgeBaseId === uploadKnowledgeBaseId && currentScope.current.token === token) {
          setBatch(result);
          setBatchToken(token);
          const refreshed = await listDocuments(token, uploadKnowledgeBaseId);
          if (currentScope.current.knowledgeBaseId === uploadKnowledgeBaseId && currentScope.current.token === token) {
            setDocuments(refreshed);
            setSuccess(`批次已接收：${result.items.length} 个文件；逐文件状态如下。`);
          }
        }
      }
      setSelectedFiles([]);
      setSelectedScope(null);
      setResumeKey(null);
      uploadKey.current = crypto.randomUUID();
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else if (currentScope.current.knowledgeBaseId === uploadKnowledgeBaseId && currentScope.current.token === token) {
        setError(errorMessage(requestError, "无法上传文件。"));
      }
    } finally {
      setIsUploading(false);
    }
  }

  async function submitProcessing(document: DocumentResponse, operation: "retry" | "reindex") {
    if (!token) return;
    setBusyDocumentId(document.id);
    setError(null);
    try {
      const updated = operation === "retry" ? await retryDocument(token, document.id) : await reindexDocument(token, document.id);
      setDocuments((rows) => rows.map((row) => row.id === updated.id ? updated : row));
      setSuccess(operation === "retry" ? "已提交重试任务。" : "已提交重索引任务，旧版本在新版本发布前仍可使用。");
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setError(errorMessage(requestError, "无法提交处理任务。"));
    } finally {
      setBusyDocumentId(null);
    }
  }

  async function viewDocument(document: DocumentResponse) {
    if (!token) return;
    const request = ++viewRequest.current;
    const scope = knowledgeBaseId;
    setViewedDocument(document);
    setDocumentText(null);
    setDocumentTextError(null);
    if (isStructured(document.original_filename)) { setIsLoadingDocumentText(false); return; }
    setIsLoadingDocumentText(true);
    try {
      const content = await getDocumentText(token, document.id);
      if (viewRequest.current === request && currentScope.current.knowledgeBaseId === scope && currentScope.current.token === token) setDocumentText(content);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else if (viewRequest.current === request && currentScope.current.knowledgeBaseId === scope) setDocumentTextError(errorMessage(requestError, "Unable to load extracted text."));
    } finally {
      if (viewRequest.current === request) setIsLoadingDocumentText(false);
    }
  }

  async function confirmDeleteDocument() {
    if (!token || !documentPendingDeletion) return;
    const document = documentPendingDeletion;
    setIsDeletingDocument(true);
    setDeleteError(null);
    try {
      await deleteDocument(token, document.id);
      window.dispatchEvent(new CustomEvent("deepdoc:document-deleted", { detail: document.id }));
      setDocuments((rows) => rows.filter((row) => row.id !== document.id));
      if (viewedDocument?.id === document.id) {
        viewRequest.current += 1;
        setViewedDocument(null);
        setDocumentText(null);
      }
      setDocumentPendingDeletion(null);
      setSuccess(`${document.original_filename} 已删除。`);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setDeleteError(errorMessage(requestError, "Unable to delete document."));
    } finally {
      setIsDeletingDocument(false);
    }
  }

  const visibleDocuments = documents.filter((document) => document.knowledge_base_id === knowledgeBaseId &&
    (document.display_name || document.original_filename).toLocaleLowerCase().includes(metadataFilters.name.trim().toLocaleLowerCase()) &&
    (metadataFilters.status === "all" || document.status === metadataFilters.status || document.processing?.status === metadataFilters.status) &&
    (metadataFilters.categoryId === null || document.category_id === metadataFilters.categoryId) &&
    (metadataFilters.tagId === null || (document.tag_ids ?? []).includes(metadataFilters.tagId)));
  const activeViewedDocument = viewedDocument && viewedDocument.knowledge_base_id === knowledgeBaseId &&
    documents.some((row) => row.id === viewedDocument.id && row.content_version === viewedDocument.content_version && row.status === viewedDocument.status)
    ? viewedDocument : null;

  return <Box as="section" aria-label="Documents in current knowledge base" minW="0">
    <Text className="dd-page-eyebrow">DEEPDOC / 文件</Text>
    <Heading as="h1" fontSize={{ base: "2xl", md: "pageTitle" }} fontWeight="800" mt="2">文件管理</Heading>
    <Text color="muted" fontSize="sm" mt="2">上传、查看和管理{knowledgeBaseName ? `「${knowledgeBaseName}」` : "当前知识库"}中的文档。</Text>
    <form onSubmit={(event) => void submitUpload(event)}>
      <Box className="dd-file-dropzone" borderColor={isDragging ? "primary" : "borderStrong"} bg={isDragging ? "blue.subtle" : "surface"}
        onDragOver={(event) => { event.preventDefault(); if (!isUploading) setIsDragging(true); }} onDragLeave={() => setIsDragging(false)} onDrop={dropFile}>
        <Box className="dd-file-upload-icon"><FileUp size={22} /></Box>
        <Text fontSize="sm" fontWeight="700" mt="3">拖入文件到此处，或选择本地文件</Text>
        <Text color="muted" fontSize="xs" mt="1">支持 PDF、DOCX、Markdown、TXT、CSV、XLSX、PPTX；可一次选择多个文件，处理状态来自后台任务。</Text>
        <Flex align="center" justify="center" gap="2" wrap="wrap" mt="4"><Input id="document-upload" className="dd-file-input" name="document" type="file" multiple size="sm" accept=".pdf,.docx,.md,.txt,.csv,.xlsx,.pptx"
          aria-label="Choose document" disabled={knowledgeBaseId === null || isUploading} onChange={selectFile} />
        <label htmlFor="document-upload" className="dd-file-picker">选择文件</label>
        <Button size="sm" type="submit" aria-label="上传文件" colorPalette="blue" disabled={selectedFiles.length === 0 || selectedScope !== knowledgeBaseId || knowledgeBaseId === null || isUploading} loading={isUploading}><FileUp size={15} /> 上传 {selectedScope === knowledgeBaseId ? selectedFiles.length || "" : ""} 个文件</Button></Flex>
        {selectedScope === knowledgeBaseId && selectedFiles.length > 0 && <Box mt="3" textAlign="left" aria-label="待上传文件">
          {selectedFiles.map((file, index) => <Flex key={`${file.name}-${index}`} justify="space-between" align="center" gap="2" py="1">
            <Text fontSize="xs" overflowWrap="anywhere">{file.name} · {fileSize(file.size)} · {file.type || "未知类型"}</Text>
            <IconButton type="button" aria-label={`移除待上传文件：${file.name}`} size="xs" variant="ghost" disabled={isUploading} onClick={() => { uploadKey.current = crypto.randomUUID(); setSelectedFiles((rows) => rows.filter((_, position) => position !== index)); }}><X size={14} /></IconButton>
          </Flex>)}
        </Box>}
      </Box>
    </form>
    <Box aria-live="polite" mt="3">
      {isUploading && selectedScope === knowledgeBaseId && <Text fontSize="sm" color="muted">正在安全接收文件…</Text>}
      {success && <Text fontSize="sm" color="success">{success}</Text>}
      {error && <Text fontSize="sm" color="error" role="alert">{error}</Text>}
    </Box>
    {knowledgeBaseId !== null && pendingScope === knowledgeBaseId && pendingBatches.length > 0 && <Box mt="4" p="4" bg="surface" borderWidth="1px" borderColor="border" borderRadius="panel" aria-label="待确认批次">
      <Text fontWeight="700" fontSize="sm">待确认的批次</Text>
      <Text color="muted" fontSize="xs">正在按原幂等键核对服务器状态。若仍有文件未接收，请重新选择原文件；浏览器不会保存文件正文。</Text>
      {pendingBatches.map((record) => <Flex key={record.key} align="center" justify="space-between" gap="2" py="2">
        <Text fontSize="xs" overflowWrap="anywhere">{record.files.map((file) => file.name).join("、")}</Text>
        <Flex gap="1"><Button type="button" size="xs" variant="outline" disabled={isUploading} onClick={() => { setResumeKey(record.key); uploadKey.current = record.key; setSelectedFiles([]); setSelectedScope(knowledgeBaseId); setError("请重新选择此批次的原文件，再点击上传。已接收的文件不会重复入队。"); }}>继续此批次</Button>
          <Button type="button" size="xs" variant="ghost" disabled={isUploading} onClick={() => { if (!user || knowledgeBaseId === null) return; const remaining = readPending(user.id, knowledgeBaseId).filter((row) => row.key !== record.key); savePending(user.id, knowledgeBaseId, remaining); setPendingBatches(remaining); if (resumeKey === record.key) setResumeKey(null); }}>不再提醒</Button></Flex>
      </Flex>)}
    </Box>}
    {batchToken === token && batch?.knowledge_base_id === knowledgeBaseId && <Box mt="4" p="4" bg="surface" borderWidth="1px" borderColor="border" borderRadius="panel" aria-label="批次处理状态">
      <Text fontWeight="700" fontSize="sm">最近批次 · {batch.items.length} 个文件</Text>
      <Text fontSize="xs" color="muted" mt="1">状态由持久任务查询，不表示估算进度。</Text>
      {batch.items.map((item) => <Flex key={item.position} justify="space-between" gap="3" py="2" borderBottomWidth="1px" borderColor="border">
        <Text fontSize="sm" overflowWrap="anywhere">{item.filename}</Text>
        <Text fontSize="xs" color={item.status === "failed" ? "error" : "muted"}>{item.status === "retry_wait" ? "等待重试" : item.status === "succeeded" ? "已完成" : item.status === "failed" ? "失败" : item.status === "running" ? PHASE_LABELS[item.phase ?? ""] ?? "处理中" : item.status === "queued" ? "排队中" : item.status === "deleted" ? "已删除" : "接收中"}{item.moved ? " · 已移至其他知识库" : ""}{item.error_code ? ` · ${item.error_code}` : ""}</Text>
      </Flex>)}
    </Box>}
    <Box className="dd-file-list" mt="7" bg="surface" borderWidth="1px" borderColor="border" borderRadius="panel" overflow="hidden">
      {token && knowledgeBaseId !== null && <DocumentManagementPanel key={`${token}:${knowledgeBaseId}`} token={token} knowledgeBaseId={knowledgeBaseId} knowledgeBases={knowledgeBases} documents={documents} selectedIds={selectedIds} onSelectionChange={setSelectedIds} onCompare={onCompare} filters={metadataFilters} onFiltersChange={setMetadataFilters} onChanged={async () => {
        const refreshed = await listDocuments(token, knowledgeBaseId);
        if (currentScope.current.knowledgeBaseId === knowledgeBaseId && currentScope.current.token === token) {
          setDocuments(refreshed);
          setSelectedIds((ids) => ids.filter((id) => refreshed.some((row) => row.id === id && row.knowledge_base_id === knowledgeBaseId)));
        }
      }} />}
      <Flex align={{ base: "stretch", sm: "center" }} justify="space-between" direction={{ base: "column", sm: "row" }} gap="3" px={{ base: "4", md: "6" }} py="4" borderBottomWidth="1px" borderColor="border">
        <Box><Heading as="h2" fontSize="md" fontWeight="700">当前知识库文件</Heading><Text fontSize="xs" color="muted" mt="1">共 {documents.length} 个文件 · 当前显示 {visibleDocuments.length} 个</Text></Box>
      </Flex>
      {isLoading ? <Flex p="6" gap="2" align="center" color="muted" fontSize="sm" role="status"><Spinner size="sm" /> 正在加载文件</Flex>
        : knowledgeBaseId === null ? <Text p="6" color="muted" fontSize="sm">请选择知识库查看文件。</Text>
          : documents.length === 0 ? <Text p="8" textAlign="center" color="muted" fontSize="sm">当前知识库暂无文档。</Text>
            : visibleDocuments.length === 0 ? <Text p="8" textAlign="center" color="muted" fontSize="sm">没有匹配的文件名称。</Text>
              : <Box overflowX="auto"><table className="dd-file-table"><thead><tr><th>选择</th><th>文件名</th><th>分类与标签</th><th>类型</th><th>大小</th><th>状态</th><th>上传时间</th><th>操作</th></tr></thead><tbody>
                {visibleDocuments.map((document) => <tr key={document.id}>
                  <td data-label="选择"><input type="checkbox" aria-label={`选择文件：${document.display_name || document.original_filename}`} checked={selectedIds.includes(document.id)} onChange={(event) => setSelectedIds((ids) => event.target.checked ? [...ids, document.id] : ids.filter((id) => id !== document.id))} /></td>
                  <td data-label="文件名"><Flex align="center" gap="3" minW="0"><Box className="dd-file-type-icon"><FileText size={18} /></Box><Text fontWeight="600" truncate title={document.original_filename}>{document.display_name || document.original_filename}</Text></Flex></td>
                  <td data-label="分类与标签"><Flex gap="1" wrap="wrap">{document.category_name && <Badge size="sm" variant="subtle" colorPalette="blue">{document.category_name}</Badge>}{(document.tag_names ?? []).map((tag, index) => <Badge size="sm" variant="outline" key={`${document.tag_ids?.[index] ?? index}`}>{tag}</Badge>)}{!document.category_name && !document.tag_names?.length && <Text color="muted" fontSize="xs">—</Text>}</Flex></td>
                  <td data-label="类型">{document.original_filename.split(".").pop()?.toUpperCase() ?? "文件"}</td>
                  <td data-label="大小">{fileSize(document.file_size_bytes)}</td>
                  <td data-label="状态"><DocumentStatus document={document} /></td>
                  <td data-label="上传时间">{document.created_at ? new Date(document.created_at).toLocaleDateString("zh-CN") : "—"}</td>
                  <td data-label="操作"><Flex gap="1"><IconButton aria-label={`查看正文：${document.original_filename}`} title="查看原文" size="sm" variant="ghost" onClick={() => void viewDocument(document)}><Eye size={16} /></IconButton>
                    <Menu.Root positioning={{ placement: "bottom-end" }}><Menu.Trigger asChild><IconButton aria-label={`文件操作：${document.original_filename}`} title="文件操作" size="sm" variant="ghost"><MoreHorizontal size={16} /></IconButton></Menu.Trigger>
                      <Menu.Positioner><Menu.Content><Menu.Item value="view" onClick={() => void viewDocument(document)}><Eye size={15} /> 查看正文</Menu.Item>
                        {document.processing?.status === "failed" && <Menu.Item value="retry" disabled={busyDocumentId === document.id} onClick={() => void submitProcessing(document, "retry")}>重试处理</Menu.Item>}
                        {document.status === "ready" && !["queued", "running", "retry_wait"].includes(document.processing?.status ?? "") && <Menu.Item value="reindex" disabled={busyDocumentId === document.id} onClick={() => void submitProcessing(document, "reindex")}>重新索引</Menu.Item>}
                        <Menu.Item value="delete" color="error" onClick={() => { setDeleteError(null); setDocumentPendingDeletion(document); }}><Trash2 size={15} /> 删除文件</Menu.Item></Menu.Content></Menu.Positioner></Menu.Root></Flex></td>
                </tr>)}</tbody></table></Box>}
    </Box>
    <DocumentTextDialog document={activeViewedDocument} content={documentText} error={documentTextError} isLoading={isLoadingDocumentText} token={token} onClose={() => { viewRequest.current += 1; setViewedDocument(null); setDocumentText(null); }} />
    <DeleteDocumentDialog document={documentPendingDeletion} isDeleting={isDeletingDocument} error={deleteError} onClose={() => setDocumentPendingDeletion(null)} onConfirm={() => void confirmDeleteDocument()} />
  </Box>;
}
