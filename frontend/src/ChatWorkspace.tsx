import { Box, Button, Dialog, Flex, Heading, IconButton, Input, Menu, Text, Textarea, VStack } from "@chakra-ui/react";
import { ArrowUp, Edit3, MessageSquareText, MoreHorizontal, Plus, Square, Sparkles, Trash2 } from "lucide-react";
import { createPortal } from "react-dom";
import { useNavigate } from "react-router-dom";
import { Fragment, lazy, Suspense, useEffect, useEffectEvent, useRef, useState, type FormEvent } from "react";

import { AgentAnswer } from "./AgentAnswer";
import { AnalysisResult } from "./AnalysisResult";
import { ToolActivityList } from "./ToolActivityList";
import { applyRunEvent, foldRunEvents, type RunView } from "./agent-events";
import { cancelRun, downloadRun, getAgentModelInfo, getRun, getSessionHistory, streamRunEvents, submitRun } from "./api/agent";
import { createChatSession, deleteChatSession, listChatSessions, renameChatSession } from "./api/chat";
import { ApiError, isUnauthorized } from "./api/client";
import { listDocuments } from "./api/documents";
import type { ChatSessionResponse, DocumentResponse, HistoricalRun, RunDetail, SessionHistory } from "./api/types";
import { useAuth } from "./use-auth";
import { useSessionNavigationTarget } from "./components/session-navigation-context";

interface Props { knowledgeBaseId: number | null; knowledgeBaseName: string | null; compareRequest?: { id: number; knowledgeBaseId: number; documents: { id: number; name: string }[] } | null }
type PendingSubmit = { content: string; knowledgeBaseId: number; key: string; selectedDocumentIds: number[] | null; selectedSkill: string | null };
const ACTIVE = new Set(["pending", "running"]);
const canExportRun = (status: string) => status === "completed" || status === "partial_completed";
const RUN_LABELS: Record<string, string> = {
  pending: "排队中", running: "执行中", completed: "已完成", partial_completed: "部分完成",
  failed: "失败", cancelled: "已取消", interrupted: "已中断",
};
const PHASE_LABELS: Record<string, string> = {
  run_claimed: "已领取任务", agent_started: "准备 Agent",
  persistence_initializing: "获取持久化连接", persistence_ready: "持久化连接已就绪",
  checkpoint_loading: "读取历史上下文", checkpoint_loaded: "历史上下文已读取",
  stream_started: "等待 Agent 图事件", model_started: "等待模型首个响应",
  model_first_response: "处理模型响应", model_completed: "等待后续执行", model_failed: "模型调用失败",
  model_waiting: "等待模型首个响应", model_responding: "处理模型响应",
  tool_execution_started: "执行工具", tool_execution_completed: "工具执行结束",
  tool_execution_failed: "工具执行失败", answer_validating: "核验引用",
  answer_validated: "引用核验结束", finalizing: "保存最终结果",
  tool_started: "执行文档工具", tool_completed: "等待模型继续回答", tool_failed: "文档工具返回错误",
};
const LEGACY_ERROR_HINTS: Record<string, string> = {
  partial_input: "本轮有工具结果标记为截断；请结合引用核对实际已读范围。",
  run_timeout: "执行超时；旧记录未保存具体卡住阶段。",
  model_timeout: "Chat API 请求超时。",
  model_unavailable: "Chat API 连接或服务响应失败。",
  database_error: "数据库操作失败。",
};
const EXAMPLES = ["总结当前知识库中的文档，并标注来源", "比较两篇文档的共同点与差异", "提取文档中的关键日期和结论"];
const errorText = (error: unknown, fallback: string) => error instanceof ApiError ? error.message : fallback;
const EvidencePreviewPanel = lazy(() => import("./EvidencePreviewPanel").then((module) => ({ default: module.EvidencePreviewPanel })));

function SessionActions({ session, onRename, onDelete }: {
  session: ChatSessionResponse; onRename: () => void; onDelete: () => void;
}) {
  return <Menu.Root positioning={{ placement: "bottom-end" }}>
    <Menu.Trigger asChild><IconButton aria-label={`Actions for chat ${session.id}`} size="sm" variant="ghost"><MoreHorizontal size={17} /></IconButton></Menu.Trigger>
    <Menu.Positioner><Menu.Content>
      <Menu.Item value="rename" onClick={onRename}><Edit3 size={15} /> Rename chat</Menu.Item>
      <Menu.Item value="delete" onClick={onDelete} color="error"><Trash2 size={15} /> Delete chat</Menu.Item>
    </Menu.Content></Menu.Positioner>
  </Menu.Root>;
}

function RunActivity({ run, view, detail, connection, onCancel, onEvidence }: {
  run: HistoricalRun;
  view: RunView | undefined;
  detail: RunDetail | undefined;
  connection: string | undefined;
  onCancel: () => void;
  onEvidence: (id: string) => void;
}) {
  const status = detail?.status ?? view?.status ?? run.status;
  const active = ACTIVE.has(status);
  const errorCode = detail?.error_code ?? run.error_code;
  const errorMessage = detail?.error_message ?? run.error_message;
  const legacyGenericError = errorMessage === "The run timed out." ||
    errorMessage === "The agent could not complete this request." ||
    errorMessage === "The run could not be scheduled.";
  const visibleError = legacyGenericError ? undefined : errorMessage;
  return <Box mt="2" aria-label={`Run ${run.run_id}`}>
    <Flex align="center" gap="2" wrap="wrap">
      <Text className="dd-run-status" fontSize="xs" color="muted">{RUN_LABELS[status] ?? status}{connection === "reconnecting" ? " · 正在重连事件流" : ""}</Text>
      {active && <Button size="xs" variant="outline" colorPalette="red" onClick={onCancel}>取消任务</Button>}
    </Flex>
    {view?.phase && (active || status === "failed") && <Text fontSize="xs" color="muted">最后阶段：{PHASE_LABELS[view.phase] ?? view.phase}</Text>}
    {errorCode && <Text color="warning" fontSize="xs">状态原因：{visibleError ?? LEGACY_ERROR_HINTS[errorCode] ?? "执行未完成，请查看后端日志。"}（{errorCode}）</Text>}
    {errorCode && <Text fontSize="xs" color="muted">Run ID：{run.run_id}</Text>}
    <ToolActivityList tools={view?.tools ?? []} historical={!active} onEvidence={onEvidence} />
  </Box>;
}

export function ChatWorkspace({ knowledgeBaseId, knowledgeBaseName, compareRequest }: Props) {
  const { token, logout } = useAuth();
  const navigate = useNavigate();
  const sessionNavigationTarget = useSessionNavigationTarget();
  const [sessions, setSessions] = useState<ChatSessionResponse[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState<number | null>(null);
  const selectedRef = useRef<number | null>(null);
  const [histories, setHistories] = useState<Record<number, SessionHistory>>({});
  const [views, setViews] = useState<Record<string, RunView>>({});
  const [details, setDetails] = useState<Record<string, RunDetail>>({});
  const [connections, setConnections] = useState<Record<string, string>>({});
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  const [selectedDocuments, setSelectedDocuments] = useState<{ id: number; name: string }[]>([]);
  const [selectedSkill, setSelectedSkill] = useState<string | null>(null);
  const [configuredModelName, setConfiguredModelName] = useState<string | null>(null);
  const [compareSuggestions, setCompareSuggestions] = useState<Record<number, { knowledgeBaseId: number; documents: { id: number; name: string }[]; text: string }>>({});
  const [availableDocuments, setAvailableDocuments] = useState<DocumentResponse[]>([]);
  const [documentPickerOpen, setDocumentPickerOpen] = useState(false);
  const [documentQuery, setDocumentQuery] = useState("");
  const [documentPickerError, setDocumentPickerError] = useState<string | null>(null);
  const compareHandled = useRef<number | null>(null);
  const [pending, setPending] = useState<Record<number, PendingSubmit>>({});
  const [submitting, setSubmitting] = useState(false);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportingRun, setExportingRun] = useState<string | null>(null);
  const [evidenceId, setEvidenceId] = useState<string | null>(null);
  const [sessionAction, setSessionAction] = useState<"rename" | "delete" | null>(null);
  const [actionSession, setActionSession] = useState<ChatSessionResponse | null>(null);
  const [renameTitle, setRenameTitle] = useState("");
  const [actionBusy, setActionBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const streams = useRef(new Map<string, AbortController>());
  const handleUnauthorized = useEffectEvent(logout);
  const history = selectedSessionId === null ? null : histories[selectedSessionId] ?? null;
  const draft = selectedSessionId === null ? "" : drafts[selectedSessionId] ?? "";

  useEffect(() => {
    if (!token) return;
    let active = true;
    void getAgentModelInfo(token).then((response) => {
      if (active) setConfiguredModelName(response.name);
    }).catch(() => { if (active) setConfiguredModelName(null); });
    return () => { active = false; };
  }, [token]);

  useEffect(() => {
    let active = true;
    queueMicrotask(() => {
      if (!active) return;
      setSelectedDocuments([]);
      setSelectedSkill(null);
      setDocumentPickerOpen(false);
      setAvailableDocuments([]);
    });
    return () => { active = false; };
  }, [knowledgeBaseId]);
  useEffect(() => {
    if (!compareRequest || compareRequest.id === compareHandled.current || compareRequest.knowledgeBaseId !== knowledgeBaseId || selectedSessionId === null) return;
    compareHandled.current = compareRequest.id;
    const suggestion = { knowledgeBaseId, documents: compareRequest.documents,
      text: `比较${compareRequest.documents.map((document) => `《${document.name}》`).join("、")}的主要内容、共同点与差异，并逐项引用。` };
    setCompareSuggestions((current) => ({ ...current, [selectedSessionId]: suggestion }));
  }, [compareRequest, knowledgeBaseId, selectedSessionId]);

  function applyCompareSuggestion(mode: "replace" | "append") {
    if (selectedSessionId === null) return;
    const suggestion = compareSuggestions[selectedSessionId];
    if (!suggestion || suggestion.knowledgeBaseId !== knowledgeBaseId) return;
    setSelectedDocuments(suggestion.documents);
    setDrafts((current) => ({ ...current, [selectedSessionId]:
      mode === "append" && current[selectedSessionId]?.trim()
        ? `${current[selectedSessionId].trim()}\n${suggestion.text}` : suggestion.text }));
    setCompareSuggestions((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; });
    setPending((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; });
  }

  async function openDocumentPicker() {
    if (!token || knowledgeBaseId === null) return;
    setDocumentPickerOpen(true);
    setDocumentPickerError(null);
    try {
      const rows = await listDocuments(token, knowledgeBaseId);
      if (knowledgeBaseId === currentKnowledgeBase.current) setAvailableDocuments(rows.filter((row) => row.status === "ready"));
    } catch (requestError) { setDocumentPickerError(errorText(requestError, "无法加载可选文件。")); }
  }
  const currentKnowledgeBase = useRef(knowledgeBaseId);
  currentKnowledgeBase.current = knowledgeBaseId;

  function abortStreams() {
    for (const controller of streams.current.values()) controller.abort();
    streams.current.clear();
  }

  async function refreshHistory(sessionId: number, connect = true) {
    if (!token) return;
    const loaded = await getSessionHistory(token, sessionId);
    setHistories((current) => ({ ...current, [sessionId]: loaded }));
    setViews((current) => {
      const next = { ...current };
      for (const run of loaded.runs) {
        // History rows are nested under a Run and therefore omit run_id per event.
        const events = (run.events ?? []).map((event) => ({ ...event, run_id: run.run_id }));
        const folded = foldRunEvents(run.run_id, events, run.status);
        if (!next[run.run_id] || folded.seq >= next[run.run_id].seq) next[run.run_id] = folded;
      }
      return next;
    });
    if (connect && selectedRef.current === sessionId) {
      for (const run of loaded.runs) if (ACTIVE.has(run.status)) connectRun(run.run_id, sessionId, Math.max(0, ...(run.events ?? []).map((event) => event.seq)));
    }
  }

  function connectRun(runId: string, sessionId: number, initialSeq: number) {
    if (!token || streams.current.has(runId)) return;
    const controller = new AbortController();
    streams.current.set(runId, controller);
    void (async () => {
      let cursor = initialSeq;
      try {
        while (!controller.signal.aborted && selectedRef.current === sessionId) {
          try {
            setConnections((current) => ({ ...current, [runId]: "connected" }));
            for await (const event of streamRunEvents(token, runId, cursor, controller.signal)) {
              if (event.seq <= cursor) continue;
              cursor = event.seq;
              setViews((current) => ({
                ...current,
                [runId]: applyRunEvent(current[runId] ?? foldRunEvents(runId, []), event),
              }));
            }
          } catch (streamError) {
            if (controller.signal.aborted) break;
            if (isUnauthorized(streamError)) { logout(); break; }
          }
          if (controller.signal.aborted) break;
          try {
            const detail = await getRun(token, runId);
            setDetails((current) => ({ ...current, [runId]: detail }));
            if (!ACTIVE.has(detail.status)) {
              await refreshHistory(sessionId, false);
              break;
            }
          } catch (readError) {
            if (isUnauthorized(readError)) { logout(); break; }
          }
          setConnections((current) => ({ ...current, [runId]: "reconnecting" }));
          await new Promise((resolve) => setTimeout(resolve, 800));
        }
      } finally {
        if (streams.current.get(runId) === controller) streams.current.delete(runId);
        setConnections((current) => ({ ...current, [runId]: "closed" }));
      }
    })();
  }

  async function selectSession(sessionId: number) {
    if (!token) return;
    abortStreams();
    if (selectedRef.current !== sessionId) {
      setSelectedDocuments([]);
      setSelectedSkill(null);
      setDocumentPickerOpen(false);
      setAvailableDocuments([]);
    }
    selectedRef.current = sessionId;
    setSelectedSessionId(sessionId);
    setEvidenceId(null);
    setLoadingHistory(true);
    setError(null);
    try {
      await refreshHistory(sessionId);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setError(errorText(requestError, "无法加载会话历史。"));
    } finally {
      setLoadingHistory(false);
    }
  }
  const selectInitialSession = useEffectEvent(selectSession);

  useEffect(() => {
    if (!token) return;
    let active = true;
    void listChatSessions(token).then((rows) => {
      if (!active) return;
      setSessions(rows);
      if (rows[0]) void selectInitialSession(rows[0].id);
    }).catch((requestError: unknown) => {
      if (!active) return;
      if (isUnauthorized(requestError)) handleUnauthorized();
      else setError(errorText(requestError, "无法加载会话。"));
    }).finally(() => { if (active) setLoadingSessions(false); });
    return () => { active = false; abortStreams(); };
  }, [token]);

  async function createSession() {
    if (!token) return;
    try {
      const session = await createChatSession(token);
      setSessions((rows) => [session, ...rows]);
      await selectSession(session.id);
      navigate("/");
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setError(errorText(requestError, "无法创建会话。"));
    }
  }

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!token || selectedSessionId === null || knowledgeBaseId === null || !draft.trim() || submitting) return;
    const sessionId = selectedSessionId;
    const selectedDocumentIds = selectedDocuments.length ? selectedDocuments.map((document) => document.id).sort((a, b) => a - b) : null;
    const submission = pending[sessionId] && pending[sessionId].content === draft.trim()
      && pending[sessionId].knowledgeBaseId === knowledgeBaseId
      && JSON.stringify(pending[sessionId].selectedDocumentIds) === JSON.stringify(selectedDocumentIds)
      && pending[sessionId].selectedSkill === selectedSkill
      ? pending[sessionId]
      : { content: draft.trim(), knowledgeBaseId, key: crypto.randomUUID(), selectedDocumentIds, selectedSkill };
    setPending((current) => ({ ...current, [sessionId]: submission }));
    setSubmitting(true);
    setError(null);
    try {
      const run = await submitRun(token, {
        session_id: sessionId, knowledge_base_id: submission.knowledgeBaseId,
        content: submission.content, idempotency_key: submission.key,
        selected_document_ids: submission.selectedDocumentIds,
        selected_skill: submission.selectedSkill,
      });
      setDrafts((current) => ({ ...current, [sessionId]: "" }));
      setSelectedDocuments([]);
      setSelectedSkill(null);
      setPending((current) => { const next = { ...current }; delete next[sessionId]; return next; });
      await refreshHistory(sessionId);
      connectRun(run.run_id, sessionId, 0);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setError(errorText(requestError, "提交失败；重试会使用相同幂等键。"));
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel(runId: string) {
    if (!token) return;
    try {
      await cancelRun(token, runId);
      const detail = await getRun(token, runId);
      setDetails((current) => ({ ...current, [runId]: detail }));
    } catch (requestError) {
      setError(errorText(requestError, "取消失败。"));
    }
  }

  async function submitSessionAction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!token || !actionSession || !sessionAction) return;
    setActionBusy(true);
    setActionError(null);
    try {
      if (sessionAction === "rename") {
        const renamed = await renameChatSession(token, actionSession.id, renameTitle.trim());
        setSessions((rows) => rows.map((row) => row.id === renamed.id ? renamed : row));
      } else {
        await deleteChatSession(token, actionSession.id);
        const remaining = sessions.filter((row) => row.id !== actionSession.id);
        setSessions(remaining);
        if (selectedSessionId === actionSession.id) {
          abortStreams();
          selectedRef.current = null;
          setSelectedSessionId(null);
          setEvidenceId(null);
          if (remaining[0]) await selectSession(remaining[0].id);
        }
      }
      setSessionAction(null);
      setActionSession(null);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setActionError(errorText(requestError, "会话操作失败。"));
    } finally {
      setActionBusy(false);
    }
  }

  const selectedTitle = sessions.find((row) => row.id === selectedSessionId)?.title ?? "新会话";
  const activeRun = history?.runs.find((run) => ACTIVE.has(details[run.run_id]?.status ?? views[run.run_id]?.status ?? run.status));
  const openEvidence = (id: string) => setEvidenceId(id);
  async function exportRun(runId: string, format: "md" | "csv") {
    if (!token || exportingRun) return;
    setExportingRun(runId); setError(null);
    try {
      await downloadRun(token, runId, format);
    } catch (cause) {
      if (isUnauthorized(cause)) logout();
      else setError(errorText(cause, "导出回答失败。"));
    } finally { setExportingRun(null); }
  }
  function exportActions(runId: string, status: string, hasResult: boolean, tableResult: boolean) {
    if (!canExportRun(status) || !hasResult) return null;
    return <Flex gap="2" mt="2" wrap="wrap">
      <Button size="xs" variant="outline" loading={exportingRun === runId} onClick={() => void exportRun(runId, "md")}>导出 Markdown</Button>
      {tableResult && <Button size="xs" variant="outline" disabled={exportingRun === runId} onClick={() => void exportRun(runId, "csv")}>导出 CSV</Button>}
    </Flex>;
  }
  return <Flex flex="1" minH="0" minW="0" position="relative" data-current-knowledge-base-id={knowledgeBaseId ?? undefined}>
    {sessionNavigationTarget && createPortal(<Box as="section" aria-label="历史会话" minW="0">
      <Flex justify="space-between" align="center" mb="2" px="2"><Text fontSize="xs" fontWeight="700" color="muted">最近会话</Text>
        <IconButton aria-label="新建会话" size="xs" variant="ghost" onClick={() => void createSession()}><Plus size={16} /></IconButton></Flex>
      {loadingSessions ? <Text role="status" px="2" fontSize="xs">正在加载会话</Text> : sessions.length === 0 ? <Text fontSize="xs" color="muted" px="2">尚无会话</Text> :
        <VStack align="stretch" gap="1">{sessions.map((session) =>
          <Flex key={session.id} className={selectedSessionId === session.id ? "dd-session-active" : "dd-session-row"} align="center" minW="0">
            <Button flex="1" minW="0" size="sm" variant="ghost" justifyContent="start" fontWeight="500" onClick={() => { void selectSession(session.id); navigate("/"); }}><Text truncate>{session.title}</Text></Button>
            <SessionActions session={session} onRename={() => { setActionSession(session); setRenameTitle(session.title); setSessionAction("rename"); }}
              onDelete={() => { setActionSession(session); setSessionAction("delete"); }} />
          </Flex>)}</VStack>}
    </Box>, sessionNavigationTarget)}

    <Flex as="main" flex="1" minW="0" minH="0" direction="column" className="dd-chat-main" px={{ base: "4", md: "9" }} py={{ base: "4", md: "6" }}>
      <Box flexShrink="0" className="dd-chat-header" mb="4"><Text fontSize="xs" color="primary" fontWeight="600">当前知识库 · {knowledgeBaseName ?? "未选择知识库"}</Text><Heading fontSize={{ base: "xl", md: "2xl" }} fontWeight="750">Agent 对话</Heading>{selectedSessionId !== null && <Text color="muted" fontSize="sm" truncate mt="1" title={selectedTitle}>当前会话 · {selectedTitle}</Text>}</Box>
      {error && <Text role="alert" color="error" mb="3">{error}</Text>}
      {selectedSessionId === null ? <Flex flex="1" minH="0" direction="column" align="center" justify="center" gap="3"><Box className="dd-chat-empty-icon"><MessageSquareText size={28} /></Box><Heading size="lg">从你的文档开始探索</Heading><Text color="muted" textAlign="center">问答、摘要和比较都在同一个会话中完成。</Text><Button colorPalette="blue" onClick={() => void createSession()}><Plus size={17} /> 新建会话</Button></Flex> :
        <>
          <VStack data-testid="conversation-scroll" className="dd-conversation" flex="1" minH="0" overflowY="auto" align="stretch" gap="5" pr="1" px={{ base: "0", md: "4" }}>
            {loadingHistory && <Text role="status">Loading conversation</Text>}
            {!loadingHistory && history?.messages.length === 0 && <Flex direction="column" flex="1" justify="center" align="center" gap="4" py="12">
              <Box className="dd-chat-empty-icon"><Sparkles size={27} /></Box>
              <Heading fontSize="xl" textAlign="center">今天想了解什么？</Heading>
              <Text color="muted" fontSize="sm" textAlign="center">从当前知识库提问，或选择一个建议开始。</Text>
              <Flex mt="2" gap="2" wrap="wrap" justify="center" maxW="42rem">{EXAMPLES.map((example) =>
                <Button key={example} size="sm" variant="outline" borderRadius="full" onClick={() => setDrafts((current) => ({ ...current, [selectedSessionId]: example }))}>{example}</Button>)}</Flex>
            </Flex>}
            {history?.messages.map((message) => {
              const run = history.runs.find((item) => item.assistant_message_id === message.id);
              const unpairedRuns = message.role === "user"
                ? history.runs.filter((item) => item.user_message_id === message.id && item.assistant_message_id === null)
                : [];
              return <Fragment key={message.id}><Flex justify={message.role === "user" ? "end" : "start"}>
                <Box className={message.role === "user" ? "dd-user-message" : "dd-assistant-message"} maxW={{ base: "100%", md: message.role === "user" ? "78%" : "88%" }}>
                    {message.role === "user" ? <Text whiteSpace="pre-wrap">{message.content}</Text>
                      : run?.result_data
                        ? <AnalysisResult data={run.result_data} mapping={run.citation_refs} onEvidence={openEvidence} />
                        : <AgentAnswer answer={message.content} citationRefs={run?.citation_refs ?? {}} sources={run?.sources ?? []} onEvidence={openEvidence} />}
                    {run?.selected_document_versions && <Text fontSize="xs" color="muted" mt="2">本轮限定文件版本：{Object.entries(run.selected_document_versions).map(([id, version]) => `${id} (v${version})`).join("、")}</Text>}
                    {run && <RunActivity run={run} view={views[run.run_id]} detail={details[run.run_id]} connection={connections[run.run_id]}
                      onCancel={() => void cancel(run.run_id)} onEvidence={openEvidence} />}
                    {run && exportActions(run.run_id, details[run.run_id]?.status ?? run.status, Boolean(message.content.trim() || run.result_data),
                      (run.result_kind === "extraction" || run.result_kind === "comparison") && Boolean(run.result_data))}
                </Box>
              </Flex>
              {unpairedRuns.map((run) => {
              const view = views[run.run_id];
              const detail = details[run.run_id];
              const status = detail?.status ?? view?.status ?? run.status;
              const finalAnswer = ACTIVE.has(status) ? null : detail?.answer ?? run.answer;
              return <Box className="dd-assistant-message" key={run.run_id} maxW={{ base: "100%", md: "88%" }}>
                {finalAnswer ? (detail?.result_data ?? run.result_data)
                  ? <AnalysisResult data={(detail?.result_data ?? run.result_data)!} mapping={detail?.citation_refs ?? run.citation_refs} onEvidence={openEvidence} />
                  : <AgentAnswer answer={finalAnswer} citationRefs={detail?.citation_refs ?? run.citation_refs}
                    sources={detail?.sources ?? run.sources} onEvidence={openEvidence} />
                  : ACTIVE.has(status) && view?.streamedText ? <Box><Text fontSize="xs" color="muted">生成中草稿 · 尚未核验引用</Text>
                    <AgentAnswer answer={view.streamedText} citationRefs={{}} sources={[]} onEvidence={openEvidence} /></Box> : null}
                {run.selected_document_versions && <Text fontSize="xs" color="muted" mt="2">本轮限定文件版本：{Object.entries(run.selected_document_versions).map(([id, version]) => `${id} (v${version})`).join("、")}</Text>}
                <RunActivity run={run} view={view} detail={detail} connection={connections[run.run_id]}
                  onCancel={() => void cancel(run.run_id)} onEvidence={openEvidence} />
                {exportActions(run.run_id, status, Boolean(finalAnswer?.trim() || detail?.result_data || run.result_data),
                  ((detail?.result_kind ?? run.result_kind) === "extraction" || (detail?.result_kind ?? run.result_kind) === "comparison") && Boolean(detail?.result_data ?? run.result_data))}
              </Box>;
              })}</Fragment>;
            })}
          </VStack>
          <Box asChild className="dd-chat-composer" mt="4"><form onSubmit={(event) => void send(event)}>
            {selectedSessionId !== null && compareSuggestions[selectedSessionId]?.knowledgeBaseId === knowledgeBaseId &&
              <Box mb="2" p="3" borderWidth="1px" borderColor="border" borderRadius="md" role="status">
                <Text fontSize="sm">文件管理页建议比较 {compareSuggestions[selectedSessionId].documents.length} 份文件。当前草稿已保留。</Text>
                <Flex gap="2" mt="2" wrap="wrap">
                  <Button type="button" size="xs" onClick={() => applyCompareSuggestion("replace")}>采用建议</Button>
                  <Button type="button" size="xs" variant="outline" onClick={() => applyCompareSuggestion("append")}>追加到草稿</Button>
                  <Button type="button" size="xs" variant="ghost" onClick={() => setCompareSuggestions((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; })}>放弃建议</Button>
                </Flex>
              </Box>}
            {documentPickerOpen && <Box mb="2" p="3" borderWidth="1px" borderColor="border" borderRadius="md" maxH="12rem" overflowY="auto" aria-label="选择本轮文件"><Flex justify="space-between"><Text fontSize="sm" fontWeight="semibold">当前知识库已就绪文件</Text><Button type="button" size="xs" variant="ghost" onClick={() => setDocumentPickerOpen(false)}>关闭</Button></Flex>
              <Input size="sm" mt="2" aria-label="搜索可选文件" value={documentQuery} onChange={(event) => setDocumentQuery(event.target.value)} placeholder="按名称搜索" />
              {selectedDocuments.map((document) => <Button key={document.id} type="button" size="xs" variant="subtle" mr="1" mt="2" onClick={() => setSelectedDocuments((rows) => rows.filter((row) => row.id !== document.id))}>{document.name} ×</Button>)}
              {selectedDocuments.length > 0 && <Button type="button" size="xs" variant="ghost" mt="2" onClick={() => setSelectedDocuments([])}>恢复自动选择</Button>}
              {documentPickerError && <Text role="alert" color="error">{documentPickerError}</Text>}
              {availableDocuments.filter((row) => row.original_filename.toLowerCase().includes(documentQuery.toLowerCase())).map((document) => <Flex key={document.id} gap="2" align="center" mt="1"><input type="checkbox" aria-label={`本轮选择：${document.original_filename}`} checked={selectedDocuments.some((row) => row.id === document.id)} disabled={selectedDocuments.length >= 20 && !selectedDocuments.some((row) => row.id === document.id)} onChange={(event) => { setSelectedDocuments((rows) => event.target.checked ? [...rows, { id: document.id, name: document.original_filename }] : rows.filter((row) => row.id !== document.id)); setPending((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; }); }} /><Text fontSize="sm">{document.original_filename} · ID {document.id}</Text></Flex>)}
            </Box>}
            <Textarea aria-label="Question" value={draft} onChange={(event) => {
                const value = event.target.value;
                setDrafts((current) => ({ ...current, [selectedSessionId]: value }));
                setPending((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; });
              }} placeholder="继续提问，或描述新的分析任务…" resize="none" minH="4.1rem" maxH="11rem" border="0" boxShadow="none" _focus={{ boxShadow: "none" }} />
            <Flex className="dd-composer-toolbar" align="center" justify="space-between" gap="2">
              <Flex align="center" gap="2" minW="0">
                <Button type="button" aria-label="选择本轮文件" size="sm" variant="subtle" borderRadius="full" onClick={() => void openDocumentPicker()} disabled={knowledgeBaseId === null}>
                  文件 · <Text as="span" fontSize="xs">{selectedDocuments.length ? `仅使用 ${selectedDocuments.length} 个选中文件` : "自动选择文件"}</Text>
                </Button>
                <select className="dd-skill-select" aria-label="本轮 Skill" value={selectedSkill ?? ""} onChange={(event) => {
                  setSelectedSkill(event.target.value || null);
                  setPending((current) => { const next = { ...current }; delete next[selectedSessionId]; return next; });
                }}>
                  <option value="">Skill · 自动选择</option>
                  <option value="information-extraction">信息提取</option>
                  <option value="document-comparison">多文档比较</option>
                  <option value="comprehensive-analysis">综合分析</option>
                </select>
                {configuredModelName && <Text fontSize="xs" color="muted">当前配置模型：{configuredModelName}</Text>}
              </Flex>
              {activeRun ? <IconButton type="button" className="dd-composer-send" aria-label="停止运行" colorPalette="red" onClick={() => void cancel(activeRun.run_id)}><Square size={16} fill="currentColor" /></IconButton>
                : <IconButton type="submit" className="dd-composer-send" aria-label={pending[selectedSessionId] ? "重试提交" : "发送"} colorPalette="blue" loading={submitting}
                    disabled={!draft.trim() || knowledgeBaseId === null || submitting}><ArrowUp size={20} /></IconButton>}
            </Flex>
          </form></Box>
        </>}
    </Flex>

    {evidenceId && token && <>
      <Box display={{ base: "block", lg: "none" }} position="fixed" inset="0" bg="blackAlpha.600" zIndex="19" onClick={() => setEvidenceId(null)} />
      <Suspense fallback={<Box as="aside" aria-label="Evidence preview" p="4">正在加载证据预览</Box>}>
        <EvidencePreviewPanel key={evidenceId} evidenceId={evidenceId} token={token} onClose={() => setEvidenceId(null)} />
      </Suspense>
    </>}
    <Dialog.Root open={sessionAction !== null} onOpenChange={(details) => { if (!details.open && !actionBusy) setSessionAction(null); }}>
      <Dialog.Backdrop /><Dialog.Positioner px="4"><Dialog.Content maxW="28rem">
        <Dialog.Header><Dialog.Title>{sessionAction === "rename" ? "Rename chat" : "Delete chat?"}</Dialog.Title></Dialog.Header>
        <form onSubmit={(event) => void submitSessionAction(event)}>
          <Dialog.Body>{sessionAction === "rename" ? <Input aria-label="Chat name" value={renameTitle} maxLength={120} onChange={(event) => setRenameTitle(event.target.value)} />
            : <Text>删除 {actionSession?.title} 及其历史记录？</Text>}
            {actionError && <Text role="alert" color="error">{actionError}</Text>}
          </Dialog.Body><Dialog.Footer>
            <Button type="button" variant="outline" onClick={() => setSessionAction(null)}>取消</Button>
            <Button type="submit" colorPalette={sessionAction === "delete" ? "red" : "blue"} loading={actionBusy}
              disabled={sessionAction === "rename" && !renameTitle.trim()}>{sessionAction === "delete" ? "删除" : "保存"}</Button>
          </Dialog.Footer>
        </form>
      </Dialog.Content></Dialog.Positioner>
    </Dialog.Root>
  </Flex>;
}
