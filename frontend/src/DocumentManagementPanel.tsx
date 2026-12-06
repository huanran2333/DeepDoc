import { Box, Button, Dialog, Flex, Input, Text } from "@chakra-ui/react";
import { useEffect, useRef, useState } from "react";
import {
  bulkDocumentMetadata, createCategory, createTag, deleteCategory, deleteTag,
  listCategories, listTags, moveDocuments, patchDocumentMetadata, renameCategory,
  renameTag, suggestClassification,
  type ClassificationSuggestion, type NamedResource,
} from "./api/document-management";
import type { DocumentResponse, KnowledgeBaseResponse } from "./api/types";

type Mode = "metadata" | "move" | "vocabulary" | null;
type Filters = { name: string; status: string; categoryId: number | null; tagId: number | null };

export function DocumentManagementPanel({ token, knowledgeBaseId, knowledgeBases, documents, selectedIds,
  onSelectionChange, onChanged, onCompare, filters, onFiltersChange }: {
  token: string; knowledgeBaseId: number; knowledgeBases: KnowledgeBaseResponse[];
  documents: DocumentResponse[]; selectedIds: number[];
  onSelectionChange: (ids: number[]) => void; onChanged: () => Promise<void>;
  onCompare?: (documents: { id: number; name: string }[]) => void;
  filters: Filters; onFiltersChange: (filters: Filters) => void;
}) {
  const [categories, setCategories] = useState<NamedResource[]>([]);
  const [tags, setTags] = useState<NamedResource[]>([]);
  const [mode, setMode] = useState<Mode>(null);
  const [name, setName] = useState("");
  const [nameTouched, setNameTouched] = useState(false);
  const [categoryChoice, setCategoryChoice] = useState("keep");
  const [tagOperation, setTagOperation] = useState<"keep" | "set" | "clear">("keep");
  const [tagIds, setTagIds] = useState<number[]>([]);
  const [targets, setTargets] = useState<Record<number, number>>({});
  const [aiEnabled, setAiEnabled] = useState(false);
  const [suggestions, setSuggestions] = useState<ClassificationSuggestion[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const suggestionEpoch = useRef(0);
  const selected = documents.filter((document) => document.knowledge_base_id === knowledgeBaseId && selectedIds.includes(document.id));
  const movable = selected.filter((document) => document.status === "ready" && !["queued", "running", "retry_wait"].includes(document.processing?.status ?? ""));
  const comparable = selected.filter((document) => document.status === "ready");

  useEffect(() => () => { suggestionEpoch.current += 1; }, []);

  useEffect(() => {
    let active = true;
    void Promise.all([listCategories(token), listTags(token)]).then(([nextCategories, nextTags]) => {
      if (active) { setCategories(nextCategories); setTags(nextTags); }
    }).catch(() => { if (active) setMessage("无法加载分类或标签。"); });
    return () => { active = false; };
  }, [token]);

  function open(next: Exclude<Mode, null>) {
    suggestionEpoch.current += 1;
    setMessage(""); setMode(next); setSuggestions([]); setAiEnabled(false);
    const first = selected[0];
    setName(selected.length === 1 ? first.display_name ?? "" : "");
    setNameTouched(false); setCategoryChoice("keep"); setTagOperation("keep");
    setTagIds(selected.length === 1 ? first.tag_ids ?? [] : []);
    setTargets(Object.fromEntries(movable.map((document) => [document.id, document.knowledge_base_id])));
  }

  async function refreshVocabulary() {
    const [nextCategories, nextTags] = await Promise.all([listCategories(token), listTags(token)]);
    setCategories(nextCategories); setTags(nextTags);
  }

  async function vocabularyAction(kind: "category" | "tag", action: "create" | "rename" | "delete", item?: NamedResource) {
    const value = action === "delete" ? null : window.prompt(action === "create" ? "输入名称" : "修改名称", item?.name ?? "");
    if (action !== "delete" && value === null) return;
    if (action === "delete" && !window.confirm(`删除「${item?.name}」？文档本身会保留。`)) return;
    setBusy(true); setMessage("");
    try {
      if (kind === "category") {
        if (action === "create") await createCategory(token, value!);
        else if (action === "rename") await renameCategory(token, item!.id, value!);
        else await deleteCategory(token, item!.id);
      } else {
        if (action === "create") await createTag(token, value!);
        else if (action === "rename") await renameTag(token, item!.id, value!);
        else await deleteTag(token, item!.id);
      }
      await refreshVocabulary(); await onChanged(); setMessage("已更新分类与标签。");
    } catch (error) { setMessage(error instanceof Error ? error.message : "操作失败。"); }
    finally { setBusy(false); }
  }

  async function saveMetadata() {
    if (!selected.length) return;
    const metadata: { display_name?: string | null; category_id?: number | null; tag_ids?: number[] } = {};
    if (selected.length === 1 && nameTouched) metadata.display_name = name.trim() || null;
    if (categoryChoice === "clear") metadata.category_id = null;
    else if (categoryChoice.startsWith("id:")) metadata.category_id = Number(categoryChoice.slice(3));
    if (tagOperation === "clear") metadata.tag_ids = [];
    else if (tagOperation === "set") {
      if (!tagIds.length) { setMessage("请选择至少一个标签；要移除全部标签，请使用“清空标签”。"); return; }
      metadata.tag_ids = tagIds;
    }
    if (!Object.keys(metadata).length) { setMessage("请选择要修改的字段。"); return; }
    setBusy(true); setMessage("");
    try {
      if (selected.length === 1) await patchDocumentMetadata(token, selected[0].id, metadata);
      else await bulkDocumentMetadata(token, selected.map((row) => row.id), metadata);
      await onChanged(); setMode(null); setMessage("文件元数据已保存。已发布正文和向量未改动。");
    } catch (error) { setMessage(error instanceof Error ? error.message : "保存失败。"); }
    finally { setBusy(false); }
  }

  async function requestSuggestions() {
    if (!aiEnabled || !movable.length) return;
    const epoch = ++suggestionEpoch.current;
    setSuggestions([]);
    setTargets(Object.fromEntries(movable.map((row) => [row.id, row.knowledge_base_id])));
    setBusy(true); setMessage("");
    try {
      const result = await suggestClassification(token, movable.map((row) => row.id));
      if (epoch !== suggestionEpoch.current) return;
      setSuggestions(result.suggestions);
      setTargets((current) => ({ ...current, ...Object.fromEntries(result.suggestions
        .filter((row) => row.suggested_knowledge_base_id !== null)
        .map((row) => [row.document_id, row.suggested_knowledge_base_id])) }));
    } catch (error) { if (epoch === suggestionEpoch.current) setMessage(error instanceof Error ? error.message : "AI 建议不可用；可手动选择目标知识库。"); }
    finally { setBusy(false); }
  }

  async function confirmMove() {
    const items = movable.filter((row) => targets[row.id] && targets[row.id] !== row.knowledge_base_id).map((row) => {
      const suggestion = aiEnabled ? suggestions.find((item) => item.document_id === row.id) : undefined;
      return { document_id: row.id,
        source_knowledge_base_id: suggestion?.source_knowledge_base_id ?? row.knowledge_base_id,
        target_knowledge_base_id: targets[row.id],
        expected_content_version: suggestion?.content_version ?? row.content_version };
    });
    if (!items.length) { setMessage("请先为至少一个文件选择不同的目标知识库。"); return; }
    setBusy(true); setMessage("");
    try {
      const result = await moveDocuments(token, items);
      const failures = result.results.filter((row) => row.status === "failed");
      await onChanged();
      onSelectionChange(failures.map((row) => row.document_id));
      setMode(null);
      setMessage(failures.length ? `已移动 ${result.results.length - failures.length} 个；失败：${failures.map((row) => `${row.document_id} ${row.error}`).join("；")}` : "文件已移动，正文和向量保持原样。");
    } catch (error) { setMessage(error instanceof Error ? error.message : "移动失败。"); }
    finally { setBusy(false); }
  }

  return <Box px={{ base: "4", md: "6" }} py="3" borderBottomWidth="1px" borderColor="border">
    <Flex gap="2" wrap="wrap" align="center">
      <Input aria-label="Search documents by name" value={filters.name} onChange={(event) => onFiltersChange({ ...filters, name: event.target.value })} size="sm" w={{ base: "full", sm: "14rem" }} placeholder="搜索文件名称" />
      <select className="dd-workspace-select" aria-label="按状态筛选文件" value={filters.status} onChange={(event) => onFiltersChange({ ...filters, status: event.target.value })}><option value="all">全部状态</option><option value="ready">已就绪</option><option value="queued">排队中</option><option value="running">处理中</option><option value="retry_wait">等待重试</option><option value="failed">处理失败</option></select>
      <select className="dd-workspace-select" aria-label="按分类筛选文件" value={filters.categoryId ?? ""} onChange={(event) => onFiltersChange({ ...filters, categoryId: event.target.value ? Number(event.target.value) : null })}>
        <option value="">全部分类</option>{categories.map((row) => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select>
      <select className="dd-workspace-select" aria-label="按标签筛选文件" value={filters.tagId ?? ""} onChange={(event) => onFiltersChange({ ...filters, tagId: event.target.value ? Number(event.target.value) : null })}>
        <option value="">全部标签</option>{tags.map((row) => <option key={row.id} value={row.id}>{row.name}</option>)}
      </select>
      <Button size="xs" variant="outline" onClick={() => open("vocabulary")}>管理分类与标签</Button>
    </Flex>
    {selected.length > 0 && <Flex gap="2" wrap="wrap" align="center" mt="3" aria-label="已选文件操作">
      <Text fontSize="xs" color="muted">已选 {selected.length} 个文件</Text>
      <Button size="xs" variant="outline" onClick={() => open("metadata")}>设置元数据（{selected.length}）</Button>
      <Button size="xs" variant="outline" disabled={!movable.length || knowledgeBases.length < 2} onClick={() => open("move")}>移动或 AI 分类</Button>
      {onCompare && <Button size="xs" variant="outline" disabled={comparable.length < 2} onClick={() => onCompare(comparable.map((document) => ({ id: document.id, name: document.display_name || document.original_filename })))}>转到对话比较（{comparable.length}）</Button>}
      <Button size="xs" variant="ghost" onClick={() => onSelectionChange([])}>清除选择</Button>
    </Flex>}
    {message && <Text mt="2" fontSize="xs" role="status">{message}</Text>}
    <Dialog.Root open={mode !== null} onOpenChange={(details) => { if (!details.open && !busy) setMode(null); }} placement="center">
      <Dialog.Backdrop /><Dialog.Positioner px="3"><Dialog.Content bg="surface" maxW="38rem"><Dialog.Header><Dialog.Title>
        {mode === "metadata" ? "编辑文件元数据" : mode === "move" ? "移动文件或使用 AI 建议" : "管理分类与标签"}
      </Dialog.Title></Dialog.Header><Dialog.Body maxH="65vh" overflowY="auto">
        {mode === "metadata" && <Flex direction="column" gap="3">
          {selected.length === 1 && <><Text fontSize="sm">显示名称（原上传文件名保持不变）</Text><Input aria-label="文件显示名称" value={name} onChange={(event) => { setName(event.target.value); setNameTouched(true); }} maxLength={255} /></>}
          <Text fontSize="sm">分类</Text><select className="dd-workspace-select" aria-label="设置文件分类" value={categoryChoice} onChange={(event) => setCategoryChoice(event.target.value)}><option value="keep">保持不变</option><option value="clear">清空分类</option>{categories.map((row) => <option key={row.id} value={`id:${row.id}`}>{row.name}</option>)}</select>
          <Text fontSize="sm">标签</Text><select className="dd-workspace-select" aria-label="标签操作" value={tagOperation} onChange={(event) => setTagOperation(event.target.value as "keep" | "set" | "clear")}><option value="keep">保持不变</option><option value="set">设置标签</option><option value="clear">清空标签</option></select>
          {tagOperation === "set" && <Flex gap="2" wrap="wrap">{tags.map((tag) => <label key={tag.id}><input type="checkbox" checked={tagIds.includes(tag.id)} onChange={(event) => setTagIds((current) => event.target.checked ? [...current, tag.id] : current.filter((id) => id !== tag.id))} /> {tag.name}</label>)}</Flex>}
          <Button size="sm" disabled={busy} onClick={() => void saveMetadata()}>保存</Button>
        </Flex>}
        {mode === "vocabulary" && <Flex direction="column" gap="3">
          <Button size="sm" variant="outline" disabled={busy} onClick={() => void vocabularyAction("category", "create")}>新建分类</Button>
          {categories.map((row) => <Flex key={row.id} gap="2" align="center"><Text flex="1">{row.name}</Text><Button size="xs" onClick={() => void vocabularyAction("category", "rename", row)}>改名</Button><Button size="xs" onClick={() => void vocabularyAction("category", "delete", row)}>删除</Button></Flex>)}
          <Button size="sm" variant="outline" disabled={busy} onClick={() => void vocabularyAction("tag", "create")}>新建标签</Button>
          {tags.map((row) => <Flex key={row.id} gap="2" align="center"><Text flex="1">{row.name}</Text><Button size="xs" onClick={() => void vocabularyAction("tag", "rename", row)}>改名</Button><Button size="xs" onClick={() => void vocabularyAction("tag", "delete", row)}>删除</Button></Flex>)}
        </Flex>}
        {mode === "move" && <Flex direction="column" gap="3">
          <label><input type="checkbox" checked={aiEnabled} onChange={(event) => { suggestionEpoch.current += 1; setAiEnabled(event.target.checked); setSuggestions([]); setTargets(Object.fromEntries(movable.map((row) => [row.id, row.knowledge_base_id]))); }} /> 启用 AI 辅助分类</label>
          {aiEnabled && <Button size="sm" variant="outline" disabled={busy} onClick={() => void requestSuggestions()}>获取 AI 建议</Button>}
          <Text fontSize="xs" color="muted">启用 AI 后，所选文件的有界正文片段会发送给当前配置的 Chat 模型服务。AI 只提供建议；逐项确认或修改目标后，点击确认移动才会修改归属。</Text>
          {movable.map((document) => <Box key={document.id} borderTopWidth="1px" borderColor="border" pt="2"><Text fontSize="sm" fontWeight="600">{document.display_name || document.original_filename}</Text><Text fontSize="xs" color="muted">当前：{knowledgeBases.find((row) => row.id === document.knowledge_base_id)?.name}</Text>
            <select className="dd-workspace-select" disabled={busy} aria-label={`目标知识库：${document.display_name || document.original_filename}`} value={targets[document.id] ?? knowledgeBaseId} onChange={(event) => setTargets((current) => ({ ...current, [document.id]: Number(event.target.value) }))}>{knowledgeBases.map((row) => <option key={row.id} value={row.id}>{row.name}</option>)}</select>
            {suggestions.find((row) => row.document_id === document.id)?.reason && <Text fontSize="xs" color="muted">AI 建议：{suggestions.find((row) => row.document_id === document.id)?.reason}</Text>}
          </Box>)}
          <Button size="sm" disabled={busy} onClick={() => void confirmMove()}>确认移动</Button>
        </Flex>}
        {message && <Text role="alert" fontSize="sm" mt="3">{message}</Text>}
      </Dialog.Body><Dialog.Footer><Button size="sm" variant="outline" disabled={busy} onClick={() => setMode(null)}>取消</Button></Dialog.Footer></Dialog.Content></Dialog.Positioner>
    </Dialog.Root>
  </Box>;
}
