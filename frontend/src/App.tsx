import { Box, Button, Card, Dialog, Flex, Heading, IconButton, Input, Menu, Spinner, Text, VStack } from "@chakra-ui/react";
import { ChevronDown, LogOut, Moon, Plus, Settings, Sun } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useLocation } from "react-router-dom";
import { useEffect, useEffectEvent, useState, type FormEvent } from "react";

import { ChatWorkspace } from "./ChatWorkspace";
import { DocumentLibrary } from "./DocumentLibrary";
import { DocumentSearchPage } from "./DocumentSearchPage";
import { MemoryPanel } from "./MemoryPanel";
import { AppShell, type WorkspacePage } from "./components/AppShell";
import { ApiError, isUnauthorized } from "./api/client";
import { createKnowledgeBase, deleteKnowledgeBase, listKnowledgeBases, renameKnowledgeBase } from "./api/knowledge-bases";
import type { KnowledgeBaseResponse } from "./api/types";
import { useAuth } from "./use-auth";
import { useColorMode } from "./use-color-mode";

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof ApiError ? error.message : fallback;
}

function AuthScreen() {
  const { login, register } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      await (mode === "login" ? login({ email, password }) : register({ email, password }));
    } catch (requestError) {
      setError(errorMessage(requestError, "Unable to sign in. Check that the backend is running."));
    } finally {
      setSubmitting(false);
    }
  }

  return <Flex flex="1" align="center" justify="center" px="5" py="12">
    <Card.Root w="full" maxW="26rem" borderColor="border" bg="surface" boxShadow="sm">
      <Card.Body gap="6">
        <VStack align="start" gap="2">
          <Text color="secondary" fontSize="sm" fontWeight="700" textTransform="uppercase">DeepDoc</Text>
          <Heading fontFamily="heading" fontSize="3xl" fontWeight="700">{mode === "login" ? "欢迎回来" : "创建工作空间"}</Heading>
          <Text color="muted">登录后管理文档、知识库和对话。</Text>
        </VStack>
        <form onSubmit={(event) => void submit(event)}>
          <VStack align="stretch" gap="4">
            <Box><Text asChild display="block" mb="1.5" fontSize="sm" fontWeight="600"><label htmlFor="email">Email address</label></Text><Input id="email" type="email" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required /></Box>
            <Box><Text asChild display="block" mb="1.5" fontSize="sm" fontWeight="600"><label htmlFor="password">Password</label></Text><Input id="password" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} value={password} onChange={(event) => setPassword(event.target.value)} minLength={8} required /></Box>
            {error && <Text role="alert" color="error" fontSize="sm">{error}</Text>}
            <Button type="submit" colorPalette="blue" loading={submitting}>{mode === "login" ? "登录" : "注册"}</Button>
          </VStack>
        </form>
        <Button alignSelf="start" variant="plain" color="primary" size="sm" onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(null); }}>
          {mode === "login" ? "创建账号" : "返回登录"}
        </Button>
      </Card.Body>
    </Card.Root>
  </Flex>;
}

function pageFromPath(pathname: string): WorkspacePage {
  if (pathname === "/files") return "files";
  if (pathname === "/search") return "search";
  return "chat";
}

function WorkspaceShell() {
  const navigate = useNavigate();
  const { token, user, logout } = useAuth();
  const pathname = useLocation().pathname;
  const page = pageFromPath(pathname);
  useEffect(() => { if (pathname === "/artifacts") navigate("/", { replace: true }); }, [navigate, pathname]);
  const { colorMode, toggleColorMode } = useColorMode();
  const [knowledgeBases, setKnowledgeBases] = useState<KnowledgeBaseResponse[]>([]);
  const [selectedKnowledgeBaseId, setSelectedKnowledgeBaseId] = useState<number | null>(null);
  const [compareRequest, setCompareRequest] = useState<{ id: number; knowledgeBaseId: number; documents: { id: number; name: string }[] } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [action, setAction] = useState<"create" | "rename" | "delete" | null>(null);
  const [name, setName] = useState("");
  const [actionError, setActionError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const handleUnauthorized = useEffectEvent(logout);
  const selectedKnowledgeBase = knowledgeBases.find((kb) => kb.id === selectedKnowledgeBaseId) ?? null;

  useEffect(() => {
    if (!token) return;
    const controller = new AbortController();
    void listKnowledgeBases(token)
      .then((rows) => {
        if (controller.signal.aborted) return;
        setKnowledgeBases(rows);
        setSelectedKnowledgeBaseId((current) => rows.some((kb) => kb.id === current) ? current : (rows.find((kb) => kb.is_default) ?? rows[0])?.id ?? null);
      })
      .catch((requestError: unknown) => {
        if (controller.signal.aborted) return;
        if (isUnauthorized(requestError)) handleUnauthorized();
        else setError(errorMessage(requestError, "Unable to load knowledge bases."));
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [token]);

  function openAction(nextAction: "create" | "rename" | "delete") {
    setName(nextAction === "rename" ? selectedKnowledgeBase?.name ?? "" : "");
    setActionError(null);
    setAction(nextAction);
  }

  async function submitAction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!token || !action || saving) return;
    setSaving(true);
    setActionError(null);
    try {
      if (action === "create") {
        const created = await createKnowledgeBase(token, name.trim());
        setKnowledgeBases((rows) => [...rows, created]);
        setSelectedKnowledgeBaseId(created.id);
      } else if (selectedKnowledgeBase) {
        if (action === "rename") {
          const renamed = await renameKnowledgeBase(token, selectedKnowledgeBase.id, name.trim());
          setKnowledgeBases((rows) => rows.map((kb) => kb.id === renamed.id ? renamed : kb));
        } else {
          await deleteKnowledgeBase(token, selectedKnowledgeBase.id);
          const remaining = knowledgeBases.filter((kb) => kb.id !== selectedKnowledgeBase.id);
          setKnowledgeBases(remaining);
          setSelectedKnowledgeBaseId((remaining.find((kb) => kb.is_default) ?? remaining[0])?.id ?? null);
        }
      }
      setAction(null);
    } catch (requestError) {
      if (isUnauthorized(requestError)) logout();
      else setActionError(errorMessage(requestError, "Unable to update knowledge base."));
    } finally {
      setSaving(false);
    }
  }

  return <>
    <AppShell page={page} accountLabel={user?.email ?? null} knowledgeBaseControl={
        <Menu.Root>
          <Menu.Trigger asChild><Button title="切换当前知识库" variant="outline" size="sm" minW="0" maxW={{ base: "8.5rem", sm: "14rem", md: "18rem" }} disabled={loading || knowledgeBases.length === 0}><Text truncate>{selectedKnowledgeBase?.name ?? "选择知识库"}</Text><ChevronDown size={15} /></Button></Menu.Trigger>
          <Menu.Positioner><Menu.Content>{knowledgeBases.map((kb) => <Menu.Item key={kb.id} value={String(kb.id)} onClick={() => setSelectedKnowledgeBaseId(kb.id)}>{kb.name}{kb.is_default ? " (default)" : ""}</Menu.Item>)}</Menu.Content></Menu.Positioner>
        </Menu.Root>} headerActions={<>
        <IconButton aria-label="Settings" title="设置" size="sm" variant="ghost" onClick={() => setSettingsOpen(true)}><Settings size={18} /></IconButton>
        <IconButton aria-label={`Switch to ${colorMode === "light" ? "dark" : "light"} mode`} size="sm" variant="ghost" onClick={toggleColorMode}>{colorMode === "light" ? <Moon size={18} /> : <Sun size={18} />}</IconButton>
        <IconButton aria-label="Sign out" title="退出登录" size="sm" variant="ghost" onClick={logout}><LogOut size={18} /></IconButton>
      </>}>
      {error && <Text role="alert" color="error" px="5" py="2">{error}</Text>}
      <Flex h="full" minH="0" display={page === "chat" ? "flex" : "none"}>
        <ChatWorkspace knowledgeBaseId={selectedKnowledgeBaseId} knowledgeBaseName={selectedKnowledgeBase?.name ?? null} compareRequest={compareRequest} />
      </Flex>
      {page === "files" && <Box h="full" overflowY="auto" px={{ base: "4", md: "8" }} py={{ base: "6", md: "8" }}><Box maxW="75rem" mx="auto"><DocumentLibrary key={selectedKnowledgeBaseId ?? "none"} knowledgeBaseId={selectedKnowledgeBaseId} knowledgeBaseName={selectedKnowledgeBase?.name ?? null} knowledgeBases={knowledgeBases} onCompare={(documents) => { if (selectedKnowledgeBaseId === null) return; setCompareRequest({ id: Date.now(), knowledgeBaseId: selectedKnowledgeBaseId, documents }); navigate("/"); }} /></Box></Box>}
      {page === "search" && token && <DocumentSearchPage key={selectedKnowledgeBaseId ?? "none"} token={token} knowledgeBaseId={selectedKnowledgeBaseId} knowledgeBaseName={selectedKnowledgeBase?.name ?? null} />}
    </AppShell>
    <Dialog.Root open={settingsOpen} onOpenChange={(details) => setSettingsOpen(details.open)} placement="center">
      <Dialog.Backdrop /><Dialog.Positioner px="4"><Dialog.Content maxW="28rem" bg="surface">
        <Dialog.Header><Dialog.Title>Workspace settings</Dialog.Title></Dialog.Header>
        <Dialog.Body><Text fontSize="sm" color="muted">Signed in as {user?.email}</Text><Text mt="5" fontWeight="700">Knowledge bases</Text>
          <VStack align="stretch" mt="3" gap="2">
            <Button variant="outline" onClick={() => { setSettingsOpen(false); openAction("create"); }}><Plus size={16} /> Create knowledge base</Button>
            <Button variant="outline" disabled={!selectedKnowledgeBase} onClick={() => { setSettingsOpen(false); openAction("rename"); }}>Rename current knowledge base</Button>
            <Button variant="outline" colorPalette="red" disabled={!selectedKnowledgeBase || selectedKnowledgeBase.is_default} onClick={() => { setSettingsOpen(false); openAction("delete"); }}>Delete current knowledge base</Button>
          </VStack>
          <Text mt="3" color="muted" fontSize="xs">Only an empty, non-default knowledge base can be deleted.</Text>
          {settingsOpen && token && <MemoryPanel token={token} />}
        </Dialog.Body><Dialog.Footer><Button variant="outline" onClick={() => setSettingsOpen(false)}>Close</Button></Dialog.Footer>
      </Dialog.Content></Dialog.Positioner>
    </Dialog.Root>
    <Dialog.Root open={action !== null} onOpenChange={(details) => { if (!details.open && !saving) setAction(null); }} placement="center">
      <Dialog.Backdrop /><Dialog.Positioner px="4"><Dialog.Content maxW="28rem" bg="surface">
        <Dialog.Header><Dialog.Title>{action === "create" ? "Create knowledge base" : action === "rename" ? "Rename knowledge base" : "Delete knowledge base?"}</Dialog.Title></Dialog.Header>
        <form onSubmit={(event) => void submitAction(event)}>
          <Dialog.Body>
            {action === "delete" ? <Text>Delete {selectedKnowledgeBase?.name}? This cannot be undone.</Text>
              : <><Text asChild display="block" mb="1" fontSize="sm"><label htmlFor="knowledge-base-name">Name</label></Text><Input id="knowledge-base-name" value={name} maxLength={120} onChange={(event) => setName(event.target.value)} autoFocus required /></>}
            {actionError && <Text mt="2" role="alert" color="error">{actionError}</Text>}
          </Dialog.Body>
          <Dialog.Footer><Button type="button" variant="outline" disabled={saving} onClick={() => setAction(null)}>Cancel</Button><Button type="submit" colorPalette={action === "delete" ? "red" : "blue"} disabled={saving || (action !== "delete" && !name.trim())} loading={saving}>{action === "delete" ? "Delete" : "Save"}</Button></Dialog.Footer>
        </form>
      </Dialog.Content></Dialog.Positioner>
    </Dialog.Root>
  </>;
}

export function App() {
  const { isLoading, user } = useAuth();
  return <Flex h="100dvh" direction="column" bg="background" overflow="hidden">
    {isLoading ? <Flex flex="1" align="center" justify="center" role="status"><Spinner size="sm" /> Restoring your session</Flex>
      : user ? <WorkspaceShell /> : <AuthScreen />}
  </Flex>;
}
