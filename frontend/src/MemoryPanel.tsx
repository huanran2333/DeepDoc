import { Box, Button, Flex, Spinner, Text, VStack } from "@chakra-ui/react";
import { useEffect, useState } from "react";

import { clearMemories, listMemories, type MemoryFile } from "./api/memories";

export function MemoryPanel({ token }: { token: string }) {
  const [files, setFiles] = useState<MemoryFile[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function refresh() {
    setError(null);
    setLoading(true);
    try {
      setFiles((await listMemories(token)).files);
    } catch {
      setError("无法读取长期记忆。");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    void listMemories(token).then((response) => { if (active) setFiles(response.files); })
      .catch(() => { if (active) setError("无法读取长期记忆。"); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [token]);

  async function clear() {
    setBusy(true);
    setError(null);
    try {
      const result = await clearMemories(token);
      setFiles([]);
      setNotice(`已清理 ${result.deleted} 项长期记忆。`);
      setConfirm(false);
    } catch {
      setError("清理失败，请重试。");
    } finally {
      setBusy(false);
    }
  }

  return <Box mt="5" borderTopWidth="1px" pt="4">
    <Flex justify="space-between" align="center"><Text fontWeight="700">长期记忆</Text><Button size="xs" variant="outline" onClick={() => void refresh()}>刷新</Button></Flex>
    <Text fontSize="xs" color="muted" mt="1">仅显示当前账户的记忆文件；清理会删除全部长期记忆，不影响聊天历史。</Text>
    {loading ? <Flex mt="2" gap="2" align="center" role="status"><Spinner size="xs" /> 加载中</Flex>
      : files.length === 0 ? <Text mt="2" fontSize="sm" color="muted">暂无长期记忆。</Text>
        : <VStack align="stretch" mt="2" maxH="12rem" overflowY="auto">{files.map((file) =>
          <Box as="details" key={`${file.active_for_agent}-${file.path}`} borderWidth="1px" p="2"><Box as="summary" fontSize="sm" cursor="pointer">{file.path}{file.active_for_agent === false ? " · 旧记忆，未自动载入 Agent" : ""}</Box>
            <Text mt="2" fontSize="xs" whiteSpace="pre-wrap" overflowWrap="anywhere">{file.content}</Text></Box>)}</VStack>}
    {error && <Text role="alert" color="error" fontSize="sm" mt="2">{error}</Text>}
    {notice && <Text role="status" color="success" fontSize="sm" mt="2">{notice}</Text>}
    {!confirm ? <Button mt="3" size="sm" variant="outline" colorPalette="red" disabled={files.length === 0} onClick={() => setConfirm(true)}>清理全部记忆</Button>
      : <Flex mt="3" gap="2" align="center"><Text fontSize="sm">确认删除当前账户的全部长期记忆？</Text>
        <Button size="sm" variant="outline" onClick={() => setConfirm(false)}>取消</Button>
        <Button size="sm" colorPalette="red" loading={busy} onClick={() => void clear()}>确认清理</Button></Flex>}
  </Box>;
}
