import { Box, Flex, IconButton, Text } from "@chakra-ui/react";
import { FolderOpen, Layers3, Menu, MessageSquareText, Search, X } from "lucide-react";
import { useCallback, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { SessionNavigationTarget } from "./session-navigation-context";

export type WorkspacePage = "chat" | "files" | "search";

const pages = [
  { id: "chat", to: "/", label: "Agent 对话", icon: MessageSquareText },
  { id: "files", to: "/files", label: "文件管理", icon: FolderOpen },
  { id: "search", to: "/search", label: "文件检索", icon: Search },
] as const;

interface Props {
  page: WorkspacePage;
  accountLabel: string | null;
  knowledgeBaseControl: ReactNode;
  headerActions: ReactNode;
  children: ReactNode;
}

export function AppShell({ page, accountLabel, knowledgeBaseControl, headerActions, children }: Props) {
  const [mobileNavigationOpen, setMobileNavigationOpen] = useState(false);
  const [sessionTarget, setSessionTarget] = useState<HTMLDivElement | null>(null);
  const bindSessionTarget = useCallback((node: HTMLDivElement | null) => setSessionTarget(node), []);
  const currentPage = pages.find((item) => item.id === page) ?? pages[0];

  const navigation = <>
    <Flex className="dd-brand" align="center" gap="3" h="4.5rem" px="5" flexShrink="0">
      <Flex className="dd-brand-mark" align="center" justify="center" aria-hidden="true"><Layers3 size={20} strokeWidth={2.4} /></Flex>
      <Text fontWeight="800" letterSpacing="-0.045em" fontSize="lg" color="text">DeepDoc</Text>
      <IconButton display={{ base: "inline-flex", lg: "none" }} aria-label="关闭导航" variant="ghost" size="sm" ml="auto" onClick={() => setMobileNavigationOpen(false)}><X size={18} /></IconButton>
    </Flex>
    <Box as="nav" aria-label="主导航" px="3" pt="5">
      <Text className="dd-nav-caption">工作台</Text>
      {pages.map((item) => <NavLink key={item.id} to={item.to} end={item.to === "/"}
        className={({ isActive }) => `dd-nav-link${isActive ? " dd-nav-link-active" : ""}`}
        onClick={() => setMobileNavigationOpen(false)}>
        <item.icon size={18} strokeWidth={page === item.id ? 2.25 : 1.9} aria-hidden="true" />
        <span>{item.label}</span>
      </NavLink>)}
    </Box>
    <Box className="dd-sidebar-sessions" mx="3" mt="6" pt="4" borderTopWidth="1px" borderColor="border" flex="1" minH="0" overflowY="auto" onClickCapture={() => setMobileNavigationOpen(false)}>
      <div ref={bindSessionTarget} />
    </Box>
    <Box mt="auto" p="4">
      <Box className="dd-account-card" p="3" borderRadius="control" bg="surface" borderWidth="1px" borderColor="border">
        <Flex align="center" gap="2" minW="0">
          <Flex className="dd-account-avatar" aria-hidden="true">{accountLabel?.slice(0, 1).toUpperCase() ?? "D"}</Flex>
          <Box minW="0"><Text fontSize="xs" fontWeight="700" color="text">当前账号</Text><Text fontSize="xs" color="muted" truncate title={accountLabel ?? undefined}>{accountLabel ?? "已登录"}</Text></Box>
        </Flex>
      </Box>
    </Box>
  </>;

  return <SessionNavigationTarget.Provider value={sessionTarget}><Flex className="dd-shell" flex="1" minH="0" minW="0" overflow="hidden" bg="background">
    {mobileNavigationOpen && <Box className="dd-mobile-scrim" display={{ base: "block", lg: "none" }} onClick={() => setMobileNavigationOpen(false)} />}
    <Flex as="aside" aria-label="工作台导航" className="dd-shell-sidebar"
      display={{ base: mobileNavigationOpen ? "flex" : "none", lg: "flex" }}
      position={{ base: "fixed", lg: "relative" }} inset={{ base: "0 auto 0 0", lg: "auto" }}
      w={{ base: "min(17rem, 84vw)", lg: "12.5rem" }} flexShrink="0" direction="column"
      zIndex={{ base: "31", lg: "auto" }} bg="navSurface" borderRightWidth="1px" borderColor="border">
      {navigation}
    </Flex>
    <Flex direction="column" flex="1" minW="0" minH="0">
      <Flex as="header" className="dd-shell-header" align="center" justify="space-between" gap="3" h="4.5rem" px={{ base: "4", md: "7" }} flexShrink="0" bg="surface" borderBottomWidth="1px" borderColor="border">
        <Flex align="center" minW="0" gap="3">
          <IconButton display={{ base: "inline-flex", lg: "none" }} aria-label="打开导航" variant="ghost" size="sm" onClick={() => setMobileNavigationOpen(true)}><Menu size={20} /></IconButton>
          <Text color="muted" fontSize="sm" fontWeight="600" display={{ base: "none", md: "block" }}>工作台</Text>
          <Text color="borderStrong" display={{ base: "none", md: "block" }} aria-hidden="true">/</Text>
          <Text color="text" fontSize="sm" fontWeight="700" display={{ base: "none", sm: "block" }} truncate>{currentPage.label}</Text>
        </Flex>
        <Flex align="center" justify="end" minW="0" gap={{ base: "1", sm: "2" }}>
          {knowledgeBaseControl}
          <Box w="1px" h="1.4rem" bg="border" mx="1" display={{ base: "none", sm: "block" }} />
          {headerActions}
        </Flex>
      </Flex>
      <Box className="dd-shell-content" flex="1" minH="0" minW="0" overflow="hidden">{children}</Box>
    </Flex>
  </Flex></SessionNavigationTarget.Provider>;
}
