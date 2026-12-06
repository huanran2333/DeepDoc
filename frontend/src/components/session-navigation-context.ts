import { createContext, useContext } from "react";

export const SessionNavigationTarget = createContext<HTMLDivElement | null>(null);

export function useSessionNavigationTarget() {
  return useContext(SessionNavigationTarget);
}
