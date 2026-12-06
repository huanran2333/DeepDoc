import { apiRequest } from "./client";

export interface MemoryFile { path: string; content: string; active_for_agent?: boolean }
export function listMemories(token: string): Promise<{ files: MemoryFile[] }> {
  return apiRequest("/memories", { token });
}
export function clearMemories(token: string): Promise<{ deleted: number }> {
  return apiRequest("/memories", { method: "DELETE", token });
}
