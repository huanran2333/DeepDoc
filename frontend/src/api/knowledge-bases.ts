import { apiRequest, apiRequestWithoutResponse } from "./client";
import type { KnowledgeBaseResponse } from "./types";

export function listKnowledgeBases(token: string): Promise<KnowledgeBaseResponse[]> {
  return apiRequest<KnowledgeBaseResponse[]>("/knowledge-bases", { token });
}

export function createKnowledgeBase(token: string, name: string): Promise<KnowledgeBaseResponse> {
  return apiRequest<KnowledgeBaseResponse>("/knowledge-bases", {
    method: "POST", token, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function renameKnowledgeBase(token: string, id: number, name: string): Promise<KnowledgeBaseResponse> {
  return apiRequest<KnowledgeBaseResponse>(`/knowledge-bases/${id}`, {
    method: "PATCH", token, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export function deleteKnowledgeBase(token: string, id: number): Promise<void> {
  return apiRequestWithoutResponse(`/knowledge-bases/${id}`, { method: "DELETE", token });
}
