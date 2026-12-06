import { apiRequest } from "./client";

export interface SearchHit {
  document_id: number;
  knowledge_base_id: number;
  knowledge_base_name: string;
  title: string;
  content_type: string;
  content_version: number;
  snippet: string;
  start_char: number;
  end_char: number;
  locator: { status?: string; locations?: Record<string, unknown>[]; source_unit_order?: number } | null;
  score: number | null;
  preview_available: boolean;
}

export interface SearchResponse {
  results: SearchHit[];
  query_mode: "keyword" | "semantic";
  score_kind: "cosine_distance" | null;
  has_more: boolean;
  next_cursor: string | null;
  window_exhausted: boolean;
}

export interface TextRange {
  document_id: number;
  knowledge_base_id: number;
  content_version: number;
  start_char: number;
  text: string;
  has_more: boolean;
  next_start_char: number | null;
}

export function searchDocuments(token: string, kb: number, query: string, mode: "keyword" | "semantic", cursor: string | null, signal?: AbortSignal) {
  return apiRequest<SearchResponse>(`/knowledge-bases/${kb}/search`, {
    token, method: "POST", signal, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, mode, limit: 20, cursor }),
  });
}

export interface ScopedSearchOptions {
  scope: "current" | "all";
  knowledge_base_id: number | null;
  category_id: number | null;
  tag_ids: number[];
}

export function searchDocumentsScoped(token: string, query: string, mode: "keyword" | "semantic",
                                      cursor: string | null, options: ScopedSearchOptions, signal?: AbortSignal) {
  return apiRequest<SearchResponse>("/document-search", {
    token, method: "POST", signal, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, mode, limit: 20, cursor, ...options }),
  });
}

export function readTextRange(token: string, kb: number, hit: SearchHit, start: number, signal?: AbortSignal) {
  const params = new URLSearchParams({ knowledge_base_id: String(kb), content_version: String(hit.content_version),
    start_char: String(start), max_chars: "4000" });
  return apiRequest<TextRange>(`/documents/${hit.document_id}/text-range?${params}`, { token, signal });
}
