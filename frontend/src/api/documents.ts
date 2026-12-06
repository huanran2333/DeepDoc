import { apiRequest, apiRequestWithoutResponse } from "./client";
import type { DocumentBatchResponse, DocumentPreviewResponse, DocumentProcessing, DocumentResponse, DocumentTextResponse } from "./types";

export function uploadDocumentBatch(token: string, files: File[], knowledgeBaseId: number, idempotencyKey: string): Promise<DocumentBatchResponse> {
  const body = new FormData();
  body.append("knowledge_base_id", String(knowledgeBaseId));
  files.forEach((file) => body.append("files", file));
  return apiRequest<DocumentBatchResponse>("/documents/batches", {
    method: "POST", body, token, headers: { "Idempotency-Key": idempotencyKey },
  });
}

export function getDocumentBatch(token: string, batchId: string, knowledgeBaseId: number, signal?: AbortSignal): Promise<DocumentBatchResponse> {
  return apiRequest<DocumentBatchResponse>(`/documents/batches/${batchId}?knowledge_base_id=${knowledgeBaseId}`, { token, signal });
}

export function getDocumentBatchByKey(token: string, idempotencyKey: string, knowledgeBaseId: number, signal?: AbortSignal): Promise<DocumentBatchResponse> {
  return apiRequest<DocumentBatchResponse>(`/documents/batches/by-key/${encodeURIComponent(idempotencyKey)}?knowledge_base_id=${knowledgeBaseId}`, { token, signal });
}

export function getDocumentPreview(token: string, documentId: number, knowledgeBaseId: number, offset = 0, limit = 60, section?: string, signal?: AbortSignal, contentVersion?: number): Promise<DocumentPreviewResponse> {
  const params = new URLSearchParams({ knowledge_base_id: String(knowledgeBaseId), offset: String(offset), limit: String(limit) });
  if (section !== undefined) params.set("section", section);
  if (contentVersion !== undefined) params.set("content_version", String(contentVersion));
  return apiRequest<DocumentPreviewResponse>(`/documents/${documentId}/preview?${params}`, { token, signal });
}

export function listDocuments(token: string, knowledgeBaseId: number, signal?: AbortSignal): Promise<DocumentResponse[]> {
  return apiRequest<DocumentResponse[]>(`/documents?knowledge_base_id=${knowledgeBaseId}`, { token, signal });
}

export function uploadDocument(token: string, file: File, knowledgeBaseId: number, idempotencyKey: string = crypto.randomUUID()): Promise<DocumentResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("knowledge_base_id", String(knowledgeBaseId));
  return apiRequest<DocumentResponse>("/documents", {
    method: "POST",
    body: formData,
    token,
    headers: { "Idempotency-Key": idempotencyKey },
  });
}

export function getDocumentProcessing(token: string, documentId: number): Promise<DocumentProcessing[]> {
  return apiRequest<DocumentProcessing[]>(`/documents/${documentId}/processing`, { token });
}

export function retryDocument(token: string, documentId: number): Promise<DocumentResponse> {
  return apiRequest<DocumentResponse>(`/documents/${documentId}/retry`, {
    method: "POST", token, headers: { "Idempotency-Key": crypto.randomUUID() },
  });
}

export function reindexDocument(token: string, documentId: number): Promise<DocumentResponse> {
  return apiRequest<DocumentResponse>(`/documents/${documentId}/reindex`, {
    method: "POST", token, headers: { "Idempotency-Key": crypto.randomUUID() },
  });
}

export function getDocumentText(token: string, documentId: number): Promise<DocumentTextResponse> {
  return apiRequest<DocumentTextResponse>(`/documents/${documentId}/text`, { token });
}

export function getDocument(token: string, documentId: number): Promise<DocumentResponse> {
  return apiRequest<DocumentResponse>(`/documents/${documentId}`, { token });
}

export function deleteDocument(token: string, documentId: number): Promise<void> {
  return apiRequestWithoutResponse(`/documents/${documentId}`, { method: "DELETE", token });
}
