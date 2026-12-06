import { apiRequest, apiRequestWithoutResponse } from "./client";
import type { DocumentResponse } from "./types";

export interface NamedResource { id: number; name: string }
export interface MetadataPatch { display_name?: string | null; category_id?: number | null; tag_ids?: number[] }
export interface MoveItem { document_id: number; source_knowledge_base_id: number; target_knowledge_base_id: number; expected_content_version: number }
export interface MoveResult { document_id: number; status: "moved" | "already_moved" | "failed"; error: string | null }
export interface ClassificationSuggestion { document_id: number; source_knowledge_base_id: number; content_version: number; suggested_knowledge_base_id: number | null; reason: string }

const json = (value: object) => JSON.stringify(value);
const headers = { "Content-Type": "application/json" };

export const listCategories = (token: string) => apiRequest<NamedResource[]>("/document-categories", { token });
export const listTags = (token: string) => apiRequest<NamedResource[]>("/document-tags", { token });
export const createCategory = (token: string, name: string) => apiRequest<NamedResource>("/document-categories", { token, method: "POST", headers, body: json({ name }) });
export const createTag = (token: string, name: string) => apiRequest<NamedResource>("/document-tags", { token, method: "POST", headers, body: json({ name }) });
export const renameCategory = (token: string, id: number, name: string) => apiRequest<NamedResource>(`/document-categories/${id}`, { token, method: "PATCH", headers, body: json({ name }) });
export const renameTag = (token: string, id: number, name: string) => apiRequest<NamedResource>(`/document-tags/${id}`, { token, method: "PATCH", headers, body: json({ name }) });
export const deleteCategory = (token: string, id: number) => apiRequestWithoutResponse(`/document-categories/${id}`, { token, method: "DELETE" });
export const deleteTag = (token: string, id: number) => apiRequestWithoutResponse(`/document-tags/${id}`, { token, method: "DELETE" });
export const patchDocumentMetadata = (token: string, id: number, metadata: MetadataPatch) => apiRequest<DocumentResponse>(`/documents/${id}/metadata`, { token, method: "PATCH", headers, body: json(metadata) });
export const bulkDocumentMetadata = (token: string, ids: number[], metadata: MetadataPatch) => apiRequest<{ updated_document_ids: number[] }>("/documents/metadata/bulk", { token, method: "PATCH", headers, body: json({ document_ids: ids, metadata }) });
export const moveDocuments = (token: string, items: MoveItem[]) => apiRequest<{ results: MoveResult[] }>("/documents/move", { token, method: "POST", headers, body: json({ items }) });
export const suggestClassification = (token: string, ids: number[]) => apiRequest<{ suggestions: ClassificationSuggestion[] }>("/documents/classification/suggest", { token, method: "POST", headers, body: json({ document_ids: ids }) });
