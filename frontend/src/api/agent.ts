import { apiBaseUrl, apiRequest, ApiError } from "./client";
import type { EvidenceDetail, RunDetail, RunEvent, RunSubmitResponse, SessionHistory } from "./types";

export function submitRun(token: string, request: { session_id: number; knowledge_base_id: number; content: string; idempotency_key: string; selected_document_ids?: number[] | null; selected_skill?: string | null }): Promise<RunSubmitResponse> {
  return apiRequest("/agent/runs", { method: "POST", token, headers: { "Content-Type": "application/json" }, body: JSON.stringify(request) });
}
export function getAgentModelInfo(token: string): Promise<{ name: string }> {
  return apiRequest("/agent/model", { token });
}
export function getRun(token: string, runId: string): Promise<RunDetail> {
  return apiRequest(`/agent/runs/${encodeURIComponent(runId)}`, { token });
}
export function cancelRun(token: string, runId: string): Promise<{ status: string; cancel_requested: boolean }> {
  return apiRequest(`/agent/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST", token });
}
export async function downloadRun(token: string, runId: string, format: "md" | "csv"): Promise<void> {
  const response = await fetch(`${apiBaseUrl}/agent/runs/${encodeURIComponent(runId)}/export?format=${format}`, {
    headers: { Authorization: `Bearer ${token}` }, cache: "no-store",
  });
  if (!response.ok) {
    const error = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new ApiError(response.status, error.detail ?? "无法导出回答");
  }
  const url = URL.createObjectURL(await response.blob());
  try {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `deepdoc-${runId}.${format}`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
  } finally { setTimeout(() => URL.revokeObjectURL(url), 0); }
}
export function getSessionHistory(token: string, sessionId: number): Promise<SessionHistory> {
  return apiRequest(`/chat/sessions/${sessionId}/history`, { token });
}
export function getEvidence(token: string, evidenceId: string): Promise<EvidenceDetail> {
  return apiRequest(`/agent/evidence/${encodeURIComponent(evidenceId)}`, { token });
}
export async function getDocumentBlob(token: string, documentId: number, signal?: AbortSignal,
                                      expected?: { knowledgeBaseId: number; contentVersion: number }): Promise<Blob> {
  const params = expected ? `?${new URLSearchParams({ knowledge_base_id: String(expected.knowledgeBaseId),
    content_version: String(expected.contentVersion) })}` : "";
  const response = await fetch(`${apiBaseUrl}/documents/${documentId}/file${params}`, {
    headers: { Authorization: `Bearer ${token}` }, signal, cache: "no-store",
  });
  if (!response.ok) throw new ApiError(response.status, "Original file is unavailable or its version changed");
  return response.blob();
}

/** Parse arbitrary UTF-8 byte boundaries, including split data lines and heartbeats. */
export async function* streamRunEvents(
  token: string, runId: string, afterSeq: number, signal: AbortSignal,
): AsyncGenerator<RunEvent> {
  const response = await fetch(`${apiBaseUrl}/agent/runs/${encodeURIComponent(runId)}/events?after_seq=${afterSeq}`, {
    headers: { Authorization: `Bearer ${token}`, Accept: "text/event-stream" },
    signal, cache: "no-store",
  });
  if (!response.ok) throw new ApiError(response.status, "Unable to connect to the Run event stream");
  if (!response.body) throw new Error("Run event stream has no body");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
      buffer = buffer.replace(/\r\n/g, "\n");
      let boundary: number;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const data = frame.split("\n").filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart()).join("\n");
        if (!data) continue;
        const event = JSON.parse(data) as RunEvent;
        if (event.run_id === runId && Number.isSafeInteger(event.seq) && event.seq > afterSeq) {
          afterSeq = event.seq;
          yield event;
        }
      }
      if (done) return;
    }
  } finally {
    reader.releaseLock();
  }
}
