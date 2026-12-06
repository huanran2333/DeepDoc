import type { RunEvent, RunStatus } from "./api/types";

export interface ToolActivity {
  callRef: string;
  tool: string;
  status: "running" | "completed" | "failed" | "interrupted";
  input: Record<string, unknown>;
  output: Record<string, unknown>;
  startedAt?: string;
  endedAt?: string;
  elapsedMs: number | null;
}
export interface RunView {
  runId: string;
  seq: number;
  status: RunStatus;
  phase?: string;
  streamedText: string;
  tools: ToolActivity[];
}
const TERMINAL: RunStatus[] = ["completed", "partial_completed", "failed", "cancelled", "interrupted"];
const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

export function emptyRunView(runId: string, status: RunStatus = "pending"): RunView {
  return { runId, seq: 0, status, streamedText: "", tools: [] };
}

/** The same fold consumes durable history rows and live Bearer SSE rows. */
export function applyRunEvent(previous: RunView, event: RunEvent): RunView {
  if (event.run_id !== previous.runId || event.seq <= previous.seq) return previous;
  const payload = record(event.payload);
  const next: RunView = { ...previous, seq: event.seq };
  if (event.type === "text_delta" && typeof payload.text === "string" && !TERMINAL.includes(next.status)) {
    next.streamedText += payload.text;
  } else if (event.type === "run_running") {
    next.status = "running";
  } else if (event.type.startsWith("run_")) {
    const status = event.type.slice(4) as RunStatus;
    if (TERMINAL.includes(status)) {
      next.status = status;
      next.tools = next.tools.map((tool) => tool.status === "running" ? { ...tool, status: "interrupted", endedAt: event.timestamp } : tool);
    }
  } else if (event.type === "progress") {
    const phase = payload.phase;
    if (typeof phase === "string") next.phase = phase;
    const callRef = typeof payload.call_ref === "string" ? payload.call_ref : `unmatched-${event.seq}`;
    const tool = typeof payload.tool === "string" ? payload.tool : "unknown_tool";
    if (phase === "tool_started") {
      next.tools = [...next.tools, { callRef, tool, status: "running", input: record(payload.input),
        output: {}, startedAt: event.timestamp, elapsedMs: null }];
    } else if (phase === "tool_completed" || phase === "tool_failed") {
      const index = next.tools.findIndex((row) => row.callRef === callRef && row.status === "running");
      const completed: ToolActivity = {
        callRef, tool, status: phase === "tool_failed" ? "failed" : "completed",
        input: index >= 0 ? next.tools[index].input : {},
        output: record(payload.output), startedAt: index >= 0 ? next.tools[index].startedAt : undefined,
        endedAt: event.timestamp, elapsedMs: typeof payload.elapsed_ms === "number" ? payload.elapsed_ms : null,
      };
      next.tools = index >= 0 ? next.tools.map((row, at) => at === index ? completed : row) : [...next.tools, completed];
    }
  }
  return next;
}

export function foldRunEvents(runId: string, events: RunEvent[], status: RunStatus = "pending"): RunView {
  const result = [...events].sort((a, b) => a.seq - b.seq).reduce(applyRunEvent, emptyRunView(runId));
  return { ...result, status };
}
