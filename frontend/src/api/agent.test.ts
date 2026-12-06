// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { streamRunEvents } from "./agent";

afterEach(() => vi.unstubAllGlobals());

describe("Bearer SSE reader", () => {
  it("reassembles split UTF-8 frames, ignores heartbeats, and skips duplicate seq", async () => {
    const bytes = new TextEncoder().encode(
      ': heartbeat\r\n\r\nid: 2\r\nevent: text_delta\r\ndata: {"run_id":"r","seq":2,"type":"text_delta","timestamp":"now","payload":{"text":"中文"}}\r\n\r\n' +
      'id: 2\n' + 'data: {"run_id":"r","seq":2,"type":"text_delta","timestamp":"now","payload":{"text":"重复"}}\n\n' +
      'id: 3\n' + 'data: {"run_id":"r","seq":3,"type":"run_completed","timestamp":"now","payload":{}}\n\n',
    );
    vi.stubGlobal("fetch", vi.fn(async (_url, init: RequestInit) => {
      expect(new Headers(init.headers).get("Authorization")).toBe("Bearer test-token");
      return new Response(new ReadableStream({
        start(controller) {
          for (let at = 0; at < bytes.length; at += 3) controller.enqueue(bytes.slice(at, at + 3));
          controller.close();
        },
      }), { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }));
    const events = [];
    for await (const event of streamRunEvents("test-token", "r", 1, new AbortController().signal)) events.push(event);
    expect(events.map((item) => [item.seq, item.payload])).toEqual([
      [2, { text: "中文" }], [3, {}],
    ]);
  });
});
