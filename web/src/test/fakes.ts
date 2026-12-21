/**
 * Test doubles for the browser's network: a `fetch` that answers from a table of
 * routes, and an `EventSource` the test can push events through.
 */
import { vi } from "vitest";
import serverLimits from "./limits.json";
import type { Limits } from "../api/limits";

/**
 * The server's `GET /api/limits`, as `server/tests/test_generation_limits.py` checks it
 * is: every fake answers it unless a test gives its own, as every screen reads it.
 */
export const LIMITS = serverLimits as Limits;

export type Route = { status?: number; body?: unknown; text?: string; headers?: Record<string, string> };
/** A route answers with a `Route`, a `Response`, or a promise of either (one that never settles stands for a slow server). */
export type Routes = Record<string, Route | ((init: RequestInit | undefined) => Route | Response | Promise<Route | Response>)>;

/**
 * Lists a lab with no machine and nothing sent answers, read by the Runs screen and a
 * run's page without contacting any machine: every fake answers them unless a test
 * gives its own, so a screen that reads them looks as it did before fleet sending.
 */
const NOTHING_SENT: Record<string, Route> = {
  "/api/fleet/runs": { body: [] },
  "/api/fleet/sends": { body: [] },
  "/api/fleet/machines": { body: [] },
};

/** Replace `fetch` with one that answers `"METHOD /path"` (or `"/path"` for GET) from `routes`. */
export function fakeFetch(routes: Routes) {
  const mock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const path = url.replace(/^https?:\/\/[^/]+/, "");
    const method = (init?.method ?? "GET").toUpperCase();
    const found = routes[`${method} ${path}`] ?? (method === "GET"
      ? routes[path] ?? (path === "/api/limits" ? { body: LIMITS } : NOTHING_SENT[path]) : undefined);
    if (found === undefined) {
      return jsonResponse(404, { error: { code: "not_in_test", message: `No fake for ${method} ${path}`, hint: null } });
    }
    const answer = typeof found === "function" ? await found(init) : found;
    if (answer instanceof Response) return answer;
    if (answer.text !== undefined) {
      return new Response(answer.text, { status: answer.status ?? 200, headers: answer.headers });
    }
    return jsonResponse(answer.status ?? 200, answer.body ?? null);
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

export function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

/** A response whose body arrives as these chunks (text, or raw bytes), as a stream would. */
export function streamResponse(chunks: (string | Uint8Array)[], status = 200): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(typeof chunk === "string" ? encoder.encode(chunk) : chunk);
      controller.close();
    },
  });
  return new Response(body, { status, headers: { "Content-Type": "text/event-stream" } });
}

/** Every `EventSource` the code under test has opened. */
export const eventSources: FakeEventSource[] = [];

export class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;

  url: string;
  readyState = 0;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onopen: ((event: Event) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    eventSources.push(this);
  }

  /** The connection succeeds (or succeeds again after the browser retried it). */
  open(): void {
    this.readyState = FakeEventSource.OPEN;
    this.onopen?.(new Event("open"));
  }

  /**
   * The connection fails. `retrying`: the browser will try again by itself (a dropped
   * stream); otherwise it gives up for good (the server answered with an error).
   */
  fail({ retrying = false } = {}): void {
    this.readyState = retrying ? FakeEventSource.CONNECTING : FakeEventSource.CLOSED;
    this.onerror?.(new Event("error"));
  }

  /** Deliver one event, as the server's `data: <json>` line would. */
  emit(data: unknown): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(data) }));
  }

  close(): void {
    this.closed = true;
    this.readyState = FakeEventSource.CLOSED;
  }
}

/** Replace `EventSource` with `FakeEventSource`, forgetting earlier instances. */
export function fakeEventSource(): void {
  eventSources.length = 0;
  vi.stubGlobal("EventSource", FakeEventSource);
}
