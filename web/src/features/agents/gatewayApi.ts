/**
 * The gateway tab's server calls and shapes (`server/modellab/agents/gateway/routes.py`),
 * as `gatewayFixture.json` records them.
 *
 * Opening the tab reads `GET /api/gateway` (settings, choices, damage, buckets, counts and
 * the worked example) and `GET /api/gateway/requests` (the log): files and memory only.
 * Saving the settings writes `settings.json` and sends nothing. Only a press of a Send
 * button posts to the front door, `POST /api/gateway/chat`, which contacts Ollama on a miss.
 */
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";

export type Outcome = "answered" | "answered_by_fallback" | "cached" | "limited" | "timed_out" | "failed" | "refused_request" | "full";
export type CacheState = "hit" | "miss" | "off" | "skip" | "damaged";
export type AttemptEnd = "ok" | "timed_out" | "not_answering" | "refused" | "server_error" | "too_large" | "bad_reply" | "injected" | "refused_by_lab";
/** Where a line's request came from, read from the socket: null for the lab's own experiments. */
export type From = "this computer" | "network" | null;

export interface RoutedModel { name: string; digest: string }
export interface GatewaySettings {
  v: 1;
  cache: { on: boolean; ttl_seconds: number };
  limit: { capacity: number; refill_seconds: number };
  route: { first: RoutedModel; fallback: RoutedModel | null } | null;
  limits: { attempt_seconds: number; overall_seconds: number };
}

export interface ExampleBody {
  model: string; stream: false; think: boolean;
  messages: { role: "system" | "user" | "assistant"; content: string }[];
  options: { num_ctx: number; num_predict: number; seed: number };
}

export interface GatewayDamage {
  settings: string | null; log: string | null; log_unreadable_lines: number; bodies: string | null; cache: string | null;
  cache_dropped: unknown[];
}

export interface GatewayOverview {
  settings: GatewaySettings;
  choices: { capacity: number[]; refill_seconds: number[]; ttl_seconds: number[]; attempt_seconds: number[]; overall_seconds: number[] };
  damage: GatewayDamage;
  buckets: { caller: string; permits: number }[];
  in_flight: number; busy: number;
  /** The running experiment's record, or null (its shape is phase 4's). */
  experiment: { id: string; kind: string; state: string } | null;
  log: { lines: number; unreadable_lines: number };
  cache: { entries: number };
  storage: { bytes: number | null; kept_bodies: { requests: number; bytes: number } };
  limits: {
    body_bytes: number; messages: number; content_characters: number; context_choices: number[]; num_predict: number;
    callers: number; in_flight: number; min_attempt_seconds: number; reply_bytes: number; cache_entries: number;
    cache_reply_bytes: number; log_lines: number; log_drop: number; kept_bodies: number; kept_bodies_bytes: number;
    burst_sizes: number[]; experiments_kept: number;
  };
  front_door: { path: string; caller_header: string; cache_header: string; reserved_callers: string[]; reply_headers: string[] };
  outcomes: Outcome[];
  example: { body: ExampleBody; check: { number: number } };
}

export interface Attempt {
  n: number; model: string; digest: string; limit_s: number; started_ms: number; ended_ms: number; ended: AttemptEnd;
  status: number | null; wall_ms: number | null;
  usage: { prompt_eval_count: number | null; prompt_eval_cached_count: number | null; eval_count: number | null } | null;
  timings_ns: { total_duration: number | null; load_duration: number | null; prompt_eval_duration: number | null; eval_duration: number | null } | null;
  done_reason: string | null; request_bytes: number | null; response_bytes: number | null;
  request_sha256: string | null; response_sha256: string | null;
}

/** One line of the request log (`gateway/log.py`): never any message or reply text. */
export interface LogLine {
  v: 1; id: string; at: string; caller: string | null; source: "page" | "front_door" | "experiment"; from: From;
  experiment: string | null; key: string | null; outcome: Outcome; status: number; error: string | null;
  model_asked: string | null; model_answered: string | null;
  bucket: { before: number; after: number; capacity: number; refill_seconds: number } | null;
  retry_after: number | null; cache: CacheState | null; gateway_ms: number; check_ms: number | null; lookup_ms: number | null;
  attempts: Attempt[]; check: { rule: { number: number }; passed: boolean } | null; other_ollama_work: boolean;
}

export interface LogPage { requests: LogLine[]; next: string | null; unreadable_lines: number; damage: string | null }
export interface OneRequest { request: LogLine; kept: Record<string, { request: boolean; response: boolean }> }

export const gatewayBase = "/api/gateway";
export const gatewayKey = ["agents", "gateway"] as const;
export const gatewayOverviewKey = [...gatewayKey, "overview"] as const;
export const gatewayRequestsKey = [...gatewayKey, "requests"] as const;
export const gatewayRequestKey = (id: string) => [...gatewayKey, "request", id] as const;

export function useGateway() {
  return useQuery({ networkMode: "always", queryKey: gatewayOverviewKey, queryFn: ({ signal }) => api.get<GatewayOverview>(gatewayBase, { signal }) });
}

export const PAGE_SIZE = 50;

/** The log, newest first, 50 at a time; `caller` and `outcome` filter it on the server. */
export function useGatewayLog(caller: string, outcome: string) {
  return useInfiniteQuery({
    networkMode: "always", queryKey: [...gatewayRequestsKey, caller, outcome], initialPageParam: null as string | null,
    queryFn: ({ signal, pageParam }) => {
      const query = new URLSearchParams({ limit: String(PAGE_SIZE) });
      if (pageParam) query.set("before", pageParam);
      if (caller) query.set("caller", caller);
      if (outcome) query.set("outcome", outcome);
      return api.get<LogPage>(`${gatewayBase}/requests?${query}`, { signal });
    },
    getNextPageParam: last => last.next,
  });
}

/** One line and which attempts' exact bytes are still kept. Reads a file; read when a row's details open. */
export function useGatewayRequest(id: string, enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled, queryKey: gatewayRequestKey(id),
    queryFn: ({ signal }) => api.get<OneRequest>(`${gatewayBase}/requests/${encodeURIComponent(id)}`, { signal }) });
}

export const attemptBytesPath = (id: string, n: number, side: "request" | "response") =>
  `${gatewayBase}/requests/${encodeURIComponent(id)}/attempts/${n}/${side}`;

/** The exact bytes one attempt sent to Ollama or received, while kept, as text. Reads a file. */
export function useAttemptBytes(id: string, n: number, side: "request" | "response", enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled, staleTime: Infinity, queryKey: [...gatewayKey, "bytes", id, n, side],
    queryFn: async ({ signal }) => (await api.getBlob(attemptBytesPath(id, n, side), { signal })).text() });
}

/** Validate and write the settings; contacts nothing. */
export const saveGatewaySettings = (settings: GatewaySettings) => api.put<{ settings: GatewaySettings }>(`${gatewayBase}/settings`, settings);

/** What the front door answered one send, as the page received it. */
export interface Exchange {
  sentText: string; sentBytes: number; status: number; headers: Record<string, string>; text: string; browserMs: number;
}

const SHOWN_HEADERS = ["x-gateway-request", "x-gateway-cache", "x-gateway-model", "x-gateway-attempts", "x-gateway-ms", "x-gateway-log", "retry-after"];

/** Send this exact JSON text through the front door, as caller page, timed by this browser. Contacts Ollama on a miss. */
export async function sendThroughGateway(text: string, now: () => number = () => performance.now()): Promise<Exchange> {
  const started = now();
  const answer = await api.postJsonExchange(`${gatewayBase}/chat`, text);
  const browserMs = now() - started;
  const headers: Record<string, string> = {};
  for (const name of SHOWN_HEADERS) {
    const value = answer.headers.get(name);
    if (value != null) headers[name] = value;
  }
  return { sentText: text, sentBytes: new TextEncoder().encode(text).length, status: answer.status, headers, text: answer.text, browserMs };
}
