/**
 * The MCP and code mode tab's server calls and shapes (`server/modellab/agents/mcp_routes.py`,
 * `mcp_runs.py`, `mcp_tools.py`, `code_mode/pattern.py`).
 *
 * Opening the tab reads `GET /api/agents/mcp` (tasks, methods, limits, which sources can be
 * used) and `GET /api/agents/mcp/compare` (figures from saved runs): files only. Listing the
 * tools is a POST pressed by the person; it sends `tools/list` to the lab's own MCP handler
 * in process and nothing to a model.
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { Check, RunRecord, Step, Verdict } from "./api";

export type McpSource = "practice" | "lab";
export type McpMethod = "tool_loop" | "code_mode";
export type ProgramState = "running" | "done" | "refused" | "not_called" | "limit" | "error" | "crashed" | "stopped" | "no_program";

export interface McpTask {
  id: string; title: string; question: string; needs: string; why: string; rule: string;
  fewest_calls: Record<McpMethod, number>; fewest_note: string;
  check: { number?: number; text?: string[] } | null; unanswerable: string | null;
  needs_calls: { tool: string; arguments: Record<string, unknown> }[];
}

export interface McpOverview {
  tasks: McpTask[];
  methods: Record<McpMethod, { title: string; short: string }>;
  system: string;
  verdicts: Record<Verdict, string>;
  code_mode: { rules: string; subset: string; extraction: string; limits: Record<string, number>;
    /** The operating system's limits on the program's process (`code_mode/host.py`); memory is set on Linux only. */
    process: { cpu_seconds: number; memory_bytes: number } };
  limits: { repeats: number; budget: number; max_reply_bytes: number; max_result_chars: number };
  sources: Record<McpSource, boolean>;
}

/** One entry of a `tools/list` reply, as the server sent it. */
export interface McpToolEntry {
  name: string; title?: string; description?: string;
  inputSchema: { type?: string; properties?: Record<string, { type?: string | string[]; description?: string }>; required?: string[] };
  outputSchema?: Record<string, unknown>; annotations?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface McpListed {
  source: McpSource; status: number; headers: Record<string, string>;
  request: string; response: string; request_bytes: number; response_bytes: number;
  error: { kind: "protocol" | "bad_reply"; code: number | null; message: string } | null;
  tools: McpToolEntry[];
  ollama_tools: { type: "function"; function: { name: string; description: string; parameters: unknown } }[];
  interface: string | null;
}

/** One saved MCP exchange of a run (`mcp_tools.McpTools._keep`); its bytes are read from the side route. */
export interface McpExchangeEntry {
  n: number; method: "tools/list" | "tools/call"; tool: string | null; at_ms: number; ms: number; status: number;
  headers: Record<string, string>; request_bytes: number; request_sha256: string; response_bytes: number; response_sha256: string;
  error: McpListed["error"]; is_error: boolean | null;
}

export type Capped = { reply_bytes: number; limit: number } | { text_chars: number; sent_chars: number; limit: number };

export type McpToolStep = Omit<Extract<Step, { kind: "tool" }>, "source"> & {
  mcp?: number | null; capped?: Capped | null; round?: number; source: "native" | "text" | "fixed" | "approved" | "program";
};

/** A program step of a code-mode run (`code_mode/pattern.py code_mode`). */
export interface ProgramStep {
  kind: "program"; call: number; round: number | null; state: ProgramState; source: string | null;
  blocks: number; unclosed: boolean; printed?: string; calls?: number[]; answered?: number; steps?: number;
  refusal?: { line: number | null; column: number | null; construct: string; message: string } | null;
  limit?: string | null; message?: string | null; line?: number | null; wall_ms?: number;
  enforced?: { cpu: boolean; memory: boolean }; sent?: string | null; capped?: Capped | null; unfinished_calls?: number;
}

export type McpStep = Step | McpToolStep | ProgramStep;

export interface McpTotals {
  model_calls: number; tool_requests?: number; refused?: number; prompt_tokens: number; output_tokens: number; wall_ms: number;
  mcp_calls?: number; programs?: number; program_steps?: number; refusals?: number; not_called?: number; limits?: number;
  program_errors?: number; crashes?: number; no_program?: boolean;
}

export type McpRecord = Omit<RunRecord, "steps" | "check" | "totals" | "pattern"> & {
  pattern: McpMethod; steps: McpStep[]; totals?: McpTotals;
  check: (Check & { trajectory?: { needed: McpTask["needs_calls"]; missing: McpTask["needs_calls"] } }) | null;
  settings: RunRecord["settings"] & { source?: McpSource };
  holds_lab_records?: boolean;
  mcp?: { source: McpSource; server: { name?: string; title?: string; version?: string } | null; tools: string[]; exchanges: McpExchangeEntry[] };
  code_mode?: { interface: string; subset: string; rules: string; extraction: string; rounds: number };
};

/** Median, least, most and total of one figure over a comparison row's runs (all null with no runs). */
export interface Figure { median: number | null; min: number | null; max: number | null; total: number | null }

export interface CompareRow {
  task_id: string; method: McpMethod; model: string; digest: string | null; source: McpSource;
  settings: Record<string, unknown>; runs: number; passed: number; not_checked: number; all_passed: boolean | null;
  seeds: number[]; batches: number; run_ids: string[];
  /** `left_running`: saved as running by a lab that stopped during the run; absent from replies saved before 29 December 2026. */
  left_out: { running: number; left_running?: number; stopped: number; failed: number }; left_out_total: number;
  model_calls: Figure; mcp_calls: Figure; prompt_tokens: Figure; output_tokens: Figure; unreported_calls: number; wall_ms: Figure;
  code_mode: { programs: Figure; program_steps: Figure; refusals: number; not_called: number; limits: number; program_errors: number;
    crashes: number; no_program: number } | null;
}

export interface Compare {
  rows: CompareRow[];
  fewest_calls: Record<string, Record<McpMethod, number> & { note: string }>;
  labels: Record<string, { label: string; how: string }>;
  caveat: string;
}

const base = "/api/agents/mcp";
export const mcpOverviewKey = ["agents", "mcp", "overview"] as const;
export const mcpCompareKey = ["agents", "mcp", "compare"] as const;

export function useMcpOverview() {
  return useQuery({ networkMode: "always", queryKey: mcpOverviewKey, queryFn: ({ signal }) => api.get<McpOverview>(base, { signal }) });
}

export function useMcpCompare() {
  return useQuery({ networkMode: "always", queryKey: mcpCompareKey, queryFn: ({ signal }) => api.get<Compare>(`${base}/compare`, { signal }) });
}

/** `tools/list` to the chosen server, in process: the exact bytes both ways and what they become. */
export const listTools = (source: McpSource) => api.post<McpListed>(`${base}/list`, { source });

/** Where one saved MCP exchange's exact bytes are served. */
export const mcpBytesPath = (runId: string, n: number, side: "request" | "response") => `/api/agents/runs/${runId}/mcp/${n}/${side}`;

/** The exact bytes of one saved MCP exchange, as text. Reads a saved file, checked against its hash; calls nothing. */
export function useMcpBytes(runId: string, n: number, side: "request" | "response", enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled, staleTime: Infinity, queryKey: ["agents", "mcp", "bytes", runId, n, side],
    queryFn: async ({ signal }) => (await api.getBlob(mcpBytesPath(runId, n, side), { signal })).text() });
}

export const isProgram = (step: McpStep): step is ProgramStep => step.kind === "program";
export const isTool = (step: McpStep): step is McpToolStep => step.kind === "tool";
