/** The agents lab's server calls and the shapes they return (`server/modellab/agents`). */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { ContextView } from "../outpostChat/types";

export type PatternId = "fixed" | "tool_loop" | "react" | "plan_execute";
export type Verdict = "ran" | "unknown_tool" | "bad_arguments" | "refused" | "tool_error";
export type EndReason = "answer" | "call_budget" | "context" | "invalid_output" | "ollama_error" | "stopped";
export interface Check { passed: boolean; reasons?: string[]; rule: string }
export interface Rule { number?: number; text?: string[]; forbid_calls?: { tool: string; arguments: Record<string, string> }[] }

export interface Task {
  id: string; title: string; question: string; needs: string; expected: string; check: Rule; why: string; rule: string;
  fixed_steps: { tool: string; arguments: Record<string, string> }[];
}
export interface TeamTask { id: string; title: string; question: string; why: string;
  parts: { question: string; expected: string; check: Rule }[] }
export interface ToolDefinition { type: "function"; function: { name: string; description: string;
  parameters: { type: "object"; required: string[]; properties: Record<string, { type: string; description: string; enum?: string[] }> } } }

export interface Settings { num_ctx: number; budget: number; overflow: "refuse" | "cut"; num_predict: number; think: boolean; seed: number }
export interface Totals { model_calls: number; tool_requests?: number; refused?: number; repeats?: number;
  prompt_tokens: number; output_tokens: number; wall_ms: number }

export interface RunSummary {
  id: string; group: string; repeat: number; of: number; kind: "pattern" | "team"; pattern: PatternId | "team";
  created_at: string; state: "running" | "complete" | "stopped" | "failed"; ended: EndReason | null; settings: Settings;
  totals: Totals | null; task_id: string; model: string; passed: boolean | null;
  judge_model?: string | null; judge_agreed?: number; judge_compared?: number; single_passed?: boolean;
}

export interface Call {
  n: number; role: string; model: string; started_ms: number; ended_ms: number | null; messages: number; tools: number;
  state: "sent" | "complete" | "failed"; wall_ms?: number; status?: number; error?: string | null;
  request_sha256?: string; request_bytes?: number; response_sha256?: string; response_bytes?: number;
  done_reason?: string | null;
  usage?: { prompt_eval_count: number | null; prompt_eval_cached_count: number | null; eval_count: number | null };
  timings_ns?: Record<string, number | null>;
  reply?: { content: string; thinking: string; tool_calls: { function?: { name?: string; arguments?: unknown } }[] };
}

export type Step =
  | { kind: "model_call"; call: number; role: string }
  | { kind: "tool"; call: number | null; role: string; tool: string; arguments: unknown; source: "native" | "text" | "fixed";
      repeat: boolean; at_ms: number; verdict: Verdict; result?: unknown; error?: string; content: string }
  | { kind: "parse_error"; call: number; role: string; error: string }
  | { kind: "plan"; call: number; role: string; items: string[] | null; valid: boolean };

export interface Worker { index: number; question: string; role: string; answer: string | null; ended: EndReason;
  detail: string | null; started_ms: number; ended_ms: number }
export interface Agreement { index: number; matched_part: string; code_passed: boolean; judge_correct: boolean | null;
  judge_reason: string | null; agree: boolean | null }
export interface Team {
  plan: { call: number; questions: string[] | null; valid: boolean } | null;
  workers: Worker[];
  gathered: { text: string; checks: Check[] } | null;
  judge: { model: string; call: number; valid: boolean; verdicts: Record<string, { correct: boolean; reason: string }>;
    agreement: Agreement[] } | null;
  single: { answer: string | null; ended: EndReason; detail?: string; checks: Check[] } | null;
}

export interface RunRecord {
  version: number; id: string; group: string; repeat: number; of: number; kind: "pattern" | "team"; pattern: PatternId | "team";
  created_at: string; state: RunSummary["state"]; ended: EndReason | null; ended_detail: string | null;
  error?: { code: string; message: string; hint: string | null } | null;
  task: Task | TeamTask; model: { name: string; digest: string }; settings: Settings;
  calls: Call[]; steps: Step[]; answer: string | null; check: Check | null; totals?: Totals; team?: Team;
}

export interface Active {
  group: string; kind: "pattern" | "team"; task_id: string; pattern: PatternId | null; model: string;
  state: "running" | "stopping" | "complete" | "stopped" | "failed"; done: number; total: number; run_ids: string[];
  error: { code: string; message: string; hint: string | null } | null; current: string | null;
  live?: { calls: number; steps: Step[] } | null;
}

export interface Overview {
  tasks: Task[]; team_task: TeamTask; tools: ToolDefinition[]; verdicts: Record<Verdict, string>;
  patterns: Record<PatternId, { title: string; short: string }>; end_reasons: Record<EndReason, string>;
  react_prompt: string; judge_rubric: string;
  limits: { repeats: number; context_choices: number[]; num_predict: number; max_calls: number; max_workers: number };
  notes: Record<string, string>; private_keys: string[]; files: string[];
  runs: RunSummary[]; runs_total: number; active: Active | null;
}

export interface InstalledModel { name: string; digest: string; size: number | null; parameter_size: string | null;
  quantization: string | null; capabilities: string[]; tools: boolean }
export interface Connection { address: string; version: string | null; local_only_attested: boolean; models: InstalledModel[] }

export interface AgentContext extends Omit<ContextView, "request_sha256" | "exchange_state" | "stop_reason" | "source_revision" | "recorded_digest"> {
  call: Call; messages: number; dropped: boolean;
}

export interface StartBody {
  kind: "pattern" | "team"; task_id?: string; pattern?: PatternId | null; model: string; digest: string; judge_model?: string | null;
  repeats: number; num_ctx: number; budget: number; overflow: "refuse" | "cut";
}

const base = "/api/agents";
export const overviewKey = ["agents", "overview"] as const;

export function useOverview() {
  return useQuery({ networkMode: "always", queryKey: overviewKey, queryFn: ({ signal }) => api.get<Overview>(base, { signal }),
    refetchInterval: ({ state }) => state.data?.active && ["running", "stopping"].includes(state.data.active.state) ? 700 : false });
}

export function useRun(id: string | undefined) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id, queryKey: ["agents", "run", id],
    queryFn: ({ signal }) => api.get<RunRecord>(`${base}/runs/${id}`, { signal }),
    refetchInterval: ({ state }) => state.data?.state === "running" ? 700 : false });
}

export function useCallContext(id: string | undefined, n: number | undefined) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id && !!n, queryKey: ["agents", "context", id, n],
    queryFn: ({ signal }) => api.get<AgentContext>(`${base}/runs/${id}/calls/${n}/context`, { signal }), staleTime: Infinity });
}

/** The exact bytes of one call's request or reply, as text. Reads a saved file; sends nothing to a model. */
export function useRaw(id: string, n: number, side: "request" | "response", enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled, queryKey: ["agents", "raw", id, n, side], staleTime: Infinity,
    queryFn: async ({ signal }) => (await api.getBlob(`${base}/runs/${id}/calls/${n}/${side}`, { signal })).text() });
}

export const connectKey = ["agents", "connect"] as const;
export const connect = () => api.post<Connection>(`${base}/connect`, {});
export const startRuns = (body: StartBody) => api.post<Active>(`${base}/runs`, body);
export const stopRuns = () => api.delete<{ active: Active | null }>(`${base}/active`);
