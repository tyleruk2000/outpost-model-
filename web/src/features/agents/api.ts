/** The agents lab's server calls and the shapes they return (`server/modellab/agents`). */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { ContextView } from "../outpostChat/types";

export type PatternId = "fixed" | "tool_loop" | "react" | "plan_execute";
export type WorkflowId = "single" | "chain" | "routing" | "sections" | "votes" | "evaluator" | "approval" | "durable";
export type RunKind = "pattern" | "team" | "workflow";
export type Verdict = "ran" | "unknown_tool" | "bad_arguments" | "refused" | "tool_error";
export type EndReason = "answer" | "call_budget" | "context" | "invalid_output" | "ollama_error" | "stopped"
  | "gate" | "no_majority" | "rounds" | "rejected" | "approved" | "interrupted" | "journal_changed";
export interface Check { passed: boolean; reasons?: string[]; rule: string }
export interface Rule { number?: number; text?: string[]; forbid_calls?: { tool: string; arguments: Record<string, string> }[] }

export interface Task {
  id: string; title: string; question: string; needs: string; expected: string; check: Rule; why: string; rule: string;
  fixed_steps: { tool: string; arguments: Record<string, string> }[];
}
export interface Route { title: string; describe: string; system: string; steps: { tool: string; arguments: Record<string, string> }[] }
/** A task a workflow can run: an agents lab task, the team's task or one of the workflows' own. */
export interface WorkflowTask {
  id: string; title: string; question: string; needs?: string; expected?: string; why: string; rule: string;
  check?: Rule; parts?: TeamTask["parts"]; route: string | null; workflows: WorkflowId[]; can_break: WorkflowId[];
}
export interface TeamTask { id: string; title: string; question: string; why: string;
  parts: { question: string; expected: string; check: Rule }[] }
export interface ToolDefinition { type: "function"; function: { name: string; description: string;
  parameters: { type: "object"; required: string[]; properties: Record<string, { type: string; description: string; enum?: string[] }> } } }

export interface Settings { num_ctx: number; budget: number; overflow: "refuse" | "cut"; num_predict: number; think: boolean; seed: number;
  votes?: number; rounds?: number; fault?: boolean; interrupt_at?: InterruptPoint | null }
/** Where a durable steps run can be interrupted: after each call's journal entry, after the key, after the write. */
export type InterruptPoint = "extract" | "formula" | "write" | "key" | "effect";
export interface Totals { model_calls: number; tool_requests?: number; refused?: number; repeats?: number;
  prompt_tokens: number; output_tokens: number; wall_ms: number }

export type RunState = "running" | "complete" | "stopped" | "failed" | "waiting" | "interrupted";

export interface RunSummary {
  id: string; group: string; repeat: number; of: number; kind: RunKind; pattern: PatternId | WorkflowId | "team";
  created_at: string; state: RunState; ended: EndReason | null; settings: Settings;
  totals: Totals | null; task_id: string; model: string; passed: boolean | null;
  judge_model?: string | null; judge_agreed?: number; judge_compared?: number; single_passed?: boolean;
  route_right?: boolean | null; false_approvals?: number | null; approval?: "waiting" | "approved" | "rejected" | null; fault?: boolean;
  durable?: { mode: "journal" | "no_journal"; attempts: number; copy_of: string | null; replayed: number };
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
  | { kind: "tool"; call: number | null; role: string; tool: string; arguments: unknown; source: "native" | "text" | "fixed" | "approved";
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

export type StageState = "running" | "done" | "failed" | "stopped";
export interface Stage { id: string; label: string; kind: "call" | "code" | "gate" | "approval" | "tool"; state: StageState;
  calls: number[]; input: string; output: string; detail: string; started_ms: number | null; ended_ms: number | null; altered?: string;
  /** A durable run's step: run for real, replayed from the journal, or refused because its inputs changed. */
  source?: "ran" | "replayed" | "refused"; replayed?: JournalCall[]; key?: string; written?: boolean }
export interface JournalCall { n: number; prompt_tokens: number | null; output_tokens: number | null; wall_ms: number | null }
export interface Attempt { n: number; mode: "journal" | "no_journal"; state: RunState; ended: EndReason | null; calls: number[];
  wall_ms: number; stages: Stage[]; replayed: string[]; ran: string[];
  saved: { model_calls: number; prompt_tokens: number; output_tokens: number; wall_ms: number }; journal_entries: number | null }
export interface Durable { attempt: number; attempts: Attempt[]; mode: "journal" | "no_journal"; copy_of?: string }
export interface Workflow {
  pattern: WorkflowId; stages: Stage[];
  route?: { chosen: string | null; expected: string | null; right: boolean };
  sections?: { index: number; question: string; answer: string | null; passed: boolean }[];
  votes?: { index: number; seed?: number; value: number | null; passed: boolean }[];
  majority?: { value: number | null; count: number; of: number };
  rounds?: { round: number; draft: string; approved: boolean | null; feedback: string; code_passed: boolean; agree: boolean | null }[];
}
export interface Approval { state: "waiting" | "approved" | "rejected"; tool: string; arguments: { line: string }; file: string;
  asked_ms: number; decided_at?: string }

export interface RunRecord {
  version: number; id: string; group: string; repeat: number; of: number; kind: RunKind; pattern: PatternId | WorkflowId | "team";
  created_at: string; state: RunState; ended: EndReason | null; ended_detail: string | null;
  error?: { code: string; message: string; hint: string | null } | null;
  task: Task | TeamTask | WorkflowTask; model: { name: string; digest: string }; settings: Settings;
  calls: Call[]; steps: Step[]; answer: string | null; check: Check | null; totals?: Totals; team?: Team;
  workflow?: Workflow; approval?: Approval; durable?: Durable;
  /** Set by the server (not saved) on a durable run saved as running that this lab is not running: a lab process stopped mid-run. */
  left_running?: boolean;
}

export interface Active {
  group: string; kind: RunKind; task_id: string; pattern: PatternId | WorkflowId | null; model: string;
  state: "running" | "stopping" | "complete" | "stopped" | "failed"; done: number; total: number; run_ids: string[];
  error: { code: string; message: string; hint: string | null } | null; current: string | null;
  live?: { calls: number; steps: Step[] } | null;
}

export interface Overview {
  tasks: Task[]; team_task: TeamTask; tools: ToolDefinition[]; verdicts: Record<Verdict, string>;
  patterns: Record<PatternId, { title: string; short: string }>; end_reasons: Record<EndReason, string>;
  react_prompt: string; judge_rubric: string;
  limits: { repeats: number; budget: number; context_choices: number[]; num_predict: number; max_calls: number; max_workers: number;
    max_parallel: number; vote_choices: number[]; max_rounds: number; note_chars: number; interrupt_points?: InterruptPoint[] };
  workflows: Record<WorkflowId, { title: string; short: string }>; workflow_tasks: WorkflowTask[];
  routes: Record<string, Route>; router_prompt: string;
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
  kind: RunKind; task_id?: string; pattern?: PatternId | WorkflowId | null; model: string; digest: string; judge_model?: string | null;
  repeats: number; num_ctx: number; budget: number; overflow: "refuse" | "cut"; votes?: number; rounds?: number; fault?: boolean;
  interrupt_at?: InterruptPoint | null;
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
/** The person's decision at an approval point. Approving writes one line to the run's own notes file, once. */
export const decide = ({ id, approve }: { id: string; approve: boolean }) => api.post<RunRecord>(`${base}/runs/${id}/approval`, { approve });

/** What the approved write put in the run's own notes file, read back from the file. */
export function useNote(id: string | undefined, enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id && enabled, queryKey: ["agents", "note", id],
    queryFn: ({ signal }) => api.get<{ text: string | null }>(`${base}/runs/${id}/note`, { signal }) });
}

/** Carry on an interrupted durable run from its journal, or start a copy again without it. */
export const resumeRun = ({ id, journal }: { id: string; journal: boolean }) => api.post<Active>(`${base}/runs/${id}/resume`, { journal });

/** A durable run's notes and scratch notes, line by line, read back from its folder. */
export function useNotes(id: string | undefined, enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!id && enabled, queryKey: ["agents", "notes", id],
    queryFn: ({ signal }) => api.get<Record<"notes.txt" | "scratch-notes.txt", string[]>>(`${base}/runs/${id}/notes`, { signal }) });
}
