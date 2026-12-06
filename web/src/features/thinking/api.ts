/** The thinking lesson's server calls and the shapes they return (`server/modellab/thinking`). */
import { api } from "../../api/client";

export type MarkName = "is_think_set" | "think_value" | "think_switch" | "no_think" | "think_tag" | "think_end" | "earlier_thinking";

export interface Question {
  id: string;
  kind: string;
  text: string;
  expected: string;
  check: { type: string; rule: string };
  why: string;
}

export interface Settings { max_new_tokens: number; num_ctx: number; seed: number }

/** What the check decided. "unchecked": its rule could not pick one answer; "cut_off": the reply hit the output limit. */
export type Verdict = "right" | "wrong" | "unchecked" | "cut_off";

export interface Check {
  /** Missing on records saved before verdicts were kept, which have only right or wrong. */
  verdict?: Verdict;
  right: boolean | null;
  found: string | null;
  how?: string | null;
  reason?: string | null;
  rule: string;
}

export interface RunSummary {
  id: string;
  created_at: string;
  state: "complete" | "stopped" | "failed";
  question_id: string;
  think: boolean;
  model: string;
  digest: string;
  right: boolean | null;
  verdict: Verdict | null;
  eval_count: number | null;
  prompt_eval_count: number | null;
  load_duration: number | null;
  prompt_eval_cached_count: number | null;
  done_reason: string | null;
  wall_ms: number | null;
  first_answer_ms: number | null;
  thinking_pieces: number;
  answer_pieces: number;
}

export interface Job {
  id: string;
  state: "running" | "stopping" | "complete" | "stopped" | "failed";
  question_id: string;
  model: string;
  digest: string;
  think: boolean;
  started_at: string;
  run_id: string | null;
  error: { code: string; message: string; hint: string | null } | null;
  thinking: string;
  content: string;
  pieces: number;
  elapsed_ms: number | null;
}

export interface Overview {
  questions: Question[];
  settings: Settings;
  runs: RunSummary[];
  /** How many runs are saved; `runs` holds the newest of them. */
  runs_total: number;
  active: Job | null;
  marks: Record<MarkName, string>;
}

export interface TemplateLine { number: number; text: string; marks: MarkName[] }

export interface InstalledModel {
  model: string;
  digest: string;
  architecture: string | null;
  capabilities: string[];
  context_length: number | null;
  template: string | null;
  template_sha256: string | null;
  details: Record<string, string | null>;
  thinking: boolean;
  template_lines: TemplateLine[] | null;
  renders: boolean;
}

export interface Connection {
  version: string;
  endpoint: string;
  local_only_attested: boolean;
  models: InstalledModel[];
  listing_truncated: boolean;
}

export interface Metrics {
  prompt_eval_count: number | null;
  eval_count: number | null;
  total_duration: number | null;
  load_duration: number | null;
  prompt_eval_duration: number | null;
  eval_duration: number | null;
  /** Prompt tokens Ollama read from its cache, part of prompt_eval_count. Missing on older records. */
  prompt_eval_cached_count?: number | null;
}

export interface RunRecord {
  version: number;
  id: string;
  created_at: string;
  state: "complete" | "stopped" | "failed";
  error: { code: string; message: string; hint: string | null } | null;
  question: Question;
  think: boolean;
  settings: Settings;
  model: { model: string; digest: string; version: string; architecture: string | null; context_length: number | null;
    template_sha256: string | null; capabilities: string[] };
  request: Record<string, unknown>;
  messages: { role: string; content: string }[];
  rendered_prompt: string | null;
  reply: { thinking: string; content: string; done_reason: string | null; metrics: Metrics | null };
  /** [milliseconds after the request was sent, kind, text] for every streamed piece. */
  pieces: [number, "thinking" | "answer", string][];
  timing: {
    wall_ms: number | null; first_piece_ms: number | null; first_thinking_ms: number | null;
    first_answer_ms: number | null; last_piece_ms: number | null; thinking_pieces: number; answer_pieces: number;
  };
  check: Check | null;
  digest: string;
}

const base = "/api/thinking";
export const overviewKey = ["thinking", "overview"] as const;
/** How many saved runs the server lists when not asked for more (`LISTED` in runs.py), and each step of "Show older runs". */
export const LISTED = 50;
export const overviewQuery = (listed = LISTED) => ({
  queryKey: [...overviewKey, listed] as const,
  queryFn: () => api.get<Overview>(listed === LISTED ? base : `${base}?runs=${listed}`),
});

/** The verdict to show for a saved run, or null when the run did not finish. A reply cut off at the
 * output limit is never given right or wrong, including records saved before that rule. */
export function verdictOf(record: { state: string; check: Check | null; reply: { done_reason: string | null } }): Verdict | null {
  if (record.state !== "complete" || !record.check) return null;
  if (record.reply.done_reason === "length") return "cut_off";
  return record.check.verdict ?? (record.check.right ? "right" : "wrong");
}

/** A run counts as having included loading the model when Ollama's load_duration is this share or more of the lab's total time. */
export const LOADING_SHARE = 0.25;
export const includedLoading = (loadNs: number | null | undefined, wallMs: number | null | undefined) =>
  loadNs != null && wallMs != null && wallMs > 0 && loadNs / 1e6 >= LOADING_SHARE * wallMs;
export const runQuery = (id: string) => ({
  queryKey: ["thinking", "run", id] as const, queryFn: () => api.get<RunRecord>(`${base}/runs/${id}`),
  enabled: !!id, staleTime: Infinity,
});
export const connect = () => api.post<Connection>(`${base}/connect`, {});
export const startRun = (body: { question_id: string; model: string; digest: string; think: boolean }) =>
  api.post<Job>(`${base}/runs`, body);
export const readJob = (id: string) => api.get<Job>(`${base}/jobs/${id}`);
export const stopJob = (id: string) => api.delete<Job>(`${base}/jobs/${id}`);
