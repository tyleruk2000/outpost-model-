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

export interface RunSummary {
  id: string;
  created_at: string;
  state: "complete" | "stopped" | "failed";
  question_id: string;
  think: boolean;
  model: string;
  digest: string;
  right: boolean | null;
  eval_count: number | null;
  prompt_eval_count: number | null;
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
  check: { right: boolean; found: string | null; rule: string } | null;
  digest: string;
}

const base = "/api/thinking";
export const overviewKey = ["thinking", "overview"] as const;
export const overviewQuery = { queryKey: overviewKey, queryFn: () => api.get<Overview>(base) };
export const runQuery = (id: string) => ({
  queryKey: ["thinking", "run", id] as const, queryFn: () => api.get<RunRecord>(`${base}/runs/${id}`),
  enabled: !!id, staleTime: Infinity,
});
export const connect = () => api.post<Connection>(`${base}/connect`, {});
export const startRun = (body: { question_id: string; model: string; digest: string; think: boolean }) =>
  api.post<Job>(`${base}/runs`, body);
export const readJob = (id: string) => api.get<Job>(`${base}/jobs/${id}`);
export const stopJob = (id: string) => api.delete<Job>(`${base}/jobs/${id}`);
