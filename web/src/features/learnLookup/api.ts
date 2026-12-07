/** The learn-or-look-up lesson's server calls and the shapes they return (`server/modellab/learn_lookup`). */
import { api } from "../../api/client";

export type ArmId = "scratch" | "base" | "trained" | "retrieval" | "retrained";
export type Kind = "once" | "many" | "reworded" | "changed" | "absent";
export type Verdict = "right" | "wrong" | "unchecked";

export interface Note { name: string; text: string }
export interface Question { id: string; kind: Kind; text: string; expected: Record<"1" | "2", string>; why: string; rule: string;
  check: { type: string } }
export interface Recipe {
  n_layer: number; n_head: number; n_embd: number; block_size: number; practice_items: number; practice_seed: number;
  windows_at_pieces: boolean; base_warmup: number; reading_items: number; base_steps: number; base_batch: number; base_rate: number; notes_steps: number; notes_batch: number; notes_rate: number; notes_window: number;
  scratch_rate: number; weight_decay: number; grad_clip: number; seed: number; passages: number; max_new_tokens: number;
}
export interface Arm { title: string; weights: string; notes_in: "weights" | "input" | "nowhere" }
export interface Summary { id: string; created_at: string; wall_ms: number; seed: number; threads: number;
  right: Partial<Record<ArmId, Record<Verdict, number>>>; right_after: Partial<Record<ArmId, Record<Verdict, number>>>;
  retrieval_after_changed: Verdict | null; reading: { right: number; asked: number } }
export interface Job { id: string; kind?: "small" | "qwen"; state: "running" | "stopping" | "complete" | "stopped" | "failed"; stage: string;
  done: number | null; total: number | null; started_at: string; run_id: string | null; seed?: number;
  error: { code: string; message: string; hint?: string } | null }
export type QwenArmId = "qwen_base" | "qwen_trained" | "qwen_retrieval" | "qwen_retrained";
export interface QwenRecipe { version: string; r: number; lora_alpha: number; lora_dropout: number; target_modules: string[];
  updates: number; learning_rate: number; weight_decay: number; clip_norm: number; separator: string; cpu_threads: number }
export interface QwenSummary { id: string; created_at: string; seed: number; wall_ms: number; learning_ms: number; base_unchanged: boolean;
  right: Partial<Record<QwenArmId, Record<Verdict, number>>>; right_after: Partial<Record<QwenArmId, Record<Verdict, number>>> }
export interface Qwen { bundle_present: boolean; revision: string; runnable: boolean; assets: "missing" | "candidate" | "ready" | "invalid";
  training_tools: "ready" | "unavailable"; reason: string | null; recipe: QwenRecipe; max_new_tokens: number;
  arms: Record<QwenArmId, { title: string; weights: string; notes_in: "adapter" | "input" | "nowhere" }>;
  before: QwenArmId[]; after: QwenArmId[]; stages: string[]; runs: QwenSummary[]; runs_total: number }
export interface QwenAnswer { rendered_input: string; input_tokens: number; output_ids: number[]; output: string; output_tokens: number;
  stopped: "end_of_turn" | "length"; adapter: string | null; wall_ms: number }
export interface QwenRow { arm: QwenArmId; snapshot: 1 | 2; question_id: string; kind: Kind; prompt: string; search: Search | null;
  answer: QwenAnswer; check: Check }
export interface QwenLearning { recipe: QwenRecipe; seed: number; snapshot: 1 | 2; tokens_seen: number; wall_ms: number;
  losses: { step: number; loss: number; grad_norm: number }[];
  adapter: { digest: string; tensors: number; elements: number; float32_bytes: number } }
export interface QwenRecord {
  version: number; id: string; created_at: string; digest: string; model: "qwen3-0.6b";
  recipe: { seed: number; passages: number; max_new_tokens: number; adapter: QwenRecipe; decoding: string };
  machine: { system: string; machine: string; hardware: string | null; macos: string; device: string; torch_threads: number };
  base: { sha256_opened: string; sha256_closed: string; parameters: number; template_revision: string; open_ms: number };
  base_unchanged: boolean;
  learning: { trained: QwenLearning; retrained: QwenLearning };
  before: QwenRow[]; after: QwenRow[];
  timing: { wall_ms: number };
}

export interface Overview {
  collection: string;
  snapshots: Record<"1" | "2", Note[]>;
  questions: Question[];
  kinds: Kind[];
  recipe: Recipe;
  arms: Record<ArmId, Arm>;
  before: ArmId[];
  after: ArmId[];
  stages: string[];
  runs: Summary[];
  runs_total: number;
  active: Job | null;
  qwen: Qwen;
}

export interface Training { steps: number; batch: number; rate: number; window: number; tokens_seen: number; text_tokens: number;
  losses: [number, number][]; wall_ms: number; process_cpu_ms: number }
export interface ModelRecord { sha256: string; bytes: number; parameters: number; started_from: string | null;
  training: Training | null; initial_sha256?: string }
export interface Ranked { name: string; score: number; rank: number | null; text: string }
export interface Search { ranked: Ranked[]; chosen: Ranked[]; terms: string[]; wall_ms: number }
export interface Answer { output: string; input_tokens: number; dropped_input_tokens: number; unknown_input_tokens: number;
  output_tokens: number; stopped: "line_break" | "length"; wall_ms: number }
export interface Check { verdict: Verdict; right: boolean | null; found: string | null; how: string | null;
  reason: string | null; rule: string; read: string; expected: string }
export interface Row { arm: ArmId; snapshot: 1 | 2; question_id: string; kind: Kind; prompt: string;
  search: Search | null; answer: Answer; check: Check }
export interface TextRecord { characters: number; tokens: number; sha256: string; text?: string; sample?: string;
  seed?: number; items?: number }

export interface RunRecord {
  version: number; id: string; created_at: string; digest: string;
  recipe: Recipe;
  machine: { system: string; machine: string; processor: string; device: string; torch: string; torch_threads: number };
  texts: { practice: TextRecord; notes_1: TextRecord; notes_2: TextRecord };
  leaks: Record<string, string[]>;
  tokeniser: { type: string; vocab_size: number; chars: string[] };
  models: Record<"base" | "scratch" | "trained" | "retrained", ModelRecord>;
  base_unchanged: boolean;
  reading_check: { asked: number; right: number; by_chance: number;
    answers: { prompt: string; expected: string; output: string; check: Check }[] };
  reindex_ms: number;
  before: Row[];
  after: Row[];
  timing: { wall_ms: number };
}

const base = "/api/learn-lookup";
export const overviewKey = ["learnLookup", "overview"] as const;
export const overviewQuery = () => ({ queryKey: overviewKey, queryFn: () => api.get<Overview>(base) });
export const runQuery = (id: string) => ({
  queryKey: ["learnLookup", "run", id] as const, queryFn: () => api.get<RunRecord>(`${base}/runs/${id}`),
  enabled: !!id, staleTime: Infinity,
});
export const startRun = (seed: number) => api.post<Job>(`${base}/runs`, { seed });
export const readJob = (id: string) => api.get<Job>(`${base}/jobs/${id}`);
export const stopJob = (id: string) => api.delete<Job>(`${base}/jobs/${id}`);
export const qwenRunQuery = (id: string) => ({
  queryKey: ["learnLookup", "run", id] as const, queryFn: () => api.get<QwenRecord>(`${base}/runs/${id}`),
  enabled: !!id, staleTime: Infinity,
});
export const startQwenRun = (seed: number) => api.post<Job>(`${base}/qwen-runs`, { seed });
