/** Shapes of `/api/outpost-chat` (server/modellab/outpost_chat/routes.py). */

export type PartKind = "system" | "tool_definition" | "history" | "passage" | "question" | "instructions"
  | "tool_call" | "tool_result" | "thinking";

export interface ContextPart {
  id: string; kind: PartKind; label: string; message: number | null; text: string; bytes: number;
  /** Counted by the lab with the model's own tokeniser; null when not counted. */
  tokens: number | null;
  /** [token ID, the tokeniser's text for it]. */
  token_ids: [number, string][] | null;
  marker?: number; where?: string;
}

export interface ContextView {
  model: string; parts: ContextPart[]; pack_recognised: boolean; think: boolean | null;
  counting: { state: "counted" | "unavailable" | "too_long"; reason: string | null;
    tokeniser: { name: string; model_blob: string; template_sha256: string } | null };
  /** Whether the model file counted with is the one the recording names (by Ollama's listed digest). */
  model_identity: { state: "same" | "different" | "not_recorded" | "unknown"; recorded: string | null; installed: string | null };
  lab_total: number | null; lab_outside_tools: number | null; tools_derived_tokens: number | null;
  template_tokens: number | null; crossing_tokens: number | null; rendered: string | null;
  spans: { owner: string; start: number; end: number }[] | null;
  reported: { prompt_eval_count: number | null; eval_count: number | null; prompt_tokens: number | null };
  check: { state: "not_counted" | "no_report" | "match" | "differ" | "tools_derived"; difference?: number | null };
  window: { requested_num_ctx: number | null; requested_num_predict: number | null; trained_context_length: number | null };
  request_bytes: number; request_sha256: string; exchange_state: string; stop_reason: string | null;
  truncate: unknown; shift: unknown; source_revision: string | null; recorded_digest: string | null;
}

export interface Rule { id: string; question: string; answered_by: { document: string; heading: string } | null; why: string | null;
  says: { regex: string }[]; must_not_say: { regex: string }[]; not_graded?: string | null }

/** Outpost's commit and whether its working tree was clean when its questions were read. */
export interface OutpostGit { commit: string | null; clean: boolean | null; eval_files_changed: boolean | null; error: string | null }

export interface Case {
  id: string; session_id: string; turn_id: string; exchange_id: string; question: string; recorded_model: string;
  recorded_digest: string | null; outpost_revision: string; request_sha256: string; request_bytes: number;
  settings: { options: Record<string, unknown> | null; think: unknown; stream: unknown; tools: number; truncate: unknown; shift: unknown };
  recorded_usage: Record<string, number>; passages: number;
  outpost_rule: { id: string; question: Rule } | null;
}

export interface CaseSet {
  id: string; name: string; created_at: string; cases: Case[]; skipped: { session_id: string; turn_id: string; reason: string }[];
  outpost_questions: { checkout: string; files: Record<string, string>; git?: OutpostGit } | null; outpost_questions_note: string | null;
}

export interface SetSummary { id: string; name: string; created_at: string; case_count: number; graded_by_outpost_rule: number; models: string[] }
export interface Progress { id: string; state: "running" | "stopping" | "complete" | "stopped" | "failed"; done: number; total: number }
export interface RunSummary { id: string; set_id: string; set_name: string; created_at: string; state: string; models: RunModel[] }
export interface Overview { sets: SetSummary[]; runs: RunSummary[]; active: Progress | null; ollama_address: string; outpost_checkout: string;
  /** The folder holding the case sets and comparisons. */
  kept_in?: string }

export interface Installed { address: string; version: string | null;
  models: { name: string; digest: string; size: number; parameter_size: string | null; quantization: string | null; family: string | null }[] }

export interface WarmUp { http_status: number | null; total_ms: number | null; load_duration_ms: number | null;
  error: { code: string; message: string; hint: string | null } | null }

export interface RunModel { name: string; digest: string; size: number; parameter_size: string | null; quantization: string | null;
  memory: { size: number | null; size_vram: number | null; context_length: number | null } | null; warm_up_result?: WarmUp | null }

export type Verdict = "correct" | "correct-uncited" | "missed" | "not-retrieved" | "wrong" | "refused" | "made-up" | "failed" | "not-graded";
export type Grade = "right" | "wrong" | "declined";

export interface Result {
  index: number; case_id: string; model: string; state: "complete" | "failed" | "stopped" | "partial";
  error: { code: string; message: string; hint: string | null } | null; http_status: number | null;
  request_sha256: string; request_bytes: number; response_bytes: number; first_byte_ms: number | null; total_ms: number | null;
  /** Computed per reply: whether the bytes sent were the recorded bytes with only the model field changed. Absent on older records. */
  request_matches_recorded?: boolean;
  reply: { content: string; thinking: string; tool_calls: unknown[]; done: boolean; done_reason: string | null;
    usage: { prompt_eval_count?: number; eval_count?: number; prompt_eval_cached_count?: number };
    timings_ns: Record<string, number>; first_token_ms: number | null; first_answer_ms: number | null; error: string | null } | null;
  outpost_grade: { verdict: Verdict; grade: Grade | null; question_id: string; retrieved: boolean | null; refused: boolean;
    faults: { invented: boolean; everything: boolean; after_refusal: boolean; none: boolean }; given: number; reason?: string } | null;
}

export interface Run {
  id: string; set_id: string; set_name: string; created_at: string; state: string; address: string;
  error: { code: string; message: string; hint: string | null } | null;
  models: RunModel[]; results: Result[]; person_grades: Record<string, { grade: Grade; note: string; at: string }>;
  progress: Progress | null;
  /** Saved with each comparison: the requests went model by model. Absent on records saved before it was kept. */
  order?: "model_by_model"; warm_up?: boolean;
}

export interface OutpostQuestions { questions: Rule[]; titles: Record<string, string>; files: Record<string, string>; checkout: string; git?: OutpostGit }

/** ``token`` is sent back with the confirmation; ``running`` says a comparison was running when the preview was taken. */
export interface SetDeletionPreview { id: string; name: string; cases: number; bytes: number; token: string; running: boolean;
  runs: { id: string; created_at: string; models: string[]; replies: number; bytes: number }[] }
export interface RunDeletionPreview { id: string; set_name: string; created_at: string; models: string[]; replies: number; bytes: number;
  token: string; running: boolean }
