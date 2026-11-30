/** The recorder stores open-ended Outpost/Ollama data. Known display fields are read separately from the raw record. */
export type Fields = Record<string, unknown>;
export type OperationKind = "model_assets" | "prepare" | "start" | "check" | "stop" | "import" | "turn";
export interface RecorderOperation {
  id: string; kind: OperationKind; state: "running" | "succeeded" | "failed" | "cancelled"; session_id: string | null;
  progress?: { label: string; digest: string | null; completed: number | null; total: number | null };
  turn_id: string | null; cancel_requested: boolean; started_at: string; finished_at: string | null; error: string | null;
}
export interface Isolation {
  checked_at: string; model: string; version: string; digest: string; outpost: Fields; ollama: Fields;
}
export interface Summary {
  id: string; created_at: string; state: string; active_turn_id: string | null;
  metadata: Fields & { model: string; source_revision: string }; turn_count: number; exchange_count: number;
}
export interface ModelAssets {
  model: string; image: string; model_root: string; local_manifest: "matching" | "missing" | "conflict" | "incomplete";
  verified: { checked_at: string; model_digest: string; image_id: string } | null;
}
export interface RecorderStatus {
  setup: { source_revision: string; capture_root: string; prepared: Record<string, string>; missing_prepared_assets: string[]; model_assets?: ModelAssets };
  runtime: { state: "running" | "stopped" | "cleanup_required"; session_id: string | null; isolation: Isolation | null; error: string | null };
  history: Summary[]; operation: RecorderOperation | null;
}
export interface Binding {
  conversation_id: string | null; assistant_id: string | null; use_library: boolean; error: string | null;
}
export interface SavedResult {
  conversation_id: string; assistant_id: string; message?: Fields | null; result_error?: string | null;
}
export interface ConfirmedResult extends SavedResult {
  session_id: string; turn_id: string; source: "send" | "read" | "stop"; observed_at: string; state: string;
}
export interface Turn {
  id: string; question: string; state: string; started_at: string; finished_at: string | null;
  result_error?: string; outpost_result: SavedResult | null;
}
export interface Exchange {
  id: string; turn_id: string | null; phase: "setup" | "turn"; path: string; method: string; created_at: string;
  protocol: "native" | "compatibility"; request_bytes: number; response_bytes: number; state: string; status: number | null;
  elapsed_ms: number | null; first_byte_ms: number | null; error: string | null; stop_reason: string | null;
  usage: Record<string, number>; backend_timings_ns: Record<string, number>; terminal_observed?: boolean | null; summary_unavailable?: boolean;
}
export interface ImportedText {
  id: string; name: string; sha256: string; bytes: number; state: string; document_id: string | null;
  upload_status: string | null; extraction: string | null; text_chars: number | null; error: string | null;
}
export interface Detail {
  capture: Omit<Summary, "turn_count" | "exchange_count"> & { turns: Turn[]; exchanges: Exchange[] };
  session: { session_id: string; documents: ImportedText[]; turns: Record<string, Binding>; confirmed_turn_ids?: string[];
    last_isolation?: Isolation | null; source_archive_sha256?: string | null };
}
export interface BodyPreview { total_bytes: number; shown_bytes: number; truncated: boolean; base64: string }
export type SubmitAction = (path: string, body?: unknown) => void;
