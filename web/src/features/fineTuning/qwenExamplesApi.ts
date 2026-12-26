/**
 * Own Qwen chat examples: check, save, template text and preparation
 * (server/modellab/fine_tuning/qwen_routes.py and qwen_prepare_routes.py).
 *
 * The import routes answer a refusal with a code only (never the person's text),
 * so this module turns each code into a sentence; the preparation routes answer in
 * the lab's usual error shape.
 */
import { ApiError } from '../../api/client';
import { requireAccess, sessionGeneration } from '../../api/accessSession';
import type { ExamplesInfo, ImportRequest } from './qwenTypes';
import { qwenImportHeader } from './qwenTypes';

export type PieceKind = 'wrapper' | 'system' | 'passage' | 'question' | 'reference' | 'end_marker';
export type TemplatePiece = { text: string; kind: PieceKind; marker: string | null };
export type TemplateRow = { id: string; family: string; split: 'train' | 'validation' | 'final'; pieces: TemplatePiece[]; prompt_end: number };
export type CheckProblem = { line: number; code: string; field: string; marker?: string; other_line?: number; other_split?: string };
export type CheckResult = {
  ok: boolean; problems: CheckProblem[]; rows: (TemplateRow & { line: number })[];
  counts: { train: number; validation: number; final: number } | null; warnings: string[];
};
export type Reason = { code: string; message: string };
export type PreparationState = 'queued' | 'running' | 'retained' | 'failed' | 'stopped' | 'unconfirmed' | 'completed';
export type PreparationStatus = {
  switch: boolean; available: boolean; reasons: Reason[];
  preparations: { operation_id: string; state: 'completed' | 'staged_without_terminal' | 'absent'; preparation_revision: string | null }[];
  active: { operation_id: string; state: string }[];
  maximum_preview_rows: number;
};
export type PreparationInfo = { operation_id: string; state: PreparationState; job_state: string | null; preparation_revision: string | null; failure?: { code: string; message: string } | null };
export type TrainingUpdate = { step: number; loss: number; gradient_norm_before_clip: number; target_tokens: number; seconds: number };
export type SavedStep = { sha256: string; bytes: number };
export type Reopened = { ok: boolean; step?: number; adapter_tensors?: number; adapter_elements?: number; optimiser_tensors?: number; bytes?: number; sha256?: string };
export type TrainingRun = {
  preparation_id: string; stopped: boolean; updates: (TrainingUpdate & { row_id: string; input_tokens: number; sha256: string })[];
  saves: Record<string, SavedStep>; base: { file: string; expected_sha256: string; before_sha256: string; after_sha256: string };
  frozen_parameters_digest: string; adapter_digest: string; planned_updates: number; train_rows: number;
};
export type TrainingInfo = {
  operation_id: string; state: PreparationState; job_state: string | null; progress: TrainingUpdate[]; stop_requested: boolean;
  failure?: { code: string; message: string } | null; run: TrainingRun | null; reopened: Record<string, Reopened> | null;
};
export type TrainingStatus = { switch: boolean; available: boolean; reasons: Reason[]; runs: { operation_id: string; state: string; preparation_revision: string | null }[] };
export type ComparisonCase = {
  index: number; id: string; split: string; prompt_ids: number[]; output_ids: number[]; output_text: string;
  reference_ids: number[]; reference_text: string; finish: 'end_of_turn' | 'end_of_text' | 'max_new_tokens';
  output_tokens: number; literal_match: boolean; reference_mean_nll: number; reference_positions: number; seconds: number;
};
export type ComparisonRow = { id: string; split: string; prompt_ids: number[] | null; reference_text: string | null; base: ComparisonCase | null; tuned: ComparisonCase | null; changed: boolean | null };
export type ComparisonSummary = {
  operation_id: string; training_run_id: string; adapter: { step: number; sha256: string }; stopped: boolean;
  base: { file: string; expected_sha256: string; before_sha256: string; after_sha256: string };
  rows: number; compared: number; changed: number; literal_matches: { base: number; tuned: number };
  lower_reference_nll: number; complete: boolean; not_attempted: number; omitted: number; ended: Record<string, string | null>;
};
export type ComparisonProgress = { arm: 'base' | 'tuned'; index: number; finish: string; literal_match: boolean; seconds: number; reference_mean_nll: number };
export type ComparisonInfo = {
  operation_id: string; state: PreparationState; job_state: string | null; progress: ComparisonProgress[]; stop_requested: boolean;
  failure?: { code: string; message: string } | null; summary: ComparisonSummary | null;
};
export type ComparisonStatus = { switch: boolean; available: boolean; reasons: Reason[]; evaluations: ComparisonSummary[] };
export type PreparedToken = { id: number; label: number; piece: string; bytes: string };
export type PreparedRow = TemplateRow & { reason: string | null; assistant_start?: number; assistant_end?: number; tokens?: PreparedToken[] };
export type PreparedPage = {
  operation_id: string; preparation_revision: string; total: number; offset: number; next_offset: number | null;
  admitted_counts: { train: number; validation: number; final: number }; data_eligible: boolean;
  omitted: Record<string, number>; train_order: string[]; planned_row_ids: string[]; rows: PreparedRow[];
};

const root = '/api/fine-tuning/qwen';

/** Plain sentences for the codes the server sends; a code not listed is shown as it is. */
export const REFUSALS: Record<string, string> = {
  empty_file: 'The file is empty.',
  upload_byte_limit: 'The file is larger than 1 MiB.',
  bom_refused: 'The file starts with a byte-order mark. Save it as plain UTF-8 without one.',
  invalid_utf8: 'The file is not UTF-8 text.',
  invalid_json: 'This line is not valid JSON.',
  duplicate_key: 'This line names the same field twice.',
  not_an_object: 'This line is not a JSON object.',
  control_marker: 'This text contains a control marker the chat template uses itself, so the model could not tell your text from the template.',
  control_character: 'This text contains an invisible control character.',
  empty_text: 'This text is empty or only spaces.',
  reference_whitespace: 'The reference answer starts or ends with spaces or a new line.',
  too_long: 'This text is longer than the limit (2,048 characters; 256 for the reference answer).',
  missing_field: 'A required field is missing.',
  unknown_field: 'This field is not part of the format.',
  invalid_name: 'Use lower-case letters, digits and hyphens, starting with a letter (at most 48).',
  invalid_choice: 'This value is not one of the allowed ones: a split is train, validation or final, and a passage marker is 1 or 2.',
  duplicate_marker: 'Two passages use the same marker.',
  invalid_field: 'This field has the wrong type.',
  duplicate_id: 'Another line already uses this id.',
  family_split_leak: 'This family is already in another split. A family must stay in one split, or near copies leak into the held-back checks.',
  prompt_split_leak: 'The same passages and question are already in another split, so the held-back check would test a row the model trained on.',
  row_limit: 'There are more than 256 rows.',
  three_nonempty_splits_required: 'Each split (train, validation and final) needs at least one row.',
  invalid_row: 'This line does not match the format. Press Check examples to see why.',
  operation_conflict: 'This upload was already used for a different file. Try again.',
  owned_import_inventory_limit: 'The lab already holds the maximum number of saved example files.',
  current_private_permission_required: 'These examples are private. Tick the private-files box for this action.',
  owned_examples_unavailable: 'The saved examples could not be read as they were written. Nothing was changed.',
  stale_examples_revision: 'These examples changed since the page read them. Refresh the list.',
  examples_service_unavailable: 'The examples service is not running in this lab.',
  invalid_request: 'The request was refused as malformed.',
  ndjson_required: 'Send the examples as JSON Lines.',
  one_import_header_required: 'The upload details were missing.',
};

export function describe(code: string): string {
  return REFUSALS[code] ?? `Refused (${code}).`;
}

async function call<T>(path: string, init: RequestInit): Promise<T> {
  const generation = sessionGeneration();
  let response: Response;
  try {
    response = await fetch(path, { cache: 'no-store', ...init });
  } catch (error) {
    if (init.signal?.aborted) throw init.signal.reason ?? error;
    throw new ApiError({ status: 0, code: 'server_unreachable', message: "The lab's server did not answer.", hint: 'Check that the lab is running, then try again.' });
  }
  if (response.ok) return (await response.json()) as T;
  let body: unknown = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  const value = (body ?? {}) as { code?: unknown; line?: unknown; error?: { code: string; message: string; hint?: string | null } };
  if (value.error && typeof value.error.code === 'string') {
    if (response.status === 401 && value.error.code === 'access_required' && generation === sessionGeneration()) requireAccess(true);
    throw new ApiError({ status: response.status, code: value.error.code, message: value.error.message, hint: value.error.hint ?? null });
  }
  if (typeof value.code === 'string') {
    const line = typeof value.line === 'number' && value.line > 0 ? ` (line ${value.line})` : '';
    throw new ApiError({ status: response.status, code: value.code, message: describe(value.code) + line });
  }
  throw new ApiError({ status: response.status, code: 'server_error', message: `The server answered with an error (status ${response.status}).` });
}

const json = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
});

export const qwenExamplesApi = {
  list: (signal?: AbortSignal) => call<ExamplesInfo[]>(`${root}/examples`, { signal }),
  check: (text: Blob, signal?: AbortSignal) =>
    call<CheckResult>(`${root}/examples/check`, { method: 'POST', headers: { Accept: 'application/json', 'Content-Type': 'application/x-ndjson' }, body: text, signal }),
  save: (text: Blob, request: ImportRequest, signal?: AbortSignal) =>
    call<ExamplesInfo>(`${root}/examples`, {
      method: 'POST', body: text, signal,
      headers: { Accept: 'application/json', 'Content-Type': 'application/x-ndjson', 'X-Qwen-Import': qwenImportHeader(request) },
    }),
  template: (examplesId: string, body: { expected_revision: string; confirm_private: boolean; operation_id: string; offset?: number; limit?: number }, signal?: AbortSignal) =>
    call<{ info: ExamplesInfo; offset: number; rows: TemplateRow[]; next_offset: number | null }>(`${root}/examples/${encodeURIComponent(examplesId)}/template`, json(body, signal)),
  status: (signal?: AbortSignal) => call<PreparationStatus>(`${root}/preparation`, { signal }),
  start: (body: { examples_id: string; examples_revision: string; confirm_private: boolean; operation_id: string }, signal?: AbortSignal) =>
    call<{ operation_id: string; state: string }>(`${root}/preparation`, json(body, signal)),
  preparation: (operationId: string, signal?: AbortSignal) => call<PreparationInfo>(`${root}/preparation/${encodeURIComponent(operationId)}`, { signal }),
  stop: (operationId: string, signal?: AbortSignal) => call<PreparationInfo>(`${root}/preparation/${encodeURIComponent(operationId)}/stop`, json({}, signal)),
  trainingStatus: (signal?: AbortSignal) => call<TrainingStatus>(`${root}/training`, { signal }),
  train: (body: { preparation_id: string; examples_id: string; examples_revision: string; confirm_private: boolean; operation_id: string }, signal?: AbortSignal) =>
    call<{ operation_id: string; state: string }>(`${root}/training`, json(body, signal)),
  training: (operationId: string, signal?: AbortSignal) => call<TrainingInfo>(`${root}/training/${encodeURIComponent(operationId)}`, { signal }),
  stopTraining: (operationId: string, signal?: AbortSignal) => call<TrainingInfo>(`${root}/training/${encodeURIComponent(operationId)}/stop`, json({}, signal)),
  comparisonStatus: (signal?: AbortSignal) => call<ComparisonStatus>(`${root}/evaluations`, { signal }),
  compare: (body: { training_run_id: string; examples_id: string; examples_revision: string; confirm_private: boolean; operation_id: string }, signal?: AbortSignal) =>
    call<{ operation_id: string; state: string }>(`${root}/evaluations`, json(body, signal)),
  comparison: (operationId: string, signal?: AbortSignal) => call<ComparisonInfo>(`${root}/evaluations/${encodeURIComponent(operationId)}`, { signal }),
  stopComparison: (operationId: string, signal?: AbortSignal) => call<ComparisonInfo>(`${root}/evaluations/${encodeURIComponent(operationId)}/stop`, json({}, signal)),
  comparisonRows: (operationId: string, body: { examples_id: string; expected_revision: string; confirm_private: boolean; operation_id: string }, signal?: AbortSignal) =>
    call<{ operation_id: string; rows: ComparisonRow[] }>(`${root}/evaluations/${encodeURIComponent(operationId)}/rows`, json(body, signal)),
  rows: (operationId: string, body: { examples_id: string; expected_revision: string; confirm_private: boolean; operation_id: string; offset?: number }, signal?: AbortSignal) =>
    call<PreparedPage>(`${root}/preparation/${encodeURIComponent(operationId)}/rows`, json(body, signal)),
};
