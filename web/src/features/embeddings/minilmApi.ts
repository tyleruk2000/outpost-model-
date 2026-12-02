import { api } from "../../api/client";
import type { RunInfo } from "../../api/types";
import type { Grade, Split } from "./api";

const base = "/api/embeddings/minilm";
const runPath = (id: string) => base + "/runs/" + encodeURIComponent(id);
const stepPath = (id: string, step: number) => runPath(id) + "/steps/" + step;

export interface MiniLMSetup {
  runtime_present: boolean;
  asset_directory_present: boolean;
  repository: string;
  revision: string;
  licence: string;
  total_bytes: number;
}

export interface MiniLMPrepared {
  corpus_id: string;
  corpus_label: string;
  private: boolean;
  counts: {
    eligible_training_queries: number;
    retained_training_queries: number;
    training_passages: number;
    retained_training_passages: number;
    excluded_queries: number;
    excluded_passages: number;
    excluded_negative_edges: number;
  };
  exclusions: { queries: Record<string, number>; passages: Record<string, number>; negative_edges: Record<string, number> };
}

export interface MiniLMStep {
  step: number;
  revision: string;
  size: number;
  evaluation_sha256: string;
}
interface SavedRun {
  run_id: string;
  base_id: string;
  archived: boolean;
  private: boolean;
  steps: MiniLMStep[];
  input: MiniLMPrepared;
}

export interface TracePosition {
  stretch: number;
  layer: number;
  head: number;
  position: number;
  coordinate: number;
}

interface Pool {
  mean: number[];
  norm: number;
  vector: number[];
}

interface TokenStretch { ids: number[]; content_start: number; content_end: number }
export interface MiniLMInspection {
  revision: string;
  step: number;
  base_weights_sha256: string;
  architecture: { layers: number; heads: number; width: number; vocab_size: number; max_stretch_tokens: number; dtype: string; device: string };
  observation: {
    policy: string;
    encoding: { ids: number[]; pieces: string[]; retained_utf16_units: number; omitted_utf16_units: number;
      content_count: number; stretches: TokenStretch[] };
    stretches: { attention_mask: number[]; token_type_ids: number[]; pool: Pool }[];
    final: Pool;
    weighted_sum: number[] | null;
    weighted_sum_norm: number | null;
    trace: { selection: TracePosition; attention_row: number[]; hidden_coordinates: number[];
      token_embedding: number; position_embedding: number; type_embedding: number } | null;
  };
}

interface RankRow { id: string; grade: Grade | null; rank: number | null; score: number | null; reason: string | null }
interface RankedQuestion { split: Split; query_version: number; answer_status: string; rows: RankRow[] }
export interface MiniLMRankSplit {
  examined_queries: number;
  known_answer_queries: number;
  judged_pairs: number;
  candidate_pairs: number;
  success_at_3: { numerator: number; denominator: number; rate: number | null };
  encoding?: { query_omitted_utf16_units: number; passage_omitted_utf16_units: number;
    invalid_queries: number; invalid_passages: number };
  queries: { query_id: string; first_known_answer_rank: number | null }[];
}
interface MeasuredRanks {
  compact: { step: number; splits: Partial<Record<Split, MiniLMRankSplit>> };
  query_id: string | null;
  ranking: RankedQuestion | null;
}
export interface MiniLMEvaluation extends MeasuredRanks {
  evidence: { bundle_id: string; question: string; passages: Partial<Record<string, string>> } | null;
  step: number;
  revision: string;
  reference?: MeasuredRanks;
  reference_revision?: string;
  paired?: Partial<Record<Split, { wins: number; ties: number; losses: number }>>;
}

export interface MiniLMExport { id: string; folder: string; lineage_sha256: string; step: number; revision: string }
export interface SelectedMiniLMStep { expected_revision: string; confirm_private: boolean }

export const miniLMReadingKey = ["minilm", "read-weights"] as const;

export const miniLMSetupQuery = {
  queryKey: ["minilm-setup"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<MiniLMSetup>(base + "/setup", { signal }),
  refetchOnWindowFocus: false,
};
export function miniLMStepsQuery(id: string) {
  return {
    queryKey: ["runs", id, "minilm-saves"] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<SavedRun>(runPath(id), { signal }),
  };
}

export const miniLMApi = {
  verify: () => api.post<{ base_id: string; runtime: Record<string, string> }>(base + "/verify"),
  prepare: (config: Record<string, unknown>) => api.post<MiniLMPrepared>(base + "/prepare", config),
  inspectBase: (text: string, trace: TracePosition) =>
    api.post<MiniLMInspection>(base + "/inspect-base", { text, trace }),
  inspect: (id: string, step: number, selected: SelectedMiniLMStep, text: string, trace: TracePosition) =>
    api.post<MiniLMInspection>(stepPath(id, step) + "/inspect", { ...selected, text, trace }),
  evaluate: (id: string, step: number, selected: SelectedMiniLMStep, compare_base: boolean, query_id: string | null) =>
    api.post<MiniLMEvaluation>(stepPath(id, step) + "/evaluate", { ...selected, compare_base, query_id }),
  export: (id: string, step: number, selected: SelectedMiniLMStep) =>
    api.post<MiniLMExport>(stepPath(id, step) + "/export", selected),
};

export function isEncoderRun(run: RunInfo): boolean {
  return run.kind === "embedding" || run.kind === "minilm";
}

export function miniLMInput(run: RunInfo): MiniLMPrepared | undefined {
  const input = run.config.minilm_input_evidence;
  if (run.kind !== "minilm" || !input || typeof input !== "object"
    || !("counts" in input) || !("corpus_label" in input) || !("private" in input)) return undefined;
  return input as MiniLMPrepared;
}
