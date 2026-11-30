import type { RunEvalRow, RunInfo, Token } from "../../api/types";

export function isTrainingLesson(run: RunInfo): boolean {
  const provenance = run.config.trained_on as { training_lesson?: unknown } | null | undefined;
  return run.kind === "gpt" && run.config.training_lesson === 1 && provenance?.training_lesson === 1;
}

export interface LessonEvaluation {
  train_loss: number | null;
  val_loss: number | null;
  sample: string | null;
  sample_settings: RunEvalRow["sample_settings"] | null;
}

interface LessonCheckpoint {
  step: number;
  revision: string;
  evaluation: LessonEvaluation;
}

interface SplitDigests { train: string; val: string }

interface LessonEvaluationRecipe {
  evaluator_version: number;
  window_selection: string;
  split_ids_sha256: SplitDigests;
  seed: number;
  batches: number;
  batch_size: number;
  block_size: number;
  units: string;
}

export interface LessonComparison {
  run_id: string;
  inputs: { dataset_id: string; tokeniser_id: string; tokeniser_sha256: string; split_ids_sha256: SplitDigests };
  earlier: LessonCheckpoint;
  later: LessonCheckpoint;
  prompt: {
    tokens: Token[];
    position: number;
    original_length: number;
    retained_length: number;
    dropped_prefix: number;
    unknown: number[];
    unknown_original: number[];
  };
  loss_windows: { matched: boolean; reason: string | null; recipe: LessonEvaluationRecipe | null };
  candidates: {
    id: number;
    text: string;
    earlier_prob: number;
    later_prob: number;
    earlier_rank: number | null;
    later_rank: number | null;
  }[];
  weight: { name: string; row: number; column: number; earlier: number; later: number; delta: number };
}
