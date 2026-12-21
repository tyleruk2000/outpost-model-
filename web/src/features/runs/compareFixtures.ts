/** Runs, losses and an experiment for the Compare, experiment page and delete tests. */

import catalogue from "../train/fixtures/catalogue.json";
import kinds from "../train/fixtures/kinds.json";
import type { CatalogueEntry, ExperimentRecord, KindInfo, RunInfo, RunLosses, TrainedOn } from "../../api/types";
import type { Routes } from "../../test/fakes";

export const A = "aaaaaa111111";
export const B = "bbbbbb222222";

export const trainedOn = (overrides: Partial<TrainedOn> = {}): TrainedOn => ({
  dataset_id: "dddddddddddd",
  dataset_name: "Built-in sample",
  format_version: 2,
  dataset_fingerprint: "f".repeat(64),
  text_sha256: { train: "a".repeat(64), validation: "b".repeat(64) },
  cleaning: [],
  tokeniser_id: "cccccccccccc",
  tokeniser_sha256: "c".repeat(64),
  sampling: "random",
  recorded_at: "2026-11-28T12:00:00+00:00",
  ...overrides,
});

export const tinyConfig = {
  dataset_id: "dddddddddddd",
  tokeniser_id: "cccccccccccc",
  n_layer: 2,
  n_head: 2,
  n_embd: 64,
  block_size: 64,
  dropout: 0,
  batch_size: 32,
  steps: 500,
  learning_rate: 0.003,
  warmup_steps: 50,
  weight_decay: 0.1,
  grad_clip: 1,
  seed: 0,
  eval_interval: 50,
  checkpoint_interval: 250,
  snapshot_interval: 25,
  sample_prompt: "\n",
  device: "auto",
  trained_on: trainedOn(),
};

export function compareRun(id: string, overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id,
    kind: "gpt",
    config: tinyConfig,
    status: "finished",
    step: 500,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [250, 500],
    last_train_loss: 1.8,
    last_val_loss: 1.9,
    snapshots: [25, 50, 75],
    steps_available: [25, 50, 75, 250, 500],
    disk_bytes: 4_200_000,
    experiment: null,
    queue_position: null,
    hardware_summary: { peak_rss_bytes: 512_000_000, peak_gpu_bytes: null, mean_tokens_per_s: 41_234, duration_s: 20, device: "cpu", session: "s1" },
    warning: null,
    ...overrides,
  };
}

/** Losses over 500 steps that fall to `final` (validation) and `final - 0.1` (training). */
export function compareLosses(final: number, sample: string): RunLosses {
  const evals = [50, 100, 250, 500].map((step, index) => {
    const val = 3 - ((3 - final) * (index + 1)) / 4;
    return { step, train_loss: val - 0.1, val_loss: val, sample: `${sample} at ${step}` };
  });
  return {
    steps: Array.from({ length: 10 }, (_, index) => ({ step: (index + 1) * 50, loss: 3 - index * 0.1 })),
    evals,
    tokens_per_step: 2048,
  };
}

export const kindList = kinds as unknown as KindInfo[];
export const catalogueList = catalogue as unknown as CatalogueEntry[];

export function experimentRecord(runs: RunInfo[]): ExperimentRecord {
  const entry = catalogueList.find((item) => item.id === "no_mlp") as CatalogueEntry;
  return {
    id: "e0e0e0e0e0e0",
    catalogue_id: entry.id,
    title: entry.title,
    created_at: "2026-11-28T12:00:00+00:00",
    run_ids: [A, B],
    question: entry.question,
    look_for: entry.look_for,
    why: entry.why,
    where: entry.where,
    runs,
  };
}

/** The routes every compare view asks for, for runs A and B. */
export function compareRoutes(runs: RunInfo[] = [compareRun(A), compareRun(B)], overrides: Routes = {}): Routes {
  return {
    "/api/runs": { body: runs },
    "/api/kinds": { body: kinds },
    [`/api/runs/${A}`]: { body: runs[0] },
    [`/api/runs/${B}`]: { body: runs[1] },
    [`/api/runs/${A}/losses`]: { body: compareLosses(1.9, "the cat") },
    [`/api/runs/${B}/losses`]: { body: compareLosses(2.3, "teh cta") },
    ...overrides,
  };
}
