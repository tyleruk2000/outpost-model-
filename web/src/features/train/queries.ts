/** The Train screen's queries: the model kinds and their settings forms, estimates, starting a run, and the guided experiments. */

import { api } from "../../api/client";
import type { CatalogueEntry, ExperimentRecord, KindEstimate, KindInfo, NewExperiment, NewRun, RunConfig, RunInfo } from "../../api/types";

type Signal = { signal: AbortSignal };

/** Every kind the lab can train, with its settings form. They do not change while the lab runs. */
export const kindsQuery = {
  queryKey: ["train", "kinds"] as const,
  queryFn: ({ signal }: Signal) => api.get<KindInfo[]>("/api/kinds", { signal }),
  staleTime: Infinity,
};

/**
 * Settings that cannot change an estimate: it counts parameters, picks the device and
 * adds up the disk, none of which depends on how the run learns or what it samples.
 * They are still sent (the server checks every setting) but left out of the query's
 * key, so changing one asks nothing new.
 */
const NOT_ESTIMATED: ReadonlySet<string> = new Set(["sample_prompt", "seed", "learning_rate", "warmup_steps", "weight_decay", "grad_clip", "dropout", "eval_interval"]);

/** What a run of `kindId` with `config` would be: its parameters, the device Auto picks, and its disk. */
export function estimateQuery(kindId: string, config: RunConfig) {
  const counted = Object.fromEntries(Object.entries(config).filter(([name]) => !NOT_ESTIMATED.has(name)));
  return {
    queryKey: ["train", "estimate", kindId, counted] as const,
    queryFn: ({ signal }: Signal) => api.post<KindEstimate>(`/api/kinds/${encodeURIComponent(kindId)}/estimate`, { config }, { signal }),
    // The same settings always give the same answer, short of a tokeniser being deleted.
    staleTime: Infinity,
    retry: false,
  };
}

export function startRun(body: NewRun): Promise<RunInfo> {
  return api.post<RunInfo>("/api/runs", body);
}

/** The guided experiments the lab offers. The catalogue is part of the server's code, so it does not change while it runs. */
export const catalogueQuery = {
  queryKey: ["train", "experiments", "catalogue"] as const,
  queryFn: ({ signal }: Signal) => api.get<CatalogueEntry[]>("/api/experiments/catalogue", { signal }),
  staleTime: Infinity,
};

/** Create an experiment's baseline and variant runs, queued in that order. */
export function startExperiment(body: NewExperiment): Promise<ExperimentRecord> {
  return api.post<ExperimentRecord>("/api/experiments", body);
}

/** Where an experiment's own page is (the runs feature draws it). */
export function experimentPath(id: string): string {
  return `/experiments/${id}`;
}

/** The learning rate at each step for these settings, from the server's `lr_at`: the function the run itself calls. */
export interface SchedulePreview {
  points: { step: number; lr: number }[];
  /** True when a long run is drawn from evenly spaced steps plus its turning points. */
  sampled: boolean;
  /** Where the decay ends, as a fraction of the learning rate (`schedule.py` `FINAL_FRACTION`). */
  final_fraction: number;
}

export function schedulePreviewQuery(learningRate: number, warmupSteps: number, steps: number) {
  const search = new URLSearchParams({ learning_rate: String(learningRate), warmup_steps: String(warmupSteps), steps: String(steps) });
  return {
    queryKey: ["train", "schedule", learningRate, warmupSteps, steps] as const,
    queryFn: ({ signal }: Signal) => api.get<SchedulePreview>(`/api/schedule/preview?${search}`, { signal }),
    // The same settings always give the same schedule.
    staleTime: Infinity,
    retry: false,
  };
}
