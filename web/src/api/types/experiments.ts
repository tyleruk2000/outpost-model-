import type { RunConfig, RunInfo } from "./runs";

// ---------------------------------------------------------------- guided experiments (training/experiments.py)

/** `[mean, lowest, highest]` over the three seeds measured. */
export type MeasuredSpread = [number, number, number];

/** How the variant was found to differ from the baseline: `scripts/calibrate_experiments.py` `check_holds`. */
export interface MeasuredCheck {
  metric: string;
  op: "ratio_above" | "ratio_below" | "diff_above" | "diff_below" | "variant_above" | "baseline_above" | "close" | (string & {});
  value: number;
}

/** What real runs of an experiment showed: `experiments._measured`. */
export interface Measured {
  summary: string;
  /** What was run: dataset, tokeniser and seeds. */
  settings: string;
  numbers: Record<string, { baseline: MeasuredSpread; variant: MeasuredSpread }>;
  /** The difference that held in every seed (all of a list), or null for none. */
  check: MeasuredCheck | MeasuredCheck[] | null;
}

/** One entry of `GET /api/experiments/catalogue`: `experiments.Experiment`. */
export interface CatalogueEntry {
  id: string;
  title: string;
  question: string;
  look_for: string;
  why: string;
  /** The screen and panel to compare the runs in. */
  where: string;
  /** Changes to the Tiny preset for each run. */
  base: RunConfig;
  variant: RunConfig;
  /** What the request must bring besides a dataset and tokeniser. */
  needs: ("variant_tokeniser" | (string & {}))[];
  measured: Measured | null;
}

/** `POST /api/experiments` body: `training/routes.py` `NewExperiment`. */
export interface NewExperiment {
  catalogue_id: string;
  dataset_id: string;
  tokeniser_id: string;
  /** The variant's tokeniser, for an experiment whose `needs` names one. */
  variant_tokeniser_id?: string | null;
  variant_location_id?: string | null;
  /** Changes applied to both runs (a number of steps, say). */
  overrides?: RunConfig;
}

/** An experiment started: `experiments.ExperimentStore.record`, with `runs` from `POST` and `GET /api/experiments/{id}`. */
export interface ExperimentRecord {
  id: string;
  catalogue_id: string;
  title: string;
  created_at: string;
  run_ids: string[];
  question: string;
  look_for: string;
  why: string;
  where: string;
  /** Those of its runs that still exist, baseline first. Left out by `GET /api/experiments`. */
  runs?: RunInfo[];
}
