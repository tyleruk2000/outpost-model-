/**
 * Comparing runs, as plain functions: the settings that differ, the loss series for
 * one chart, the nearest evaluation to a step, what differs in the data the runs
 * trained on, and the numbers the guided experiments were measured by, worked out
 * from a run's losses the way `scripts/calibrate_experiments.py` works them out.
 */

import type { MeasuredCheck, RunConfig, RunInfo, RunLossEval, RunLosses, TrainedOn } from "../../api/types";
import type { ChartSeries } from "../../components/LineChart";
import { shortId } from "./queries";

// ---------------------------------------------------------------- settings

/** One setting that differs between the runs, with each run's value (undefined where a run has none). */
export interface SettingRow {
  name: string;
  values: unknown[];
}

/** Settings that are not compared as settings: the record of the data is compared by `trainedOnDiff`. */
const NOT_SETTINGS = new Set(["trained_on"]);

/**
 * The settings whose values differ between `runs`, in the order they first appear,
 * each with every run's value. A setting a run leaves out takes its value from
 * `defaults` (a run made before switches keeps every part, as the switch's default
 * says), so an old run and a new one are not shown as differing in a setting the
 * old one simply predates. Empty when every setting is the same.
 */
export function settingsDiff(runs: { config: RunConfig }[], defaults: RunConfig = {}): SettingRow[] {
  const names: string[] = [];
  const seen = new Set<string>();
  for (const run of runs) {
    for (const name of Object.keys(run.config)) {
      if (!seen.has(name) && !NOT_SETTINGS.has(name)) {
        seen.add(name);
        names.push(name);
      }
    }
  }
  const valueOf = (config: RunConfig, name: string) => (name in config ? config[name] : defaults[name]);
  // undefined has no JSON form; it is told apart from every value.
  const key = (value: unknown) => (value === undefined ? "\u0000undefined" : JSON.stringify(value));
  const rows: SettingRow[] = [];
  for (const name of names) {
    const values = runs.map((run) => valueOf(run.config, name));
    if (new Set(values.map(key)).size > 1) rows.push({ name, values });
  }
  return rows;
}

// ---------------------------------------------------------------- the loss chart

export type LossAxis = "step" | "tokens";

/**
 * Dash patterns, one per run after the first, so runs are told apart without colour.
 * Several runs share a colour after eight; with a pattern each too, no two of the
 * first forty look alike.
 */
const DASHES = [undefined, "7 4", "2 3", "9 3 2 3", "1 5"];

export interface ChartRun {
  label: string;
  losses: RunLosses;
}

/**
 * For every run, a training and a validation series of its evaluations, against the
 * step or the tokens seen (`step × tokens_per_step`). Each run has its own colour and
 * dash pattern; training is the thinner, fainter line and validation has a dot at each
 * evaluation, so the two are told apart without colour too.
 */
export function lossSeries(runs: ChartRun[], axis: LossAxis): ChartSeries[] {
  return runs.flatMap(({ label, losses }, index) => {
    const scale = axis === "tokens" ? (losses.tokens_per_step ?? 0) : 1;
    const colour = (index % 8) + 1;
    const dash = DASHES[index % DASHES.length];
    const style = dash === undefined ? { colour } : { colour, dash };
    return [
      { name: `${label} training`, points: losses.evals.map((row) => ({ x: row.step * scale, y: row.train_loss })), faint: true, ...style },
      { name: `${label} validation`, points: losses.evals.map((row) => ({ x: row.step * scale, y: row.val_loss })), dots: true, ...style },
    ];
  });
}

/** The evaluation nearest `step` (the earlier of two as near), or undefined for a run with none. */
export function nearestEval(evals: RunLossEval[], step: number): RunLossEval | undefined {
  let best: RunLossEval | undefined;
  for (const row of evals) {
    if (best === undefined || Math.abs(row.step - step) < Math.abs(best.step - step)) best = row;
  }
  return best;
}

/** How a run is named on a comparison: its short id, with its part in an experiment. */
export function runLabel(run: RunInfo): string {
  return run.experiment ? `${shortId(run.id)} (${run.experiment.role})` : shortId(run.id);
}

// ---------------------------------------------------------------- what the runs trained on

export interface TrainedOnRow {
  label: string;
  values: string[];
}

function recordOf(run: RunInfo): TrainedOn | null {
  const record = run.config.trained_on;
  return typeof record === "object" && record !== null ? (record as TrainedOn) : null;
}

/** A hash as the page shows it: its first twelve characters, enough to tell two apart. */
function shortHash(hash: string | undefined): string {
  return hash ? hash.slice(0, 12) : "not recorded";
}

function describeCleaning(cleaning: TrainedOn["cleaning"] | undefined): string {
  if (!cleaning) return "not recorded";
  return cleaning.length === 0 ? "none" : cleaning.map((step) => step.name).join(", ");
}

const NOT_RECORDED = "not recorded";

/**
 * What differs in what the runs trained on, from the record each new run keeps of it
 * (`config.trained_on`, as `GET /api/runs/{id}/trained-on` returns it as `recorded`):
 * rows for the dataset's fingerprint, its cleaning steps, the tokeniser's file and
 * the sampling, where they differ; and warnings when the comparison is not like for
 * like. Different data makes the losses not directly comparable; a different
 * tokeniser makes a loss per token a different measure.
 *
 * When a run predates the record, the runs are compared by the dataset and tokeniser
 * they name instead (`dataset_id`, `tokeniser_id`): that tells different ones apart,
 * though not a dataset whose text changed under the same id.
 */
export function trainedOnDiff(runs: RunInfo[]): { rows: TrainedOnRow[]; warnings: string[] } {
  const records = runs.map(recordOf);
  const rows: TrainedOnRow[] = [];
  const warnings: string[] = [];
  const add = (label: string, read: (record: TrainedOn) => string) => {
    const values = records.map((record) => (record ? read(record) : NOT_RECORDED));
    if (new Set(values).size > 1) rows.push({ label, values });
  };
  add("Dataset fingerprint", (record) => shortHash(record.dataset_fingerprint));
  add("Cleaning steps", (record) => describeCleaning(record.cleaning));
  add("Tokeniser file", (record) => shortHash(record.tokeniser_sha256));
  add("Sampling", (record) => record.sampling ?? NOT_RECORDED);

  const missing = runs.filter((_, index) => records[index] === null).map((run) => shortId(run.id));
  const allRecorded = missing.length === 0;
  const named = (run: RunInfo, key: string) => String(run.config[key] ?? "");
  const datasets = allRecorded ? records.map((record) => record?.dataset_fingerprint) : runs.map((run) => named(run, "dataset_id"));
  const tokenisers = allRecorded ? records.map((record) => record?.tokeniser_sha256) : runs.map((run) => named(run, "tokeniser_id"));
  const differentData = new Set(datasets).size > 1;

  if (!allRecorded) {
    const who = missing.length === 1 ? `Run ${missing[0]} was` : `Runs ${missing.join(", ")} were`;
    warnings.push(
      differentData
        ? `${who} made before runs recorded exactly what they trained on, so the runs are compared by the dataset and tokeniser they name.`
        : `${who} made before runs recorded exactly what they trained on. The runs name the same dataset, but whether its text was exactly the same when each trained cannot be told.`,
    );
  }
  if (differentData) {
    warnings.push(
      allRecorded
        ? "These runs trained on different data (their datasets' fingerprints differ), so their losses are not directly comparable: a loss is measured on each run's own validation text."
        : "These runs trained on different datasets, so their losses are not directly comparable: a loss is measured on each run's own validation text.",
    );
  }
  if (new Set(tokenisers).size > 1) {
    warnings.push(
      "These runs used different tokenisers, so a loss per token is not on the same scale: a token is a different amount of text in each. Compared per character they would be, but the lab does not report a loss per character for a run, so the losses here are per token.",
    );
  }
  return { rows, warnings };
}

/** The native trainer repeats its sampled windows when these exact inputs and settings agree. */
export function matchedLossWindows(runs: RunInfo[]): boolean {
  const digest = /^[a-f0-9]{64}$/;
  function population(run: RunInfo) {
    const record = recordOf(run);
    const { seed, batch_size, block_size, use_causal_mask } = run.config;
    if (run.kind !== "gpt" || !record || !digest.test(record.dataset_fingerprint) ||
        !digest.test(record.tokeniser_sha256) || !digest.test(record.text_sha256?.train ?? "") ||
        !digest.test(record.text_sha256?.val ?? "") ||
        ![seed, batch_size, block_size].every(value => typeof value === "number" && Number.isSafeInteger(value))) return null;
    return JSON.stringify([record.dataset_fingerprint, record.tokeniser_sha256, record.text_sha256.train,
      record.text_sha256.val, seed, batch_size, block_size, use_causal_mask !== false]);
  }
  const known = runs.map(population);
  return known[0] !== null && known.every(value => value === known[0]);
}

// ---------------------------------------------------------------- the measured numbers

/** The calibration's early window: the first 100 steps (`EARLY_STEPS`). */
const EARLY_STEPS = 100;

/** The largest amount a step's loss rose above the lowest loss before it (`largest_rise`). */
function largestRise(losses: number[]): number {
  let rise = 0;
  let lowest = Number.POSITIVE_INFINITY;
  for (const loss of losses) {
    if (loss - lowest > rise) rise = loss - lowest;
    lowest = Math.min(lowest, loss);
  }
  return rise;
}

/** The measured numbers the losses can give; the rest need the text, the gradients or the time. */
export const LOSS_MEASURES = new Set(["val_loss", "train_loss", "first_val_loss", "best_val_loss", "val_rise_from_best", "largest_rise", "early_rise"]);

export function isRiseMeasure(metric: string): boolean {
  return metric === "largest_rise" || metric === "early_rise";
}

/** Four decimals, as the calibration keeps every number before checking it. */
function fourDecimals(value: number | null): number | null {
  return value === null ? null : Math.round(value * 1e4) / 1e4;
}

/**
 * A measured number of an experiment, for one run, from its losses, as
 * `scripts/calibrate_experiments.py` `summarise` works it out, to four decimals as it
 * keeps them; null for a number the losses cannot give (word shares need the training
 * text, gradients the layer statistics) or a run with no evaluation yet.
 */
export function measureOf(metric: string, losses: RunLosses): number | null {
  return fourDecimals(rawMeasure(metric, losses));
}

/**
 * A run's number as the calibration judges a run that broke down (`metric`): from the
 * losses recorded before failure. Calibration counts absent evaluation measures as
 * infinite, and starts the largest-rise calculation at zero even with no step losses.
 * Numbers the losses cannot give stay null.
 */
export function brokenMeasureOf(metric: string, losses: RunLosses): number | null {
  if (!LOSS_MEASURES.has(metric)) return null;
  return measureOf(metric, losses) ?? (isRiseMeasure(metric) ? 0 : Number.POSITIVE_INFINITY);
}

function rawMeasure(metric: string, losses: RunLosses): number | null {
  const { evals, steps } = losses;
  const last = evals[evals.length - 1];
  const first = evals[0];
  const best = evals.reduce<RunLossEval | undefined>((low, row) => (low === undefined || row.val_loss < low.val_loss ? row : low), undefined);
  switch (metric) {
    case "val_loss":
      return last?.val_loss ?? null;
    case "train_loss":
      return last?.train_loss ?? null;
    case "first_val_loss":
      return first?.val_loss ?? null;
    case "best_val_loss":
      return best?.val_loss ?? null;
    case "val_rise_from_best":
      return last && best ? last.val_loss - best.val_loss : null;
    case "largest_rise":
      return steps.length > 0 ? largestRise(steps.map((row) => row.loss)) : null;
    case "early_rise":
      return steps.length > 0 ? largestRise(steps.slice(0, EARLY_STEPS).map((row) => row.loss)) : null;
    default:
      return null;
  }
}

/**
 * Whether a measured check (`check_holds`) holds between this baseline and variant,
 * reading each number with `baseline` and `variant`; null when a number it needs
 * cannot be worked out here.
 */
export function checkHolds(
  check: MeasuredCheck | MeasuredCheck[],
  baseline: (metric: string) => number | null,
  variant: (metric: string) => number | null,
): boolean | null {
  if (Array.isArray(check)) {
    const results = check.map((one) => checkHolds(one, baseline, variant));
    if (results.includes(null)) return null;
    return results.every(Boolean);
  }
  const b = baseline(check.metric);
  const v = variant(check.metric);
  const { op, value } = check;
  if (op === "variant_above") return v === null ? null : v > value;
  if (op === "baseline_above") return b === null ? null : b > value;
  if (b === null || v === null) return null;
  switch (op) {
    case "ratio_above":
      return v > b * value;
    case "ratio_below":
      return v < b * value;
    case "diff_above":
      return v > b + value;
    case "diff_below":
      return v < b + value;
    case "close":
      return Math.abs(v - b) < value;
    default:
      return null;
  }
}
