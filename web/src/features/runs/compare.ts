/**
 * Comparing runs, as plain functions: the settings that differ, the loss series for
 * one chart, the nearest evaluation to a step, what differs in the data the runs
 * trained on, and the numbers the guided experiments were measured by, worked out
 * from a run's losses the way `scripts/calibrate_experiments.py` works them out.
 */

import type { MeasuredCheck, RunConfig, RunInfo, RunLossEval, RunLosses, TrainedOn } from "../../api/types";
import type { ChartSeries } from "../../components/LineChart";
import { shown } from "../fleet";
import { shortId } from "../../api/runQueries";
import { type RecordNames, runLabel, runName, shortId as shortIdOf } from "../../components/recordNames";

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

/**
 * How the runs are named side by side, with `recordNames.runLabel`. Runs compared together
 * often share a dataset and tokeniser; then every column and legend entry would repeat the
 * same words before the short id that tells them apart, so each is named by its id (and its
 * part in an experiment) alone and the name they share is given once (`shared`).
 */
export function compareLabels(runs: RunInfo[], names: RecordNames): { shared: string | null; labels: string[] } {
  const first = runs.length > 1 && runs[0] ? runName(runs[0], names) : null;
  const shared = first !== null && runs.every((run) => runName(run, names) === first) ? first : null;
  return { shared, labels: runs.map((run) => runLabel(run, names, { idOnly: shared !== null })) };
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
  return hash ? shortIdOf(hash, "digest") : "not recorded";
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

/**
 * The native trainer repeats its sampled windows when these exact inputs and settings
 * agree: the recorded text of both splits (`text_sha256.train` and `.validation`, as
 * `datasets/provenance.py trained_on` records them), the tokeniser, the seed, the batch,
 * the context, the mask and how windows are drawn (`sampling`; "random" when a record
 * predates it, as the server reads it).
 */
export function matchedLossWindows(runs: RunInfo[]): boolean {
  const digest = /^[a-f0-9]{64}$/;
  function population(run: RunInfo) {
    const record = recordOf(run);
    const { seed, batch_size, block_size, use_causal_mask } = run.config;
    if (run.kind !== "gpt" || !record || !digest.test(record.dataset_fingerprint) ||
        !digest.test(record.tokeniser_sha256) || !digest.test(record.text_sha256?.train ?? "") ||
        !digest.test(record.text_sha256?.validation ?? "") ||
        ![seed, batch_size, block_size].every(value => typeof value === "number" && Number.isSafeInteger(value))) return null;
    return JSON.stringify([record.dataset_fingerprint, record.tokeniser_sha256, record.text_sha256.train,
      record.text_sha256.validation, seed, batch_size, block_size, use_causal_mask !== false, record.sampling ?? "random"]);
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

// ---------------------------------------------------------------- runs on other machines

/** The most runs compared at once (`server/modellab/fleet/compare.py MAX_RUNS`). */
export const MAX_COMPARED = 8;

/** One id of `?ids=`: a run made here, or `m:<machine>:<run>` for a copy of a run sent to a machine. */
export interface CompareEntry {
  key: string;
  machine: string | null;
  run: string;
}

const LOCAL_ID = /^[0-9a-f]{12}$/;
const REMOTE_ID = /^m:([0-9a-f]{32}):([0-9a-f]{12})$/;

/**
 * The ids in the address, each once, in order, each in full: a run id of 12
 * characters 0 to 9 and a to f, or `m:<32 of them>:<12 of them>`. Spaces around an id
 * and empty places are ignored, as before. Anything else, or more than
 * `MAX_COMPARED` when one is a run on a machine (the server's limit; a comparison of
 * runs made here has never had one), is refused with words that say why; fewer than
 * two is not an error (the page asks for more).
 */
export function parseCompareIds(value: string | null): { entries: CompareEntry[]; error: string | null } {
  const parts = (value ?? "").split(",").map((part) => part.trim()).filter(Boolean);
  const entries: CompareEntry[] = [];
  for (const part of parts) {
    const remote = REMOTE_ID.exec(part);
    if (!LOCAL_ID.test(part) && !remote) {
      return { entries: [], error: "The address names something that is not a run: each must be a run id of 12 characters 0 to 9 and a to f, or m:<machine>:<run> for a run sent to a machine." };
    }
    if (!entries.some((entry) => entry.key === part)) {
      entries.push(remote ? { key: part, machine: remote[1] as string, run: remote[2] as string } : { key: part, machine: null, run: part });
    }
  }
  if (entries.length > MAX_COMPARED && entries.some((entry) => entry.machine !== null)) return { entries: [], error: `The address names ${entries.length} runs; at most ${MAX_COMPARED} are compared at once.` };
  return { entries, error: null };
}

/** `GET /api/fleet/compare`: one run as the comparison read it (`fleet/compare.py _run_view`). */
export interface ComparedRun {
  key: string;
  where: "here" | "machine";
  run_id: string;
  kind: string;
  status: string | null;
  step: number | null;
  total_steps: number | null;
  /** For a run on a machine: which, its name here, and when it was last heard from and asked. */
  machine: { id: string; name: string; removed: boolean; heard_at: number | null; checked_at: number | null; lab_version_now: string | null } | null;
  settings: Record<string, string | number | boolean | null>;
  environment: { lab_version: string | null; torch_version: string | null; python_version: string | null; operating_system: string | null; machine: string | null; recorded_at: string | null; devices: string[]; threads: number | null } | null;
  summary: { peak_rss_bytes: number | null; peak_gpu_bytes: number | null; mean_tokens_per_s: number | null; duration_s: number | null; device: string | null } | null;
  device: string | null;
  final_val_loss: number | null;
  rows: { steps: number; evals: number; set_aside: number; complete: boolean; damaged: boolean; capped: boolean; diverged: boolean };
  measures: { mean_tokens_per_s: number | null; median_tokens_per_s_after_warmup: number | null; steps_after_warmup: number; step_time_to_target: number | null; target_reached_at_step: number | null };
  /** A copy's evaluations for the chart and samples; null for a run made here (it has its own `/losses`). */
  evals: RunLossEval[] | null;
  evals_thinned: boolean;
  tokens_per_step: number | null;
}

/** How `run` compares with `against` at the steps both recorded. */
export interface LossMatch {
  run: string;
  against: string;
  steps_compared: number;
  evals_compared: number;
  identical: boolean;
  first_difference: { step: number; what: "training batch" | "validation"; values: [number, number]; difference: number } | null;
  largest_difference: number | null;
  differing: number;
}

export interface CompareReason {
  code: string;
  run: string | null;
}

/** `GET /api/fleet/compare`. */
export interface FleetComparison {
  runs: ComparedRun[];
  warmup_steps: number;
  target: { value: number | null; default: number | null; chosen: boolean };
  like_for_like: { settings_checked: string[]; settings_differ: string[]; same_settings: boolean; same_data: boolean | null };
  losses: LossMatch[];
  versions: { state: "same" | "differ" | "unknown"; values: (string | null)[] };
  devices: { values: (string | null)[]; same_kind: boolean | null };
  reasons: CompareReason[];
}

// Reading the answer. The server checked every value it read from a copy; the page
// checks again before any arithmetic or chart, so a value that is not what it should be
// is shown as unknown and never reaches a sum, a scale or the DOM as anything but text.

type Raw = Record<string, unknown>;

const object = (value: unknown): Raw | null => (typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Raw) : null);
const finite = (value: unknown, low = Number.NEGATIVE_INFINITY, high = Number.POSITIVE_INFINITY): number | null =>
  typeof value === "number" && Number.isFinite(value) && value >= low && value <= high ? value : null;
const whole = (value: unknown): number | null => (typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null);
const flag = (value: unknown): boolean => value === true;
/** Text from a machine: cleaned of control and direction characters and cut, as the Machines screen does. */
const words = (value: unknown, limit: number): string | null => shown(value, limit);
const ids = (value: unknown, pattern: RegExp): string | null => (typeof value === "string" && pattern.test(value) ? value : null);

function readEval(value: unknown): RunLossEval | null {
  const row = object(value);
  if (!row) return null;
  const step = whole(row.step);
  const train = finite(row.train_loss, 0, 1e6);
  const val = finite(row.val_loss, 0, 1e6);
  if (step === null || train === null || val === null) return null;
  // A sample is model output and keeps its line breaks; it is only ever React text.
  return { step, train_loss: train, val_loss: val, sample: typeof row.sample === "string" ? row.sample.slice(0, 4000) : "" };
}

function readRun(value: unknown): ComparedRun | null {
  const run = object(value);
  if (!run) return null;
  const key = typeof run.key === "string" && (LOCAL_ID.test(run.key) || REMOTE_ID.test(run.key)) ? run.key : null;
  const runId = ids(run.run_id, LOCAL_ID);
  if (key === null || runId === null) return null;
  const machine = object(run.machine);
  const environment = object(run.environment);
  const summary = object(run.summary);
  const rows = object(run.rows) ?? {};
  const measures = object(run.measures) ?? {};
  const settings: ComparedRun["settings"] = {};
  for (const [name, setting] of Object.entries(object(run.settings) ?? {}).slice(0, 64)) {
    if (!/^[a-z_]{1,64}$/.test(name)) continue;
    if (typeof setting === "string") settings[name] = setting.slice(0, 4000);
    else if (typeof setting === "boolean" || setting === null || finite(setting) !== null) settings[name] = setting as number | boolean | null;
  }
  const evals = Array.isArray(run.evals) ? run.evals.slice(0, 2000).map(readEval).filter((row): row is RunLossEval => row !== null) : null;
  return {
    key, where: run.where === "machine" && machine ? "machine" : "here", run_id: runId,
    kind: words(run.kind, 40) ?? "unknown", status: words(run.status, 20), step: whole(run.step), total_steps: whole(run.total_steps),
    machine: machine ? {
      id: ids(machine.id, /^[0-9a-f]{32}$/) ?? "", name: words(machine.name, 80) ?? "a machine", removed: flag(machine.removed),
      heard_at: whole(machine.heard_at), checked_at: whole(machine.checked_at), lab_version_now: words(machine.lab_version_now, 80),
    } : null,
    settings,
    environment: environment ? {
      lab_version: words(environment.lab_version, 80), torch_version: words(environment.torch_version, 80),
      python_version: words(environment.python_version, 80), operating_system: words(environment.operating_system, 200),
      machine: words(environment.machine, 80), recorded_at: words(environment.recorded_at, 40),
      devices: Array.isArray(environment.devices) ? environment.devices.slice(0, 16).map((device) => words(device, 16)).filter((device): device is string => device !== null) : [],
      threads: whole(environment.threads),
    } : null,
    summary: summary ? {
      peak_rss_bytes: whole(summary.peak_rss_bytes), peak_gpu_bytes: whole(summary.peak_gpu_bytes),
      mean_tokens_per_s: finite(summary.mean_tokens_per_s, 0), duration_s: finite(summary.duration_s, 0), device: words(summary.device, 16),
    } : null,
    device: words(run.device, 16),
    final_val_loss: finite(run.final_val_loss, 0, 1e6),
    rows: {
      steps: whole(rows.steps) ?? 0, evals: whole(rows.evals) ?? 0, set_aside: whole(rows.set_aside) ?? 0, complete: flag(rows.complete),
      damaged: flag(rows.damaged), capped: flag(rows.capped), diverged: flag(rows.diverged),
    },
    measures: {
      mean_tokens_per_s: finite(measures.mean_tokens_per_s, 0, 1e12), median_tokens_per_s_after_warmup: finite(measures.median_tokens_per_s_after_warmup, 0, 1e12),
      steps_after_warmup: whole(measures.steps_after_warmup) ?? 0, step_time_to_target: finite(measures.step_time_to_target, 0, 1e15),
      target_reached_at_step: whole(measures.target_reached_at_step),
    },
    evals, evals_thinned: flag(run.evals_thinned), tokens_per_step: whole(run.tokens_per_step),
  };
}

function readMatch(value: unknown): LossMatch | null {
  const match = object(value);
  if (!match || typeof match.run !== "string" || typeof match.against !== "string") return null;
  const first = object(match.first_difference);
  const values = Array.isArray(first?.values) ? first.values.map((one) => finite(one)) : [];
  const step = whole(first?.step);
  const difference = finite(first?.difference, 0);
  const firstDifference = first && step !== null && difference !== null && values.length === 2 && values.every((one) => one !== null)
    ? { step, what: first.what === "validation" ? "validation" as const : "training batch" as const, values: values as [number, number], difference }
    : null;
  return {
    run: match.run, against: match.against, steps_compared: whole(match.steps_compared) ?? 0, evals_compared: whole(match.evals_compared) ?? 0,
    identical: flag(match.identical) && firstDifference === null, first_difference: firstDifference,
    largest_difference: finite(match.largest_difference, 0), differing: whole(match.differing) ?? 0,
  };
}

/** The comparison as the page uses it, every value checked; null if it is not one. */
export function readComparison(value: unknown): FleetComparison | null {
  const answer = object(value);
  if (!answer || !Array.isArray(answer.runs)) return null;
  const runs = answer.runs.slice(0, MAX_COMPARED).map(readRun);
  if (runs.length < 1 || runs.some((run) => run === null)) return null;
  const target = object(answer.target) ?? {};
  const like = object(answer.like_for_like) ?? {};
  const names = (list: unknown) => (Array.isArray(list) ? list.filter((name): name is string => typeof name === "string" && /^[a-z_]{1,64}$/.test(name)) : []);
  const versions = object(answer.versions) ?? {};
  const devices = object(answer.devices) ?? {};
  const state = versions.state === "same" || versions.state === "differ" ? versions.state : "unknown";
  return {
    runs: runs as ComparedRun[],
    warmup_steps: whole(answer.warmup_steps) ?? 10,
    target: { value: finite(target.value, 0, 1e6), default: finite(target.default, 0, 1e6), chosen: flag(target.chosen) },
    like_for_like: {
      settings_checked: names(like.settings_checked), settings_differ: names(like.settings_differ),
      same_settings: flag(like.same_settings), same_data: like.same_data === true ? true : like.same_data === false ? false : null,
    },
    losses: Array.isArray(answer.losses) ? answer.losses.slice(0, MAX_COMPARED).map(readMatch).filter((match): match is LossMatch => match !== null) : [],
    versions: { state, values: Array.isArray(versions.values) ? versions.values.slice(0, MAX_COMPARED).map((one) => words(one, 80)) : [] },
    devices: {
      values: Array.isArray(devices.values) ? devices.values.slice(0, MAX_COMPARED).map((one) => words(one, 16)) : [],
      same_kind: devices.same_kind === true ? true : devices.same_kind === false ? false : null,
    },
    reasons: Array.isArray(answer.reasons)
      ? answer.reasons.slice(0, 200).flatMap((reason) => {
        const found = object(reason);
        return found && typeof found.code === "string" && /^[a-z_]{1,40}$/.test(found.code)
          ? [{ code: found.code, run: typeof found.run === "string" ? found.run : null }] : [];
      })
      : [],
  };
}

/** How a compared run is named on the page: its short id, and the machine's name for a run on one. */
export function comparedLabel(run: ComparedRun): string {
  return run.machine ? `${run.machine.name} · ${shortId(run.run_id)}` : shortId(run.run_id);
}

/** Where a compared run's own page is: the remote run page for a run on a machine. */
export function comparedHref(run: ComparedRun, anchor = ""): string {
  return run.machine ? `/machines/${run.machine.id}/runs/${run.run_id}` : `/runs/${run.run_id}${anchor}`;
}

/**
 * Why a comparison of speed or loss is not meaningful yet, in words about the run named.
 * `label` names the run; `machine` its machine, for a run on one.
 */
export function reasonWords(code: string, label: string, machine: string | null, settingsDiffer: string[] = []): string {
  const where = machine ? ` (as last fetched from ${machine})` : "";
  switch (code) {
    case "not_gpt":
      return `${label} is not a GPT run, and only GPT runs record the step times and environment this comparison needs.`;
    case "not_heard":
      return `Nothing has been fetched yet about ${label} from ${machine ?? "its machine"}. Open its page to fetch its rows.`;
    case "still_training":
      return `${label} was still training or waiting${where}, so its numbers will change.${machine ? " Open its page to fetch the rest." : ""}`;
    case "run_failed":
      return `${label} did not finish${where}: it failed or was interrupted, so its numbers cover only part of the run.`;
    case "copy_damaged":
      return `Part of the copy of ${label} kept here could not be read, so the rows after it were left out.`;
    case "copy_capped":
      return `The copy of ${label} is full (a copy keeps at most 200,000 rows of each kind). The rest stays on ${machine ?? "its machine"}.`;
    case "copy_diverged":
      return `${machine ?? "The machine"} rewrote some of ${label}'s rows (the run was carried on there), so the copy will be fetched again from the start when its page is opened.`;
    case "rows_set_aside":
      return `Some of ${label}'s rows held a value that is not a usable number, or repeated a step, and were set aside.`;
    case "steps_missing":
      return `${label} has no row for some of its steps${where}, so sums over its steps would come out too small.`;
    case "data_unrecorded":
      return `${label} has no record of exactly which text and tokeniser it trained on${where}.`;
    case "environment_missing":
      return `${label} has no record of the lab and PyTorch versions and threads it was queued with${where}.`;
    case "hardware_missing":
      return `${label} has no hardware summary${where} (it is written when a run ends), so its peak memory is unknown.`;
    case "different_settings":
      return `The runs were trained with different settings (${settingsDiffer.join(", ") || "see below"}), so their speed and losses differ for that reason too.`;
    case "different_data":
      return "The runs trained on different text or with a different tokeniser, so their losses are not measured on the same thing.";
    default:
      return `${label}: ${code.replace(/_/g, " ")}.`;
  }
}
