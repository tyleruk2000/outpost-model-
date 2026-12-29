/**
 * Rows a machine reported, checked here before any chart or table sees them.
 *
 * `schemas.py` read each row when it was fetched: its `type`, an integer `step`, known
 * numeric fields of their type, keys from a short alphabet, text cleaned. It does not
 * type what is nested inside a row (for example `layer_grad_norms`), and the existing
 * charts compare such values as numbers. So every value a chart reads is checked again
 * here: a whole step from 0 to `Number.MAX_SAFE_INTEGER`, finite numbers, nested numbers
 * kept only when finite, keys that could reach an object's prototype dropped, and text
 * cleaned and cut. A row that fails is left out, never mended.
 */

import type { RunEvalRow, RunStepRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { mergeRows } from "../runs/metrics";
import { shown } from "./MachineCard";

/** `schemas.py ROW_TEXT_LIMIT`: a row's text is at most this many characters. */
const ROW_TEXT = 4000;
const NESTED_KEYS = 256;
const KEY_TEXT = 80;
const UNSAFE_KEYS = new Set(["__proto__", "constructor", "prototype"]);

const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

/** A count the machine reported: a whole number from 0 to the largest one counted exactly, else null. */
export function reportedCount(value: unknown): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : null;
}

/** The finite numbers of a nested object, under keys safe to set, or undefined. */
function numbers(value: unknown): Record<string, number> | undefined {
  const source = record(value);
  if (!source) return undefined;
  const kept: [string, number][] = [];
  for (const [key, entry] of Object.entries(source).slice(0, NESTED_KEYS)) {
    const name = shown(key, KEY_TEXT);
    if (name === null || UNSAFE_KEYS.has(name) || !finite(entry)) continue;
    kept.push([name, entry]);
  }
  return Object.fromEntries(kept);
}

const OPTIONAL_NUMBERS = ["grad_clip", "step_duration_s", "epoch", "weight_update_norm", "weight_update_measure_s",
  "weight_update_copy_s", "weight_update_compare_s"] as const;
const OPTIONAL_COUNTS = ["input_tokens", "epochs_done"] as const;

function stepRow(value: unknown, runId: string): RunStepRow | null {
  const row = record(value);
  if (!row || row.type !== "run.step" || (row.run_id !== undefined && row.run_id !== runId)) return null;
  const step = reportedCount(row.step);
  if (step === null || !finite(row.loss) || !finite(row.lr) || !finite(row.grad_norm) || !finite(row.tokens_per_s)) return null;
  const kept: RunStepRow = { type: "run.step", run_id: runId, step, loss: row.loss, lr: row.lr, grad_norm: row.grad_norm, tokens_per_s: row.tokens_per_s };
  for (const name of OPTIONAL_NUMBERS) if (finite(row[name])) kept[name] = row[name] as number;
  for (const name of OPTIONAL_COUNTS) {
    const count = reportedCount(row[name]);
    if (count !== null) kept[name] = count;
  }
  if (row.weight_update_unavailable === "non_finite") kept.weight_update_unavailable = "non_finite";
  // Kept so a sent run measured on MPS is not read as the CPU, which an absent device means.
  if (row.weight_update_device === "cpu" || row.weight_update_device === "mps") kept.weight_update_device = row.weight_update_device;
  const norms = numbers(row.layer_grad_norms);
  if (norms !== undefined) kept.layer_grad_norms = norms;
  return kept;
}

function evalRow(value: unknown, runId: string): RunEvalRow | null {
  const row = record(value);
  if (!row || row.type !== "run.eval" || (row.run_id !== undefined && row.run_id !== runId)) return null;
  const step = reportedCount(row.step);
  if (step === null || !finite(row.train_loss) || !finite(row.val_loss)) return null;
  // Layer statistics and sample settings are not drawn from a copy: they are left out.
  return { type: "run.eval", run_id: runId, step, train_loss: row.train_loss, val_loss: row.val_loss,
    sample: shown(row.sample, ROW_TEXT) ?? "", layers: [] };
}

function inOrder<R extends { step: number }>(rows: (R | null)[]): R[] {
  return mergeRows<R>([], rows.filter((row): row is R => row !== null));
}

/** The training steps among `rows`, checked, in step order. */
export function stepRows(rows: readonly unknown[], runId: string): RunStepRow[] {
  return inOrder(rows.map(row => stepRow(row, runId)));
}

/** The evaluations among `rows`, checked, in step order. */
export function evalRows(rows: readonly unknown[], runId: string): RunEvalRow[] {
  return inOrder(rows.map(row => evalRow(row, runId)));
}

/** A step and total as reported, in words; null counts are said plainly. */
export function stepText(step: unknown, total: unknown): string {
  const done = reportedCount(step);
  const of = reportedCount(total);
  if (step === null || step === undefined) return "No step reported yet";
  if (done === null) return "Reported a step this lab cannot show (not a whole number from 0)";
  if (total === null || total === undefined) return `step ${formatCount(done)}`;
  return of === null ? `step ${formatCount(done)} of a total this lab cannot show` : `step ${formatCount(done)} of ${formatCount(of)}`;
}
