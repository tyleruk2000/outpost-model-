import type { RunEvalRow, RunStepRow } from "../../../api/types";

export function evaluatedAt(rows: RunEvalRow[], step: number) {
  let exact: RunEvalRow | undefined;
  let earlier: RunEvalRow | undefined;
  let later: RunEvalRow | undefined;
  for (const row of rows) {
    if (row.step === step) exact = row;
    else if (row.step < step && (earlier === undefined || row.step > earlier.step)) earlier = row;
    else if (row.step > step && (later === undefined || row.step < later.step)) later = row;
  }
  return { exact, earlier, later };
}

export function perplexity(kind: string, loss: number | undefined): number | null {
  if (kind !== "gpt" || loss === undefined || !Number.isFinite(loss) || loss < 0) return null;
  const value = Math.exp(loss);
  return Number.isFinite(value) ? value : null;
}

/** Distinguish the known subtotal from an exact total over the retained history. */
export function retainedWork(rows: RunStepRow[], step: number) {
  const counts = new Map<number, number | null>();
  for (const row of rows) {
    if (!Number.isSafeInteger(row.step) || row.step < 1 || row.step > step) continue;
    const count = row.input_tokens;
    counts.set(row.step, counts.has(row.step) || count === undefined || !Number.isSafeInteger(count) || count < 1
      ? null : count);
  }
  let sum = 0;
  let recorded = 0;
  for (const count of counts.values()) {
    if (count === null) continue;
    sum += count;
    recorded++;
  }
  const subtotal = Number.isSafeInteger(sum) ? sum : null;
  return { total: recorded === step ? subtotal : null, subtotal, recorded };
}

export const UPDATE_WINDOW = 5;
export const UPDATE_FRESH_MS = 15_000;

/** Use contiguous observed update intervals and leave evaluation and saves outside the estimate. */
export function updateWork(rows: RunStepRow[], target: number) {
  const last = rows.at(-1)?.step;
  if (last === undefined || !Number.isSafeInteger(last) || !Number.isSafeInteger(target) || target <= last) return null;
  let elapsed = 0;
  let count = 0;
  for (let i = rows.length - 1; i >= 0 && count < UPDATE_WINDOW; i--) {
    const row = rows[i];
    const seconds = row?.step_duration_s;
    if (!row || row.step !== last - count || seconds === undefined || !Number.isFinite(seconds) || seconds <= 0) break;
    elapsed += seconds;
    count++;
  }
  if (count < 2) return null;
  const rate = count / elapsed;
  const remaining = target - last;
  const seconds = remaining / rate;
  return Number.isFinite(seconds) && seconds > 0 && Number.isFinite(rate)
    ? { first: last - count + 1, last, remaining, rate, seconds } : null;
}
