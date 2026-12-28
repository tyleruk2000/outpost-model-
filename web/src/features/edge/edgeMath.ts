/**
 * Medians, ranges and sums the speed, size and quality screen shows, worked out here from
 * the raw rows of a saved `bench.json`, so a test (or a person) can recompute every figure
 * from the file. The server keeps raw rows only (`server/modellab/edge/bench.py`).
 */

import type { BenchVariant, Repetition, VariantId } from "./edgeApi";

export interface Spread { median: number; min: number; max: number; count: number }

/** The middle value (the mean of the two middle values for an even count), or null for none. */
export function median(values: readonly number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

/** The median, the smallest and the largest of `values`, or null for none. */
export function spread(values: readonly number[]): Spread | null {
  const middle = median(values);
  if (middle === null) return null;
  return { median: middle, min: Math.min(...values), max: Math.max(...values), count: values.length };
}

export type RungId = "file_read" | "new_process" | "bytes_received" | "first_load" | "loaded_process" | "warm";

export interface Rung {
  id: RungId;
  label: string;
  /** Whose clock measured it. */
  clock: string;
  spread: Spread;
}

/** What each rung is, in the order the code runs them (`edge/host.py` `run_timing`, `edge/worker.py` `_timing`). */
export const RUNGS: readonly { id: RungId; label: string; clock: string; what: string }[] = [
  { id: "file_read", label: "File read", clock: "the lab's clock",
    what: "Reading the variant's file into memory, before the process starts. After the first bench this usually comes from the operating system's page cache, which the lab cannot empty." },
  { id: "new_process", label: "New process", clock: "the lab's clock",
    what: "From just before the process starts to its ready byte: Python, PyTorch and the lab's model code importing." },
  { id: "bytes_received", label: "Bytes received", clock: "the process's clock",
    what: "From the ready byte to holding the whole request and the file's bytes from its pipe: a copy on one machine." },
  { id: "first_load", label: "First load in the new process", clock: "the process's clock",
    what: "Building the model from those bytes, then making the first token." },
  { id: "loaded_process", label: "Loaded process", clock: "a sum of two measurements",
    what: "The lab's read of the file plus this process building the model again from bytes it already held and making a first token: what a process that is already running would pay to load the model." },
  { id: "warm", label: "Warm", clock: "the process's clock",
    what: "The first token of each warm reply, from a model already built and already used." },
];

function values(repetitions: readonly Repetition[], id: RungId): number[] {
  switch (id) {
    case "file_read": return repetitions.map(r => r.file_read_ms);
    case "new_process": return repetitions.map(r => r.new_process_ms);
    case "bytes_received": return repetitions.map(r => r.bytes_received_ms);
    case "first_load": return repetitions.map(r => r.model_built_ms + r.first_token_ms);
    case "loaded_process": return repetitions.map(r => r.loaded_process_ms.value);
    case "warm": return repetitions.flatMap(r => r.warm.map(w => w.first_token_ms));
  }
}

/** Each rung's median and range over the repetitions, in milliseconds; empty without repetitions. */
export function ladder(repetitions: readonly Repetition[]): Rung[] {
  if (!repetitions.length) return [];
  return RUNGS.map(({ id, label, clock }) => ({ id, label, clock, spread: spread(values(repetitions, id))! }));
}

/** The rung with the largest median among those a start from nothing pays (not the warm one, not the sum). */
export function dominantRung(rungs: readonly Rung[]): Rung | null {
  const paid = rungs.filter(rung => ["file_read", "new_process", "bytes_received", "first_load"].includes(rung.id));
  return paid.reduce<Rung | null>((best, rung) => (best === null || rung.spread.median > best.spread.median ? rung : best), null);
}

/** From nothing to the first token: file read, new process, bytes received, model built and first token, per repetition. */
export function fromNothing(repetition: Repetition): number {
  return repetition.file_read_ms + repetition.new_process_ms + repetition.bytes_received_ms
    + repetition.model_built_ms + repetition.first_token_ms;
}

export interface Speed {
  id: VariantId;
  warmFirstToken: Spread | null;
  laterTokensPerSecond: Spread | null;
  fromNothing: Spread | null;
  loadedProcess: Spread | null;
  peakResident: Spread | null;
  modelAdded: Spread | null;
}

/** One variant's speed and memory row, from its raw repetitions; null figures where it was not timed. */
export function speed(variant: BenchVariant): Speed {
  const repetitions = variant.timing?.repetitions ?? [];
  const warm = repetitions.flatMap(r => r.warm);
  const rates = warm.map(w => w.later_tokens_per_second).filter((rate): rate is number => rate !== null);
  const added = repetitions.map(r => r.memory.model_added_bytes).filter((bytes): bytes is number => bytes !== null);
  return {
    id: variant.id,
    warmFirstToken: spread(warm.map(w => w.first_token_ms)),
    laterTokensPerSecond: spread(rates),
    fromNothing: spread(repetitions.map(fromNothing)),
    loadedProcess: spread(repetitions.map(r => r.loaded_process_ms.value)),
    peakResident: spread(repetitions.map(r => r.memory.max_rss.bytes)),
    modelAdded: spread(added),
  };
}

/**
 * The wait for the first token if the machine were `roundTripMs` away: the person's own
 * round trip plus this computer's measured median. Null without a usable round trip.
 */
export function withRoundTrip(roundTripMs: number | null, measuredMs: number | null): number | null {
  if (roundTripMs === null || measuredMs === null || !Number.isFinite(roundTripMs) || roundTripMs < 0) return null;
  return roundTripMs + measuredMs;
}

/** A typed round trip in milliseconds, or null when the field is empty or not a number of zero or more. */
export function parseRoundTrip(text: string): number | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const value = Number(trimmed);
  return Number.isFinite(value) && value >= 0 ? value : null;
}

/** Milliseconds to three significant figures, with the unit: "2,010 ms", "14.9 ms", "0.491 ms". */
export function ms(value: number): string {
  if (value >= 1000) return `${Math.round(value).toLocaleString("en-GB")} ms`;
  return `${Number(value.toPrecision(3)).toString()} ms`;
}

/** A median with its range and count: "15.5 ms (14.9 to 16.1, 2 values)"; a single value says so. */
export function msSpread(value: Spread, unit: "ms" | "tokens a second" = "ms"): string {
  const show = (n: number) => unit === "ms" ? ms(n).replace(/ ms$/, "") : Math.round(n).toLocaleString("en-GB");
  const middle = unit === "ms" ? ms(value.median) : `${show(value.median)} tokens a second`;
  return value.count > 1 ? `${middle} (${show(value.min)} to ${show(value.max)}, ${value.count} values)` : `${middle} (one value)`;
}
