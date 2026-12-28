/**
 * The design's worked example followed on the person's own bench (lab-4gh.9, "One worked
 * example, end to end"): the same stages, the same figures and the same arithmetic as the
 * recorded example from the owner's Mac, side by side, with every way the two benches were
 * not measured alike said beside them. Pure: every figure is read or worked out here from
 * the two saved `bench.json` files (`edgeMath.ts` does the medians), and the recorded one
 * is never changed.
 */
import type { Bench, BenchVariant, MeasuredQuality, VariantId } from "./edgeApi";
import { median, speed } from "./edgeMath";
import type { EdgeEvidence, RecordedBenchEntry } from "./recordedEvidence";

/** The recorded bench to set beside the person's: one timed on the same device, else the first. */
export function recordedFor(bench: Bench, evidence: EdgeEvidence): RecordedBenchEntry | null {
  return evidence.benches.find(entry => entry.device === bench.settings.device) ?? evidence.benches[0] ?? null;
}

export interface SameWay {
  id: string; label: string; yours: string; recorded: string; same: boolean;
  /** What a difference means for the figures below; empty when they are the same. */
  differs: string;
}

const shapeKeys = ["n_layer", "n_head", "n_embd", "block_size", "vocab_size"] as const;
const shapeText = (bench: Bench) => {
  const a = bench.runs[0]!.architecture;
  return `${a.n_layer} ${a.n_layer === 1 ? "layer" : "layers"}, ${a.n_head} ${a.n_head === 1 ? "head" : "heads"}, ${a.n_embd} wide, context ${a.block_size}, vocabulary ${a.vocab_size}`;
};
const deviceText = (device: string) => device === "cpu" ? "CPU" : "MPS (the Mac’s graphics processor)";

/** Each way the two benches could have been measured differently, in the order the bench sets them. */
export function sameWay(bench: Bench, entry: RecordedBenchEntry): SameWay[] {
  const other = entry.bench;
  const row = (id: string, label: string, yours: string, recorded: string, differs: string): SameWay =>
    ({ id, label, yours, recorded, same: yours === recorded, differs: yours === recorded ? "" : differs });
  const s = bench.settings, r = other.settings, c = bench.conditions, o = other.conditions;
  return [
    row("shape", "The model’s shape", shapeText(bench), shapeText(other),
      "Another shape has other parameters, so every size and every quality figure is of another model: set side by side, they show how the two models differ, not how the bench does."),
    row("device", "Device the ladder was timed on", deviceText(s.device), deviceText(r.device),
      "Times on another device are not the same measurement: compare sizes and quality only."),
    row("threads", "Threads", String(s.threads), String(r.threads),
      "Another thread count changes every time: compare sizes and quality only."),
    row("repetitions", "New processes a variant, warm replies in each", `${s.repetitions}, ${s.warm_replies}`, `${r.repetitions}, ${r.warm_replies}`,
      "Each median is over another number of values, so it is steadier or less steady than the other."),
    row("reply", "Tokens a reply, temperature", `${s.max_new_tokens}, ${s.temperature}`, `${r.max_new_tokens}, ${r.temperature}`,
      "Later tokens a second are averaged over replies of another length."),
    row("windows", "Held-back batches for quality", String(s.evaluation_batches), String(r.evaluation_batches),
      "Losses and agreement are over another number of windows."),
    row("software", "Python, PyTorch", `${c.python}, ${c.torch}`, `${o.python}, ${o.torch}`,
      "Another PyTorch may build and run the model differently, so times may differ for that reason too."),
    row("computer", "Computer", `${c.platform}, ${c.machine}${c.cpu_count ? `, ${c.cpu_count} cores` : ""}`,
      `${o.platform}, ${o.machine}${o.cpu_count ? `, ${o.cpu_count} cores` : ""}`,
      "Times are this computer’s against another’s: a difference may be the computer, not the variant."),
  ];
}

/** The shapes match, so sizes and quality can be read side by side. */
export const sameShape = (bench: Bench, entry: RecordedBenchEntry) =>
  shapeKeys.every(key => bench.runs[0]!.architecture[key] === entry.bench.runs[0]!.architecture[key]);

/** Times can be read side by side only when the device and the threads match (the computer and its load still differ). */
export const timesComparable = (bench: Bench, entry: RecordedBenchEntry) =>
  bench.settings.device === entry.bench.settings.device && bench.settings.threads === entry.bench.settings.threads;

export type Basis = "measured" | "worked out" | "counted";

/** One figure of one bench: a number, or the reason there is none. */
export type Figure = { value: number; unit: "ms" | "bytes" | "count" | "tokens a second" | "loss" | "share" } | { none: string };

export interface StageRow { id: string; stage: string; label: string; basis: Basis; yours: Figure; recorded: Figure }

const VARIANTS: readonly VariantId[] = ["f32", "f16", "bf16", "int8-storage", "int4-storage", "int8-dynamic"];

function variantOf(bench: Bench, id: VariantId): BenchVariant | undefined {
  return bench.variants.find(variant => variant.id === id);
}

function fileBytes(bench: Bench, id: VariantId): Figure {
  const variant = variantOf(bench, id);
  if (!variant) return { none: "Not in this bench" };
  if (!variant.available || variant.file_bytes === undefined) return { none: `Not made: ${variant.reason ?? "no file"}` };
  return { value: variant.file_bytes, unit: "bytes" };
}

function timed(bench: Bench, id: VariantId, pick: (s: ReturnType<typeof speed>) => number | null, unit: "ms" | "tokens a second"): Figure {
  const variant = variantOf(bench, id);
  if (!variant) return { none: "Not in this bench" };
  if (!variant.timing || variant.timing.unavailable || !variant.timing.repetitions?.length) {
    return { none: `Not timed: ${variant.timing?.unavailable ?? variant.reason ?? "no repetitions"}` };
  }
  const value = pick(speed(variant));
  return value === null ? { none: "Not measured" } : { value, unit };
}

function quality(bench: Bench, id: VariantId, field: "held_back_loss" | "top_token_agreement"): Figure {
  const run = bench.quality[bench.runs[0]!.run_id];
  if (!run) return { none: "Not measured" };
  if ("unavailable" in run) return { none: `Not measured: ${run.unavailable}` };
  const row = (run as MeasuredQuality).variants[id];
  if (!row) return { none: "Not in this bench" };
  if (row.unavailable) return { none: `Not measured: ${row.unavailable}` };
  const value = row[field];
  return value === undefined ? { none: "Not measured" } : { value, unit: field === "held_back_loss" ? "loss" : "share" };
}

/** The worked example's stages, each with the person's figure and the recorded one, worked out the same way. */
export function stageRows(bench: Bench, entry: RecordedBenchEntry): StageRow[] {
  const other = entry.bench;
  const both = (id: string, stage: string, label: string, basis: Basis, read: (b: Bench) => Figure): StageRow =>
    ({ id, stage, label, basis, yours: read(bench), recorded: read(other) });
  const label = (id: VariantId) => variantOf(bench, id)?.label ?? variantOf(other, id)?.label ?? id;
  return [
    both("parameters", "Choose", "Parameters in the chosen run", "counted", b => ({ value: b.runs[0]!.parameters, unit: "count" })),
    ...VARIANTS.map(id => both(`file-${id}`, "Variants", `File, ${label(id)}`, "measured", b => fileBytes(b, id))),
    both("from-nothing", "Ladder", `From nothing to the first token, ${label("f32")}, median`, "measured",
      b => timed(b, "f32", s => s.fromNothing?.median ?? null, "ms")),
    both("loaded", "Ladder", `Loaded process, ${label("f32")}, median`, "measured",
      b => timed(b, "f32", s => s.loadedProcess?.median ?? null, "ms")),
    ...(["f32", "int8-storage", "int8-dynamic"] as const).map(id => both(`warm-${id}`, "Speed", `Warm first token, ${label(id)}, median`, "measured",
      b => timed(b, id, s => s.warmFirstToken?.median ?? null, "ms"))),
    ...(["f32", "int8-storage", "int8-dynamic"] as const).map(id => both(`later-${id}`, "Speed", `Later tokens a second, ${label(id)}, median`, "measured",
      b => timed(b, id, s => s.laterTokensPerSecond?.median ?? null, "tokens a second"))),
    both("loss-f32", "Quality", `Held-back loss, ${label("f32")}`, "measured", b => quality(b, "f32", "held_back_loss")),
    ...(["f16", "int8-storage", "int4-storage"] as const).map(id => both(`agree-${id}`, "Quality", `Top-token agreement with 32-bit, ${label(id)}`, "measured",
      b => quality(b, id, "top_token_agreement"))),
  ];
}

/**
 * The share of the 32-bit file a variant's file is, on one bench (worked out from the two
 * measured sizes), or null when either is missing.
 */
export function shareOfF32(bench: Bench, id: VariantId): number | null {
  const f32 = fileBytes(bench, "f32"), other = fileBytes(bench, id);
  return "value" in f32 && "value" in other ? other.value / f32.value : null;
}

/** The lowest and highest one-minute load average a bench saw, before, after and in each repetition, or null if none was read. */
export function benchLoad(bench: Bench): { low: number; high: number } | null {
  const values: number[] = [];
  const add = (load: number[] | null | undefined) => { if (load?.length) values.push(load[0]!); };
  add(bench.conditions.load_before); add(bench.conditions.load_after);
  for (const variant of bench.variants) for (const row of variant.timing?.repetitions ?? []) { add(row.load_before); add(row.load_after); }
  return values.length ? { low: Math.min(...values), high: Math.max(...values) } : null;
}

/** Whether two sets of warm first-token times overlap: if they do, these runs cannot tell the two variants apart on this figure. */
export function warmRangesOverlap(bench: Bench, a: VariantId, b: VariantId): boolean | null {
  const first = variantOf(bench, a), second = variantOf(bench, b);
  const values = (variant?: BenchVariant) => (variant?.timing?.repetitions ?? []).flatMap(r => r.warm.map(w => w.first_token_ms));
  const x = values(first), y = values(second);
  if (!x.length || !y.length || median(x) === null) return null;
  return Math.max(...x) >= Math.min(...y) && Math.max(...y) >= Math.min(...x);
}
