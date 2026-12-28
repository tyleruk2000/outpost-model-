/**
 * The lab's own recorded runs for "Swap one activation" (section 9): the copying task in both
 * forms, seeds 0, 1 and 2, trained through Train with the lesson's suggestion, averaged over the
 * written pairs and mapped on the pair the lab writes; and a Small model trained on the built-in
 * sample, where three hand-written pairs were checked and the search for a corrupted prompt was
 * tried. The record is made by `server/tests/test_interventions_evidence.py` through the lab's
 * own routes; its tests work every share out again from its raw margins. Every sentence here is
 * built from the record by the rules of `copyingWords.ts`, and none names a mechanism.
 */
import evidence from "./interventionsEvidence.json";
import { movedInside, READS } from "./copyingWords";
import { MATTERS } from "./sentences";

export interface RecordedMap {
  margins: { clean: number; corrupted: number; gap: number };
  top: string[];
  answers: string[];
  resid: { rows: string[]; margins: number[][]; restored: number[][] };
  heads: { rows: string[]; columns: string[]; margins: number[][]; restored: number[][] };
  probe: { accuracy: number[][]; control: number[][] } | null;
}

export interface RecordedCopying {
  form: "fixed" | "varying";
  seed: number;
  settings: { steps: number; learning_rate: number; seed: number };
  validation_loss: number;
  training: { seconds: number; load_before: number; load_after: number };
  average: {
    pairs: number;
    usable: number;
    min_usable: number;
    position_labels: string[];
    resid: { rows: string[]; mean: number[][] | null };
    heads: { rows: string[]; columns: string[]; mean: number[][] | null };
  };
  probe: { accuracy: number[][]; control: number[][]; chance: number; label_position: number };
  check_pair: { clean: string; corrupted: string; usable: boolean; map?: RecordedMap };
}

export interface RecordedSamplePair {
  clean: string;
  corrupted: string;
  usable: boolean;
  failed: string[];
  margins: { clean: number; corrupted: number; gap: number } | null;
  top: string[] | null;
  suggestion: { tried: number; changed_top: number; largest_gap: number | null; best: { text: string; gap: number; position: number; answers: { pieces: string[] } } | null; candidates: number; threshold: number };
}

export interface RecordedSample {
  preset: string;
  settings: { steps: number; learning_rate: number; n_layer: number; n_head: number; n_embd: number };
  validation_loss: number;
  training: { seconds: number; load_before: number; load_after: number };
  pairs: RecordedSamplePair[];
  suggested_map?: { clean: string; corrupted: string; usable: boolean; map?: RecordedMap };
}

export interface Evidence {
  about: string;
  made_on: string;
  cores: number;
  copying: RecordedCopying[];
  sample: RecordedSample;
}

export const EVIDENCE = evidence as unknown as Evidence;

const printed = (value: number) => Number(value.toFixed(3));

/** The cells whose printed share reaches `MATTERS`, as (row, position). */
export function strongCells(grid: number[][]): { row: number; col: number; value: number }[] {
  return grid.flatMap((row, r) => row.flatMap((value, c) => printed(value) >= MATTERS ? [{ row: r, col: c, value }] : []));
}

/** The head whose mean share is largest, with its value. */
export function topHead(mean: number[][]): { layer: number; head: number; value: number } {
  let best = { layer: 0, head: 0, value: -Infinity };
  mean.forEach((row, layer) => row.forEach((value, head) => { if (value > best.value) best = { layer, head, value }; }));
  return best;
}

const join = (items: string[]) => items.length <= 1 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;

const seedWord = (seeds: number[]) => `${seeds.length === 1 ? "seed" : "seeds"} ${join(seeds.map(String))}`;

/**
 * For one form: averaged over each seed's usable written pairs, inside which block the one position
 * where copying the residual stream restores `MATTERS` or more moved (`movedInside`), with the
 * seeds grouped by what their maps show. Only what the averaged maps show; null without the form.
 */
export function formSentence(entries: RecordedCopying[], form: RecordedCopying["form"]): string | null {
  const these = entries.filter(entry => entry.form === form);
  if (!these.length) return null;
  const name = form === "fixed" ? "Fixed form" : "Varying form";
  const seeds = these.map(entry => entry.seed);
  const averaged = these.filter(entry => entry.average.resid.mean !== null);
  if (!averaged.length) return `${name}, ${seedWord(seeds)}: no seed had ${these[0]!.average.min_usable} usable written pairs, so no average was drawn.`;
  const groups = new Map<string, number[]>();
  for (const entry of averaged) {
    const move = movedInside(entry.average.resid.mean!);
    const key = move ? `from ${move.from} to ${move.to} inside block ${move.block}` : "";
    groups.set(key, [...(groups.get(key) ?? []), entry.seed]);
  }
  const moves = [...groups].filter(([key]) => key !== "");
  const none = groups.get("");
  const clauses = moves.map(([key, group], index) => `in ${seedWord(group)} ${index ? "it" : "the one position where copying the residual stream restores 0.5 or more"} moved ${key}`);
  if (none) clauses.push(moves.length
    ? `in ${seedWord(none)} no block has one such position before it and a different one after it`
    : `in ${seedWord(none)} no block has one position where copying the residual stream restores 0.5 or more before it and a different one after it`);
  const notDrawn = these.filter(entry => entry.average.resid.mean === null).map(entry => entry.seed);
  if (notDrawn.length) clauses.push(`${seedWord(notDrawn)} had too few usable pairs to average`);
  const usable = join(these.map(entry => `${entry.average.usable}`));
  return `${name}, ${seedWord(seeds)} (${usable} of ${these[0]!.average.pairs} written pairs usable), averaged over the usable pairs: ${clauses.join("; ")}.`;
}

/** Where the probe names the changed letter (at least `READS`) away from the changed position, in a run. */
export function probeAway(entry: RecordedCopying): { row: number; col: number; value: number }[] {
  return entry.probe.accuracy.flatMap((row, r) => row.flatMap((value, c) => value >= READS && c !== entry.probe.label_position ? [{ row: r, col: c, value }] : []));
}
