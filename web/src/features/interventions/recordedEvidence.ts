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
import { formatCount } from "../../components/format";
import { MATTERS, three } from "./sentences";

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
  probe: { accuracy: number[][]; control: number[][]; chance: number; label_position: number; test: { pairs: number } };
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

/** Every one-letter change of a clean prompt at least `earlier_gap` positions before its last, through the checks. */
export interface RecordedEarlier {
  clean: string;
  tried: number;
  passed: number;
  failed: Record<string, number>;
  best: { corrupted: string; position: number; gap: number; answers: string[] } | null;
  earlier_gap: number;
}

export interface RecordedSample {
  preset: string;
  settings: { steps: number; learning_rate: number; n_layer: number; n_head: number; n_embd: number };
  validation_loss: number;
  training: { seconds: number; load_before: number; load_after: number };
  pairs: RecordedSamplePair[];
  suggested_map?: { clean: string; corrupted: string; usable: boolean; map?: RecordedMap };
  earlier?: RecordedEarlier[];
  earlier_map?: { clean: string; corrupted: string; usable: boolean; map?: RecordedMap };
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

/**
 * What the probe read in every recorded run, at the changed letter's own position on every row
 * of the residual stream (the lowest accuracy there over the runs), beside its control and
 * chance; and what a probe does not show. Null without runs.
 */
export function probeSentence(entries: RecordedCopying[]): string | null {
  if (!entries.length) return null;
  const first = entries[0]!.probe;
  const lowest = Math.min(...entries.map(entry => Math.min(...entry.probe.accuracy.map(row => row[entry.probe.label_position]!))));
  const control = Math.max(...entries.map(entry => Math.max(...entry.probe.control.flat())));
  const tested = first.test.pairs;
  const right = lowest === 1 ? `all ${tested}` : `at least ${Math.round(lowest * tested)} of ${tested}`;
  return `In every run a linear probe, trained on other written pairs, named the changed letter at its own position (position ${first.label_position}), on every row of the residual stream, in ${right} test pairs. Its control, the same probe trained on shuffled labels, scored at most ${three(control)} at any site; chance is 1 in 26 (${three(first.chance)}). A probe that names the letter shows it can be read there by a straight cut through the vectors, not that the model uses it there.`;
}

const quoted = (text: string) => `“${text.replaceAll("\n", "⏎")}”`;

/** How many one-letter changes further back than the last positions passed every check. Null without the search. */
export function earlierSentence(sample: RecordedSample): string | null {
  const found = sample.earlier;
  if (!found?.length) return null;
  const tried = found.reduce((sum, item) => sum + item.tried, 0);
  const passed = found.reduce((sum, item) => sum + item.passed, 0);
  const each = join(found.map(item => `${formatCount(item.passed)} of ${formatCount(item.tried)} for ${quoted(item.clean)}`));
  return `The search offers only its largest gap, which here was always a change of the last token. So the lab also checked every one-letter change of each clean prompt (a lower-case letter for another) at least ${found[0]!.earlier_gap} positions before its last: ${formatCount(passed)} of ${formatCount(tried)} passed every check (${each}).`;
}

/**
 * What the map of the passing change with the largest gap showed: where copying the residual stream
 * restored `MATTERS` or more, and inside which block that one position moved (`movedInside`). Null without it.
 */
export function earlierMapSentence(sample: RecordedSample): string | null {
  const found = sample.earlier_map;
  const map = found?.map;
  if (!found || !map) return null;
  const best = sample.earlier?.find(item => item.clean === found.clean)?.best;
  const strong = strongCells(map.resid.restored);
  const cells = strong.map(cell => `${map.resid.rows[cell.row]}, position ${cell.col} (${three(cell.value)})`);
  const moved = movedInside(map.resid.restored);
  const where = cells.length ? `only at these sites: ${cells.join("; ")}` : "at no site";
  const move = moved ? ` So, for this one pair, inside block ${moved.block} the one position where copying restores ${MATTERS} or more moved from ${moved.from} to ${moved.to}.` : "";
  return `Mapped, the passing change with the largest gap, ${quoted(found.clean)} against ${quoted(found.corrupted)}${best ? ` (position ${best.position}, margin gap ${three(map.margins.gap)})` : ""}: copying the residual stream restored ${MATTERS} or more ${where}.${move} That is one pair on one run, chosen by its checks and not by its map; it is not a description of how the model reads prose.`;
}
