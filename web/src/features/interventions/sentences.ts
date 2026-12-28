/**
 * The sentences sections 5 to 7 of "Swap one activation" build from a map's values, and the
 * rules that choose them (design, "How the sentences are chosen"). Each sentence is shown only
 * when its numbers satisfy its rule, and the numbers are printed in it; none adds shares
 * together, names a mechanism, or says what a vector "contains". Pure, so a test checks every
 * rule against made-up maps where it holds and where it does not.
 *
 * Every share is printed with three decimals, as measured: 1.001 is never rounded to 1.
 */
import type { Ablation, HeadByPosition, MapResult, PatchTable, ReverseCell } from "./interventionsApi";

/** "differs" and "does not matter": the server's `job.DIFFERS` and `job.DOES_NOT_MATTER` (0.05 each). */
export const DIFFERS = 0.05;
export const DOES_NOT_MATTER = 0.05;
/** A cell "matters" when copying it restores at least half the gap (the design's call). */
export const MATTERS = 0.5;
/** Below this in size everywhere, a map shows nothing localised for the pair (the design's call). */
export const NOTHING_LOCALISED = 0.2;
/** A head is "needed" when switching it off (mean ablation) takes away at least half the clean margin (this phase's call). */
export const NEEDED = 0.5;

const MINUS = "−";

/** A share or a ratio with three decimals and a real minus sign: "1.001", "−0.012". */
export function three(value: number): string {
  const text = Math.abs(value).toFixed(3);
  return value < 0 && text !== "0.000" ? `${MINUS}${text}` : text;
}

/**
 * A map's shares as printed, three decimals, for colouring: a share that prints as 0.000
 * (a rounding error of a patch that changed nothing) is drawn in the neutral colour, not
 * the faintest red or blue.
 */
export function asPrinted(rows: readonly (readonly number[])[]): number[][] {
  return rows.map(row => row.map(value => Number(value.toFixed(3)) || 0));
}

/** A margin with three decimals and its sign: "+9.822", "−9.268". */
export function signed(value: number): string {
  const text = Math.abs(value).toFixed(3);
  return text === "0.000" ? text : `${value < 0 ? MINUS : "+"}${text}`;
}

/**
 * The value as `three` prints it, so a mark agrees with the printed number: `toFixed` rounds
 * the size and keeps the sign (−0.0005 prints −0.001), which `Math.round` does not.
 */
const printed = (value: number) => Number(value.toFixed(3));

export interface Cell {
  row: number;
  col: number;
  value: number;
}

/** The map's cells beyond the drawn domain of −1 to 1, as printed: above 1, and below −1. */
export function beyondDomain(values: number[][]): { above: Cell[]; below: Cell[] } {
  const above: Cell[] = [];
  const below: Cell[] = [];
  values.forEach((row, r) => row.forEach((value, c) => {
    if (printed(value) > 1) above.push({ row: r, col: c, value });
    else if (printed(value) < -1) below.push({ row: r, col: c, value });
  }));
  return { above, below };
}

/** Cells whose share prints below 0 (every one of them, the cells below −1 included). */
export function belowZero(values: number[][]): Cell[] {
  return values.flatMap((row, r) => row.flatMap((value, c) => printed(value) < 0 ? [{ row: r, col: c, value }] : []));
}

export const ABOVE_ONE = "the patched run’s margin is larger than the clean run’s: this patch pushed past the clean answer.";
export const BELOW_ZERO = "the patched run’s margin is further from the clean answer than the corrupted run’s: this patch pushed the other way.";
export const DO_NOT_ADD = "Shares do not add up: patching two places together can restore more or less than the two shares added.";

/** A position's name with its token piece: "position 7 (“c”)". */
export function positionName(position: number, pieces: string[]): string {
  const piece = pieces[position];
  return piece === undefined ? `position ${position}` : `position ${position} (“${piece}”)`;
}

/**
 * The residual map's "moved" sentence: for the first block k where the row before it and the
 * row after it each restore at least `MATTERS` at exactly one position, and at different
 * positions. Shown only then; it says where copying brings the answer back, nothing more.
 */
export function movedSentence(resid: PatchTable): string | null {
  const only = (row: number[]) => {
    const found = row.flatMap((value, col) => value >= MATTERS ? [col] : []);
    return found.length === 1 ? found[0]! : null;
  };
  for (let k = 1; k < resid.restored.length; k++) {
    const before = resid.restored[k - 1]!;
    const after = resid.restored[k]!;
    const p = only(before);
    const q = only(after);
    if (p === null || q === null || p === q) continue;
    const name = (col: number) => positionName(col, resid.columns);
    return `${capital(resid.rows[k - 1]!)}, copying the residual stream restores ${MATTERS} or more only at ${name(p)} (${three(before[p]!)}). `
      + `${capital(resid.rows[k]!)}, only at ${name(q)} (${three(after[q]!)}), and at ${name(p)} it restores ${three(after[p]!)}. `
      + `So inside block ${k - 1}, the position where copying brings the answer back moved from ${p} to ${q}.`;
  }
  return null;
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** The largest share in size, with where it is; null for an empty map. */
export function largest(values: number[][]): Cell | null {
  let best: Cell | null = null;
  values.forEach((row, r) => row.forEach((value, c) => {
    if (!best || Math.abs(value) > Math.abs(best.value)) best = { row: r, col: c, value };
  }));
  return best;
}

/** "No single place restores more than 0.2 …", shown only when every cell is under 0.2 in size. */
export function nothingLocalisedSentence(values: number[][], name: (cell: Cell) => string, what: string): string | null {
  const top = largest(values);
  if (!top || Math.abs(top.value) >= NOTHING_LOCALISED) return null;
  return `No single ${what} restores ${NOTHING_LOCALISED} or more of the margin for this pair: the largest in size is ${three(top.value)}, at ${name(top)}.`;
}

/** Cells that matter (share at least 0.5), up to two, largest first. The two cells every
 * causal map restores by construction (the embeddings at a changed position, the last block at
 * the last position) come after the others, so a cell found by the map is named first. */
export function mattersCells(resid: PatchTable, changed: number[]): Cell[] {
  const last = resid.restored.length - 1;
  const lastPosition = resid.columns.length - 1;
  const given = (cell: Cell) => (cell.row === 0 && changed.includes(cell.col)) || (cell.row === last && cell.col === lastPosition);
  const cells = resid.restored.flatMap((row, r) => row.flatMap((value, c) => value >= MATTERS ? [{ row: r, col: c, value }] : []));
  return cells.sort((a, b) => Number(given(a)) - Number(given(b)) || b.value - a.value).slice(0, 2);
}

/**
 * Section 6's sentence for one outlined cell (the server's reverse patch): "differs but does
 * not matter". It says the answer "does not depend on that vector" only when both directions
 * moved the margin by less than 0.05 of the gap; otherwise only what copying it alone did.
 */
export function differsSentence(cell: ReverseCell, difference: number | null, rows: string[], pieces: string[],
  changed: number[], residual: boolean): string {
  const where = `${capital(rows[cell.layer] ?? `layer ${cell.layer}`)}, at ${positionName(cell.position, pieces)}`;
  const differs = difference === null ? "the two runs’ vectors are compared against a clean vector of size 0, so their difference is undefined"
    : `the two runs differ by ${three(difference)}`;
  const own = residual && changed.includes(cell.position)
    ? " This is a changed position: the token’s own embedding is still in the stream here, carried by the residual connection." : "";
  const tail = cell.both_under
    ? `copying that vector into the corrupted run restores ${three(cell.restored)} of the answer, and copying the corrupted vector into the clean run moves its margin by ${three(cell.moved)} of the gap. For this pair, the answer does not depend on that vector.`
    : Math.abs(cell.restored) < DOES_NOT_MATTER
      ? `copying that vector into the corrupted run restores only ${three(cell.restored)} of the answer: copying it alone brings almost none of the answer back. Copying the corrupted vector into the clean run moves its margin by ${three(cell.moved)} of the gap, so this check cannot say the answer does not depend on it.`
      : `copying that vector into the corrupted run restores ${three(cell.restored)} of the answer, and copying the corrupted vector into the clean run moves its margin by ${three(cell.moved)} of the gap.`;
  return `${where}, ${differs}, but ${tail}${own}`;
}

/** Why section 6 outlines no "differs but does not matter" cell. */
export function noDiffersSentence(): string {
  return `No cell differs by ${DIFFERS} or more and restores under ${DOES_NOT_MATTER}, so none is outlined. The page does not search other pairs to find one.`;
}

export interface HeadRow {
  layer: number;
  head: number;
  restored: number;
  zero: number;
  mean: number;
  /** The mean-ablated margin minus the clean margin. */
  change: number;
  difference: number | null;
}

/** One row per head: the patch, both ablations and the output difference, from the result. */
export function headRows(result: Pick<MapResult, "maps" | "ablations" | "readings" | "margins">): HeadRow[] {
  const clean = result.margins?.clean ?? 0;
  return result.ablations.map((ablation: Ablation) => ({
    layer: ablation.layer, head: ablation.head,
    restored: result.maps.heads.restored[ablation.layer]?.[ablation.head] ?? Number.NaN,
    zero: ablation.zero, mean: ablation.mean, change: ablation.mean - clean,
    difference: result.readings.head_difference[ablation.layer]?.[ablation.head] ?? null,
  }));
}

/**
 * Section 7's sentence for a head that is needed (its mean ablation takes away at least half
 * of a positive clean margin) but carries none of the difference (patching it restores under
 * 0.05 in size). Two forms, chosen by the measured output difference. Null when the rule fails.
 */
export function neededSentence(row: HeadRow, clean: number): string | null {
  if (!(clean > 0) || !(clean - row.mean >= NEEDED * clean) || !(Math.abs(row.restored) < DOES_NOT_MATTER)) return null;
  const name = `block ${row.layer}, head ${row.head}`;
  const start = `Switching off ${name} on the clean prompt (mean ablation) lowers the margin from ${signed(clean)} to ${signed(row.mean)}, taking away at least half of it, so the answer needs it.`;
  const differs = row.difference === null ? null : row.difference;
  const middle = differs !== null && differs < DIFFERS
    ? ` Its output differs by only ${three(differs)} between the two prompts, so copying it from the clean run restores ${three(row.restored)}.`
    : differs !== null
      ? ` Its output differs by ${three(differs)} between the two prompts, yet copying it from the clean run restores ${three(row.restored)}: that difference does not move the margin.`
      : ` Copying it from the clean run restores ${three(row.restored)}.`;
  return `${start}${middle} Ablation asks whether a part is needed at all; patching asks whether it carries what differs between the two prompts.`;
}

/** The rows of the "one head by position" map, labelled as the heads map labels them. */
export function headByPositionTable(rows: HeadByPosition[], columns: string[]): PatchTable {
  return {
    kind: "heads", columns,
    rows: rows.map(row => `block ${row.layer}, head ${row.head}`),
    margins: rows.map(row => row.margins), restored: rows.map(row => row.restored), flips: rows.map(row => row.flips),
  };
}
