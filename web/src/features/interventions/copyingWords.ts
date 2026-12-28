/**
 * The sentences section 8 of "Swap one activation" builds from "Average over 50 pairs": the
 * averaged residual map and the linear probe. As in `sentences.ts`, each sentence is shown
 * only when its numbers satisfy its rule, its numbers are printed in it, and none names a
 * mechanism, adds shares together or says what a vector "contains". A probe that reads a
 * letter shows the letter is linearly readable there, not that the model uses it there.
 */
import { formatCount } from "../../components/format";
import type { AverageResult, CopyingRun, CopyingTries, ProbeReason, ProbeResult } from "./interventionsApi";
import { DOES_NOT_MATTER, MATTERS, three } from "./sentences";

/** A probe "reads" the letter at a site when it names it in at least this share of the test pairs (this phase's call). */
export const READS = 0.9;

const printed = (value: number) => Number(value.toFixed(3));
const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** "copy 3 (position 11)" */
export function placeName(position: number, labels: string[]): string {
  const label = labels[position];
  return label === undefined ? `position ${position}` : `${label} (position ${position})`;
}

/** How many written pairs passed, and why no average is drawn when too few did. */
export function countSentence(average: AverageResult["average"]): string {
  const passed = `${average.usable} of ${average.pairs} written pairs passed every check`;
  if (average.usable >= average.min_usable) return `${passed}; the averages below are over those ${average.usable}.`;
  return `${passed}. The lesson draws averages only from ${average.min_usable} usable pairs upward (its choice), so none is drawn for this saved step.`;
}

/** The cells whose mean restores at least `MATTERS`, and the largest other mean in size. Null without averages. */
export function averageWhereSentence(mean: number[][] | null, rows: string[], labels: string[], usable: number): string | null {
  if (!mean) return null;
  const strong: string[] = [];
  let other: { row: number; col: number; value: number } | null = null;
  mean.forEach((row, r) => row.forEach((value, c) => {
    if (printed(value) >= MATTERS) strong.push(`${rows[r]}, ${placeName(c, labels)} (${three(value)})`);
    else if (!other || Math.abs(value) > Math.abs(other.value)) other = { row: r, col: c, value };
  }));
  const rest = other as { row: number; col: number; value: number } | null;
  const tail = rest ? ` Every other cell’s mean is smaller: the largest in size is ${three(rest.value)}, ${rows[rest.row]}, ${placeName(rest.col, labels)}.` : "";
  if (!strong.length) return `On average over the ${usable} usable pairs, no cell restores ${MATTERS} or more.${tail}`;
  return `On average over the ${usable} usable pairs, copying the residual stream restores ${MATTERS} or more at ${strong.join("; ")}.${tail}`;
}

/**
 * The averaged map's "moved" sentence, by `sentences.movedSentence`'s rule on the means: for
 * the first block where the row before it and the row after it each reach `MATTERS` at
 * exactly one position, and at different positions.
 */
export function averageMovedSentence(mean: number[][] | null, rows: string[], labels: string[]): string | null {
  const moved = mean ? movedInside(mean) : null;
  if (!mean || !moved) return null;
  const { block, from: p, to: q } = moved;
  return `${capital(rows[block]!)}, the mean reaches ${MATTERS} only at ${placeName(p, labels)}; ${rows[block + 1]}, only at ${placeName(q, labels)}, where it is ${three(mean[block + 1]![q]!)}. So, averaged over these pairs, inside block ${block} the position where copying brings the answer back moved from ${p} to ${q}.`;
}

/**
 * The rule of `averageMovedSentence`: the first block where the row before it and the row after
 * it each reach `MATTERS` (printed) at exactly one position, and at different positions. Null when none.
 */
export function movedInside(mean: number[][]): { block: number; from: number; to: number } | null {
  const only = (row: number[]) => {
    const found = row.flatMap((value, col) => printed(value) >= MATTERS ? [col] : []);
    return found.length === 1 ? found[0]! : null;
  };
  for (let k = 1; k < mean.length; k++) {
    const p = only(mean[k - 1]!);
    const q = only(mean[k]!);
    if (p === null || q === null || p === q) continue;
    return { block: k - 1, from: p, to: q };
  }
  return null;
}

export interface ProbeCell {
  row: number;
  col: number;
  accuracy: number;
  share: number | null;
}

/**
 * Cells where the probe reads the changed letter (accuracy at least `READS`) but copying the
 * vector restores under `DOES_NOT_MATTER` on average: up to two, positions other than the
 * changed one first (there the letter's own embedding is in the stream in any model with
 * residual connections), then the highest accuracy. Empty without averages.
 */
export function readsButNotNeeded(probe: ProbeResult, mean: number[][] | null): ProbeCell[] {
  if (!mean) return [];
  const found: ProbeCell[] = [];
  probe.accuracy.forEach((row, r) => row.forEach((accuracy, c) => {
    const share = mean[r]?.[c];
    if (share !== undefined && accuracy >= READS && Math.abs(printed(share)) < DOES_NOT_MATTER) found.push({ row: r, col: c, accuracy, share });
  }));
  const own = (cell: ProbeCell) => Number(cell.col === probe.label_position);
  return found.sort((a, b) => own(a) - own(b) || b.accuracy - a.accuracy || a.row - b.row || a.col - b.col).slice(0, 2);
}

/** `averaged`: the share is the mean over the written pairs (section 8); otherwise it is this one pair's (section 6). */
export function readsSentence(cell: ProbeCell, probe: ProbeResult, residual: boolean, averaged = true): string {
  const right = Math.round(cell.accuracy * probe.test.pairs);
  const where = `${capital(probe.rows[cell.row] ?? `layer ${cell.row}`)}, at ${placeName(cell.col, probe.position_labels)}`;
  const own = residual && cell.col === probe.label_position
    ? " This is the changed position: the letter’s own embedding is still in the stream here, carried by the residual connection." : "";
  return `${where}, the probe names the changed letter in ${right} of ${probe.test.pairs} test pairs (${three(cell.accuracy)}), yet copying that vector into the corrupted run restores ${three(cell.share ?? 0)}${averaged ? " on average" : " for this pair"}: copying it alone brings almost none of the answer back.${own}`;
}

/** Where the probe reads the letter at all, when there is no average to set it beside. */
export function readsWhereSentence(probe: ProbeResult): string {
  const cells = probe.accuracy.flatMap((row, r) => row.flatMap((accuracy, c) => accuracy >= READS ? [`${probe.rows[r]}, ${placeName(c, probe.position_labels)} (${three(accuracy)})`] : []));
  return cells.length
    ? `The probe names the changed letter in at least ${READS} of the test pairs at ${cells.join("; ")}.`
    : `The probe names the changed letter in fewer than ${READS} of the test pairs at every site.`;
}

/** The control beside the probe: the same probe trained on shuffled labels. */
export function controlSentence(probe: ProbeResult): string {
  const top = Math.max(...probe.control.flat());
  return `The control, the same probe trained on the same vectors with the labels shuffled, scores at most ${three(top)} at any site; chance is 1 in 26 (${three(probe.chance)}).`;
}

/** Why section 6 draws no probe map beside this pair's maps (the server's `probe_reason`; undefined: saved before the lab drew one). */
export function probeAbsentSentence(reason: ProbeReason | null | undefined): string {
  const which = "On a run trained on the lab’s copying text (section 8), a third map here shows how well a linear probe reads the changed letter at each site, for a pair of the written pairs’ shape.";
  if (reason === "not_copying") return `${which} This run was not trained on that text, so no probe is drawn.`;
  if (reason === "tokeniser") return `${which} This run’s tokeniser does not read each letter as one token, so no probe is drawn.`;
  if (reason === "other_shape") return `${which} This pair is not of that shape (a newline, 8 different letters, the bar and the first 3 again, with the fourth letter changed to one not in the line), so its positions do not mean what they meant to the probe, and no probe is drawn. Check a pair the lab writes, in section 8, to see it.`;
  return `${which} This map was saved before the lab drew one.`;
}

export const LINEARLY_READABLE = "A probe that names the letter at a site shows the letter is linearly readable there: a straight cut through the vectors separates the letters. It does not show that the model uses it there. Copying the vector, as the map above does, is what tests that.";

/**
 * How often the suggested settings taught the copying task in the lab's own tries through Train
 * (the server's `copying.TRIES`), and how often Train's default learning rate did. Only counts
 * the lab measured; null when it has not tried the form.
 */
export function triesSentence(tries: CopyingTries, stuck: number): string | null {
  const { suggested, default_learning_rate: other } = tries;
  if (!suggested.runs) return null;
  const these = `In the lab’s own tries through Train, on the processor, these settings taught ${suggested.learnt} of ${suggested.runs} runs to copy (at least 45 of the 50 written pairs passing).`;
  if (!other) return these;
  return `${these} With Train’s default learning rate of ${other.learning_rate} instead, ${other.learnt} of ${other.runs} learnt; the others kept a validation loss near ${stuck} and passed none of the written pairs.`;
}

/**
 * Said when too few written pairs pass for an average: this saved step does not do the task, so
 * its maps cannot show where copying happens. The probe still reads the letter at its own position.
 */
export function notLearntSentence(run: CopyingRun, residual: boolean): string {
  const used = run.trained_with;
  const differs: string[] = [];
  if (used.learning_rate !== null && used.learning_rate !== run.suggested_learning_rate) differs.push(`a learning rate of ${used.learning_rate} (the lesson suggests ${run.suggested_learning_rate})`);
  if (used.steps !== null && used.steps < run.suggested_steps) differs.push(`${formatCount(used.steps)} updates (the lesson suggests ${formatCount(run.suggested_steps)})`);
  const how = differs.length ? ` It was trained with ${differs.join(" and ")}.` : "";
  const loss = `In the lab’s own tries, a run that did not learn kept a validation loss near ${run.stuck_loss}, which Train and the run’s page show.`;
  const probe = residual ? " The probe below still names the changed letter at its own position: the letter’s own embedding is in the stream there in any model with residual connections, whether it copies or not." : "";
  return `This saved step has not learnt to copy: its top answer is wrong, or barely ahead, on too many written pairs.${how} ${loss} A map of a model that does not do the task shows nothing about how the task is done, so train again (another seed, or the suggested settings) and average that run.${probe}`;
}
