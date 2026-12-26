/**
 * Reveals worked out by running the person's own model: which end of a long prompt the
 * model reads (`window-ends`) and what one real update did to its batch's loss
 * (`update-after`). Kept apart from `Predict.tsx`, which calls them.
 */
import type { ReactNode } from "react";
import type { DatasetInfo, InspectResult, OneStepResult, RunInfo, RunLosses } from "../../../api/types";
import type { Option } from "../../../content/courses/types";
import { formatAnswer, parseNumber } from "../compute";
import { datasetQuery } from "../../../api/datasetQueries";
import { heldBackStart, runDataset, SplitBar } from "../widgets/DatasetSplit";
import { differing, lossesOfQuery, pairOf, runName } from "../widgets/TwoRuns";
import { bytes, lessonTreeQuery, treeSource, type LessonTree } from "../widgets/LessonTree";
import { chatScript, ScriptLines, type ChatScript } from "../widgets/ChatTemplate";
import type { QueryClient } from "@tanstack/react-query";
import { allTokens, contextLength, oddsOfIds, runMetrics, type CourseLab } from "../labData";
import { firstBatchQuery, firstBatchSource } from "../widgets/FirstBatch";
import { trainingRun } from "../runLosses";
import { OddsBars, percent, savedAt, shownToken } from "../widgets/Odds";
import { figure, oneUpdateQuery } from "../widgets/OneUpdate";
import { sameChances } from "../widgets/Window";

export interface WindowEnds { kind: "window-ends"; total: number; context: number; whole: InspectResult; first: InspectResult; last: InspectResult }
export interface UpdateAfter { kind: "update-after"; result: OneStepResult }

export async function windowEndsData(lab: CourseLab, prompt: string, signal: AbortSignal): Promise<WindowEnds> {
  const run = lab.run!;
  const ids = (await allTokens(run, prompt, signal)).tokens.map(token => token.id);
  const context = contextLength(run);
  const [whole, first, last] = await Promise.all([
    oddsOfIds(run, ids, signal), oddsOfIds(run, ids.slice(0, context), signal), oddsOfIds(run, ids.slice(-context), signal),
  ]);
  return { kind: "window-ends", total: ids.length, context, whole, first, last };
}

/** The same update the step's widget took, from the query cache when it has been taken (`oneUpdateQuery`). */
export async function updateAfterData(lab: CourseLab, client: QueryClient): Promise<UpdateAfter> {
  return { kind: "update-after", result: await client.fetchQuery(oneUpdateQuery(trainingRun(lab)!)) };
}

const top = (result: InspectResult) => result.odds?.raw[0];

/** Which of the two cut prompts gives the whole prompt's chances. */
export function windowEndsView(data: WindowEnds, lab: CourseLab, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const whole = data.whole.odds?.raw ?? [];
  const sameLast = sameChances(whole, data.last.odds?.raw ?? []);
  const sameFirst = sameChances(whole, data.first.odds?.raw ?? []);
  const fits = data.total <= data.context;
  const line = (name: string, result: InspectResult, same: boolean) => {
    const best = top(result);
    return <li>{name}: {same ? "the same chances as the whole text." : best ? `different: its top token is ${shownToken(best.text)}, ${percent(best.prob)}.` : "different."}</li>;
  };
  return {
    title: fits ? "This text fits in your model's window"
      : sameLast ? `${picked ? picked.right ? "Your prediction matches: " : "Your prediction does not match: " : ""}your model reads the last tokens`
      : "Here is what your model read",
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <p>The text is {formatAnswer(data.total)} tokens; your model's window is {formatAnswer(data.context)}.{fits ? " Nothing is cut, so all three prompts are the same text." : ""} With the whole text, its top token is {top(data.whole) ? `${shownToken(top(data.whole)!.text)}, ${percent(top(data.whole)!.prob)}` : "not known"}.</p>
      <ul className="course-feedback__list">
        {line(`Only its last ${formatAnswer(Math.min(data.context, data.total))} tokens`, data.last, sameLast)}
        {line(`Only its first ${formatAnswer(Math.min(data.context, data.total))} tokens`, data.first, sameFirst)}
      </ul>
      <OddsBars candidates={whole} count={5} label="Your model's five likeliest next tokens after the whole text" />
      <p>{why}</p>
      <p className="course-feedback__source">{savedAt(lab.run!)}</p>
    </>,
  };
}

/** The batch's loss before and after the update, beside the person's prediction. */
export function updateAfterView(data: UpdateAfter, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const { loss_before: before, loss_after: after } = data.result.after;
  const went = after < before ? "lower" : after > before ? "higher" : "the same";
  return {
    title: `${picked ? picked.text.toLowerCase() === went ? "Your prediction matches: " : "Your prediction does not match: " : ""}${went === "the same" ? "the loss stayed the same" : `the loss went ${went}`}`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <p>On the same batch, before the update {figure(before)}, after it {figure(after)}{went === "the same" ? "." : `: ${went} by ${figure(Math.abs(after - before), 3)}.`} This was update {formatAnswer(data.result.step)} of your run, taken on a copy in memory.</p>
      <p>{why}</p>
    </>,
  };
}

export interface FirstBatchLoss { kind: "first-batch-loss"; result: OneStepResult; recorded: number | null; run: RunInfo }

/** The first batch the step's widget scored (from the query cache when it has), and the loss the run recorded for its update 1. */
export async function firstBatchLossData(lab: CourseLab, client: QueryClient, signal: AbortSignal): Promise<FirstBatchLoss> {
  const run = trainingRun(lab)!;
  const [result, metrics] = await Promise.all([client.fetchQuery(firstBatchQuery(run)), runMetrics(run, signal)]);
  return { kind: "first-batch-loss", result, recorded: metrics.steps.find(row => row.step === 1)?.loss ?? null, run };
}

/** The average, sum and largest of the batch's penalties, beside the loss the run recorded. */
export function firstBatchLossView(data: FirstBatchLoss, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const all = data.result.forward.per_position.flat();
  const sum = all.reduce((total, value) => total + value, 0);
  const mean = sum / all.length, largest = Math.max(...all);
  const whole = data.result.forward.per_position.length === data.result.batch_size;
  const recorded = data.recorded;
  const close = (value: number) => recorded !== null && Math.abs(value - recorded) < 1e-4;
  // With every window sent, the penalties themselves say which; with only some, the replay's
  // own loss on the whole batch (the loop's `F.cross_entropy`, an average) is the one to match.
  const which = whole ? close(mean) ? "average" : close(sum) ? "sum" : close(largest) ? "largest" : null
    : close(data.result.forward.loss) && !close(sum) && !close(largest) ? "average" : null;
  const windows = data.result.batch_size, positions = data.result.forward.per_position[0]?.length ?? 0;
  const said = picked ? picked.text.toLowerCase().includes(which ?? "\u0000") : false;
  return {
    title: `${picked && which ? said ? "Your prediction matches: " : "Your prediction does not match: " : ""}${which ? `the loss is the ${which === "average" ? "average" : which === "sum" ? "sum" : "largest"} of the penalties` : "Here are the numbers"}`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <ul className="course-feedback__list">
        <li>Average of the {whole ? "" : "shown "}{formatAnswer(all.length)} penalties, worked out here: <span className="num">{figure(mean, 6)}</span></li>
        <li>Their sum: <span className="num">{figure(sum, 6)}</span></li>
        <li>The largest: <span className="num">{figure(largest, 6)}</span></li>
        {!whole && <li>The replay's loss on the whole batch, the average of all {formatAnswer(windows)} windows' {formatAnswer(windows * positions)} penalties: <span className="num">{figure(data.result.forward.loss, 6)}</span></li>}
        <li>The loss your run recorded for update 1 as it trained: <span className="num">{recorded === null ? "not recorded" : figure(recorded, 6)}</span></li>
      </ul>
      {!whole && <p>The lab sends {data.result.forward.per_position.length} of the batch's {formatAnswer(windows)} windows, so the average, sum and largest here are of those alone; the replay worked out the average over the whole batch itself.</p>}
      <p>{why}</p>
      {which === "average" && <p>One loss per update is the average penalty over every prediction in the batch. Any difference in the last digits is rounding: the model works in 32-bit numbers and this page in 64-bit ones.</p>}
      <p className="course-feedback__source">{firstBatchSource(data.run)}</p>
    </>,
  };
}

/** The same update the step's widget took: which way its weight moved, beside the gradient's sign and AdamW's sum. */
export interface WeightMoves { kind: "weight-moves"; result: OneStepResult }

export async function weightMovesData(lab: CourseLab, client: QueryClient): Promise<WeightMoves> {
  return { kind: "weight-moves", result: (await updateAfterData(lab, client)).result };
}

export function weightMovesView(data: WeightMoves, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const update = data.result.update;
  const moved = update.new_value - update.value;
  const went = moved > 0 ? "up" : moved < 0 ? "down" : "nowhere";
  const against = Math.sign(moved) !== 0 && Math.sign(moved) === -Math.sign(update.grad);
  const answer = went === "nowhere" ? "it stayed where it was" : against ? "it moved against its gradient" : "it moved with its gradient";
  const said = picked ? picked.text.startsWith("Against") ? against : picked.text.startsWith("With") ? went !== "nowhere" && !against : went === "nowhere" : false;
  const decay = update.decayed ? update.lr * update.weight_decay * update.value : 0;
  const sameSign = Math.sign(update.m_hat) === Math.sign(update.grad);
  return {
    title: `${picked ? said ? "Your prediction matches: " : "Your prediction does not match: " : ""}${answer}`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <p>Its gradient was {figure(update.grad, 4)}; the weight went from {figure(update.value, 6)} to {figure(update.new_value, 6)}, {went === "nowhere" ? "not moving at all" : `${went} by ${figure(Math.abs(moved), 4)}`}. This was update {formatAnswer(data.result.step)} of your run, taken on a copy in memory.</p>
      <p>AdamW does not move a weight by the learning rate times this gradient. It takes the learning rate × m̂ ÷ (√v̂ + ε) off it, where m̂ is a running average of this weight's gradients, here {figure(update.m_hat, 4)}{update.t <= 1 ? " (this weight's first update, so the average is this gradient after clipping)" : sameSign ? ", the same sign as this gradient" : ": earlier gradients outweighed this one, so its sign differs"}, and v̂ a running average of their squares: a step of {figure(Math.abs(update.step_size), 4)} {update.step_size > 0 ? "down" : "up"}.{update.decayed ? ` Weight decay also takes the learning rate × ${figure(update.weight_decay, 3)} × the weight, ${figure(decay, 4)}, off it.` : ""}</p>
      <p className="num">{figure(update.value, 6)}{update.decayed ? ` − (${figure(decay, 4)})` : ""} − ({figure(update.step_size, 4)}) = {figure(update.value - decay - update.step_size, 6)}</p>
      <p>{why}</p>
    </>,
  };
}

export interface SplitCounts { kind: "split-counts"; dataset: DatasetInfo; start: string }

export async function splitCountsData(lab: CourseLab, client: QueryClient, signal: AbortSignal): Promise<SplitCounts> {
  const id = runDataset(trainingRun(lab)!);
  const [dataset, start] = await Promise.all([client.fetchQuery(datasetQuery(id)), heldBackStart(id, 160, signal)]);
  return { kind: "split-counts", dataset, start: start.text };
}

/** The dataset's own counts of training and held-back characters, beside the person's number. */
export function splitCountsView(data: SplitCounts, guess: string): { title: string; body: ReactNode } {
  const given = parseNumber(guess);
  const held = data.dataset.val_chars;
  const off = given === null ? null : Math.abs(given - held) / Math.max(1, held);
  return {
    title: off !== null && off <= 0.02 ? `Close: the lab held back ${formatAnswer(held)} characters` : `The lab held back ${formatAnswer(held)} characters`,
    body: <>
      <p>You predicted {guess.trim()}.</p>
      <SplitBar dataset={data.dataset} />
      <p>The held-back text begins: <span className="course-split__start">“{data.start.replace(/\s+/g, " ").trim()}…”</span></p>
    </>,
  };
}

export interface RunsLower { kind: "runs-lower"; a: RunInfo; b: RunInfo; lossA: RunLosses; lossB: RunLosses; differ: string[] }

export async function runsLowerData(lab: CourseLab, client: QueryClient): Promise<RunsLower> {
  const pair = pairOf(lab.scratchRuns);
  if (!pair) throw new Error("This step needs two finished runs trained from scratch; the step before it says how to make another.");
  const [a, b] = pair;
  const [lossA, lossB] = await Promise.all([client.fetchQuery(lossesOfQuery(a)), client.fetchQuery(lossesOfQuery(b))]);
  return { kind: "runs-lower", a, b, lossA, lossB, differ: differing(a, b) };
}

/** Which of the two runs ended with the lower validation loss, beside the person's prediction. */
export function runsLowerView(data: RunsLower, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const lastA = data.lossA.evals.at(-1), lastB = data.lossB.evals.at(-1);
  if (!lastA || !lastB) return { title: "One of the runs has no evaluation yet", body: <p>Both runs need at least one evaluation to compare.</p> };
  const gap = lastA.val_loss - lastB.val_loss;
  const outcome = Math.abs(gap) <= 0.01 ? "same" : gap < 0 ? "A" : "B";
  const said = picked ? picked.text.startsWith("Run A") ? "A" : picked.text.startsWith("Run B") ? "B" : "same" : null;
  const unlike = data.differ.includes("tokeniser_id") || data.differ.includes("dataset_id");
  return {
    title: `${said ? said === outcome ? "Your prediction matches: " : "Your prediction does not match: " : ""}${outcome === "same" ? "they end within 0.01 of each other" : `run ${outcome} ends lower`}`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <ul className="course-feedback__list">
        <li>{runName("A", data.a)}: validation loss {lastA.val_loss.toFixed(3)} at update {lastA.step.toLocaleString("en-GB")}</li>
        <li>{runName("B", data.b)}: validation loss {lastB.val_loss.toFixed(3)} at update {lastB.step.toLocaleString("en-GB")}</li>
      </ul>
      {unlike && <p>These two runs {data.differ.includes("tokeniser_id") ? "used different tokenisers, so each predicts different tokens and ln V differs" : "trained and were measured on different text"}: the lower number is not, on its own, the better model. Compare runs that share a tokeniser and held-back text.</p>}
      <p>{why}</p>
    </>,
  };
}

const signedChange = (value: number) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(4)}`;

export type TreeAsk = "changed" | "merge" | "quant" | "lowest";
export interface TreeReveal { kind: "tree"; lesson: LessonTree }

export async function treeData(client: QueryClient): Promise<TreeReveal> {
  return { kind: "tree", lesson: await client.fetchQuery(lessonTreeQuery) };
}

const NAMES: Record<string, string> = { base: "the base", fine_tune: "the full fine-tune", adapter: "the adapter", merged: "the adapter merged into the base", average: "the average of the two fine-tunes", int8: "the 8-bit copy", int4: "the 4-bit copy" };

/** What the tree measured, for the question asked, beside the person's prediction. */
export function treeView(data: TreeReveal, ask: TreeAsk, picked: Option | undefined, guess: string, why: ReactNode): { title: string; body: ReactNode } {
  const { tree } = data.lesson;
  const at = (id: string) => tree.nodes.find(each => each.id === id)!;
  const match = (said: boolean) => picked ? said ? "Your prediction matches: " : "Your prediction does not match: " : "";
  const source = <p className="course-feedback__source">{treeSource(data.lesson)}</p>;
  if (ask === "changed") {
    const full = at("fine_tune"), adapter = at("adapter");
    const all = full.changed === tree.parameters;
    return {
      title: `${match(picked ? picked.text.startsWith("All") === all : false)}the full fine-tune changed ${formatAnswer(full.changed)} of ${formatAnswer(tree.parameters)} numbers`,
      body: <>
        {picked && <p>You predicted “{picked.text}”.</p>}
        <p>Every weight with a gradient moved at every update, so {all ? "every number differs from the base" : `${formatAnswer(full.changed)} numbers differ from the base`}, and its file is as large as the base's: {bytes(full.file_bytes)}. The adapter, for comparison, learned {formatAnswer(adapter.learned)} numbers and left every base weight as it was.</p>
        <p>{why}</p>{source}
      </>,
    };
  }
  if (ask === "merge") {
    const adapter = at("adapter"), merged = at("merged");
    const gap = merged.held_back_loss - adapter.held_back_loss;
    const same = Math.abs(gap) < 1e-3;
    const said = picked ? picked.text.startsWith("The same") ? same : picked.text.startsWith("Higher") ? !same && gap > 0 : !same && gap < 0 : false;
    return {
      title: `${match(said)}${same ? "the same, up to rounding" : gap > 0 ? "the merged model scored higher" : "the merged model scored lower"}`,
      body: <>
        {picked && <p>You predicted “{picked.text}”.</p>}
        <ul className="course-feedback__list">
          <li>Base with the adapter: held-back loss {adapter.held_back_loss.toFixed(6)}</li>
          <li>Adapter merged into the base: {merged.held_back_loss.toFixed(6)}</li>
        </ul>
        <p>On {formatAnswer(tree.merge_check.positions)} held-back positions their scores differed by at most {Number(tree.merge_check.max_logit_difference.toPrecision(3))}, {tree.merge_check.within ? "within" : "outside"} the lab's tolerance of {tree.merge_check.tolerance}. Merging changed {formatAnswer(merged.changed)} of the base's numbers: every weight of the adapted layers, from {formatAnswer(adapter.learned)} learned ones. Its file is the base's size, {bytes(merged.file_bytes)}.</p>
        <p>{why}</p>{source}
      </>,
    };
  }
  if (ask === "quant") {
    const merged = at("merged"), int8 = at("int8"), int4 = at("int4");
    const share = (node: { file_bytes: number }) => 100 * node.file_bytes / merged.file_bytes;
    const given = parseNumber(guess);
    return {
      title: given !== null && Math.abs(given - share(int4)) <= 3 ? `Close: the 4-bit file is ${share(int4).toFixed(1)}% of the merged model's` : `The 4-bit file is ${share(int4).toFixed(1)}% of the merged model's`,
      body: <>
        <p>You predicted {guess.trim()}%.</p>
        <ul className="course-feedback__list">
          <li>Merged model, 32-bit: {bytes(merged.file_bytes)}, held-back loss {merged.held_back_loss.toFixed(4)}</li>
          <li>8-bit copy: {bytes(int8.file_bytes)} ({share(int8).toFixed(1)}%), loss {int8.held_back_loss.toFixed(4)}</li>
          <li>4-bit copy: {bytes(int4.file_bytes)} ({share(int4).toFixed(1)}%), loss {int4.held_back_loss.toFixed(4)}</li>
        </ul>
        <p>4 bits of 32 alone would be 12.5%. The file also keeps a scale and zero point for every row, biases and layer-norm numbers at 32 bits, and its own header, so a model this small saves less. Each weight comes back as the nearest of its row's steps: the held-back loss moved by {signedChange(int8.held_back_loss - merged.held_back_loss)} at 8 bits and {signedChange(int4.held_back_loss - merged.held_back_loss)} at 4 bits.</p>
        <p>{why}</p>{source}
      </>,
    };
  }
  const ranked = [...tree.nodes].sort((a, b) => a.held_back_loss - b.held_back_loss);
  const lowest = ranked[0]!;
  const said = picked ? (picked.text.startsWith("The full") && lowest.id === "fine_tune") || (picked.text.startsWith("The adapter") && lowest.id === "adapter") || (picked.text.startsWith("The average") && lowest.id === "average") : false;
  return {
    title: `${match(said)}${NAMES[lowest.id] ?? lowest.label} scored lowest`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <ol className="course-feedback__list" aria-label="Every model in the tree, lowest held-back loss first">
        {ranked.map(each => <li key={each.id}>{NAMES[each.id] ?? each.label}: {each.held_back_loss.toFixed(4)}</li>)}
      </ol>
      <p>{why}</p>{source}
    </>,
  };
}

export interface SystemChange { kind: "system-change"; before: ChatScript; after: ChatScript }

export async function systemChangeData(lab: CourseLab, reveal: { before: string; after: string; message: string }, signal: AbortSignal): Promise<SystemChange> {
  const [before, after] = await Promise.all([chatScript(lab.run!, reveal.before, reveal.message, signal), chatScript(lab.run!, reveal.after, reveal.message, signal)]);
  return { kind: "system-change", before, after };
}

/** Which tokens changed when only the system line did, beside the person's prediction. */
export function systemChangeView(data: SystemChange, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const rest = (script: ChatScript) => { const first = script.segments.find(segment => segment.kind !== "system"); return script.tokens.slice(first?.start ?? 0).map(token => token.id); };
  const same = JSON.stringify(rest(data.before)) === JSON.stringify(rest(data.after));
  const system = (script: ChatScript) => script.segments.filter(segment => segment.kind === "system").reduce((count, segment) => count + segment.tokens, 0);
  const shift = system(data.after) - system(data.before);
  const said = picked ? picked.text.startsWith("Only the system") === same : false;
  return {
    title: `${picked ? said ? "Your prediction matches: " : "Your prediction does not match: " : ""}${same ? "only the system line's tokens changed" : "more than the system line changed"}`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <p>The system line went from {system(data.before)} tokens to {system(data.after)}. {same ? `Your message and the “Model:” cue kept every ID; they start ${shift === 0 ? "at the same place" : `${Math.abs(shift)} ${Math.abs(shift) === 1 ? "place" : "places"} ${shift > 0 ? "later" : "earlier"}`}.` : "Some of the conversation's IDs changed too."}</p>
      <ScriptLines script={data.before} label="Before: the script line by line" />
      <ScriptLines script={data.after} label="After: the script line by line" />
      <p>{why}</p>
    </>,
  };
}
