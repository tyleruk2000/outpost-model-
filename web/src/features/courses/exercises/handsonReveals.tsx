/**
 * Reveals worked out by running the person's own model: which end of a long prompt the
 * model reads (`window-ends`) and what one real update did to its batch's loss
 * (`update-after`). Kept apart from `Predict.tsx`, which calls them.
 */
import type { ReactNode } from "react";
import type { InspectResult, OneStepResult } from "../../../api/types";
import type { Option } from "../../../content/courses/types";
import { formatAnswer } from "../compute";
import type { QueryClient } from "@tanstack/react-query";
import { allTokens, contextLength, oddsOfIds, type CourseLab } from "../labData";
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
