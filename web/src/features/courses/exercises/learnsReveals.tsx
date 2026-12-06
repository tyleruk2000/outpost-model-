/**
 * The reveals of "How a model learns": what the person's own run measured, set beside
 * their prediction. Kept apart from `Predict.tsx`, which calls them.
 */
import type { ReactNode } from "react";
import type { RunLosses } from "../../../api/types";
import { formatAnswer, parseNumber } from "../compute";
import type { CourseLab } from "../labData";
import { isFineTune, runLosses, runVocab, trainingRun } from "../runLosses";

export interface FirstLoss { kind: "first-loss"; losses: RunLosses; vocab: number }

export async function firstLossData(lab: CourseLab, signal: AbortSignal): Promise<FirstLoss> {
  const run = trainingRun(lab)!;
  return { kind: "first-loss", losses: await runLosses(run, signal), vocab: await runVocab(lab, run, signal) };
}

/** The run's loss at its first update beside ln V and the person's guess. */
export function firstLossView(data: FirstLoss, guess: string, lab: CourseLab): { title: string; body: ReactNode } {
  const first = data.losses.steps[0];
  const lnV = Math.log(data.vocab);
  if (!first) return { title: "Your newest run has no updates yet", body: <p>Come back once it has trained for at least one update.</p> };
  const guessed = parseNumber(guess);
  const near = Math.abs(first.loss - lnV);
  return {
    title: guessed !== null && Math.abs(guessed - first.loss) <= 0.25 ? "Close: within 0.25 of your run's first loss" : `Your run's first loss was ${first.loss.toFixed(3)}`,
    body: <>
      <p>You predicted {guess.trim()}. At update {formatAnswer(first.step)} your newest run trained from scratch had a loss was {first.loss.toFixed(3)}; ln V for its vocabulary of {formatAnswer(data.vocab)} is {lnV.toFixed(3)}, {near.toFixed(3)} away.</p>
      {isFineTune(trainingRun(lab)!) && <p>This run is a fine-tune: it started from another model's trained weights, not random ones, so its first loss need not be near ln V.</p>}
    </>,
  };
}
