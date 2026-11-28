/**
 * The logit lens, traced: where the model's final answer stands at each stage.
 *
 * The server sends the top five guesses at each stage (`inspect/service.py`
 * `LENS_GUESSES`): after the embeddings, then after each block. The last stage is the
 * model's real output, so its top guess is the final answer.
 */

import type { Candidate } from "../../api/types";

/** Stage 0 is straight after the embeddings; stage n is after block n. */
export function stageLabel(stage: number): string {
  return stage === 0 ? "after embeddings" : `after block ${stage}`;
}

export interface StageRank {
  /** 1 for the top guess; null when the answer is not among the guesses sent. */
  rank: number | null;
  prob: number | null;
}

export interface AnswerTrace {
  answer: Candidate | null;
  stages: StageRank[];
}

export function traceAnswer(lens: Candidate[][]): AnswerTrace {
  const answer = lens[lens.length - 1]?.[0] ?? null;
  if (!answer) return { answer: null, stages: [] };
  return {
    answer,
    stages: lens.map((guesses) => {
      const index = guesses.findIndex((guess) => guess.id === answer.id);
      return index === -1 ? { rank: null, prob: null } : { rank: index + 1, prob: (guesses[index] as Candidate).prob };
    }),
  };
}

/** The first stage from which the answer is the top guess at every later stage. */
export function answerForms(stages: StageRank[]): number | null {
  if (stages.length === 0) return null;
  let first = stages.length;
  for (let stage = stages.length - 1; stage >= 0 && stages[stage]?.rank === 1; stage--) first = stage;
  return first < stages.length ? first : null;
}
