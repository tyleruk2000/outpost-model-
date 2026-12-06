/**
 * The logit lens, read: where the model's final answer forms.
 *
 * The server traces the final answer (the model's own top token at the chosen
 * position) through every stage: after the embeddings, then after each block, with
 * its rank and probability under that stage's lens (`inspect/service.py`).
 */

import type { AnswerStage } from "../../api/types";

/** Stage 0 is straight after the embeddings; stage n is after block n − 1 (blocks count from 0, DESIGN.md). */
export function stageLabel(stage: number): string {
  return stage === 0 ? "after embeddings" : `after block ${stage - 1}`;
}

/** The first stage from which the answer is the top guess at every later stage. */
export function answerForms(stages: AnswerStage[]): number | null {
  if (stages.length === 0) return null;
  let first = stages.length;
  for (let stage = stages.length - 1; stage >= 0 && stages[stage]?.rank === 1; stage--) first = stage;
  return first < stages.length ? first : null;
}
