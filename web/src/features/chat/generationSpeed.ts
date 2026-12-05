import type { ChatMeasurement, GenStep } from "../../api/types";

/**
 * Generation speed for one reply, from times the server already recorded. Nothing is
 * estimated: a figure whose timing was not recorded is null.
 *
 * Every step carries `ms`, the server's `time.perf_counter()` around one pass of the
 * sampling loop in `server/modellab/model/sampling.py` (`generate`): the model's forward
 * pass, temperature and top-k, the draw and appending the token. The first step's pass
 * also reads every prompt position the cache does not yet hold, so it includes the
 * prompt's processing. Tokenising, building the candidate list and sending the event
 * are outside it.
 */
export interface GenerationSpeed {
  tokens: number;
  /** Sum of every step's recorded time. */
  computeMs: number;
  /** The first step's time: reading the prompt and choosing the first token. */
  firstStepMs: number;
  /** Prompt positions the first step computed. */
  firstStepPositions: number;
  /** Sum of the later steps' times; null with one token. */
  laterStepsMs: number | null;
  /** (tokens − 1) over the later steps' time; null with one token or no time. */
  laterTokensPerSecond: number | null;
  /** Every token over every step's time, the prompt's processing included. */
  overallTokensPerSecond: number | null;
  /** From the opt-in inference measurement (`server/modellab/chat/measurements.py`). */
  measured: null | {
    timeToFirstTokenMs: number | null;
    laterTokensWallMs: number | null;
    laterTokensPerSecond: number | null;
    replyWorkMs: number;
  };
}

const perSecond = (count: number, ms: number | null) => ms === null || ms <= 0 || count <= 0 ? null : count / (ms / 1000);

export function generationSpeed(steps: Pick<GenStep, "ms" | "computed_positions">[], measurement?: ChatMeasurement): GenerationSpeed | null {
  const first = steps[0];
  if (!first) return null;
  const computeMs = steps.reduce((sum, step) => sum + step.ms, 0);
  const laterStepsMs = steps.length > 1 ? computeMs - first.ms : null;
  const generated = measurement?.generated_tokens ?? 0;
  return {
    tokens: steps.length, computeMs, firstStepMs: first.ms, firstStepPositions: first.computed_positions, laterStepsMs,
    laterTokensPerSecond: perSecond(steps.length - 1, laterStepsMs),
    overallTokensPerSecond: perSecond(steps.length, computeMs),
    measured: measurement ? {
      timeToFirstTokenMs: measurement.time_to_first_token_ms,
      laterTokensWallMs: measurement.later_tokens_wall_ms,
      laterTokensPerSecond: perSecond(generated - 1, measurement.later_tokens_wall_ms),
      replyWorkMs: measurement.reply_work_wall_ms,
    } : null,
  };
}
