import { expect, it } from "vitest";
import type { ChatMeasurement } from "../../api/types";
import { generationSpeed } from "./generationSpeed";

it("divides the later tokens by the sum of their recorded step times", () => {
  const speed = generationSpeed([
    { ms: 40, computed_positions: 12 }, { ms: 10, computed_positions: 1 }, { ms: 15, computed_positions: 1 }, { ms: 25, computed_positions: 1 },
  ])!;
  expect(speed.firstStepMs).toBe(40);
  expect(speed.firstStepPositions).toBe(12);
  expect(speed.laterStepsMs).toBe(50);
  expect(speed.laterTokensPerSecond).toBeCloseTo(3 / 0.05);
  expect(speed.overallTokensPerSecond).toBeCloseTo(4 / 0.09);
  expect(speed.measured).toBeNull();
});

it("records no later rate for one token and nothing for no tokens", () => {
  expect(generationSpeed([])).toBeNull();
  const one = generationSpeed([{ ms: 20, computed_positions: 5 }])!;
  expect(one.laterStepsMs).toBeNull();
  expect(one.laterTokensPerSecond).toBeNull();
  expect(one.overallTokensPerSecond).toBeCloseTo(50);
});

it("takes the wall-clock figures from the opt-in measurement and leaves unrecorded ones null", () => {
  const measurement = { time_to_first_token_ms: 300, later_tokens_wall_ms: 500, reply_work_wall_ms: 900, generated_tokens: 6 } as ChatMeasurement;
  const steps = Array.from({ length: 6 }, () => ({ ms: 5, computed_positions: 1 }));
  expect(generationSpeed(steps, measurement)!.measured).toEqual({
    timeToFirstTokenMs: 300, laterTokensWallMs: 500, laterTokensPerSecond: 10, replyWorkMs: 900,
  });
  const early = { ...measurement, time_to_first_token_ms: null, later_tokens_wall_ms: null };
  expect(generationSpeed(steps, early)!.measured).toMatchObject({ timeToFirstTokenMs: null, laterTokensPerSecond: null });
});
