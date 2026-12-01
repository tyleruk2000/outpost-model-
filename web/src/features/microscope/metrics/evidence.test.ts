import { describe, expect, it } from "vitest";
import type { RunEvalRow, RunStepRow } from "../../../api/types";
import { evaluatedAt, perplexity, retainedWork, updateWork } from "./evidence";

const step = (number: number, input_tokens?: number, step_duration_s = 0.5): RunStepRow => ({
  type: "run.step", run_id: "run", step: number, loss: 2, lr: 0.1, grad_norm: 3, tokens_per_s: 128,
  ...(input_tokens === undefined ? {} : { input_tokens }), step_duration_s,
});
const evaluation = (number: number): RunEvalRow => ({
  type: "run.eval", run_id: "run", step: number, train_loss: 2, val_loss: 3, layers: [], sample: "",
});

describe("saved-step evidence", () => {
  it("keeps evaluations at the step actually measured", () => {
    const at0 = evaluation(0);
    const at3 = evaluation(3);
    expect(evaluatedAt([at0, at3], 2)).toEqual({ exact: undefined, earlier: at0, later: at3 });
    expect(evaluatedAt([at0, at3], 0).exact).toBe(at0);
  });

  it("uses finite GPT cross-entropy and preserves zero loss", () => {
    expect(perplexity("gpt", Math.log(32))).toBeCloseTo(32);
    expect(perplexity("gpt", 0)).toBe(1);
    for (const loss of [-1, NaN, Infinity, 710, undefined]) expect(perplexity("gpt", loss)).toBeNull();
    expect(perplexity("embedding", 2)).toBeNull();
  });

  it("counts only retained, explicit input positions through the saved step", () => {
    expect(retainedWork([], 0)).toEqual({ total: 0, subtotal: 0, recorded: 0 });
    expect(retainedWork([step(1, 32), step(2, 16), step(3, 48)], 2)).toEqual({ total: 48, subtotal: 48, recorded: 2 });
    expect(retainedWork([step(1), step(2, 16), step(3, 48)], 2)).toEqual({ total: null, subtotal: 16, recorded: 1 });
    expect(retainedWork([step(1, 16), step(1, 32)], 1)).toEqual({ total: null, subtotal: 0, recorded: 0 });
    expect(retainedWork([step(1, Number.MAX_SAFE_INTEGER), step(2, 1)], 2)).toEqual({ total: null, subtotal: null, recorded: 2 });
  });
});

describe("remaining update work", () => {
  it("uses only the latest contiguous positive update durations, capped at five", () => {
    const rows = [step(2), step(3), step(4), step(5), step(6), step(7, 64, 1)];
    expect(updateWork(rows, 10)).toEqual({ first: 3, last: 7, remaining: 3, rate: 5 / 3, seconds: 3 / (5 / 3) });
    expect(updateWork([step(1), step(3), step(4)], 6)).toEqual({ first: 3, last: 4, remaining: 2, rate: 2, seconds: 1 });
    expect(updateWork([step(1), step(2, 64, 0)], 6)).toBeNull();
    expect(updateWork([step(1), step(2, 64, Infinity)], 6)).toBeNull();
    expect(updateWork([step(1), step(2)], 2)).toBeNull();
  });
});
