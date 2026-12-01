import { describe, expect, it } from "vitest";
import type { RunEvalRow } from "../../api/types";
import { latestSavedEvaluation, lossVerdict } from "./RunCharts";

function evalRow(step: number, train: number, val: number): RunEvalRow {
  return { type: "run.eval", run_id: "r", step, train_loss: train, val_loss: val, sample: "", layers: [] };
}

describe("lossVerdict", () => {
  it("says nothing before the first evaluation", () => {
    expect(lossVerdict([])).toBe("");
  });

  it("describes close measured losses without claiming generalisation", () => {
    expect(lossVerdict([evalRow(100, 2.1, 2.15)])).toContain("0.050 nats per token above");
  });

  it("describes the measured rise and gap without diagnosing overfitting", () => {
    const verdict = lossVerdict([evalRow(500, 2, 1.9), evalRow(1000, 1, 2.2), evalRow(5000, 0.15, 4.37)]);
    expect(verdict).toContain("At step 5,000 the validation loss is 4.370");
    expect(verdict).toContain("lowest, 1.900, at step 500");
    expect(verdict).toContain("4.220 nats per token above");
    expect(verdict).not.toContain("overfitting");
    expect(verdict).not.toContain("does best on new text");
  });
});

describe("the loss chart's Python program", () => {
  const evals = [100, 110, 120].map((step) => evalRow(step, 2, 2));

  it("uses the latest evaluation with saved weights, including a snapshot", () => {
    expect(latestSavedEvaluation(evals, [100, 105, 110, 115], "run")).toEqual({ run_id: "run", step: 110 });
  });

  it("has no program if no evaluated step can be loaded", () => {
    expect(latestSavedEvaluation(evals, [105], "run")).toBeNull();
  });
});
