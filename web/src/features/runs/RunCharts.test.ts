import { describe, expect, it } from "vitest";
import type { RunEvalRow } from "../../api/types";
import { lossVerdict } from "./RunCharts";

function evalRow(step: number, train: number, val: number): RunEvalRow {
  return { type: "run.eval", run_id: "r", step, train_loss: train, val_loss: val, sample: "", layers: [] };
}

describe("lossVerdict", () => {
  it("says nothing before the first evaluation", () => {
    expect(lossVerdict([])).toBe("");
  });

  it("calls close losses a model that generalises", () => {
    expect(lossVerdict([evalRow(100, 2.1, 2.15)])).toContain("close together");
  });

  it("calls a validation loss risen from its lowest overfitting, and names where it was lowest", () => {
    const verdict = lossVerdict([evalRow(500, 2, 1.9), evalRow(1000, 1, 2.2), evalRow(5000, 0.15, 4.37)]);
    expect(verdict).toContain("At step 5,000 the validation loss is 4.370");
    expect(verdict).toContain("lowest, 1.900, at step 500");
    expect(verdict).toContain("overfitting");
  });
});
