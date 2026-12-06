import { render, screen } from "@testing-library/react";
import { createElement } from "react";
import { describe, expect, it } from "vitest";
import type { RunEvalRow, RunStepRow } from "../../api/types";
import { chartLossReading, LearningRateChart, latestSavedEvaluation, lossVerdict } from "./RunCharts";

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

describe("reading the selected evaluation", () => {
  it("uses externally selected microscope saves and reports a missing comparison evaluation", () => {
    const reading = chartLossReading([evalRow(10, 1, 2), evalRow(20, 0.5, 0.25)], undefined,
      [{ x: 10, label: "Selected" }, { x: 15, label: "Comparison" }]);
    expect(reading).toContain("Selected: At step 10");
    expect(reading).toContain("Comparison: No evaluation was recorded at step 15");
    expect(reading).not.toContain("Choose a recorded evaluation");
    expect(reading).not.toContain("At step 20");
  });
  it("compares matching observations and never borrows a neighbouring step", async () => {
    const { selectedLossReading } = await import("./RunCharts");
    const rows = [evalRow(10, 1, 2), evalRow(20, 0.5, 0.25)];
    expect(selectedLossReading(rows, 10)).toContain("1.000 nats per token above");
    expect(selectedLossReading(rows, 20)).toContain("0.250 nats per token below");
    expect(selectedLossReading(rows, 15)).toContain("No evaluation was recorded at step 15");
    expect(selectedLossReading(rows, undefined)).toContain("Choose a recorded evaluation");
  });
});

describe("LearningRateChart", () => {
  it("writes the rate as a plain decimal, as the Train schedule does", () => {
    const steps = [1, 2].map(step => ({ type: "run.step", run_id: "r", step, loss: 3, lr: step === 1 ? 6e-5 : 3e-4, grad_norm: 1, tokens_per_s: 1 }) as RunStepRow);
    render(createElement(LearningRateChart, { steps }));
    expect(screen.getByRole("list", { name: "Latest values" })).toHaveTextContent("Learning rate 0.0003 at step 2");
  });
});
