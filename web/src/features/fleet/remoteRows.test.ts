import { describe, expect, it } from "vitest";
import { evalRows, reportedCount, stepRows } from "./remoteRows";

const RUN = "abcdef012345";

const step = (over: Record<string, unknown> = {}) => ({
  type: "run.step", run_id: RUN, step: 1, loss: 4.2, lr: 0.001, grad_norm: 1.5, tokens_per_s: 900, ...over,
});
const evaluation = (over: Record<string, unknown> = {}) => ({
  type: "run.eval", run_id: RUN, step: 2, train_loss: 4.0, val_loss: 4.1, sample: "the cat", layers: [], ...over,
});

describe("rows a machine reported, checked before any chart sees them", () => {
  it("keeps a step row whose values are all finite numbers", () => {
    expect(stepRows([step()], RUN)).toEqual([step()]);
  });

  it("drops a step row whose step is negative, fractional, too large to count exactly or not a number", () => {
    const rows = [step({ step: -1 }), step({ step: 1.5 }), step({ step: 1e300 }), step({ step: "3" }), step({ step: 4 })];
    expect(stepRows(rows, RUN).map(row => row.step)).toEqual([4]);
  });

  it("drops a step row whose loss, rate, gradient or speed is not a finite number", () => {
    const rows = [step({ step: 1, loss: "4.2" }), step({ step: 2, lr: null }), step({ step: 3, grad_norm: { a: 1 } }),
      step({ step: 4, tokens_per_s: [1] }), step({ step: 5 })];
    expect(stepRows(rows, RUN).map(row => row.step)).toEqual([5]);
  });

  it("keeps only the numbers of a nested layer_grad_norms and drops names that could reach a prototype", () => {
    const hostile = JSON.parse('{"block 1": 0.5, "block 2": "1e9", "final layer norm": {"x": 1}, "__proto__": 3, "constructor": 2, "tail": 0.25}');
    const [row] = stepRows([step({ layer_grad_norms: hostile })], RUN);
    expect(row!.layer_grad_norms).toEqual({ "block 1": 0.5, tail: 0.25 });
    expect(Object.getPrototypeOf(row!.layer_grad_norms)).toBe(Object.prototype);
  });

  it("drops a layer_grad_norms that is not an object, and optional numbers that are not finite", () => {
    const [row] = stepRows([step({ layer_grad_norms: [1, 2], step_duration_s: "slow", input_tokens: -4, weight_update_norm: 0.1 })], RUN);
    expect(row).not.toHaveProperty("layer_grad_norms");
    expect(row).not.toHaveProperty("step_duration_s");
    expect(row).not.toHaveProperty("input_tokens");
    expect(row!.weight_update_norm).toBe(0.1);
  });

  it("keeps where a weight movement was measured and its two times, and drops any other device word (lab-7va)", () => {
    const measured = { weight_update_norm: 0.08, weight_update_measure_s: 0.003, weight_update_copy_s: 0.001,
      weight_update_compare_s: 0.002 };
    const [mps, cpu, other] = stepRows([step({ ...measured, weight_update_device: "mps" }),
      step({ step: 2, ...measured, weight_update_device: "cpu" }), step({ step: 3, ...measured, weight_update_device: "cuda" })], RUN);
    expect(mps).toMatchObject({ ...measured, weight_update_device: "mps" });
    expect(cpu!.weight_update_device).toBe("cpu");
    expect(other).not.toHaveProperty("weight_update_device");
    expect(other!.weight_update_copy_s).toBe(0.001);
  });

  it("keeps rows in step order, the last of a repeated step winning, and ignores rows of another run or type", () => {
    const rows = [step({ step: 1 }), step({ step: 2 }), step({ step: 2, loss: 3 }), step({ step: 3, run_id: "000000000000" }),
      evaluation(), "text", null, 7];
    expect(stepRows(rows, RUN).map(row => [row.step, row.loss])).toEqual([[1, 4.2], [2, 3]]);
  });

  it("keeps an evaluation's losses and cleaned sample, never its layers or settings", () => {
    const [row] = evalRows([evaluation({ sample: "a‮b\u0000c", layers: [{ name: "x", weight_hist: "no" }], sample_settings: { prompt: 1 } })], RUN);
    expect(row).toEqual({ type: "run.eval", run_id: RUN, step: 2, train_loss: 4.0, val_loss: 4.1, sample: "abc", layers: [] });
  });

  it("cuts a long sample and drops an evaluation without finite losses", () => {
    const rows = evalRows([evaluation({ sample: "x".repeat(10_000) }), evaluation({ step: 3, val_loss: "low" })], RUN);
    expect(rows).toHaveLength(1);
    expect(rows[0]!.sample.length).toBeLessThanOrEqual(4001);
  });
});

describe("a count the machine reported", () => {
  it("is a whole number from 0 to the largest exactly counted, else null", () => {
    expect(reportedCount(40)).toBe(40);
    expect(reportedCount(0)).toBe(0);
    expect(reportedCount(-3)).toBeNull();
    expect(reportedCount(1e15)).toBe(1e15);
    expect(reportedCount(2 ** 60)).toBeNull();
    expect(reportedCount("40")).toBeNull();
    expect(reportedCount(4.5)).toBeNull();
  });
});
