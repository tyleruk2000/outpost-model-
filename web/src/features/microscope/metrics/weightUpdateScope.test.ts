/**
 * The words for an MPS reading take their figures from the fixture the server's test writes
 * (server/tests/test_weight_update_mps.py, test_the_web_scope_fixture_holds_the_servers_figures).
 */
import { describe, expect, it } from "vitest";
import { trainControls } from "../../../content/controls/train";
import scope from "./fixtures/weightUpdateScope.json";
import { weightMeasurementFlow } from "./weightMeasurementFlow";
import { boundPercent, ceilingWords, deviceWords, measurementDevice, precisionSentence } from "./weightUpdateScope";

describe("weightUpdateScope", () => {
  it("states the bound, the group size and the change limits the server's fixture holds", () => {
    expect(scope).toEqual({ mps_group_values: 1024, mps_relative_bound: 3.058e-5, mps_change_floor: 1.08e-19, mps_change_ceiling: 1.84e19 });
    expect(boundPercent()).toBe("0.0031%");
    expect(ceilingWords()).toBe("about 1.8 × 10¹⁹");
    const mps = precisionSentence("mps");
    expect(mps).toContain("groups of 1,024 on the graphics processor");
    expect(mps).toContain("at most 0.0031% of its value");
    expect(mps).toContain("A change smaller than about 10⁻¹⁹ in one weight counts as zero. A change larger than about 1.8 × 10¹⁹ in one weight, "
      + "or large changes whose squares in one group of 1,024 add up past the largest FP32 number, make the reading unavailable.");
    expect(precisionSentence("cpu")).toBe("Measured on the CPU in 64-bit numbers (FP64).");
  });

  it("reads a row without a device as the CPU, the only device before MPS was supported", () => {
    expect(measurementDevice({})).toBe("cpu");
    expect(measurementDevice({ weight_update_device: "mps" })).toBe("mps");
    expect([deviceWords("cpu"), deviceWords("mps")]).toEqual(["(CPU, FP64)", "(MPS, FP32)"]);
  });

  it("Train's help for the setting names the CPU and MPS, and says a CUDA run is refused", () => {
    const help = trainControls["train.gpt.measure_weight_updates"];
    expect(help.range).toBe("On needs the CPU or Apple's graphics processor (mps) and a model whose measurement arrays fit in 64 MiB "
      + "(about 16.7 million parameters); otherwise the start is refused. It has not been checked on an NVIDIA graphics processor (cuda), "
      + "so a run there is refused.");
    expect(help.notMeasured).toMatch(/^Its cost is recorded for each step/);
  });

  it("draws five steps on MPS and three on the CPU, with no figure a row did not record", () => {
    const row = { type: "run.step" as const, run_id: "a", step: 4, loss: 1, lr: 1e-3, grad_norm: 1, tokens_per_s: 1, weight_update_norm: 0.1 };
    const old = weightMeasurementFlow(row)!;
    expect(old.nodes.map(n => n.id)).toEqual(["copy", "update", "compare"]);
    expect(old.nodes.every(n => !n.figures?.length)).toBe(true);
    const mps = weightMeasurementFlow({ ...row, weight_update_device: "mps", weight_update_copy_s: 0.001, weight_update_compare_s: 0.002,
      weight_update_measure_s: 0.003 }, 2048)!;
    expect(mps.nodes.map(n => n.id)).toEqual(["copy", "update", "groups", "move", "sum"]);
    expect(mps.nodes.find(n => n.id === "move")!.figures![0]).toMatchObject({ value: 8, unit: "bytes", basis: "worked_out" });
    expect(mps.nodes.find(n => n.id === "update")!.figures).toBeUndefined();
    // The copy's clock starts after the wait for the clipping and stops after the wait for the copy: one wait inside it.
    expect(mps.nodes.find(n => n.id === "copy")!.figures![0]!.label).toBe("time, with the wait for MPS to finish the copy");
    expect(mps.total).toBeUndefined();
    expect(mps.note).toBe("The measurement's own time in this update: 3 ms");
    expect(weightMeasurementFlow({ ...row, weight_update_norm: undefined })).toBeNull();
  });
});
