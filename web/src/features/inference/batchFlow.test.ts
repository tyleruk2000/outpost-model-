import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import fixture from "./inferenceFixture.json";
import type { BatchingResult } from "./inferenceApi";
import { BATCH_BOXES, drawnRepetition, plannedBatch, recordedBatch } from "./batchFlow";

// Section 6's record, made by the server's own code on a tiny GPT trained in the tests.
expect(fixture.real_model).toBe(false);
const result = fixture.records["6"].result as unknown as BatchingResult;
const largest = Math.max(...result.settings.batch_sizes);
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);

describe("the path of one batch", () => {
  it("follows server/modellab/inference/batched.py write_together: pad, positions, the key mask, the forward pass, the pick, the endings", () => {
    expect(BATCH_BOXES.map(box => box.id)).toEqual(["pad", "positions", "mask", "forward", "pick", "keep"]);
    const plan = plannedBatch();
    expect(plan.mode).toBe("plan");
    expect(plan.source).toContain("batched.py write_together");
    expect(plan.nodes.every(node => node.state === "not_started" && !node.figures)).toBe(true);
    expect(() => prepare([{ title: "Together", record: plan }], [])).not.toThrow();
  });

  it("puts one figure from the record's own steps on each box, and loops back once per decode step", () => {
    const drawn = recordedBatch(result, largest, "Section 6's record")!;
    const rep = drawnRepetition(result, largest)!;
    expect(rep.warmup).toBe(false);
    const { steps } = rep.together;
    const entry = result.summary.by_batch_size.find(row => row.batch_size === largest)!;
    const figure = (id: string) => drawn.record.nodes.find(node => node.id === id)!.figures!;
    for (const node of drawn.record.nodes) expect(node.figures!.length).toBe(1);
    // The fixture's prompts are uneven, so the prefill has pads: the record's own count.
    expect(figure("pad")[0]!.value).toBe(entry.padding.prefill.pad_positions);
    expect(figure("pad")[0]!.value).toBeGreaterThan(0);
    expect(figure("positions")[0]!.value).toBe(sum(steps.map(step => step.computed_positions)));
    expect(figure("mask")[0]!.value).toBe(sum(steps.map(step => step.masked_key_slots)));
    expect(figure("forward")[0]).toMatchObject({ unit: "ms", basis: "measured", value: sum(steps.map(step => step.forward_ms)) });
    expect(figure("keep")[0]!.value).toBe(entry.padding.endings.row_steps_after_end);
    const back = drawn.record.edges.find(edge => edge.back)!;
    expect(back).toMatchObject({ from: "pick", to: "positions", times: steps.length - 1 });
    expect(drawn.details.positions).toContain("c − pad_i");
    expect(drawn.details.mask).toContain("exactly 0");
    expect(() => prepare([{ title: "Together", record: drawn.record }], [])).not.toThrow();
  });

  it("says nothing is padded for one prompt alone", () => {
    const drawn = recordedBatch(result, 1, "Section 6's record")!;
    expect(drawn.record.nodes.find(node => node.id === "pad")!.figures![0]!.value).toBe(0);
    expect(drawn.details.pad).toMatch(/nothing is padded/);
    expect(drawn.details.mask).toMatch(/hides nothing/);
  });
});
