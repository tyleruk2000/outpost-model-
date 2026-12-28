import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import fixture from "./inferenceFixture.json";
import type { ForcedResult } from "./inferenceApi";
import { figureValue } from "../../components/processFlow/words";
import { CONSTRAINED_BOXES, plannedStep, recordedStep } from "./constrainedStepFlow";
import { probability } from "./samplingMath";

// Section 9's record, made by the server's own code on a tiny byte-pair GPT trained in the tests.
expect(fixture.real_model).toBe(false);
const result = fixture.records["9"].result as unknown as ForcedResult;
const reply = result.replies[0]!.forced;

describe("one constrained step", () => {
  it("follows server/modellab/inference/constrained.py forced_reply: scores, the allowed set, the mask, the settings, the draw", () => {
    expect(CONSTRAINED_BOXES.map(box => box.id)).toEqual(["forward", "allowed", "mask", "settings", "draw"]);
    const plan = plannedStep();
    expect(plan.mode).toBe("plan");
    expect(plan.source).toContain("constrained.py forced_reply");
    expect(plan.edges.find(edge => edge.back)).toMatchObject({ from: "draw", to: "forward" });
    expect(() => prepare([{ title: "Forced", record: plan }], [])).not.toThrow();
  });

  it("puts the step's own numbers on the boxes, labelling the shares by when they were taken", () => {
    const step = reply.steps[0]!;
    const { record, details } = recordedStep(step, reply.steps.length, "Section 9's record");
    const node = (id: string) => record.nodes.find(entry => entry.id === id)!;
    for (const entry of record.nodes) expect(entry.figures!.length).toBe(1);
    expect(node("allowed").figures![0]).toMatchObject({ value: step.allowed_count, unit: "count" });
    expect(node("allowed").tags).toEqual(["forced"]);
    expect(node("mask").figures![0]).toMatchObject({ value: step.allowed_share, unit: "share", label: expect.stringContaining("temperature 1, no cuts") });
    expect(node("settings").figures![0]).toMatchObject({ value: step.allowed_top[0]!.prob, label: expect.stringContaining("after the mask and settings") });
    expect(record.edges.find(edge => edge.back)!.times).toBe(reply.steps.length - 1);
    expect(details.allowed).toContain(step.state);
    expect(() => prepare([{ title: "Forced", record }], [])).not.toThrow();
  });

  it("prints each share on its box as the words beside it print it, at every step", () => {
    // Review of phase 6: the box rounded 0.268% to "0.3%" while the sentence said "0.268%".
    for (const step of result.replies.flatMap(entry => entry.forced.steps)) {
      const { record, details } = recordedStep(step, reply.steps.length, "Section 9's record");
      const value = (id: string) => figureValue(record.nodes.find(entry => entry.id === id)!.figures![0]!);
      expect(value("mask")).toBe(probability(step.allowed_share));
      expect(details.mask).toContain(value("mask"));
      expect(value("settings")).toBe(probability(step.allowed_top[0]!.prob));
      expect(details.settings).toContain(value("settings"));
    }
  });

  it("marks a step where the budget rule took tokens away, and never calls the reply's wall time the mask's cost", () => {
    const step = reply.steps.find(entry => entry.budget_removed > 0)!;
    const { record, details } = recordedStep(step, reply.steps.length, "Section 9's record");
    expect(record.nodes.find(entry => entry.id === "allowed")!.marks).toEqual([`budget rule removed ${step.budget_removed}`]);
    expect(details.allowed).toContain(`the budget rule took away ${step.budget_removed} more`);
    expect(JSON.stringify(record)).not.toMatch(/wall/);
  });
});
