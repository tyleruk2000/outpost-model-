import { describe, expect, it } from "vitest";
import { fakeTrace } from "./traceFixture";
import { blockCount, findStep, firstStepOfBlock, formatShape, groupSteps, nextStep, prevStep, removedParts } from "./walk";

const tokens = [..."abcd"].map((text, index) => ({ id: index + 1, text }));

describe("walk", () => {
  it("groups the steps by stage and block, in the trace's own order", () => {
    const { steps } = fakeTrace(tokens, 3, 0, { layers: 2 });
    const groups = groupSteps(steps);
    expect(groups.map((group) => group.title)).toEqual(["Embeddings", "Block 1 · attention", "Block 1 · MLP", "Block 2 · attention", "Block 2 · MLP", "Output"]);
    // Every step once, in order.
    expect(groups.flatMap((group) => group.steps.map((placed) => placed.index))).toEqual(steps.map((_, index) => index));
    expect(groups[1]?.steps.map((placed) => placed.step.id)).toEqual(["ln1", "qkv", "scores", "mask", "softmax", "mix", "proj", "add_attn"]);
  });

  it("has no MLP group for a model built without MLPs, and says the MLP was removed", () => {
    const { steps } = fakeTrace(tokens, 3, 0, { mlp: false });
    expect(groupSteps(steps).map((group) => group.stage)).not.toContain("mlp");
    expect(removedParts(steps)).toEqual(["No MLP: each block is attention alone."]);
  });

  it("names every part a model was built without, and none for the full model", () => {
    expect(removedParts(fakeTrace(tokens, 3, 0).steps)).toEqual([]);
    const parts = removedParts(fakeTrace(tokens, 3, 0, { position: false, mask: false, layerNorm: false, residual: false }).steps);
    expect(parts.map((part) => part.split(":")[0])).toEqual(["No position embeddings", "No layer norm", "No causal mask", "No residual connections"]);
    expect(parts[3]).toMatch(/attention output and MLP output each replace/);
    // Untied weights change no step, so they come from the run's settings.
    expect(removedParts(fakeTrace(tokens, 3, 0).steps, true)).toEqual([expect.stringMatching(/^No weight tying:/)]);
    // Without MLPs, only attention replaces the stream.
    expect(removedParts(fakeTrace(tokens, 3, 0, { mlp: false, residual: false }).steps)[1]).toMatch(/attention output replaces the stream/);
  });

  it("moves one step at a time and stops at both ends", () => {
    expect(nextStep(0, 3)).toBe(1);
    expect(nextStep(2, 3)).toBe(2);
    expect(prevStep(1)).toBe(0);
    expect(prevStep(0)).toBe(0);
  });

  it("finds the first step of a block, and a step by id and block", () => {
    const { steps } = fakeTrace(tokens, 3, 0, { layers: 3 });
    expect(blockCount(steps)).toBe(3);
    expect(steps[firstStepOfBlock(steps, 2)]).toMatchObject({ id: "ln1", layer: 2 });
    expect(firstStepOfBlock(steps, 3)).toBe(-1);
    expect(steps[findStep(steps, "softmax", 1)]).toMatchObject({ id: "softmax", layer: 1 });
    expect(findStep(steps, "gelu", 7)).toBe(-1);
  });

  it("writes shapes as the code does", () => {
    expect(formatShape([])).toBe("()");
    expect(formatShape([64])).toBe("(64,)");
    expect(formatShape([3, 16])).toBe("(3, 16)");
  });
});
