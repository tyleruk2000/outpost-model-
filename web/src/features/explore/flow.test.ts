import { describe, expect, it } from "vitest";
import { ATTENTION_THRESHOLD, attentionCut, layoutFlow, vectorLength } from "./flow";
import { fakeTrace } from "./traceFixture";

const tokens = [..."abcd"].map((text, index) => ({ id: index + 1, text }));

describe("flow", () => {
  it("measures a vector's length, skipping masked scores", () => {
    expect(vectorLength([3, 4])).toBe(5);
    expect(vectorLength([3, null, 4])).toBe(5);
  });

  it("keeps every weight at or above the threshold while they fit", () => {
    const attention = [[[0.5, 0.3, ATTENTION_THRESHOLD, 0.01]]];
    expect(attentionCut(attention, 4)).toEqual({ threshold: ATTENTION_THRESHOLD, shown: 3, total: 3 });
    // Weights for tokens the chosen one cannot see do not count.
    expect(attentionCut(attention, 2)).toEqual({ threshold: ATTENTION_THRESHOLD, shown: 2, total: 2 });
  });

  it("raises the threshold until the links fit, keeping the largest", () => {
    const attention = [[[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]]];
    expect(attentionCut(attention, 4, 3)).toEqual({ threshold: 0.3, shown: 2, total: 8 });
    expect(attentionCut(attention, 4, 6)).toEqual({ threshold: 0.25, shown: 6, total: 8 });
    expect(attentionCut(attention, 4, 7)).toEqual({ threshold: 0.2, shown: 7, total: 8 });
  });

  it("weighs the stream and what each part adds by their real lengths", () => {
    const trace = fakeTrace(tokens, 3, 0);
    const layout = layoutFlow({ tokens, position: 3, steps: trace.steps, attention: null, nHead: 2 });
    const addAttn = trace.steps.find((step) => step.id === "add_attn" && step.layer === 0);
    const link = layout.links.find((one) => one.kind === "add" && one.target === "add-attn-0");
    expect(link?.weight).toBeCloseTo(vectorLength(addAttn?.inputs[1]?.values));
    expect(layout.links.filter((one) => one.kind === "attention")).toHaveLength(0);
    expect(layout.hasAttention).toBe(false);
  });

  it("draws no position table or MLP for a model built without them", () => {
    const trace = fakeTrace(tokens, 3, 0, { position: false, mlp: false });
    const layout = layoutFlow({ tokens, position: 3, steps: trace.steps, attention: null, nHead: 2 });
    const kinds = new Set(layout.nodes.map((node) => node.kind));
    expect(kinds.has("position")).toBe(false);
    expect(kinds.has("mlp")).toBe(false);
    expect(layout.stages[1]).toMatch(/no position embeddings/);
  });

  it("draws a stream a block replaces with no weight, and says it is replaced", () => {
    const trace = fakeTrace(tokens, 3, 0, { residual: false });
    const layout = layoutFlow({ tokens, position: 3, steps: trace.steps, attention: null, nHead: 2 });
    const into = layout.links.find((one) => one.kind === "stream" && one.target === "add-attn-0");
    expect(into?.weight).toBeNull();
    expect(layout.nodes.find((one) => one.id === "block-0")?.detail).toMatch(/puts in the stream's place/);
    expect(layout.links.find((one) => one.kind === "add" && one.target === "add-attn-0")?.weight).not.toBeNull();
  });
});
