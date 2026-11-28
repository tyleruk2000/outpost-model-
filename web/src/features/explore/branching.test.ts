import { describe, expect, it } from "vitest";
import type { GenStep } from "../../api/types";
import { applyStep, branchAt, idsOf, marksOf, startState, stepSeed, textOf, tokensOf } from "./branching";

function step(index: number, id: number, text: string): GenStep {
  return {
    index,
    token: { id, text },
    candidates: [{ id, text, logit: 1, prob: 0.6 }],
    ms: 1,
    cache_used: true,
    computed_positions: 1,
    reused_positions: 2,
  };
}

const prompt = startState("Hi", [
  { id: 1, text: "H" },
  { id: 2, text: "i" },
]);

describe("branching", () => {
  it("starts with the prompt and no steps", () => {
    expect(prompt.steps).toEqual([]);
    expect(prompt.forced).toEqual({});
    expect(textOf(prompt)).toBe("Hi");
  });

  it("adds each step in its place", () => {
    const state = applyStep(applyStep(prompt, step(0, 3, " t")), step(1, 4, "o"));
    expect(state.steps.map((one) => one.token.text)).toEqual([" t", "o"]);
    // A step at an earlier index replaces it and everything after it.
    const again = applyStep(state, step(0, 5, "!"));
    expect(again.steps.map((one) => one.token.text)).toEqual(["!"]);
  });

  it("joins the prompt and the steps' tokens, or the text up to one step", () => {
    const state = applyStep(applyStep(prompt, step(0, 3, " t")), step(1, 4, "o"));
    expect(textOf(state)).toBe("Hi to");
    expect(textOf(state, 0)).toBe("Hi t");
    expect(tokensOf(state).map((token) => token.id)).toEqual([1, 2, 3, 4]);
    expect(idsOf(state)).toEqual([1, 2, 3, 4]);
    expect(idsOf(state, 0)).toEqual([1, 2, 3]);
    expect(idsOf(state, -1)).toEqual([1, 2]);
  });

  it("branching drops the steps after the index and records the forced id", () => {
    let state = prompt;
    for (const [index, id] of [3, 4, 5].entries()) state = applyStep(state, step(index, id, String(id)));
    const branched = branchAt(state, 1, 9);
    expect(branched.steps.map((one) => one.token.id)).toEqual([3]);
    expect(branched.forced).toEqual({ 1: 9 });
    // The re-requested step keeps its mark; the steps before it are untouched.
    const answered = applyStep(branched, step(1, 9, "9"));
    expect(answered.forced).toEqual({ 1: 9 });
    expect(marksOf(answered)).toEqual({ 2: "generated", 3: "forced" });
  });

  it("forgets forced tokens that a later branch or a fresh step replaced", () => {
    let state = applyStep(branchAt(applyStep(prompt, step(0, 3, "a")), 0, 7), step(0, 7, "b"));
    state = applyStep(state, step(1, 4, "c"));
    expect(state.forced).toEqual({ 0: 7 });
    const earlier = branchAt(state, 0, 8);
    expect(earlier.forced).toEqual({ 0: 8 });
    // A step drawn afresh at a forced index is not forced.
    expect(applyStep(earlier, step(0, 5, "d")).forced).toEqual({});
  });

  it("gives each step its own seed", () => {
    expect(stepSeed(10, 0)).toBe(10);
    expect(stepSeed(10, 3)).toBe(13);
  });
});
