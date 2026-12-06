import { describe, expect, it } from "vitest";
import { answerForms, stageLabel } from "./lens";

describe("stageLabel", () => {
  it("names the stage after the embeddings and after each block", () => {
    expect(stageLabel(0)).toBe("after embeddings");
    expect(stageLabel(2)).toBe("after block 1"); // blocks count from 0 (DESIGN.md)
  });
});

describe("answerForms", () => {
  it("is the first stage from which the answer stays on top", () => {
    expect(answerForms([{ rank: 1, prob: 0.1 }, { rank: 2, prob: 0.2 }, { rank: 1, prob: 0.4 }, { rank: 1, prob: 0.6 }])).toBe(2);
    expect(answerForms([{ rank: 1, prob: 0.6 }])).toBe(0);
    expect(answerForms([{ rank: 40, prob: 0.01 }, { rank: 1, prob: 0.6 }])).toBe(1);
    expect(answerForms([])).toBeNull();
  });
});
