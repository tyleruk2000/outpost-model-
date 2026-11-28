import { describe, expect, it } from "vitest";
import type { Candidate } from "../../api/types";
import { answerForms, stageLabel, traceAnswer } from "./lens";

const c = (id: number, prob: number): Candidate => ({ id, text: `t${id}`, prob, logit: 0 });

describe("stageLabel", () => {
  it("names the stage after the embeddings and after each block", () => {
    expect(stageLabel(0)).toBe("after embeddings");
    expect(stageLabel(2)).toBe("after block 2");
  });
});

describe("traceAnswer", () => {
  it("finds the final answer's rank and probability at each stage, or none below the top five", () => {
    const lens = [
      [c(5, 0.2), c(6, 0.1), c(7, 0.1), c(8, 0.05), c(9, 0.04)],
      [c(6, 0.3), c(1, 0.2), c(5, 0.1), c(8, 0.05), c(9, 0.04)],
      [c(1, 0.6), c(6, 0.1), c(5, 0.1), c(8, 0.05), c(9, 0.04)],
    ];
    expect(traceAnswer(lens)).toEqual({
      answer: c(1, 0.6),
      stages: [
        { rank: null, prob: null },
        { rank: 2, prob: 0.2 },
        { rank: 1, prob: 0.6 },
      ],
    });
  });

  it("copes with no stages", () => {
    expect(traceAnswer([])).toEqual({ answer: null, stages: [] });
  });
});

describe("answerForms", () => {
  it("is the first stage from which the answer stays on top", () => {
    expect(answerForms([{ rank: 1, prob: 0.1 }, { rank: 2, prob: 0.2 }, { rank: 1, prob: 0.4 }, { rank: 1, prob: 0.6 }])).toBe(2);
    expect(answerForms([{ rank: 1, prob: 0.6 }])).toBe(0);
    expect(answerForms([])).toBeNull();
  });
});
