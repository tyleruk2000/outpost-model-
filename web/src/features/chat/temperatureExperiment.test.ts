import { describe, expect, it } from "vitest";
import type { ChatRequest, GenStep, ReplyGeneration } from "../../api/types";
import type { Reply } from "./conversation";
import { compareFirstDecisions, experimentRequests, type ExperimentInput } from "./temperatureExperimentModel";

const input: ExperimentInput = {
  runId: "saved-run", checkpoint: 12, message: "  The birds 😊  ", temperature: 1.5, confirmed: true,
};

function recorded(request: ChatRequest, tokenId = 7): Reply {
  return {
    status: "done",
    prompt: "You:   The birds 😊  \nModel:",
    promptIds: [10, 20, 30, 40],
    context: { segments: [], window: 3, total: 4, dropped: 1 },
    generation: {
      run_id: request.run_id, step: request.step!, revision: "c".repeat(64),
      seed: request.seed!, temperature: request.temperature!, top_k: request.top_k!,
      max_new_tokens: request.max_new_tokens!, use_cache: request.use_cache!, forced: {},
    },
    steps: [{ index: 0, token: { id: tokenId, text: "a" } } as GenStep],
    text: "a", ids: [tokenId], seed: request.seed!, maxNewTokens: request.max_new_tokens!, error: null,
  };
}

describe("Temperature experiment requests", () => {
  it("sends precisely one untrimmed message per request and changes only temperature", () => {
    const [zero, positive] = experimentRequests(input);
    expect(zero).toEqual({
      run_id: "saved-run", step: 12, messages: [{ role: "you", text: "  The birds 😊  " }],
      seed: 0, top_k: null, max_new_tokens: 24, use_cache: true, inspect_reply: true,
      confirm_private: true, temperature: 0,
    });
    expect(positive).toEqual({ ...zero, temperature: 1.5 });
    for (const publicRequest of experimentRequests({ ...input, confirmed: false })) {
      expect(publicRequest).not.toHaveProperty("confirm_private");
    }
  });
});

describe("Recorded first decisions", () => {
  const requests = () => experimentRequests(input);

  it.each([7, 8])("verifies equal conditions for a second first token of id %s", tokenId => {
    const pair = requests();
    expect(compareFirstDecisions(pair, [recorded(pair[0]), recorded(pair[1], tokenId)])).toBe("verified");
  });

  it("compares only the retained ids and allows later stop or failure", () => {
    const pair = requests();
    expect(compareFirstDecisions(pair, [
      { ...recorded(pair[0]), status: "failed", text: null },
      { ...recorded(pair[1]), status: "stopped", text: null, promptIds: [99, 20, 30, 40] },
    ])).toBe("verified");
  });

  it.each<Partial<ReplyGeneration>>([
    { revision: "e".repeat(64) }, { run_id: "changed" }, { step: 9 }, { seed: 2 }, { temperature: 1 },
    { top_k: 8 }, { max_new_tokens: 12 }, { use_cache: false }, { forced: { "0": 7 } }, { step: null },
  ])("detects a known recorded mismatch %j", override => {
    const pair = requests();
    const first = recorded(pair[0]);
    const second = recorded(pair[1]);
    second.generation = { ...second.generation!, ...override };
    expect(compareFirstDecisions(pair, [first, second])).toBe("different_conditions");
  });

  it("rejects different retained ids or different window sizes", () => {
    const pair = requests();
    const first = recorded(pair[0]);
    const second = recorded(pair[1]);
    expect(compareFirstDecisions(pair, [first, { ...second, promptIds: [10, 21, 30, 40] }])).toBe("different_conditions");
    expect(compareFirstDecisions(pair, [first, { ...second, context: { ...second.context!, window: 4 } }])).toBe("different_conditions");
  });

  it("requires the first decision, real retained input and complete current metadata in both arms", () => {
    const pair = requests();
    const first = recorded(pair[0]);
    const second = recorded(pair[1]);
    for (const legacy of [
      { generation: undefined }, { generation: { ...second.generation!, revision: "old" } },
      { generation: { ...second.generation!, revision: null } }, { generation: { ...second.generation!, top_k: undefined } },
      { generation: { ...second.generation!, forced: undefined } }, { context: null }, { promptIds: null },
      { promptIds: [] }, { steps: [] }, { steps: [{ ...second.steps[0]!, index: 1 }] },
    ]) {
      expect(compareFirstDecisions(pair, [first, { ...second, ...legacy } as Reply])).toBe("missing_evidence");
    }
  });

  it("keeps a known mismatch even when a different record is missing", () => {
    const pair = requests();
    const first = recorded(pair[0]);
    const second = recorded(pair[1]);
    expect(compareFirstDecisions(pair, [
      { ...first, generation: undefined },
      { ...second, generation: { ...second.generation!, seed: 1 } },
    ])).toBe("different_conditions");
  });
});
