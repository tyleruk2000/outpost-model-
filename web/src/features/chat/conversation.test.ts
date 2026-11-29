import { describe, expect, it } from "vitest";
import type { GenStep } from "../../api/types";
import { exploreLink, howItEnded, MAX_LINK_IDS_CHARS, messagesBefore, promptUpTo, rankOf, type Reply, replyCount, replyText, type Turn } from "./conversation";

function step(index: number, text: string, id = index + 1): GenStep {
  return {
    index,
    token: { id, text },
    candidates: [
      { id: 90, text: "a", logit: 2, prob: 0.5 },
      { id, text, logit: 1, prob: 0.3 },
    ],
    ms: 1,
    cache_used: true,
    computed_positions: 1,
    reused_positions: 0,
  };
}

function reply(overrides: Partial<Reply> = {}): Reply {
  return { status: "done", prompt: "You: hi\nModel:", promptIds: null, context: null, steps: [], text: null, ids: null, seed: 0, maxNewTokens: 100, error: null, ...overrides };
}

describe("the conversation as the server is sent it", () => {
  it("lists every message before a turn, a reply by its text", () => {
    const turns: Turn[] = [
      { role: "you", text: "hi" },
      { role: "model", reply: reply({ text: "hello", steps: [step(0, " hello"), step(1, "\n")] }) },
      { role: "you", text: "how?" },
      { role: "model", reply: reply({ status: "streaming" }) },
    ];
    expect(messagesBefore(turns, 3)).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "hello" },
      { role: "you", text: "how?" },
    ]);
  });

  it("sends a finished reply with its own token ids, which need not be the text's encoding", () => {
    // "ab" written as two tokens, "a" (6) and "b" (7), where encoding the text would
    // give one merged token: the ids keep what the model wrote.
    const turns: Turn[] = [
      { role: "you", text: "hi" },
      { role: "model", reply: reply({ text: "ab", ids: [6, 7], steps: [step(0, "a", 6), step(1, "b", 7), step(2, "\n", 2)] }) },
      { role: "you", text: "more" },
      { role: "model", reply: reply({ status: "stopped", ids: null, steps: [step(0, " so")] }) },
      { role: "you", text: "again" },
    ];
    expect(messagesBefore(turns, 5)).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "ab", ids: [6, 7] },
      { role: "you", text: "more" },
      { role: "model", text: "so" },
      { role: "you", text: "again" },
    ]);
  });

  it("leaves out an incomplete reply that has no tokens, and keeps one that has", () => {
    const turns: Turn[] = [
      { role: "you", text: "hi" },
      { role: "model", reply: reply({ status: "failed", steps: [] }) },
      { role: "you", text: "again" },
      { role: "model", reply: reply({ status: "stopped", steps: [step(0, " so")] }) },
      { role: "you", text: "more" },
    ];
    expect(messagesBefore(turns, 5)).toEqual([
      { role: "you", text: "hi" },
      { role: "you", text: "again" },
      { role: "model", text: "so" },
      { role: "you", text: "more" },
    ]);
  });

  it("gives an incomplete reply the text that arrived, cut as the server cuts it", () => {
    expect(replyText(reply({ status: "stopped", steps: [step(0, " he"), step(1, "llo")] }))).toBe("hello");
    expect(replyText(reply({ status: "failed", steps: [step(0, " ok"), step(1, ".\nYou")] }))).toBe("ok.");
    expect(replyText(reply({ status: "failed", steps: [] }))).toBe("");
  });

  it("counts the replies before a turn, for the seed", () => {
    const turns: Turn[] = [
      { role: "you", text: "a" },
      { role: "model", reply: reply() },
      { role: "you", text: "b" },
      { role: "model", reply: reply() },
    ];
    expect(replyCount(turns, 1)).toBe(0);
    expect(replyCount(turns, 3)).toBe(1);
    expect(replyCount(turns)).toBe(2);
  });
});

describe("one token of a reply", () => {
  const answered = reply({ steps: [step(0, " Hi", 7), step(1, " there", 8), step(2, "\n", 9)] });

  it("is the prompt and the reply's tokens up to and including it", () => {
    expect(promptUpTo(answered, 0)).toBe("You: hi\nModel: Hi");
    expect(promptUpTo(answered, 2)).toBe("You: hi\nModel: Hi there\n");
  });

  it("links to Explore's step-through at the very tokens read, with the text for the prompt box", () => {
    const link = exploreLink("abc", 200, { ...answered, promptIds: [3, 4, 5] }, 1);
    expect(link.exact).toBe(true);
    const url = new URL(link.href, "http://lab");
    expect(url.searchParams.get("ids")).toBe("3,4,5,7,8");
    expect(url.searchParams.get("text")).toBe("You: hi\nModel: Hi there");
  });

  it("links by the text alone when the ids would make too long an address, and says so", () => {
    const many = Array.from({ length: MAX_LINK_IDS_CHARS }, () => 1);
    const link = exploreLink("abc", 200, { ...answered, promptIds: many }, 1);
    expect(link.exact).toBe(false);
    expect(new URL(link.href, "http://lab").searchParams.has("ids")).toBe(false);
  });

  it("links to Explore's step-through at that text", () => {
    const link = exploreLink("abc", 200, answered, 1).href;
    const url = new URL(link, "http://lab");
    expect(url.pathname).toBe("/explore");
    expect(url.searchParams.get("run")).toBe("abc");
    expect(url.searchParams.get("step")).toBe("200");
    expect(url.searchParams.get("text")).toBe("You: hi\nModel: Hi there");
    expect(url.searchParams.get("panel")).toBe("step");
  });

  it("has a rank among the candidates listed, or none if it is not among them", () => {
    expect(rankOf(step(0, "x", 90))).toBe(1);
    expect(rankOf(step(0, "x", 5))).toBe(2);
    expect(rankOf({ ...step(0, "x", 5), candidates: [] })).toBeNull();
  });

  it("says why the reply ended", () => {
    expect(howItEnded(answered)).toBe("newline");
    expect(howItEnded(reply({ steps: [step(0, "a"), step(1, "b")], maxNewTokens: 2 }))).toBe("limit");
    expect(howItEnded(reply({ status: "stopped", steps: [step(0, "a")] }))).toBeNull();
  });
});
