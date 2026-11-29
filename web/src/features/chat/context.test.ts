import { describe, expect, it } from "vitest";
import type { ContextSegment, GenStep } from "../../api/types";
import { contextOf, contextSentence, layout, partNames, withWritten } from "./context";
import type { Reply, Turn } from "./conversation";

function seg(kind: ContextSegment["kind"], turn: number, start: number, tokens: number): ContextSegment {
  return { kind, turn, start, tokens };
}

/** Step `index`, which read `read` positions (as the server counts them: computed plus reused). */
function step(index: number, read: number, text = "a"): GenStep {
  return { index, token: { id: index, text }, candidates: [], ms: 1, cache_used: true, computed_positions: 1, reused_positions: read - 1 };
}

function reply(overrides: Partial<Reply> = {}): Reply {
  return { status: "done", prompt: "x", promptIds: [], context: null, steps: [], text: "", ids: [], seed: 0, maxNewTokens: 10, error: null, ...overrides };
}

const you = (text: string): Turn => ({ role: "you", text });
const model = (r: Partial<Reply> = {}): Turn => ({ role: "model", reply: reply(r) });

describe("layout", () => {
  const segments = [seg("you", 0, 0, 10), seg("model", 1, 10, 20), seg("you", 2, 30, 5), seg("cue", 3, 35, 6)];

  it("keeps everything visible when the script fits, and reports how full the window is", () => {
    expect(layout(segments, 64, 41)).toEqual({ visible: segments, dropped: [], fill: 41 / 64 });
    expect(layout(segments, 41, 41).fill).toBe(1);
  });

  it("drops whole segments from the front and splits the one that straddles the cut", () => {
    // 41 tokens in a window of 25: the first 16 are dropped, 10 of the first message and 6 of the reply.
    const found = layout(segments, 25, 41);
    expect(found.dropped).toEqual([seg("you", 0, 0, 10), seg("model", 1, 10, 6)]);
    expect(found.visible).toEqual([seg("model", 1, 16, 14), seg("you", 2, 30, 5), seg("cue", 3, 35, 6)]);
    expect(found.fill).toBe(1);
    const count = (list: ContextSegment[]) => list.reduce((sum, part) => sum + part.tokens, 0);
    expect(count(found.dropped)).toBe(16);
    expect(count(found.visible)).toBe(25);
  });

  it("does not split a segment that ends exactly at the cut", () => {
    const found = layout(segments, 31, 41);
    expect(found.dropped).toEqual([seg("you", 0, 0, 10)]);
    expect(found.visible[0]).toEqual(seg("model", 1, 10, 20));
  });
});

describe("withWritten", () => {
  it("adds the tokens written to the last segment, the cue the reply follows", () => {
    const segments = [seg("you", 0, 0, 10), seg("cue", 1, 10, 6)];
    expect(withWritten(segments, 3)).toEqual([seg("you", 0, 0, 10), seg("cue", 1, 10, 9)]);
    expect(withWritten(segments, 0)).toEqual(segments);
    expect(withWritten([], 3)).toEqual([]);
  });
});

describe("contextOf", () => {
  it("is null before the prompt event, or from a server that does not send the parts", () => {
    expect(contextOf(reply({ context: null }))).toBeNull();
  });

  it("is what the latest step read: the script and every token written before it, the one it wrote unread", () => {
    const context = { segments: [seg("you", 0, 0, 58), seg("cue", 1, 58, 6)], window: 64, total: 64, dropped: 0 };
    // Step 0 read the 64 of the script; steps 1 and 2 read 65 and 66, so 64 of each.
    const writing = reply({ status: "streaming", context, steps: [step(0, 64), step(1, 64), step(2, 64)] });
    const found = contextOf(writing);
    expect(found).toMatchObject({ total: 66, seen: 64, dropped: 2, readWritten: 2, unread: 1, scriptTotal: 64 });
    expect(found?.layout.dropped).toEqual([seg("you", 0, 0, 2)]);
    expect(found?.layout.visible.at(-1)).toEqual(seg("cue", 1, 58, 8));
    expect(found?.layout.fill).toBe(1);
  });

  it("before any token is written, is what the first step will read", () => {
    const context = { segments: [seg("you", 0, 0, 10), seg("cue", 1, 10, 6)], window: 64, total: 16, dropped: 0 };
    expect(contextOf(reply({ status: "streaming", context, steps: [] }))).toMatchObject({ total: 16, seen: 16, dropped: 0, readWritten: 0, unread: 0 });
  });

  it("reports nothing dropped for a reply that ends exactly at the limit", () => {
    // 14 tokens of script in a window of 16: the third step read 14 + 2 = 16; the token it wrote was never read.
    const context = { segments: [seg("you", 0, 0, 8), seg("cue", 1, 8, 6)], window: 16, total: 14, dropped: 0 };
    const done = reply({ status: "done", context, steps: [step(0, 14), step(1, 15), step(2, 16, "\n")] });
    const found = contextOf(done);
    expect(found).toMatchObject({ total: 16, seen: 16, dropped: 0, unread: 1 });
    expect(found?.layout.dropped).toEqual([]);
  });

  it("takes how many the step saw from the step's own count", () => {
    const context = { segments: [seg("you", 0, 0, 10), seg("cue", 1, 10, 6)], window: 64, total: 16, dropped: 0 };
    // A step that says it read 12 positions: the first 4 were out of its sight.
    const found = contextOf(reply({ context, steps: [step(0, 12)] }));
    expect(found).toMatchObject({ total: 16, seen: 12, dropped: 4 });
    expect(found?.layout.dropped).toEqual([seg("you", 0, 0, 4)]);
  });
});

describe("partNames", () => {
  it("names each part by who and its turn in the conversation on screen", () => {
    const turns = [you("hi"), model(), you("more"), model({ status: "streaming" })];
    const segments = [seg("you", 0, 0, 3), seg("model", 1, 3, 4), seg("you", 2, 7, 5), seg("cue", 3, 12, 6)];
    expect(partNames(turns, 3, segments)).toEqual([
      { who: "You", turn: 1, label: "1 You", name: "your 1st message" },
      { who: "Model", turn: 2, label: "2 Model", name: "reply 1" },
      { who: "You", turn: 3, label: "3 You", name: "your 2nd message" },
      { who: "Model", turn: 4, label: "4 Model", name: 'the cue "Model:" and reply 2' },
    ]);
  });

  it("skips a reply that was left out of the script, as the server was sent it", () => {
    // Turn 2 failed with no tokens, so the messages sent were turns 1, 3 and 4.
    const turns = [you("hi"), model({ status: "failed", steps: [] }), you("again"), model()];
    const segments = [seg("you", 0, 0, 3), seg("you", 1, 3, 5), seg("cue", 2, 8, 6)];
    expect(partNames(turns, 3, segments).map((part) => part.label)).toEqual(["1 You", "3 You", "4 Model"]);
    expect(partNames(turns, 3, segments)[2]?.name).toBe('the cue "Model:" and reply 2');
  });

  it("names system lines, which the chat API puts first", () => {
    expect(partNames([you("hi")], 1, [seg("system", 0, 0, 4)])).toEqual([{ who: "System", turn: null, label: "System", name: "system line 1" }]);
  });
});

describe("contextSentence", () => {
  const turns = [you("hi"), model(), you("more"), model()];
  const names = partNames(turns, 3, [seg("you", 0, 0, 10), seg("model", 1, 10, 20), seg("you", 2, 30, 5), seg("cue", 3, 35, 6)]);
  const segments = [seg("you", 0, 0, 10), seg("model", 1, 10, 20), seg("you", 2, 30, 5), seg("cue", 3, 35, 6)];

  it("says all of it is visible, and how much room is left, when it fits", () => {
    expect(contextSentence(layout(segments, 64, 41), segments, names, 64, 41)).toBe(
      "The model can see 64 tokens. This conversation is 41, so all of it is visible to it, with room for 23 more.",
    );
    expect(contextSentence(layout(segments, 41, 41), segments, names, 41, 41)).toBe("The model can see 41 tokens. This conversation is 41, so it fills the window exactly.");
  });

  it("names what was lost: whole parts, and the part that was cut", () => {
    expect(contextSentence(layout(segments, 31, 41), segments, names, 31, 41)).toBe(
      "The model can see 31 tokens. This conversation is 41, so the first 10, all of your 1st message, are no longer visible to it. It cannot know they were ever said.",
    );
    expect(contextSentence(layout(segments, 25, 41), segments, names, 25, 41)).toBe(
      "The model can see 25 tokens. This conversation is 41, so the first 16, all of your 1st message and the first 6 of the 20 tokens of reply 1, are no longer visible to it. It cannot know they were ever said.",
    );
    expect(contextSentence(layout(segments, 6, 41), segments, names, 6, 41)).toBe(
      "The model can see 6 tokens. This conversation is 41, so the first 35, all of turns 1 to 3, are no longer visible to it. It cannot know they were ever said.",
    );
  });

  it("says when the latest token written has not been read", () => {
    expect(contextSentence(layout(segments, 64, 41), segments, names, 64, 41, { count: 1, streaming: true })).toBe(
      "The model can see 64 tokens. This conversation is 41, so all of it is visible to it, with room for 23 more. That counts what its latest step read; the token that step wrote is not read yet, and the next step reads it.",
    );
    expect(contextSentence(layout(segments, 64, 41), segments, names, 64, 41, { count: 1, streaming: false })).toMatch(/the token that step wrote, the reply's last, was written but never read\.$/);
  });

  it("speaks of a single token in the singular", () => {
    expect(contextSentence(layout(segments, 40, 41), segments, names, 40, 41)).toBe(
      "The model can see 40 tokens. This conversation is 41, so the first token, the first of the 10 tokens of your 1st message, is no longer visible to it. It cannot know it was ever said.",
    );
  });
});
