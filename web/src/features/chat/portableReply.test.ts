import { afterEach, expect, it } from "vitest";
import { clearChatHandoff, getChatHandoff, openChatHandoff } from "./chatHandoff";
import type { Turn } from "./conversation";
import { encodePortableReply, MAX_PORTABLE_REPLY_BYTES, readPortableReply } from "./portableReply";
import type { Limits } from "../../api/limits";
import recorded from "../../test/limits.json";

const limits = recorded as unknown as Limits;
const replyLimit = limits.generation.gpt.max_new_tokens;

const runId = "f".repeat(12);
const turns: Turn[] = [{ role: "you", text: "  <strong>One?</strong>\r\n  " }, { role: "model", reply: {
  status: "stopped", prompt: "You:   <strong>One?</strong>   \nModel:", promptIds: [3, 4],
  context: { segments: [], window: 2, total: 2, dropped: 0 },
  steps: [{ index: 0, token: { id: 195, text: "�" }, candidates: [{ id: 195, text: "�", logit: 1, prob: 0.5 }],
    ms: 1.25, cache_used: true, computed_positions: 2, reused_positions: 0 }],
  text: "é  ", canonicalPrefix: true, ids: null, seed: 1, maxNewTokens: 20, error: null,
  generation: { run_id: runId, step: 0, revision: "a".repeat(64), format: "snapshot", seed: 1, max_new_tokens: 20,
    temperature: 0.8, top_k: null, use_cache: true, forced: {} },
} }];

function encoded() {
  const open = openChatHandoff({ runId, step: 0, turns, selected: { turn: 1, step: 0 },
    consent: { scope: "private-owned-file", confirmed: true } });
  expect(open).toHaveProperty("key");
  return encodePortableReply(getChatHandoff()!);
}

afterEach(clearChatHandoff);

it("round trips the exact script and stopped reply and leaves consent and authentication outside the file", () => {
  const serial = encoded();
  clearChatHandoff();
  const record = readPortableReply(serial, replyLimit);
  expect(record).toEqual({ runId, step: 0, selected: { turn: 1, step: 0 }, turns });
  expect(serial).not.toContain("private-owned-file");
  expect(serial).not.toContain("confirmed");
  expect(getChatHandoff()).toBeNull();
});

it("rejects a wrong version, forged consent and malformed nested evidence", () => {
  const source = () => JSON.parse(encoded());
  expect(() => readPortableReply(JSON.stringify({ ...source(), version: 2 }), replyLimit)).toThrow();
  expect(() => readPortableReply(JSON.stringify({ ...source(), runId: "../../arbitrary" }), replyLimit)).toThrow();
  expect(() => readPortableReply(JSON.stringify({ ...source(), consent: { confirmed: true } }), replyLimit)).toThrow();
  const malformed = source();
  malformed.turns[1].reply.steps[0].candidates[0].logit = "fake";
  expect(() => readPortableReply(JSON.stringify(malformed), replyLimit)).toThrow();
  const selection = source();
  selection.selected = { turn: 1, step: 400 };
  expect(() => readPortableReply(JSON.stringify(selection), replyLimit)).toThrow();
});

it("counts UTF-8 bytes before parsing a local record", () => {
  expect(() => readPortableReply("é".repeat(MAX_PORTABLE_REPLY_BYTES / 2 + 1), replyLimit)).toThrow(/2 MiB/);
});

it("round trips cumulative UTF-8 and omitted masses without inferring either from a token fragment", () => {
  const raw = JSON.parse(encoded());
  const event = raw.turns[1].reply.steps[0];
  event.reply_prefix = "é  ";
  event.sampling_evidence = { point: 0.25, lower: 0, upper: 0.5, sampled_id: 195, forced: false, logit: 1,
    base_prob: 0.1, prob: 0.5, base_omitted_mass: 0.9, omitted_mass: 0.5 };
  const parsed = readPortableReply(JSON.stringify(raw), replyLimit);
  const opened = openChatHandoff({ ...parsed, imported: true, consent: { scope: "", confirmed: false } });
  expect(opened).toHaveProperty("key");
  const result = readPortableReply(encodePortableReply(getChatHandoff()!), replyLimit);
  expect(result.turns[1]).toMatchObject({ reply: { steps: [{ token: { id: 195, text: "�" }, reply_prefix: "é  ",
    sampling_evidence: { base_omitted_mass: 0.9, omitted_mass: 0.5 } }] } });
  event.sampling_evidence.omitted_mass = 1.01;
  expect(() => readPortableReply(JSON.stringify(raw), replyLimit)).toThrow();
});

it("takes the reply length limit from the server's GPT limits, not its own number", () => {
  const gpt = limits.generation.gpt.max_new_tokens;
  const at = (n: number) => {
    const [you, model] = turns as [Turn, Extract<Turn, { role: "model" }>];
    const reply = { ...model.reply, maxNewTokens: n, generation: { ...model.reply.generation!, max_new_tokens: n } };
    return JSON.stringify({ format: "model-lab-chat-reply", version: 1, runId, step: 0, selected: { turn: 1, step: 0 },
      turns: [you, { role: "model", reply }] });
  };
  expect(readPortableReply(at(Number(gpt.maximum)), gpt).turns).toHaveLength(2);
  expect(() => readPortableReply(at(Number(gpt.maximum) + 1), gpt)).toThrow(/schema/);
  const narrower = { ...gpt, maximum: 10 };
  expect(() => readPortableReply(at(20), narrower)).toThrow(/schema/);
  expect(readPortableReply(at(20), { ...gpt, maximum: 20 }).turns).toHaveLength(2);
});

it("keeps the limit a reply was asked for when the lab lowered it, and only a higher one", () => {
  const gpt = limits.generation.gpt.max_new_tokens;
  const lowered = (from: number) => {
    const [you, model] = turns as [Turn, Extract<Turn, { role: "model" }>];
    return JSON.stringify({ format: "model-lab-chat-reply", version: 1, runId, step: 0, selected: { turn: 1, step: 0 },
      turns: [you, { role: "model", reply: { ...model.reply, loweredFrom: from } }] });
  };
  const [, read] = readPortableReply(lowered(100), gpt).turns;
  expect(read).toMatchObject({ reply: { maxNewTokens: 20, loweredFrom: 100 } });
  expect(() => readPortableReply(lowered(20), gpt)).toThrow(/schema/);
  expect(() => readPortableReply(lowered(Number(gpt.maximum) + 1), gpt)).toThrow(/schema/);
});
