import { afterEach, describe, expect, it, vi } from "vitest";
import type { ReplyGeneration } from "../../api/types";
import { type Reply, type Turn } from "./conversation";
import {
  CHAT_HANDOFF_MS, clearChatHandoff, getChatHandoff, openChatHandoff, promptFromChat,
  readChatHandoffKey, recordedWindow, revokeUnrelatedChatHandoff, selectChatHandoffStep,
} from "./chatHandoff";
import { requireAccess } from "../../api/accessSession";
import type { ModelManifest } from "../microscope/modelState";

const run = "abcdabcdabcd";
const revision = "a".repeat(64);
const tokeniser = "b".repeat(64);
const record: ReplyGeneration = {
  run_id: run, step: 0, revision, seed: 8, temperature: 0.6, top_k: 4, use_cache: true, max_new_tokens: 12, forced: {},
};

function reply(): Reply {
  return {
    status: "streaming", generation: record, prompt: "You: �\nModel:",
    promptIds: [1, 8, 14, 28, 9],
    context: { window: 4, total: 5, dropped: 1, segments: [] },
    steps: [{ id: 17, text: "�" }, { id: 34, text: "�" }, { id: 3, text: "\n" }].map((token, index) => ({
      index, token, candidates: [{ ...token, logit: 0.8, prob: 0.5 }], ms: 1,
      cache_used: false, computed_positions: 4, reused_positions: 0,
      sampling_evidence: { point: 0.5, lower: 0.4, upper: 0.9, sampled_id: token.id, forced: false,
        logit: 0.8123456789, base_prob: 0.3, prob: 0.5 },
    })),
    text: null, ids: null, seed: 8, maxNewTokens: 12, error: null,
  };
}

function open(turns: Turn[] = [{ role: "you", text: "�" }, { role: "model", reply: reply() }], turn = 1) {
  return openChatHandoff({ runId: run, step: 0, turns, selected: { turn, step: 2 },
    consent: { scope: JSON.stringify([run, "dataset", "Diary"]), confirmed: true } });
}

afterEach(() => {
  clearChatHandoff();
  requireAccess(false);
  vi.useRealTimers();
});

describe("recorded reply window", () => {
  it("keeps literal partial-BPE and rolling ids before each choice, including the new line", () => {
    const source = reply();
    expect(recordedWindow(source, 0)).toEqual({ first: 1, total: 5, ids: [8, 14, 28, 9] });
    expect(recordedWindow(source, 1)).toEqual({ first: 2, total: 6, ids: [14, 28, 9, 17] });
    expect(recordedWindow(source, 2)).toEqual({ first: 3, total: 7, ids: [28, 9, 17, 34] });
  });

  it("requires the streamed context and sequential generated ids", () => {
    const source = reply();
    expect(recordedWindow({ ...source, context: null }, 2)).toBeNull();
    expect(recordedWindow({ ...source, context: { ...source.context!, dropped: 0 } }, 0)).toBeNull();
    source.steps[1]!.index = 2;
    expect(recordedWindow(source, 2)).toBeNull();
  });
});

describe("tab receipt", () => {
  it("moves only the selected decision, keeping the same exact text, consent, access and original expiry", () => {
    vi.useFakeTimers();
    open();
    const receipt = getChatHandoff()!;
    vi.advanceTimersByTime(CHAT_HANDOFF_MS - 10);
    expect(selectChatHandoffStep(receipt, 1)).toBe(true);
    const selected = getChatHandoff()!;
    expect(selected).toMatchObject({ key: receipt.key, expires: receipt.expires, access: receipt.access,
      consent: receipt.consent, selected: { turn: 1, step: 1 }, point: { event: { token: { id: 34 } },
        window: { ids: [14, 28, 9, 17] }, replyText: "��" } });
    expect(selected.turns).toBe(receipt.turns);
    expect(selectChatHandoffStep(receipt, 0)).toBe(false);
    expect(selectChatHandoffStep(selected, 5)).toBe(false);
    vi.advanceTimersByTime(10);
    expect(getChatHandoff()).toBeNull();
  });

  it("rejects a stale cursor after access is required and then restored", () => {
    open();
    const receipt = getChatHandoff()!;
    requireAccess(true);
    expect(selectChatHandoffStep(receipt, 0)).toBe(false);
    requireAccess(false);
    expect(selectChatHandoffStep(receipt, 1)).toBe(false);
    expect(getChatHandoff()).toBeNull();
  });

  it("keeps one immutable snapshot, stops a captured stream, and revokes by expiry or route", () => {
    vi.useFakeTimers();
    const source = reply();
    const first = open([{ role: "you", text: "�" }, { role: "model", reply: source }]);
    expect(first).toMatchObject({ key: expect.stringMatching(/^[a-f0-9]{32}$/) });
    if (!("key" in first)) throw Error("No receipt created");
    source.steps[2]!.token.text = "later callback";
    source.promptIds![4] = 99;
    const receipt = getChatHandoff();
    expect(receipt?.point.event.token).toEqual({ id: 3, text: "\n" });
    expect(receipt?.point.window?.ids).toEqual([28, 9, 17, 34]);
    expect(receipt?.turns[1]).toMatchObject({ role: "model", reply: { status: "stopped" } });
    expect(Object.isFrozen(receipt?.point.event.token)).toBe(true);
    expect(readChatHandoffKey(new URLSearchParams({ reply: first.key }))).toBe(first.key);
    revokeUnrelatedChatHandoff("/microscope", first.key);
    revokeUnrelatedChatHandoff("/chat", first.key);
    expect(getChatHandoff()).toBe(receipt);
    vi.advanceTimersByTime(CHAT_HANDOFF_MS);
    expect(getChatHandoff()).toBeNull();
    open();
    window.dispatchEvent(new Event("pagehide"));
    expect(getChatHandoff()).toBeNull();
    open();
    revokeUnrelatedChatHandoff("/train", null);
    expect(getChatHandoff()).toBeNull();
  });

  it("refuses an oversized transcript without rewriting the conversation or its existing receipt", () => {
    expect(open()).toHaveProperty("key");
    const retained = getChatHandoff();
    const source: Turn[] = [
      { role: "you", text: "a".repeat(131_073) }, { role: "model", reply: reply() },
      { role: "you", text: "kept" }, { role: "model", reply: reply() },
    ];
    expect(open(source, 3)).toHaveProperty("error");
    expect(getChatHandoff()).toBe(retained);
    expect(source[3]).toMatchObject({ role: "model", reply: { status: "streaming" } });
  });

  it("clears an overdue receipt when the tab wakes before the expiry timer runs", () => {
    vi.useFakeTimers();
    open();
    vi.setSystemTime(Date.now() + CHAT_HANDOFF_MS + 1);
    document.dispatchEvent(new Event("visibilitychange"));
    vi.setSystemTime(Date.now() - 2);
    expect(getChatHandoff()).toBeNull();
  });

  it("preserves a legacy recorded event without inventing an exact source", () => {
    const source = { ...reply(), generation: undefined };
    expect(open([{ role: "you", text: "�" }, { role: "model", reply: source }])).toHaveProperty("key");
    expect(getChatHandoff()?.point.revision).toBeNull();
    expect(getChatHandoff()?.point.event.token.id).toBe(3);
    expect(getChatHandoff()?.point).toMatchObject({ canonicalPrefix: false, replyText: "��", replyStatus: "stopped" });
  });

  it("uses the digest only from the manifest checked against the exact stream revision", () => {
    open();
    const point = getChatHandoff()!.point;
    const manifest = { run_id: run, step: 0, revision, tokeniser: { sha256: tokeniser } } as ModelManifest;
    expect(promptFromChat(point, manifest)).toEqual({
      kind: "ids", ids: [28, 9, 17, 34], tokeniser_sha256: tokeniser, supplied_window: { first: 3, total: 7 },
    });
    expect(promptFromChat(point, { ...manifest, revision: "c".repeat(64) })).toBeNull();
    expect(promptFromChat(point, { ...manifest, step: 1 })).toBeNull();
    expect(promptFromChat({ ...point, window: { first: 0, total: 129, ids: Array(129).fill(1) } }, manifest)).toBeNull();
  });
});
