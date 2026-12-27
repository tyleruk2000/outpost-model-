import { afterEach, describe, expect, it, vi } from "vitest";
import type { ChatMeasurement, ChatRequest } from "../../api/types";
import { fakeFetch, streamResponse } from "../../test/fakes";
import { loopbackRequest, NEW_TOKENS, ollamaTokensPerSecond, timeChatReplyThroughLab, timeOllamaReply, type OllamaReferenceReply } from "./edgeApi";

afterEach(() => vi.unstubAllGlobals());

const data = (event: unknown) => `data: ${JSON.stringify(event)}\n\n`;
const step = (index: number, text: string) => ({ index, token: { id: index + 1, text }, candidates: [], ms: 1 });
const measurement = (first: number | null) => ({ version: 1, scope: "lab_server_process", device: "cpu", complete: true,
  time_to_first_token_ms: first }) as unknown as ChatMeasurement;

/** A clock that gives these readings in turn. */
function readings(...values: number[]) {
  const queue = [...values];
  return () => {
    const next = queue.shift();
    if (next === undefined) throw new Error("the clock was read more often than the test expects");
    return next;
  };
}

describe("one Chat reply timed in the browser beside the server", () => {
  it("sends a greedy, measured reply of at most 64 tokens and nothing about Ollama", async () => {
    expect(loopbackRequest({ runId: "0123456789ab", step: 30, text: "Being ready" })).toEqual({
      run_id: "0123456789ab", step: 30, messages: [{ role: "you", text: "Being ready" }], temperature: 0, seed: 0,
      max_new_tokens: NEW_TOKENS, measure_inference: true,
    });
    expect(NEW_TOKENS).toBe(64);
    expect(loopbackRequest({ runId: "0123456789ab", step: null, text: "x", confirmPrivate: true }).confirm_private).toBe(true);
  });

  it("times from just before sending to the first step, and works out the time outside the server's clock", async () => {
    let sent: ChatRequest | null = null;
    const fetch = fakeFetch({
      "POST /api/chat": init => {
        sent = JSON.parse(String(init?.body)) as ChatRequest;
        return streamResponse([data({ prompt: "You: Being ready\nModel:", measurement: measurement(null) }),
          data(step(0, " a")), data(step(1, " b")),
          data({ done: true, text: "a b", stop_reason: "token_limit", total_ms: 5, measurement: measurement(12.5) })]);
      },
    });
    const timing = await timeChatReplyThroughLab({ runId: "0123456789ab", step: 30, text: "Being ready" },
      { clock: readings(100, 130, 160) });
    expect(sent).toEqual(loopbackRequest({ runId: "0123456789ab", step: 30, text: "Being ready" }));
    expect(fetch.mock.calls.map(([url]) => String(url))).toEqual(["/api/chat"]);
    expect(timing).toEqual({ browser_first_token_ms: 30, browser_total_ms: 60, server: measurement(12.5),
      outside_server_ms: 17.5, text: "a b", stop_reason: "token_limit" });
  });

  it("works out nothing it lacks a measurement for", async () => {
    fakeFetch({ "POST /api/chat": () => streamResponse([data({ prompt: "p" }), data({ done: true, text: "", total_ms: 1 })]) });
    const timing = await timeChatReplyThroughLab({ runId: "0123456789ab", step: null, text: "x" }, { clock: readings(0, 4) });
    expect(timing).toMatchObject({ browser_first_token_ms: null, browser_total_ms: 4, server: null, outside_server_ms: null,
      stop_reason: null });
  });

  it("says so when the stream ends before the server finished the reply", async () => {
    fakeFetch({ "POST /api/chat": () => streamResponse([data({ prompt: "p" }), data(step(0, "a"))]) });
    await expect(timeChatReplyThroughLab({ runId: "0123456789ab", step: null, text: "x" }, { clock: readings(0, 1, 2) }))
      .rejects.toMatchObject({ code: "generation_failed" });
  });

  it("passes the server's refusal on as it is", async () => {
    fakeFetch({ "POST /api/chat": { status: 403, body: { error: { code: "private_confirmation_required", message: "Private", hint: null } } } });
    await expect(timeChatReplyThroughLab({ runId: "0123456789ab", step: null, text: "x" }, { clock: readings(0, 1) }))
      .rejects.toMatchObject({ code: "private_confirmation_required" });
  });
});

describe("one reply timed in the local Ollama", () => {
  it("asks the lab's server, never Ollama, with the model and the prompt only", async () => {
    const reply = { model: "qwen3:0.6b" } as OllamaReferenceReply;
    let body: unknown = null;
    const fetch = fakeFetch({ "POST /api/edge/ollama-reference": init => ((body = JSON.parse(String(init?.body))), { body: reply }) });
    await expect(timeOllamaReply("qwen3:0.6b", "Being ready")).resolves.toEqual(reply);
    expect(body).toEqual({ model: "qwen3:0.6b", prompt: "Being ready" });
    expect(fetch.mock.calls.map(([url]) => String(url))).toEqual(["/api/edge/ollama-reference"]);
  });

  it("works out tokens per second from Ollama's own count and duration only", () => {
    const metrics = { prompt_eval_count: 3, eval_count: 64, total_duration: 1, load_duration: 1, prompt_eval_duration: 1,
      eval_duration: 400_000_000 };
    expect(ollamaTokensPerSecond(metrics)).toBe(160);
    expect(ollamaTokensPerSecond({ ...metrics, eval_duration: null })).toBeNull();
    expect(ollamaTokensPerSecond({ ...metrics, eval_duration: 0 })).toBeNull();
    expect(ollamaTokensPerSecond({ ...metrics, eval_count: null })).toBeNull();
  });
});
