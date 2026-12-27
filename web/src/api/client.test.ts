import { describe, expect, it, vi } from "vitest";
import { fakeFetch, streamResponse } from "../test/fakes";
import { ApiError, PAGE_HEADER, api, streamPost } from "./client";

const conflict = {
  error: {
    code: "run_in_progress",
    message: "The run abc is still training; only one run trains at a time.",
    hint: "Wait for it to finish, or stop it, then try again.",
  },
};

describe("api.get", () => {
  it("returns the parsed body", async () => {
    fakeFetch({ "/api/system": { body: { device: "cpu" } } });
    await expect(api.get("/api/system")).resolves.toEqual({ device: "cpu" });
  });

  it("throws an ApiError with the server's code on a 409", async () => {
    fakeFetch({ "/api/runs": { status: 409, body: conflict } });
    const error = await api.get("/api/runs").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      status: 409,
      code: "run_in_progress",
      message: conflict.error.message,
      hint: conflict.error.hint,
    });
  });

  it("keeps the error's other fields beside its code, for a screen that words the state itself", async () => {
    fakeFetch({ "/api/x": { status: 502, body: { error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" } } } });
    const error = await api.get("/api/x").catch((caught: unknown) => caught);
    expect(error).toMatchObject({ code: "fleet_unreachable", fields: { reason: "refused" } });
    expect((error as ApiError).fields).not.toHaveProperty("code");
    fakeFetch({ "/api/y": { status: 409, body: conflict } });
    expect(await api.get("/api/y").catch((caught: ApiError) => caught.fields)).toEqual({});
  });

  it("throws an ApiError for a body that is not the lab's error shape", async () => {
    fakeFetch({ "/api/x": { status: 502, text: "Bad gateway" } });
    await expect(api.get("/api/x")).rejects.toMatchObject({ status: 502, code: "server_error" });
  });

  it("throws an ApiError when the server cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    await expect(api.get("/api/x")).rejects.toMatchObject({ code: "server_unreachable" });
  });
});

describe("the lab's own page", () => {
  it("marks every request as coming from it, which the lookups that connect out require", async () => {
    const fetch = fakeFetch({ "/api/hub/datasets": { body: { results: [] } }, "POST /api/datasets": { body: {} } });
    await api.get("/api/hub/datasets");
    await api.post("/api/datasets", { name: "Guides" });
    for (const [, init] of fetch.mock.calls) expect(new Headers(init?.headers).get(PAGE_HEADER)).toBe("1");
    expect(PAGE_HEADER).toBe("X-Modellab-Page");
  });
});

describe("api.post", () => {
  it("sends the body as JSON", async () => {
    const fetch = fakeFetch({ "POST /api/datasets": { body: { id: "d1" } } });
    await expect(api.post("/api/datasets", { name: "Guides" })).resolves.toEqual({ id: "d1" });
    const [, init] = fetch.mock.calls[0] ?? [];
    expect(init?.body).toBe(JSON.stringify({ name: "Guides" }));
    expect(new Headers(init?.headers).get("Content-Type")).toBe("application/json");
  });

  it("throws the server's invalid_request error", async () => {
    fakeFetch({
      "POST /api/datasets": {
        status: 422,
        body: { error: { code: "invalid_request", message: "The request was not valid (name: Field required).", hint: "Correct the fields named and try again." } },
      },
    });
    await expect(api.post("/api/datasets", {})).rejects.toMatchObject({ status: 422, code: "invalid_request" });
  });
});

describe("api.postJsonText", () => {
  it("preserves an exact integer while passing the abort and no-store options through", async () => {
    const raw = '{"seed":4611686018427387903}';
    const signal = new AbortController().signal;
    const fetch = fakeFetch({ "POST /api/x": { text: raw } });
    await expect(api.postJsonText("/api/x", { step: 0 }, { signal, cache: "no-store" })).resolves.toBe(raw);
    expect(fetch.mock.calls[0]?.[1]).toMatchObject({ body: '{"step":0}', signal, cache: "no-store" });
  });

  it("keeps the lab error and recovery hint on refusal", async () => {
    fakeFetch({ "POST /api/x": { status: 409, body: conflict } });
    await expect(api.postJsonText("/api/x", {})).rejects.toMatchObject(conflict.error);
  });
});

describe("api.postJsonExchange", () => {
  it("sends the text exactly as JSON from the page and returns any status with its headers and body", async () => {
    const calls = fakeFetch({ "POST /api/gateway/chat": () => new Response('{"error":{"code":"gateway_limited","message":"No permit.","hint":null}}',
      { status: 429, headers: { "x-gateway-request": "g-20261227-0001", "Retry-After": "10" } }) });
    const answer = await api.postJsonExchange("/api/gateway/chat", '{"model":"m"}', { "x-gateway-cache": "skip" });
    expect(answer.status).toBe(429);
    expect(answer.headers.get("retry-after")).toBe("10");
    expect(answer.text).toContain("gateway_limited");
    const [, init] = calls.mock.calls[0]!;
    const headers = new Headers(init?.headers);
    expect(init?.body).toBe('{"model":"m"}');
    expect([headers.get("content-type"), headers.get(PAGE_HEADER), headers.get("x-gateway-cache")]).toEqual(["application/json", "1", "skip"]);
  });

  it("throws when the server cannot be reached or asks for the access token", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(api.postJsonExchange("/api/gateway/chat", "{}")).rejects.toMatchObject({ code: "server_unreachable" });
    fakeFetch({ "POST /api/gateway/chat": { status: 401, body: { error: { code: "access_required", message: "Token.", hint: null } } } });
    await expect(api.postJsonExchange("/api/gateway/chat", "{}")).rejects.toMatchObject({ status: 401, code: "access_required" });
  });
});

describe("NDJSON transfers", () => {
  it("posts exactly the selected file bytes with an abort signal", async () => {
    const file = new File(["{\"name\":\"café\"}\n"], "corpus.jsonl");
    const signal = new AbortController().signal;
    const fetch = fakeFetch({ "POST /api/import": { body: { bundle_id: "example" } } });
    await expect(api.postJsonLines("/api/import", file, { signal })).resolves.toEqual({ bundle_id: "example" });
    const [, init] = fetch.mock.calls[0] ?? [];
    expect(init).toMatchObject({ body: file, signal, cache: "no-store" });
    expect(new Headers(init?.headers).get("Content-Type")).toBe("application/x-ndjson");
  });

  it("returns the download attachment with its original bytes and filename", async () => {
    const body = '{"place":"café"}\n';
    fakeFetch({
      "POST /api/download": { text: body, headers: { "Content-Disposition": 'attachment; filename="example.jsonl"' } },
    });
    const attachment = await api.postJsonLinesAttachment("/api/download", { confirm_private: true });
    expect(attachment.disposition).toBe('attachment; filename="example.jsonl"');
    expect(await attachment.blob.text()).toBe(body);
  });

  it("keeps the server's recovery hint for a refused transfer", async () => {
    fakeFetch({ "POST /api/download": { status: 409, body: conflict } });
    await expect(api.postJsonLinesAttachment("/api/download", {})).rejects.toMatchObject(conflict.error);
  });
});

describe("api.delete", () => {
  it("sends a DELETE and returns the answer", async () => {
    const fetch = fakeFetch({ "DELETE /api/downloads/d1": { body: { id: "d1", deleted: true } } });
    await expect(api.delete("/api/downloads/d1")).resolves.toEqual({ id: "d1", deleted: true });
    const [, init] = fetch.mock.calls[0] ?? [];
    expect(init?.method).toBe("DELETE");
    expect(init?.body).toBeUndefined();
  });

  it("throws the server's refusal, hint and all", async () => {
    fakeFetch({ "DELETE /api/downloads/d1": { status: 409, body: { error: { code: "download_active", message: "The download d1 is still running.", hint: "Cancel it first." } } } });
    await expect(api.delete("/api/downloads/d1")).rejects.toMatchObject({ status: 409, code: "download_active", hint: "Cancel it first." });
  });
});

describe("streamPost", () => {
  const step = (index: number) => ({ index, token: { id: index, text: "a" }, candidates: [], ms: 1, cache_used: true, computed_positions: 1, reused_positions: index });

  it("calls onEvent for each event, even when events are split across chunks", async () => {
    const one = `data: ${JSON.stringify(step(0))}\n\n`;
    const two = `data: ${JSON.stringify(step(1))}\n\n`;
    const done = `data: ${JSON.stringify({ done: true, text: "aa", total_ms: 2 })}\n\n`;
    fakeFetch({ "POST /api/generate": () => streamResponse([one.slice(0, 10), one.slice(10) + two.slice(0, 5), two.slice(5), done]) });
    const events: unknown[] = [];
    await streamPost("/api/generate", { run_id: "r", text: "a" }, (event) => events.push(event));
    expect(events).toEqual([step(0), step(1), { done: true, text: "aa", total_ms: 2 }]);
  });

  it("ignores comment lines and handles CRLF line ends", async () => {
    fakeFetch({ "POST /api/chat": () => streamResponse([": heartbeat\r\n\r\n", 'data: {"prompt": "You: hi\\nModel:"}\r\n\r\n']) });
    const events: unknown[] = [];
    await streamPost("/api/chat", {}, (event) => events.push(event));
    expect(events).toEqual([{ prompt: "You: hi\nModel:" }]);
  });

  it("rejects with an ApiError when the request is refused", async () => {
    fakeFetch({ "POST /api/generate": { status: 400, body: { error: { code: "empty_prompt", message: "The prompt is empty.", hint: "Type some text." } } } });
    const onEvent = vi.fn();
    await expect(streamPost("/api/generate", { text: "" }, onEvent)).rejects.toMatchObject({ status: 400, code: "empty_prompt", hint: "Type some text." });
    expect(onEvent).not.toHaveBeenCalled();
  });

  it("rejects with an ApiError for an error event inside the stream, after the events before it", async () => {
    const error = { error: { code: "generation_failed", message: "Generation stopped with an error: boom", hint: "Try again." } };
    fakeFetch({ "POST /api/generate": () => streamResponse([`data: ${JSON.stringify(step(0))}\n\n`, `data: ${JSON.stringify(error)}\n\n`]) });
    const events: unknown[] = [];
    await expect(streamPost("/api/generate", {}, (event) => events.push(event))).rejects.toMatchObject({ code: "generation_failed", hint: "Try again." });
    expect(events).toEqual([step(0)]);
  });

  it("stops reading and rejects with the abort when its signal is aborted", async () => {
    const encoder = new TextEncoder();
    let cancelled = false;
    // A stream that sends one event and then stays open, as a long generation would.
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(step(0))}\n\n`));
      },
      cancel() {
        cancelled = true;
      },
    });
    fakeFetch({ "POST /api/generate": () => new Response(body, { status: 200 }) });
    const controller = new AbortController();
    const events: unknown[] = [];
    const finished = streamPost(
      "/api/generate",
      {},
      (event) => {
        events.push(event);
        controller.abort();
      },
      { signal: controller.signal },
    );
    await expect(finished).rejects.toMatchObject({ name: "AbortError" });
    expect(events).toEqual([step(0)]);
    expect(cancelled).toBe(true);
  });

  it("joins a character whose bytes are split between two chunks", async () => {
    const bytes = new TextEncoder().encode(`data: ${JSON.stringify({ prompt: "café →" })}\n\n`);
    // Cut inside the three bytes of "→".
    const cut = bytes.length - 6;
    fakeFetch({ "POST /api/chat": () => streamResponse([bytes.slice(0, cut), bytes.slice(cut)]) });
    const events: unknown[] = [];
    await streamPost("/api/chat", {}, (event) => events.push(event));
    expect(events).toEqual([{ prompt: "café →" }]);
  });

  it("delivers a last event that has no blank line after it", async () => {
    fakeFetch({ "POST /api/generate": () => streamResponse([`data: ${JSON.stringify(step(0))}\n\ndata: {"done": true, "text": "a", "total_ms": 1}`]) });
    const events: unknown[] = [];
    await streamPost("/api/generate", {}, (event) => events.push(event));
    expect(events).toEqual([step(0), { done: true, text: "a", total_ms: 1 }]);
  });

  it("rejects with a server_error ApiError for an event that is not JSON", async () => {
    fakeFetch({ "POST /api/generate": () => streamResponse(["data: {not json\n\n"]) });
    const error = await streamPost("/api/generate", {}, () => undefined).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "server_error" });
    expect((error as ApiError).hint).toBeTruthy();
  });

  it("rejects with a server_unreachable ApiError when the connection drops part-way", async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(step(0))}\n\n`));
      },
      pull(controller) {
        controller.error(new TypeError("network error"));
      },
    });
    fakeFetch({ "POST /api/generate": () => new Response(body, { status: 200 }) });
    const events: unknown[] = [];
    const error = await streamPost("/api/generate", {}, (event) => events.push(event)).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ code: "server_unreachable" });
    expect((error as ApiError).hint).toBeTruthy();
    expect(events).toEqual([step(0)]);
  });

  it("rejects with the abort's own reason", async () => {
    const reason = new Error("The person pressed Stop.");
    const controller = new AbortController();
    controller.abort(reason);
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(reason));
    await expect(streamPost("/api/generate", {}, () => undefined, { signal: controller.signal })).rejects.toBe(reason);
  });

  it("rejects with the abort's own reason when aborted mid-stream", async () => {
    const reason = new Error("Stopped.");
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(step(0))}\n\n`));
      },
    });
    fakeFetch({ "POST /api/generate": () => new Response(body, { status: 200 }) });
    const controller = new AbortController();
    const finished = streamPost("/api/generate", {}, () => controller.abort(reason), { signal: controller.signal });
    await expect(finished).rejects.toBe(reason);
  });
});
