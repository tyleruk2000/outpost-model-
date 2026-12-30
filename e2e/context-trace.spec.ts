import { execFileSync } from "node:child_process";
import { lstat, realpath, rm, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type APIResponse, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { ChatRequest, ChatStepEvent, DoneEvent, PromptEvent } from "../web/src/api/types";
import type { Comparison, SearchReceipt, Snapshot } from "../web/src/features/knowledge/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";

const step = 240;
const question = "How many servers does Falcon use?";
const followup = "How many servers does it use?";
const section = "follow-one-question-through-saved-inputs";
const server = resolve("../server");
const python = resolve(server, ".venv/bin/python");

function practice(material: "notes" | "training" | "earlier-message") {
  return execFileSync(python, ["-B", resolve("../examples/context/falcon_practice.py"), material], { encoding: "utf8" });
}

async function checked<T>(reply: APIResponse): Promise<T> {
  expect(reply.ok(), await reply.text()).toBeTruthy();
  return reply.json() as Promise<T>;
}

async function start<T>(request: APIRequestContext, path: string, data: unknown) {
  return checked<T>(await request.post(path, { data }));
}

async function work<T>(request: APIRequestContext, id: string, collection: string) {
  const status = async () => checked<{ state: string; result_id: string }>(await request.get(`/api/knowledge/work/${id}`));
  await expect.poll(async () => (await status()).state).toBe("complete");
  return checked<T>(await request.get(`/api/knowledge/${collection}/${(await status()).result_id}`));
}

async function dataset(request: APIRequestContext, name: string, text: string) {
  const { id } = await start<{ id: string }>(request, "/api/datasets", {
    name, private: false, sources: [{ type: "text", title: name, text }],
  });
  await expect.poll(async () => (await checked<{ status: string }>(await request.get(`/api/datasets/${id}`))).status).toBe("ready");
  return id;
}

async function enter(page: Page, name: string) {
  const button = page.getByRole("button", { name, exact: true });
  await expect(button).toBeEnabled();
  await button.press("Enter");
}

function responseAt(page: Page, path: string) {
  return page.waitForResponse(reply => new URL(reply.url()).pathname === path && reply.request().method() === "POST");
}

function readChat(raw: string) {
  const events = raw.split("\n").filter(line => line.startsWith("data: ")).map(line => JSON.parse(line.slice(6)));
  const input = events[0] as PromptEvent;
  const end = events.at(-1) as DoneEvent;
  expect(end.done).toBe(true);
  const steps: ChatStepEvent[] = events.filter(event => "token" in event);
  return { input, end, steps };
}

async function typeChat(page: Page, question: string) {
  const path = "/api/chat";
  let raw = "";
  // Keep the one real streaming response while passing it back unchanged.
  await page.route(`**${path}`, async route => {
    const reply = await route.fetch();
    raw = await reply.text();
    await route.fulfill({ response: reply, body: raw });
  }, { times: 1 });
  const reply = responseAt(page, path);
  await page.getByRole("textbox", { name: "Your message" }).fill(question);
  await enter(page, "Send");
  const response = await reply;
  expect(response.ok(), raw).toBeTruthy();
  return { body: response.request().postDataJSON() as ChatRequest, raw, ...readChat(raw) };
}

async function checkLayouts(page: Page, info: TestInfo, evidence: string, target: Locator, capture?: (path: string) => Promise<void>) {
  await expect(page).toHaveTitle(/Model lab/);
  await expect(page.locator("vite-error-overlay")).toHaveCount(0);
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 950 });
    const toggle = page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true });
    await toggle.press("Space");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
    await noPageOverflow(page, width, `${evidence} at ${width} in ${theme}`);
    const path = info.outputPath(`${evidence}-${width}-${theme.toLowerCase()}.png`);
    await target.scrollIntoViewIfNeeded();
    if (capture) await capture(path);
    else await page.screenshot({ path, animations: "disabled" });
  }
}

async function captureContext(page: Page, conversation: Locator, path: string) {
  const clip = await conversation.evaluate(element => {
    element.scrollIntoView({ block: "start" });
    const header = document.querySelector<HTMLElement>(".shell__header")!;
    const top = getComputedStyle(header).position === "sticky" ? header.offsetHeight : 0;
    window.scrollBy(0, -top - 8);
    const frame = element.getBoundingClientRect();
    const details = element.querySelector(".chat-context")!.getBoundingClientRect();
    return { x: frame.left, y: frame.top, width: frame.width, height: details.bottom - frame.top + 12 };
  });
  await page.screenshot({ path, clip, animations: "disabled" });
}

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("follows real earlier Chat text and a generated marker to its saved passage", async ({ page, request, context, baseURL }, info) => {
  test.setTimeout(120_000);
  page.setDefaultTimeout(15_000);
  assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const origin = new URL(baseURL!).origin;
  const external: string[] = [];
  const errors: string[] = [];
  // What the context panel may read: the chat itself, and the run's vocabulary once its tokens are opened.
  const chatReads: string[] = [];
  // The reply's walkthrough names the last input token from the run's saved tokeniser, read once.
  const namingReads: string[] = [];
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.startsWith("/api/tokenisers/") && path.endsWith("/vocab")) namingReads.push(path);
    else if (path === "/api/chat" || path.endsWith("/vocab")) chatReads.push(path);
  });
  await context.route(url => url.origin !== origin, route => { external.push(route.request().url()); return route.abort(); });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });

  const docs = await dataset(request, "Authored Falcon register", practice("notes"));
  const recipe = { dataset_id: docs, recipe: { size: 80, overlap: 8 } };
  const reviewed = await start<Snapshot>(request, "/api/knowledge/preview", recipe);
  const prep = await start<{ id: string }>(request, "/api/knowledge/prepare", { ...recipe, expected_digest: reviewed.digest });
  const snapshot = await work<Snapshot>(request, prep.id, "snapshots");
  const searched = await start<{ id: string }>(request, "/api/knowledge/search", {
    snapshot_id: snapshot.id, question, retrieval: { kind: "bm25" }, top_k: 1,
  });
  const search = await work<SearchReceipt>(request, searched.id, "searches");
  expect(search.selected_chunk_ids).toHaveLength(1);
  const selected = snapshot.chunks.find(chunk => chunk.id === search.selected_chunk_ids[0]);
  expect(selected?.text).toContain("Falcon uses three servers.");
  // Deliberately memorisable practice. The exact note and answer appear here.
  // This proves a real marker link can be inspected, not that RAG taught a fact.
  const training = practice("training");
  const prompt = `Use references if present. Say when unknown. Cite [n].\n[1] ${selected!.text}\nQ: ${question}\nA:`;
  expect(training.startsWith(prompt)).toBe(true);
  const trainingId = await dataset(request, "Authored citation practice", training);
  const tokeniser = await start<{ id: string }>(request, "/api/tokenisers", { dataset_id: trainingId, type: "bpe", vocab_size: 330 });
  await expect.poll(async () => (await checked<{ status: string }>(await request.get(`/api/tokenisers/${tokeniser.id}`))).status).toBe("ready");
  const run = await start<{ id: string }>(request, "/api/runs", { kind: "gpt", config: {
    dataset_id: trainingId, tokeniser_id: tokeniser.id, device: "cpu",
    n_layer: 1, n_head: 2, n_embd: 24, block_size: 128, batch_size: 4, dropout: 0,
    steps: step, checkpoint_interval: step, eval_interval: step, eval_iters: 1, snapshot_interval: 0, save_initial: true,
    learning_rate: 0.006, weight_decay: 0.1, grad_clip: 1, warmup_steps: 0, seed: 91, sample_prompt: "Falcon", sampling: "random",
  } });
  await expect.poll(async () => (await checked<{ status: string }>(await request.get(`/api/runs/${run.id}`))).status).toBe("finished");

  await page.goto(`/chat?run=${run.id}&step=${step}`);
  const conversation = page.getByRole("region", { name: "Conversation" });
  const contextEntry = conversation.getByText("Explore context", { exact: true });
  const inspect = conversation.getByRole("checkbox", { name: "Inspect reply tokens" });
  await inspect.focus();
  // The switch's own help comes straight after it, then the context entry.
  await page.keyboard.press("Tab");
  await expect(conversation.getByRole("button", { name: "Help with Inspect reply tokens", exact: true })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(contextEntry).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(conversation.getByText(/Send a message to see which tokens fit/)).toBeVisible();
  await expect(conversation.getByRole("link", { name: "Follow one question through saved inputs" })).toHaveAttribute("href", `/guides/concepts-context#${section}`);
  expect(chatReads).toEqual([]);
  await contextEntry.press("Enter");
  await page.getByText("Reply settings (optional)", { exact: true }).press("Enter");
  await page.getByRole("spinbutton", { name: "Temperature", exact: true }).fill("1");
  await page.getByRole("spinbutton", { name: "Seed", exact: true }).fill("74");
  await page.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("4");
  const prior = practice("earlier-message");
  const first = await typeChat(page, prior);
  expect(first.input).toMatchObject({ total: 559, window: 128, dropped: 431 });
  expect(first.end).toMatchObject({ text: "ordinator", stop_reason: "token_limit" });
  expect(first.end.ids).toHaveLength(4);
  const later = await typeChat(page, followup);
  expect(later.body.messages).toEqual([
    { role: "you", text: prior }, { role: "model", text: first.end.text, ids: first.end.ids }, { role: "you", text: followup },
  ]);
  expect(later.input.prompt).toContain("Use the Falcon note");
  expect(later.input).toMatchObject({ total: 587, window: 128, dropped: 459 });
  expect(later.end).toMatchObject({ text: "[1].", stop_reason: "newline" });
  expect(later.input.segments?.[0]?.tokens).toBeGreaterThan(later.input.dropped!);
  expect(later.input.segments?.[1]?.start).toBeGreaterThan(later.input.dropped!);

  const isolatedBody = { ...later.body, messages: later.body.messages.slice(-1) };
  const isolatedReply = await request.post("/api/chat", { data: isolatedBody });
  const isolatedRaw = await isolatedReply.text();
  expect(isolatedReply.ok(), isolatedRaw).toBeTruthy();
  const isolated = readChat(isolatedRaw);
  expect(isolated.input.generation).toEqual(later.input.generation);
  expect(isolated.input).toMatchObject({ total: 23, window: 128, dropped: 0 });
  expect(isolated.end).toMatchObject({ text: "Falcon uses three servers", stop_reason: "token_limit" });
  expect(later.input.ids!.slice(later.input.dropped)).not.toEqual(isolated.input.ids);
  expect(later.input.ids!.slice(-isolated.input.ids!.length)).toEqual(isolated.input.ids);
  const same = await request.post("/api/chat", { data: later.body });
  expect(same.ok()).toBeTruthy();
  const repeated = readChat(await same.text());
  expect(repeated.input).toEqual(later.input);
  expect(repeated.end).toMatchObject({ ids: later.end.ids, text: later.end.text, stop_reason: later.end.stop_reason });

  await contextEntry.press("Enter");
  // The first reply to finish opened its odds; the context panel reads the latest reply either way.
  await expect(inspect).toBeChecked();
  const contextPanel = conversation.getByRole("region", { name: "What the model reads: its context" });
  await expect(contextPanel.getByText("Reply 2 · latest prediction")).toBeVisible();
  const graph = contextPanel.getByRole("figure", { name: /^What the model reads for reply 2/ });
  const last = later.steps.at(-1)!;
  const retained = last.computed_positions + last.reused_positions;
  const candidateInput = [...later.input.ids!, ...later.steps.slice(0, -1).map(event => event.token.id)];
  const dropped = candidateInput.length - retained;
  await expect(graph.getByRole("list", { name: `In the window: ${retained} tokens of ${later.input.window}` })).toBeVisible();
  await expect(graph.getByRole("list", { name: `Dropped from the front: ${dropped} tokens the model cannot see` })).toBeVisible();
  await expect(graph.getByRole("list", { name: "Written by this step: 1 token" })).toBeVisible();
  expect(chatReads).toEqual(["/api/chat", "/api/chat"]);

  await page.getByText("Reply settings (optional)", { exact: true }).press("Enter");
  await checkLayouts(page, info, "chat-context", contextPanel, path => captureContext(page, conversation, path));
  await contextEntry.focus();
  await page.keyboard.press("Tab");
  const firstPart = graph.getByRole("img", { name: /your 1st message.*dropped from the front/ });
  await expect(firstPart).toBeFocused();
  await page.keyboard.press("ArrowRight");
  await expect(graph.getByRole("img", { name: /your 1st message.*the last.*the model reads/ })).toBeFocused();
  await page.keyboard.press("End");
  await expect(graph.getByRole("img", { name: /written after the last prediction/ })).toBeFocused();
  await expect(graph.locator(".context-bar__readout")).toContainText("written after the last prediction");
  await captureContext(page, conversation, info.outputPath("chat-context-390-dark-keyboard.png"));

  await enter(page, "Show the full script");
  await expect(contextPanel.getByLabel("Full script for reply 2")).toContainText("Use␣the␣Falcon␣note");
  expect(chatReads).toEqual(["/api/chat", "/api/chat"]);
  await enter(page, "Show the tokens in the window");
  const inputIds = contextPanel.getByRole("list", { name: "Tokens the model reads for reply 2" }).locator(".token__id");
  await expect(inputIds).toHaveCount(retained);
  expect((await inputIds.allTextContents()).map(Number)).toEqual(candidateInput.slice(dropped));
  const droppedIds = contextPanel.getByRole("list", { name: "Dropped tokens of reply 2" }).locator(".token__id");
  expect((await droppedIds.allTextContents()).map(Number)).toEqual(candidateInput.slice(0, dropped));
  await expect(contextPanel.getByRole("list", { name: "Written at the latest step of reply 2" }).locator(".token__id")).toHaveText(String(last.token.id));
  expect(chatReads).toEqual(["/api/chat", "/api/chat", `/api/runs/${run.id}/vocab`]);
  expect(namingReads).toEqual([`/api/tokenisers/${tokeniser.id}/vocab`]);
  await writeFile(info.outputPath("native-chat-requests.json"), JSON.stringify([
    { body: first.body, events: first.raw }, { body: later.body, events: later.raw }, { body: isolatedBody, events: isolatedRaw },
  ], null, 2));

  await page.goto(`/knowledge/searches/${search.id}`);
  await enter(page, "Build model input");
  await page.getByRole("combobox", { name: "Answer model run", exact: true }).selectOption(run.id);
  await page.getByRole("combobox", { name: "Answer model saved step", exact: true }).selectOption(String(step));
  await enter(page, "Pin answer model");
  await page.getByLabel("New token budget", { exact: true }).fill("8");
  await page.getByText("Sampling settings", { exact: true }).press("Enter");
  await page.getByLabel("Sampling top-k", { exact: true }).fill("1");
  await page.getByLabel("Seed", { exact: true }).fill("72");
  await enter(page, "Preview model input");
  await expect(page.getByRole("region", { name: "Reviewed model input" })).toBeVisible();
  const contextLesson = page.getByText("What is absent, what changes, and what does this cost?", { exact: true }).first();
  await contextLesson.press("Enter");
  const guide = page.getByRole("link", { name: "Follow one question through saved inputs", exact: true }).first();
  await expect(guide).toHaveAttribute("href", `/guides/concepts-context#${section}`);
  const compare = responseAt(page, "/api/knowledge/compare");
  await enter(page, "Compare answers");
  const compared = await (await compare).json();
  const saved = await work<Comparison>(request, compared.id, "comparisons");
  expect(saved.preview.model).toMatchObject({ kind: "native", run_id: run.id, step, expected_revision: later.input.generation?.revision });
  expect(saved.preview.arms.map(arm => arm.context.input_tokens)).toEqual([40, 71]);
  expect(saved.preview.arms[1]?.text).toBe(prompt);
  expect(saved.arms[0]?.markers?.valid).toEqual([]);
  const rag = saved.arms[1]!;
  expect(rag.output).toContain("Falcon uses three servers [1].");
  expect(rag.markers?.valid).toEqual([{ marker: 1, chunk_id: selected!.id, first_window: "full" }]);
  expect(saved.arms.map(arm => arm.done_reason)).toEqual(["length", "length"]);
  await page.goto(`/knowledge/comparisons/${saved.id}`);
  await expect(page.getByLabel("Original output for Model with RAG")).toHaveText(rag.output);
  await enter(page, "Read passage [1]");
  await expect(page.getByLabel("Source passage 1")).toHaveText(selected!.text);
  await expect(page.getByText(/Read each linked passage and decide whether it supports the answer/).last()).toBeVisible();
  await checkLayouts(page, info, "citation", page.getByLabel("Source passage 1"));
  await enter(page, "Inspect this passage in search");
  await expect(page.getByRole("region", { name: "Search only" }).getByText(selected!.id, { exact: true })).toBeVisible();
  await page.reload();
  expect(await checked<Comparison>(await request.get(`/api/knowledge/comparisons/${saved.id}`))).toEqual(saved);
  await writeFile(info.outputPath("native-knowledge-comparison.json"), JSON.stringify(saved, null, 2));
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});

const recordFixture = `
from pathlib import Path
import json, runpy, sys
from modellab.recorder.capture import CaptureStore

folder, sid, script = sys.argv[1:]
trace = runpy.run_path(script)["build_trace"]()
store = CaptureStore(Path(folder) / "captures")
session = store.create(sid, {"model": "Authored protocol example", "source_revision": "Scripted replies and a local register read"})
session.begin("followup", "How many servers does it use?")
for item in trace["exchanges"]:
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, "POST", "/api/chat", item["request"].encode("utf-8"))
    exchange.headers(200)
    exchange.write(item["response"].encode("utf-8"))
    terminal = json.loads(item["response"])
    exchange.finish("complete", None, {"terminal_observed": terminal["done"], "stop_reason": terminal["done_reason"]})
    session.detach(connection)
session.finish("followup", "complete")
node = (Path(folder) / "captures" / sid).stat()
print(json.dumps({"trace": trace, "history": store.list(), "capture_identity": [node.st_dev, node.st_ino]}))
`;

test("reads the two authored tool exchanges from Recorder without a live provider", async ({ page, context, request, baseURL }, info) => {
  page.setDefaultTimeout(15_000);
  const folder = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const sid = `authored-context-${randomUUID()}`;
  const captureRoot = resolve(folder, "captures");
  const capture = resolve(captureRoot, sid);
  let captureIdentity: [number, number] | undefined;
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const writes: string[] = [];
  await context.route(url => url.origin !== origin, route => {
    errors.push("Outside the lab " + route.request().url());
    return route.abort();
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  page.on("request", outgoing => { if (outgoing.method() !== "GET") writes.push(outgoing.url()); });
  try {
    const { trace, history, capture_identity } = JSON.parse(execFileSync(python, [
      "-B", "-c", recordFixture, folder, sid, resolve("../examples/context/request_trace.py"),
    ], { cwd: server, env: { ...process.env, PYTHONPATH: server }, encoding: "utf8" }));
    captureIdentity = capture_identity;

    // Setup status alone is inert. The real detail and raw bodies come from the
    // disposable CaptureStore, with no setup probe into the owner's model store.
    await context.route(url => url.origin === origin && url.pathname === "/api/recorder", route => {
      expect(route.request().method()).toBe("GET");
      return route.fulfill({ json: { setup: { source_revision: "Authored protocol example", capture_root: resolve(folder, "captures"),
        prepared: {}, missing_prepared_assets: ["outpost", "helper"] }, runtime: { state: "stopped", session_id: null },
      history, operation: null } });
    });

    await page.goto(`/guides/concepts-context#${section}`);
    await expect(page.getByRole("heading", { name: "Follow one question through saved inputs", exact: true })).toBeVisible();
    await expect(page.getByText(/Authored protocol example with scripted replies/)).toBeVisible();
    await checkLayouts(page, info, "context-guide", page.getByRole("heading", { name: "Follow one question through saved inputs", exact: true }));
    await page.getByRole("link", { name: "Read the offline example’s source", exact: true }).press("Enter");
    await expect(page.getByRole("heading", { name: "request_trace.py", exact: true })).toBeVisible();

    await page.goto(`/recorder?session=${sid}&turn=followup&stage=messages`);
    await expect(page.getByText("Scripted replies and a local register read", { exact: true })).toBeVisible();
    const openMessage = async (name: string) => page.locator("summary").filter({ hasText: name }).press("Enter");
    await openMessage("Message 2 · user");
    await expect(page.getByLabel("Message 2 content")).toHaveText("Use the Falcon note for the next question.");
    await openMessage("Message 3 · assistant");
    await expect(page.getByLabel("Message 3 content")).toHaveText("The next question is about Falcon.");
    await page.getByRole("button", { name: /Ollama exchanges/ }).press("Enter");
    await expect(page.getByRole("heading", { name: "Model tool-call fields in order" })).toBeVisible();
    await expect(page.getByText(/Per-message token counts, hidden reasoning/)).toBeVisible();

    for (const [index, item] of trace.exchanges.entries()) {
      await enter(page, `Exchange ${index + 1} · POST /api/chat`);
      for (const kind of ["request", "response"] as const) {
        await page.getByText(`Raw ${kind} body · ${item[`${kind}_bytes`]} bytes`, { exact: true }).press("Enter");
        const download = page.getByRole("link", { name: `Download exact ${kind} bytes`, exact: true });
        const href = await download.getAttribute("href");
        const original = await request.get(href!);
        expect(original.ok()).toBeTruthy();
        expect(await original.body()).toEqual(Buffer.from(item[kind]));
      }
    }
    await expect(page.getByLabel("Model reply text")).toHaveText("Falcon uses three servers [1].");

    const messageStage = page.getByRole("button", { name: /Messages and tools/ });
    await messageStage.press("Enter");
    await expect(messageStage).toHaveAttribute("aria-current", "step");
    await enter(page, "Exchange 2 · POST /api/chat");
    await openMessage("Message 5 · assistant");
    await expect(page.getByRole("heading", { name: "Tool calls carried in this message" })).toBeVisible();
    await openMessage("Message 6 · tool");
    await expect(page.getByLabel("Message 6 content")).toHaveText(JSON.parse(trace.exchanges[1].request).messages[5].content);
    await checkLayouts(page, info, "recorded-tool-result", page.getByLabel("Message 6 content"));
    await writeFile(info.outputPath("authored-tool-trace.json"), JSON.stringify(trace, null, 2));
    expect(writes).toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    // The fixture process has exited. Remove only its uniquely named capture;
    // never manufacture runtime pairing or clear another session's evidence.
    assertDisposableDataDir(folder);
    if (captureIdentity) {
      if (await realpath(captureRoot) !== captureRoot) throw new Error("Capture root changed before fixture cleanup");
      const node = await lstat(capture);
      if (!node.isDirectory() || node.dev !== captureIdentity[0] || node.ino !== captureIdentity[1]) {
        throw new Error("Authored capture identity changed; preserve it for review");
      }
      await rm(capture, { recursive: true });
    }
  }
});
