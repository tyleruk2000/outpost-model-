import { execFileSync } from "node:child_process";
import { copyFileSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type Page, type Request, type Route } from "@playwright/test";
import type { ChatRequest, DatasetInfo, DoneEvent, GenStep, PromptEvent, RunInfo } from "../web/src/api/types";
import type { PromptObservation } from "../web/src/features/microscope/prompt/promptApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test.use({ actionTimeout: 15_000 });

const message = "🜁";
const text = Array.from({ length: 30 }, (_, index) =>
  "Estuary note " + index + ". A reed bends by the bank. Water rises near the brass gauge.\n").join("");

async function makePrivateRun(request: APIRequestContext) {
  const added = await request.post("/api/datasets", { data: {
    name: "Private authored estuary notes", private: true, sources: [{ type: "text", title: "Field notes", text }],
  } });
  expect(added.ok(), await added.text()).toBeTruthy();
  const dataset: DatasetInfo = await added.json();
  await expect.poll(async () => (await (await request.get("/api/datasets/" + dataset.id)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "bpe", vocab_size: 270 } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser = await fitted.json();
  await expect.poll(async () => (await (await request.get("/api/tokenisers/" + tokeniser.id)).json()).status).toBe("ready");
  const trained = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 32,
    block_size: 10, batch_size: 2, dropout: 0.15, steps: 3, checkpoint_interval: 3, snapshot_interval: 2,
    eval_interval: 3, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Estuary", warmup_steps: 0, seed: 91, save_initial: true,
  } } });
  expect(trained.ok(), await trained.text()).toBeTruthy();
  const run: RunInfo = await trained.json();
  await expect.poll(async () => (await (await request.get("/api/runs/" + run.id)).json()).status).toBe("finished");
  return run.id;
}

function parseStream(text: string) {
  const evidence = text.split("\n").filter(line => line.startsWith("data: ")).map(line => JSON.parse(line.slice(6)));
  const first = evidence.shift() as PromptEvent;
  const done = evidence.pop() as DoneEvent;
  expect(done.done).toBeTruthy();
  return { first, events: evidence as GenStep[], done };
}

function decisionInput(stream: ReturnType<typeof parseStream>, selected: number) {
  const ids = [...stream.first.ids!, ...stream.events.slice(0, selected).map(event => event.token.id)];
  const first = Math.max(0, ids.length - stream.first.window!);
  return { ids: ids.slice(first), first, total: ids.length };
}

function independent(run: string, step: number, ids: readonly number[]) {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "from pathlib import Path",
    "import hashlib, json, sys, torch",
    "from modellab.model.gpt import GPT",
    "from modellab.tokenisers.store import tokeniser_from_bytes",
    "from modellab.training.loop import model_config",
    "torch.set_num_threads(1)",
    "data, run, step, raw_ids = sys.argv[1:]",
    "ids = json.loads(raw_ids)",
    "saved = torch.load(Path(data)/'runs'/run/'checkpoints'/f'step_{step}.pt', map_location='cpu', weights_only=True)",
    "tok = tokeniser_from_bytes(saved['tokeniser_bytes'])",
    "model = GPT(model_config(saved['config'], saved['config']['vocab_size'])).eval()",
    "model.load_state_dict(saved['model'])",
    "with torch.inference_mode():",
    "    logits = model(torch.tensor([ids]))[0][0, -1]",
    "ends = (logits / 0.8).softmax(dim=0).cumsum(dim=0)",
    "newline, = tok.encode(chr(10))",
    "for seed in range(4096):",
    "    point = torch.rand((), generator=torch.Generator().manual_seed(seed)) * ends[-1]",
    "    if ends[newline - 1] <= point < ends[newline]: break",
    "else: raise AssertionError('No seeded newline in the authored fixture')",
    "print(json.dumps(dict(seed=seed, point=float(point), newline=newline, logits=logits.tolist(), probs=logits.softmax(dim=0).tolist(),",
    "    digest=hashlib.sha256(saved['tokeniser_bytes']).hexdigest(), roundtrip=tok.encode(tok.decode(ids)))))",
  ].join("\n"), data, run, String(step), JSON.stringify(ids)], { encoding: "utf8" })) as {
    seed: number; point: number; newline: number; logits: number[]; probs: number[]; digest: string; roundtrip: number[];
  };
}

async function sendChat(page: Page, run: string, step: number, temperature: number, seed: number) {
  await page.goto("/chat?" + new URLSearchParams({ run, step: String(step) }));
  return writeChat(page, temperature, seed);
}

async function writeChat(page: Page, temperature: number, seed: number) {
  await page.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  await page.getByText("Reply settings (optional)", { exact: true }).press("Enter");
  await page.getByRole("spinbutton", { name: "Temperature", exact: true }).fill(String(temperature));
  await page.getByRole("spinbutton", { name: "Seed", exact: true }).fill(String(seed));
  await page.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("4");
  await page.getByRole("textbox", { name: "Your message" }).fill(message);
  let wire: string | undefined;
  // Chromium can discard a no-store SSE body from its debugging protocol.
  // Keep a copy of the one real response while delivering it unchanged to Chat.
  await page.route("**/api/chat", async route => {
    const response = await route.fetch();
    wire = await response.text();
    await route.fulfill({ response, body: wire });
  }, { times: 1 });
  const outgoing = page.waitForResponse(response => response.url().endsWith("/api/chat"));
  await page.getByRole("button", { name: "Send", exact: true }).press("Enter");
  const response = await outgoing;
  expect(response.ok(), wire).toBeTruthy();
  if (wire === undefined) throw new Error("The disposable lab did not return a Chat stream.");
  const stream = parseStream(wire);
  await page.getByRole("button", { name: "Explain this reply" }).press("Enter");
  // Opening the explanation moves focus to its heading. Wait for that, as a keyboard
  // user would, before the next key press.
  await expect(page.getByRole("region", { name: "Inside this reply" }).getByRole("heading", { name: "Inside this reply" })).toBeFocused();
  return stream;
}

test("keeps every exact saved-model view tied to a real private Chat piece and returns on keyboard", async ({ page, request, context, baseURL }, info) => {
  test.setTimeout(90_000);
  const base = new URL(baseURL!).origin;
  const faults: string[] = [];
  const posted: { path: string; body: {
    step?: number; expected_revision?: string; confirm_private?: boolean; primary?: unknown; sources?: unknown[];
  } }[] = [];
  let checkingChangedArchive = false;
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === base) return route.fallback();
    faults.push("Unexpected request outside the disposable lab: " + route.request().url());
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => faults.push(error.message));
  page.on("console", line => {
    if (["warning", "error"].includes(line.type()) && !(checkingChangedArchive &&
        line.location().url.endsWith("/model-state") && line.text().includes("409"))) faults.push(line.text());
  });
  page.on("request", req => {
    if (req.method() === "POST") posted.push({ path: new URL(req.url()).pathname, body: req.postDataJSON() });
  });
  const run = await makePrivateRun(request);
  const original = await sendChat(page, run, 0, 0, 71);
  const path = page.getByRole("region", { name: "Inside this reply" });
  const open = path.getByRole("button", { name: "Open this piece in the model microscope", exact: true });
  const banner = page.getByRole("region", { name: "Recorded reply" });
  const inspector = page.getByRole("region", { name: "Follow an actual prediction" });
  await expect(open).toBeVisible();
  const firstInput = decisionInput(original, 0);
  const firstNative = independent(run, 0, firstInput.ids);
  expect(firstNative.roundtrip).not.toEqual(firstInput.ids);
  expect(original.events[0]!.sampling_evidence?.prob).toBe(1);
  await open.press("Enter");
  await expect(banner.getByRole("heading", { name: "Recorded reply" })).toBeFocused();
  await expect(banner).toContainText("Reply 1 · token 1");
  const firstKey = new URL(page.url()).searchParams.get("reply");
  expect(firstKey).toMatch(/^[a-f0-9]{32}$/);
  const rev = original.first.generation!.revision!;
  expect(new URL(page.url()).searchParams.has("run")).toBe(false);
  expect(await page.evaluate(() => JSON.stringify(history.state))).not.toContain(rev);
  expect(posted.filter(call => call.path.includes("/model-prompt/"))).toHaveLength(0);

  async function calculate() {
    const outgoing = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/observe"));
    await inspector.getByRole("button", { name: "Calculate recorded input", exact: true }).press("Enter");
    const response = await outgoing;
    expect(response.ok(), await response.text()).toBeTruthy();
    const result: PromptObservation = await response.json();
    return result;
  }

  const firstResult = await calculate();
  expect(firstResult.input).toMatchObject(firstInput);
  expect(firstResult.input.pieces.some(piece => piece.kind === "partial_utf8")).toBeTruthy();
  expect(firstResult.primary.source).toMatchObject({ run_id: run, step: 0, revision: rev, tokeniser: { sha256: firstNative.digest } });
  expect(firstResult.primary.evidence).toMatchObject({ kind: "prediction", logits: firstNative.logits, probabilities: firstNative.probs });
  await page.goBack();
  await expect(banner).toContainText("Reply 1 · token 1");
  await expect(banner.getByRole("link", { name: "Open this piece in the model microscope" })).toBeFocused();

  const later = await sendChat(page, run, 0, 0, 71);
  const nextToken = path.getByRole("button", { name: "Next token" });
  // Explain can open on the first streamed piece. Wait for the next actual
  // piece and its visible selection before opening the recorded receipt.
  await expect(nextToken).toBeEnabled();
  await nextToken.press("Enter");
  await expect(path.getByText(/Reply 1 · token 2 of /)).toBeVisible();
  await open.press("Enter");
  await expect(banner).toContainText("Reply 1 · token 2");
  const laterInput = decisionInput(later, 1);
  expect(laterInput.first).toBe(firstInput.first + 1);
  const laterNative = independent(run, 0, laterInput.ids);
  // Finish opening A before selecting B: cancelling a browser read does not stop its CPU work.
  await expect(inspector.getByRole("button", { name: "Calculate recorded input", exact: true })).toBeVisible();
  await page.getByRole("combobox", { name: "Compare with" }).selectOption("3");
  const paired = await calculate();
  expect(paired.input).toMatchObject(laterInput);
  expect(paired.primary.evidence).toMatchObject({ kind: "prediction", logits: laterNative.logits });
  expect(paired.comparison?.source.step).toBe(3);
  expect(paired.comparison?.source.revision).not.toBe(rev);
  await inspector.getByText("Read all vocabulary scores and chances", { exact: true }).press("Enter");
  await expect(inspector.getByRole("table").first()).toBeVisible();

  await inspector.getByRole("combobox", { name: "What to inspect" }).selectOption("attention");
  const attention = await calculate();
  expect(attention.input).toMatchObject(laterInput);
  expect(attention.primary.evidence.kind).toBe("attention");
  await expect(inspector.getByRole("heading", { name: "Attention weights" })).toBeVisible();
  await inspector.getByText("Read the exact attention row", { exact: true }).first().press("Enter");
  await expect(inspector.getByRole("table").first()).toBeVisible();

  await inspector.getByRole("combobox", { name: "What to inspect" }).selectOption("activations");
  const activated = await calculate();
  expect(activated.input).toMatchObject(laterInput);
  expect(activated.primary.evidence.kind).toBe("activations");
  await expect(inspector.getByRole("heading", { name: "Follow the selected token through the blocks" })).toBeVisible();
  await inspector.getByText("Read exact feature values", { exact: true }).first().press("Enter");
  await expect(inspector.getByRole("table").first()).toBeVisible();
  await inspector.getByText("Read exact feature values", { exact: true }).first().press("Enter");
  const rawChoice = banner.getByText("Raw recorded choice and input", { exact: true });
  await rawChoice.press("Enter");
  await expect(banner.locator('[aria-label="Exact retained input IDs"]')).toHaveText(laterInput.ids.join(" "));
  await rawChoice.press("Enter");
  const screenshot = {
    animations: "disabled" as const,
    style: ".shell__header { position: static !important; visibility: hidden !important; }",
  };
  for (const [width, height] of [[1440, 1000], [390, 844]] as const) {
    await page.setViewportSize({ width, height });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
      const suffix = width + "-" + theme.toLowerCase() + ".png";
      await banner.screenshot({ path: info.outputPath("chat-origin-" + suffix), ...screenshot });
      await inspector.screenshot({ path: info.outputPath("chat-activations-" + suffix), ...screenshot });
    }
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
  const views = page.getByRole("navigation", { name: "Microscope views" });
  await views.getByRole("link", { name: "Architecture", exact: true }).press("Enter");
  const architecture = page.getByRole("region", { name: "Model architecture" });
  const expand = architecture.getByRole("button", { name: "Expand map" });
  await expect(expand).toBeVisible();
  await expand.press("Enter");
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(expand).toBeFocused();
  await expect(banner).toContainText("Reply 1 · token 2");

  const replyKey = new URL(page.url()).searchParams.get("reply");
  await architecture.getByRole("button", { name: "Inspect Vocabulary scores" }).press("Enter");
  const operation = architecture.getByRole("region", { name: "Follow one calculation" });
  await expect(operation.getByText(/last retained token that led to the recorded reply/)).toBeVisible();
  await expect(operation.getByRole("textbox", { name: "Input text" })).toHaveCount(0);
  const candidate = later.events[1]!.sampling_evidence!.sampled_id;
  await operation.getByRole("spinbutton", { name: "Vocabulary ID" }).fill(String(candidate));
  expect(posted.filter(call => call.path === "/api/model-prompt/observe")).toHaveLength(4);
  const operationRead = page.waitForResponse(response => response.url().endsWith("/api/model-prompt/observe"));
  await operation.getByRole("button", { name: "Calculate this cell", exact: true }).press("Enter");
  const operationResponse = await operationRead;
  expect(operationResponse.ok(), await operationResponse.text()).toBeTruthy();
  const calculated: PromptObservation = await operationResponse.json();
  expect(calculated.input).toMatchObject(laterInput);
  expect(calculated.primary.evidence).toMatchObject({
    kind: "operation", view: { operation: "vocabulary_logit", coordinate: candidate },
    observed: laterNative.logits[candidate], facts: { probability: laterNative.probs[candidate] },
  });
  expect(calculated.comparison?.source.step).toBe(3);
  await expect(operation.getByRole("region", { name: "Calculated operation" })).toBeVisible();
  await expect(banner).toContainText("Reply 1 · token 2");
  expect(new URL(page.url()).searchParams.get("reply")).toBe(replyKey);
  await architecture.getByRole("button", { name: "Inspect Embeddings" }).press("Enter");
  await architecture.locator("summary", { hasText: /^Token lookup$/ }).press("Enter");
  const tokenLookup = architecture.locator("summary", { hasText: /^Token lookup$/ }).locator("..");
  await tokenLookup.getByRole("link", { name: "Open tok_emb.weight in Saved tensors" }).press("Enter");
  expect(new URL(page.url()).searchParams.get("reply")).toBe(replyKey);
  const tensors = page.getByRole("region", { name: "Saved tensors" });
  await tensors.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  await tensors.getByText("Exact window values", { exact: true }).press("Enter");
  await expect(tensors.getByRole("table", { name: "Exact window values" })).toBeVisible();

  await views.getByRole("link", { name: "Embedding maps", exact: true }).press("Enter");
  const embeddings = page.getByRole("region", { name: "Embedding maps" });
  const projection = page.waitForResponse(response => response.url().endsWith("/api/model-projections/start"));
  await embeddings.getByRole("button", { name: "Analyse saved embeddings", exact: true }).press("Enter");
  expect((await projection).ok()).toBeTruthy();
  await embeddings.getByRole("button", { name: "Show raw coordinates" }).press("Enter");
  await expect(embeddings.getByRole("table", { name: "Raw projected coordinates" })).toBeVisible();
  await banner.getByRole("link", { name: "Return to recorded reply" }).press("Enter");
  await expect(banner).toContainText("Reply 1 · token 2");
  await expect(banner.getByRole("link", { name: "Open this piece in the model microscope" })).toBeFocused();

  const probe = await request.post("/api/chat", { data: {
    run_id: run, step: 3, inspect_reply: true, confirm_private: true, messages: [{ role: "you", text: message }],
    max_new_tokens: 1, temperature: 0, use_cache: true, seed: 0,
  } satisfies ChatRequest });
  expect(probe.ok(), await probe.text()).toBeTruthy();
  const newlineNative = independent(run, 3, decisionInput(parseStream(await probe.text()), 0).ids);
  const finalReply = await sendChat(page, run, 3, 0.8, newlineNative.seed);
  expect(finalReply.done.stop_reason).toBe("newline");
  expect(finalReply.events[0]!.sampling_evidence).toMatchObject({ sampled_id: newlineNative.newline, point: newlineNative.point, forced: false });
  const originalSave = resolve(assertDisposableDataDir(process.env.MODELLAB_E2E_DATA), "runs", run, "checkpoints", "step_3.pt");
  copyFileSync(originalSave, originalSave + ".replacement");
  renameSync(originalSave + ".replacement", originalSave);
  checkingChangedArchive = true;
  await open.press("Enter");
  await expect(banner).toContainText("This new line ended the reply.");
  await expect(page.getByRole("alert").filter({ hasText: /changed|no longer matches/i })).toBeVisible();
  await expect(inspector).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Leave recorded reply" })).toBeVisible();
  unlinkSync(originalSave);
  await banner.getByRole("link", { name: "Return to recorded reply" }).press("Enter");
  await expect(banner).toContainText("This new line ended the reply.");
  await page.reload();
  await expect(page.getByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();

  const reads = posted.filter(call => call.path.startsWith("/api/model-"));
  const exactA = { run_id: run, step: 0, expected_revision: rev, format: "checkpoint", confirm_private: true };
  expect(finalReply.first.generation.format).toBe("checkpoint");
  const openA = posted.filter(call => call.path.endsWith("/model-state") && call.body.step === 0);
  expect(openA.length).toBeGreaterThan(3);
  expect(openA.every(call => call.body.expected_revision === rev && call.body.format === "checkpoint" && call.body.confirm_private === true)).toBeTruthy();
  expect(reads.filter(call => call.path === "/api/model-prompt/observe")).toHaveLength(5);
  for (const call of reads.filter(call => call.path === "/api/model-prompt/observe")) expect(call.body.primary).toEqual(exactA);
  expect(reads.filter(call => call.path.startsWith("/api/model-prompt/")).every(call => call.path.endsWith("/observe"))).toBeTruthy();
  expect(reads.filter(call => call.path.startsWith("/api/model-tensors/")).map(call => call.body.primary)).toContainEqual(exactA);
  expect(reads.find(call => call.path === "/api/model-projections/start")?.body.sources?.[0]).toEqual(exactA);
  expect(posted.filter(call => call.path === "/api/chat")).toHaveLength(3);
  expect(posted.filter(call => call.path === "/api/runs")).toHaveLength(0);
  expect(faults).toEqual([]);
  writeFileSync(info.outputPath("chat-handoff-identities.json"), JSON.stringify({
    firstInput, firstResult, laterInput, paired, attention, activated, calculated,
    recordedNewline: finalReply.events[0], recordedSource: finalReply.first.generation,
  }, null, 2) + "\n");
});

test("keeps cold native and explicit historical returns visible with read-only metadata", async ({ page, request, context, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  await context.route("**/*", route => new URL(route.request().url()).origin === origin
    ? route.fallback() : route.abort("blockedbyclient"));
  const run = await makePrivateRun(request);
  const readOnly = (url: URL) => url.pathname === "/api/runs" && url.searchParams.get("read_only") === "true";

  for (const way of ["native", "explicit"] as const) {
    await sendChat(page, run, 0, 0, 71);
    const recovering: string[] = [];
    const record = (req: Request) => {
      const url = new URL(req.url());
      if (req.method() === "GET" && url.pathname === "/api/runs" && !readOnly(url)) recovering.push(req.url());
    };
    let release!: () => void;
    const held = new Promise<void>(resolve => { release = resolve; });
    const holdCatalogue = async (route: Route) => {
      await held;
      await route.continue();
    };
    page.on("request", record);
    await page.route(readOnly, holdCatalogue);
    try {
      const checking = page.waitForRequest(req => readOnly(new URL(req.url())));
      await page.getByRole("button", { name: "Open this piece in the model microscope", exact: true }).press("Enter");
      await checking;
      await expect(page).toHaveURL(/\/microscope\?reply=[a-f0-9]{32}$/);
      const banner = page.getByRole("region", { name: "Recorded reply" });
      await expect(banner).toContainText("Reply 1 · token 1");
      if (way === "native") await page.goBack();
      else await banner.getByRole("link", { name: "Return to recorded reply" }).press("Enter");
      await expect(page.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
      await expect(banner).toContainText("Reply 1 · token 1");
      await expect(banner.getByRole("link", { name: "Open this piece in the model microscope" })).toBeFocused();
      const catalogue = page.waitForResponse(res => readOnly(new URL(res.url())));
      release();
      expect((await catalogue).ok()).toBeTruthy();
      await expect(banner).toHaveCount(1);
      expect(recovering).toEqual([]);
    } finally {
      release();
      page.off("request", record);
      await page.unroute(readOnly, holdCatalogue);
    }
  }
});

test("keeps the native origin read-only after reloading the microscope or opening a second handoff", async ({ page, request, context, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  await context.route("**/*", route => new URL(route.request().url()).origin === origin
    ? route.fallback() : route.abort("blockedbyclient"));
  const run = await makePrivateRun(request);
  const banner = page.getByRole("region", { name: "Recorded reply" });
  const missing = page.getByRole("heading", { name: "Recorded reply unavailable" });
  const composer = page.getByRole("textbox", { name: "Your message" });
  const recovering: string[] = [];
  const chatPosts: string[] = [];
  const ordinary = (req: Request) => req.method() === "GET" && new URL(req.url()).pathname === "/api/runs"
    && !new URL(req.url()).searchParams.has("read_only");
  const readOnly = (url: URL) => url.pathname === "/api/runs" && url.searchParams.get("read_only") === "true";
  page.on("request", req => {
    if (ordinary(req)) recovering.push(req.url());
    if (req.method() === "POST" && new URL(req.url()).pathname === "/api/chat") chatPosts.push(req.url());
  });

  async function openMicroscope() {
    await page.getByRole("button", { name: "Open this piece in the model microscope", exact: true }).press("Enter");
    await expect(page).toHaveURL(/\/microscope\?reply=[a-f0-9]{32}$/);
    await expect(banner).toBeVisible();
    return new URL(page.url()).searchParams.get("reply");
  }

  await sendChat(page, run, 0, 0, 71);
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const holdCatalogue = async (route: Route) => {
    await gate;
    await route.continue().catch(() => {
      // Reload can discard the originating document's request.
    });
  };
  await page.route(readOnly, holdCatalogue);
  try {
    const firstKey = await openMicroscope();
    recovering.length = 0;
    const coldRead = page.waitForRequest(req => readOnly(new URL(req.url())));
    await page.reload();
    await coldRead;
    await expect(missing).toBeVisible();
    await page.goBack();
    await expect(page.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
    await expect(missing).toBeVisible();
    expect(new URL(page.url()).searchParams.get("reply")).toBe(firstKey);
    await expect(composer).toHaveCount(0);
    expect(recovering).toEqual([]);
    expect(chatPosts).toHaveLength(1);
    release();
    const returningToChat = page.waitForRequest(ordinary);
    await page.getByRole("link", { name: "Open Chat" }).press("Enter");
    await returningToChat;
    await expect(composer).toBeVisible();
  } finally {
    release();
    await page.unroute(readOnly, holdCatalogue);
  }

  await sendChat(page, run, 0, 0, 71);
  const olderKey = await openMicroscope();
  await page.goBack();
  await expect(banner).toBeVisible();
  const freshCatalogue = page.waitForRequest(ordinary);
  await banner.getByRole("link", { name: "Start a new conversation" }).press("Enter");
  await freshCatalogue;
  await writeChat(page, 0, 71);
  const newerKey = await openMicroscope();
  expect(newerKey).not.toBe(olderKey);
  recovering.length = 0;
  await page.goBack();
  await expect(banner).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
  await expect(missing).toBeVisible();
  expect(new URL(page.url()).searchParams.get("reply")).toBe(olderKey);
  await expect(composer).toHaveCount(0);
  expect(recovering).toEqual([]);
  expect(chatPosts).toHaveLength(3);
});

test("plays the recorded reply phases without generating another answer", async ({page,request}) => {
  const run = await makePrivateRun(request);
  const original = await sendChat(page,run,0,0,13);
  const posts:string[]=[];
  page.on("request", request => {if(request.method()==="POST") posts.push(new URL(request.url()).pathname);});
  await page.getByRole("button",{name:"Play back this reply",exact:true}).click();
  const playback=page.getByRole("region",{name:"Reply playback",exact:true});
  await expect(playback).toBeVisible();
  await playback.getByRole("button",{name:"Next phase",exact:true}).click();
  await expect(playback.getByRole("heading",{name:"Look up the input pieces"})).toBeVisible();
  await playback.getByRole("button",{name:"Scores and chances",exact:true}).click();
  await expect(playback).toContainText("All IDs outside the candidate list");
  await playback.getByRole("button",{name:"Append",exact:true}).click();
  await expect(playback).toContainText(String(original.events[0]!.token.id));
  await playback.getByRole("combobox",{name:"Reply token",exact:true}).selectOption("1");
  await expect(playback.getByRole("heading",{name:"Read the retained input"})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth)).toBeTruthy();
  expect(posts).toEqual([]);
  if(process.env.MODELLAB_SCREENSHOTS_DIR){
    await page.setViewportSize({width:1440,height:900});
    await playback.getByRole("button",{name:"Scores and chances",exact:true}).click();
    await page.addStyleTag({content:".shell__header {position:static!important}"});
    await playback.screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/reply-playback.png`});
  }
});
