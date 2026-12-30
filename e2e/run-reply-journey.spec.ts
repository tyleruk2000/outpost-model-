import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type Locator } from "@playwright/test";
import type { DoneEvent, GenStep, PromptEvent, RunInfo, RunMetrics } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("reads the selected training save and the actual reply without changing saved weights", async ({ context, page, request, baseURL }, info) => {
  test.setTimeout(90_000);
  const dataDir = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const status = await request.get("/api/system");
  expect(status.ok()).toBeTruthy();
  expect((await status.json()).data_dir).toBe(dataDir);

  const notes = [
    "A wren watches the river. A reed bends in the wind. The river moves past the reeds.",
    "A wren waits by the river. A reed bends near the bridge. The river moves past the bridge.",
    "A wren lands by the river. A reed bends beside the path. The river moves past the path.",
  ];
  const text = Array.from({ length: 90 }, (_, index) => notes[index % notes.length]).join("\n");
  const posted = async (path: string, data: object) => {
    const response = await request.post(path, { data });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const waitFor = (path: string, status: string) => expect.poll(async () =>
    (await (await request.get(path)).json()).status).toBe(status);
  const dataset = await posted("/api/datasets", {
    name: "Authored river observations", sources: [{ type: "text", title: "River notes", text }],
  });
  await waitFor(`/api/datasets/${dataset.id}`, "ready");
  const tokeniser = await posted("/api/tokenisers", { dataset_id: dataset.id, type: "char" });
  await waitFor(`/api/tokenisers/${tokeniser.id}`, "ready");
  const start: RunInfo = await posted("/api/runs", { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 16,
    block_size: 24, batch_size: 2, dropout: 0.15, steps: 3, checkpoint_interval: 3, snapshot_interval: 2,
    eval_interval: 1, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "A wren", warmup_steps: 0, seed: 91, save_initial: true,
  } });
  const run = `/api/runs/${start.id}`;
  await waitFor(run, "finished");
  const saved: RunInfo = await (await request.get(run)).json();
  expect(saved.checkpoints).toEqual([0, 3]);
  expect(saved.snapshots).toEqual([2]);
  const metrics: RunMetrics = await (await request.get(`${run}/metrics`)).json();
  const saveHashes = () => Promise.all([
    ["checkpoints", "step_0.pt"], ["snapshots", "step_2.pt"], ["checkpoints", "step_3.pt"],
  ].map(async sections => createHash("sha256").update(await readFile(join(dataDir, "runs", start.id, ...sections))).digest("hex")));
  const before = await saveHashes();

  const lab = new URL(baseURL!);
  const issues: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === lab.origin) return route.fallback();
    issues.push("Request outside the disposable lab");
    return route.abort("blockedbyclient");
  });
  await context.routeWebSocket(url => url.host !== lab.host, socket => {
    issues.push("Socket outside the disposable lab");
    return socket.close();
  });
  page.on("pageerror", error => issues.push(error.message));
  page.on("console", message => { if (["warning", "error"].includes(message.type())) issues.push(message.text()); });
  const calls: { path: string; body: { step?: number; format?: string; primary?: unknown; source?: unknown; position?: number } }[] = [];
  page.on("request", request => {
    if (request.method() === "POST") calls.push({ path: new URL(request.url()).pathname, body: request.postDataJSON() });
  });
  const latest = (path: string) => calls.findLast(call => call.path === path)?.body;
  const region = (name: string) => page.getByRole("region", { name, exact: true });
  const link = (name: string) => page.getByRole("link", { name, exact: true });
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const crop = async (target: Locator, name: string) => {
    if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
    await target.evaluate(element => element.scrollIntoView({ block: "start", behavior: "instant" }));
    await target.screenshot({ path: info.outputPath(name + ".png"), style: ".shell__header { position: static !important; }" });
  };
  const noOverflow = () => noPageOverflow(page, 390);

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/runs");
  await link(start.id).click();
  const loss = region("Loss");
  const plot = loss.getByRole("group", { name: /Loss against step: use/ });
  const overlay = plot.locator(".chart__overlay");
  await expect(overlay).toBeVisible();
  const box = (await overlay.boundingBox())!;
  await overlay.click({ position: { x: box.width * 2 / 3, y: box.height / 2 } });
  const evaluation = metrics.evals.find(row => row.step === 2)!;
  const batch = metrics.steps.find(row => row.step === 2)!;
  const exact = `Update batch loss ${batch.loss.toFixed(3)}, Sampled training loss ${evaluation.train_loss.toFixed(3)}, Validation loss on held-back text ${evaluation.val_loss.toFixed(3)}`;
  const readout = loss.getByTestId("chart-readout");
  await expect(readout).toContainText(exact);
  expect(calls).toHaveLength(0);
  await button("Light").press("Enter");
  await crop(loss, "selected-loss-snapshot-1440-light");
  await link("Open model diagram at step 2").press("Enter");
  await expect(region("Saved model state").getByText("Weights-only snapshot")).toBeVisible();
  expect(latest(run + "/model-state")).toMatchObject({ step: 2, format: "snapshot" });
  const architecture = region("Model architecture");
  const map = architecture.getByRole("region", { name: "Architecture map" });
  await map.getByRole("button", { name: "Inspect Vocabulary scores" }).press("Enter");
  await expect(architecture.locator("summary", { hasText: /^Vocabulary scores$/ })).toBeFocused();
  expect(latest("/api/model-tensors/catalogue")?.primary).toMatchObject({ run_id: start.id, step: 2, format: "snapshot" });
  await crop(map, "saved-snapshot-diagram-1440-light");
  await link("Open tok_emb.weight in Saved tensors").press("Enter");
  await expect(page.getByRole("combobox", { name: "Tensor", exact: true })).toHaveValue("tok_emb.weight");
  expect(latest(run + "/model-state")).toMatchObject({ step: 2, format: "snapshot" });
  await page.getByRole("spinbutton", { name: "Start row" }).fill("10");
  const window = page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-tensors/window");
  await button("Show values").press("Enter");
  const tokenRow = await window;
  expect(tokenRow.ok(), await tokenRow.text()).toBeTruthy();
  expect(tokenRow.request().postDataJSON()).toMatchObject({
    row: 10, primary: { run_id: start.id, step: 2, format: "snapshot" },
  });
  await page.goBack();
  await page.goBack();
  await expect(readout).toContainText(exact);

  const begin = button("Follow this example");
  const example = region("Training example");
  const position = page.getByRole("combobox", { name: "Prediction position", exact: true });
  await link("Follow a training example at step 2").press("Enter");
  await expect(begin).toBeEnabled();
  await begin.press("Enter");
  await expect(example).toContainText("Chosen passage from the training split · saved step 2 · weights-only snapshot · starts at token 0");
  expect(latest("/api/model-targets/read")?.source).toMatchObject({ run_id: start.id, step: 2, format: "snapshot" });
  await example.getByRole("button", { name: "Position 4, token 10" }).press("Enter");
  await button("Reveal the answer").press("Enter");
  await expect(example.getByLabel("Selected token")).toHaveText("e");
  await expect(example.getByLabel("Expected next token")).toHaveText("n");
  await button("Follow this token into its embedding").press("Enter");
  await expect(page.getByText(/This weights-only file has no optimiser state/)).toBeVisible();
  await button("Calculate this prediction").press("Enter");
  await expect(page.getByText(/Explicit evaluation with fixed weights/)).toHaveCount(1);
  expect(latest("/api/model-prompt/observe")).toMatchObject({ position: 4, primary: { step: 2, format: "snapshot" } });
  await button("How was this calculated?").press("Enter");
  await expect(position).toHaveValue("4");
  await button("Learn").press("Enter");
  await expect(position).toHaveValue("4");
  await page.goBack();
  await expect(readout).toContainText(exact);

  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["Light", "Dark"]) {
    await button(theme).press("Enter");
    await plot.press("Home");
    await expect(readout).toHaveText("Step 0: Selected step. No measurement at this step.");
    await expect(plot.locator(".chart__cursor circle")).toHaveCount(0);
    await expect(loss.getByText("Step 0 · starting weights · checkpoint")).toBeVisible();
    await noOverflow();
    await crop(loss.locator(".chart"), `starting-weights-390-${theme.toLowerCase()}`);
  }
  await link("Follow a training example at step 0").press("Enter");
  await expect(begin).toBeEnabled();
  await begin.press("Enter");
  await expect(example).toContainText("Chosen passage from the training split · saved step 0 · starts at token 0");
  expect(latest("/api/model-targets/read")?.source).toMatchObject({ run_id: start.id, step: 0, format: "checkpoint" });
  await example.getByRole("button", { name: "Position 4, token 10" }).press("Enter");
  await button("Follow this token into its embedding").press("Enter");
  await button("Capture one isolated update").press("Enter");
  await expect(page.getByText("Displayed recording:", { exact: true })).toBeVisible({ timeout: 20_000 });
  await button("10. Mix and transform information").press("Enter");
  const arithmetic = region("Actual attention and neuron arithmetic");
  await arithmetic.getByRole("combobox", { name: "Position to compare with" }).selectOption("2");
  await expect(arithmetic).toContainText("Weight actually used");
  await noOverflow();
  await crop(arithmetic, "isolated-attention-390-dark");
  await page.goBack();
  await expect(readout).toContainText("Step 0: Selected step. No measurement");

  await page.setViewportSize({ width: 1440, height: 1000 });
  await link("Chat with step 3").press("Enter");
  await page.getByText("Reply settings (optional)", { exact: true }).press("Enter");
  await page.getByRole("spinbutton", { name: "Temperature", exact: true }).fill("0.8");
  await page.getByRole("spinbutton", { name: "Seed", exact: true }).fill("71");
  await page.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("4");
  await page.getByRole("textbox", { name: "Your message" }).fill("A wren");
  let wire = "";
  await page.route("**/api/chat", async route => {
    const response = await route.fetch();
    wire = await response.text();
    await route.fulfill({ response, body: wire });
  }, { times: 1 });
  await button("Send").press("Enter");
  const explain = region("Inside this reply");
  await button("Explain this reply").press("Enter");
  await expect(explain).toBeVisible();
  // Opening the explanation moves focus to its heading. Wait for that, as a keyboard
  // user would, before the next key press.
  await expect(explain.getByRole("heading", { name: "Inside this reply" })).toBeFocused();
  const events = wire.split("\n").filter(line => line.startsWith("data: ")).map(line => JSON.parse(line.slice(6)));
  const prompt = events.shift() as PromptEvent;
  expect((events.pop() as DoneEvent).done).toBeTruthy();
  const pieces = events as GenStep[];
  const decision = pieces[1]!;
  const reply = pieces.map(event => event.token.text).join("");
  await explain.getByRole("button", { name: "Next token" }).press("Enter");
  await expect(explain).toContainText("token 2 of 4");
  await expect(explain).toContainText(`id ${decision.token.id}`);
  await expect(explain.getByLabel("Exact reply text")).toHaveJSProperty("textContent", reply);
  await button("Calculate this token’s path").press("Enter");
  await expect(explain.getByRole("heading", { name: "Reconstructed from the saved weights" })).toBeVisible();
  expect(latest("/api/chat/inspect-token")).toMatchObject({ run_id: start.id, step: 3, format: "checkpoint",
    revision: prompt.generation?.revision, ids: [...prompt.ids!, pieces[0]!.token.id] });
  await button("Play back this reply").press("Enter");
  const playback = region("Reply playback");
  const token = playback.getByRole("combobox", { name: "Reply token" });
  await expect(token).toHaveValue("1");
  await playback.getByRole("button", { name: "Draw", exact: true }).press("Enter");
  await expect(playback).toContainText(`ID ${decision.token.id}`);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["Light", "Dark"]) {
    await button(theme).press("Enter");
    await noOverflow();
    await expect(token).toHaveValue("1");
  }
  await crop(playback.locator(".reply-playback__stage"), "reply-draw-390-dark");
  await link("Return to recorded reply").press("Enter");
  const retained = region("Recorded reply");
  await expect(retained).toContainText("Reply 1 · token 2");
  await expect(retained).toContainText(`ID ${decision.token.id}`);
  await expect(retained.getByLabel("Exact reply text")).toHaveJSProperty("textContent", reply);
  await expect(link("Play back this reply")).toBeFocused();
  expect(calls.filter(call => call.path === "/api/chat")).toHaveLength(1);
  expect(calls.filter(call => call.path === "/api/model-debugger/start-window")).toHaveLength(1);
  expect(calls.filter(call => ["/api/runs", "/api/generate"].includes(call.path))).toHaveLength(0);
  expect(await saveHashes()).toEqual(before);
  expect(issues).toEqual([]);
  await info.attach("authored-observations", { contentType: "application/json", body: JSON.stringify({
    run: start.id, practiceBatch: batch.loss, sampledPractice: evaluation.train_loss, validation: evaluation.val_loss,
    reply, token: decision.token, recordedDraw: decision.sampling_evidence, files: before,
  }, null, 2) });
});
