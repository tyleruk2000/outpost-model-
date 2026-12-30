import { createHash } from "node:crypto";
import { readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type Locator } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("reads exact native and imported replies, expiry and differently configured saved runs", async ({ page, context, request, baseURL }, info) => {
  test.setTimeout(120_000);
  page.setDefaultTimeout(12_000);
  const dataDir = assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const faults: string[] = [], consoleErrors: string[] = [], calls: { path: string; body: unknown }[] = [];
  const observations: unknown[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    faults.push("Non-local request: " + route.request().url()); return route.abort("blockedbyclient");
  });
  await context.routeWebSocket(url => url.host !== new URL(origin).host, socket => { faults.push(socket.url()); return socket.close(); });
  page.on("pageerror", error => faults.push(error.message));
  page.on("console", item => { if (item.type() === "error") consoleErrors.push(item.text()); });
  page.on("request", req => { if (req.method() === "POST") calls.push({ path: new URL(req.url()).pathname, body: req.postDataJSON() }); });
  const main = page.getByRole("main");
  async function capture(name: string, target: Locator) {
    await expect(target).toBeVisible();
    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 950 });
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      await target.scrollIntoViewIfNeeded();
      await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
      await noPageOverflow(page, width);
      await page.screenshot({ path: info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`), animations: "disabled" });
    }
    observations.push({ name, url: page.url(), title: await page.title(), text: await target.innerText() });
    await expect(page.locator("vite-error-overlay")).toHaveCount(0);
  }
  const post = async (path: string, body: object) => {
    const response = await request.post(path, { data: body }); expect(response.ok(), await response.text()).toBe(true); return response.json();
  };
  const get = async (path: string) => { const response = await request.get(path); expect(response.ok()).toBe(true); return response.json(); };
  const wait = (path: string, status: string) => expect.poll(async () => (await get(path)).status).toBe(status);
  const dataset = await post("/api/datasets", { name: "Saved reply cedar notes", sources: [{ type: "text", title: "Cedar trail", text:
    "Cedar grows beside the trail. Birds rest in its branches. Rain falls on the leaves.\n".repeat(40) }] });
  await wait(`/api/datasets/${dataset.id}`, "ready");
  const runs = [];
  for (const [type, block_size, seed] of [["char", 24, 91], ["word", 16, 23]] as const) {
    const tokeniser = await post("/api/tokenisers", { dataset_id: dataset.id, type, ...(type === "word" ? { vocab_size: 64 } : {}) });
    await wait(`/api/tokenisers/${tokeniser.id}`, "ready");
    const run = await post("/api/runs", { kind: "gpt", config: {
      dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 16,
      block_size, batch_size: 2, dropout: 0, steps: 2, checkpoint_interval: 2, snapshot_interval: 0,
      eval_interval: 1, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
      sample_prompt: "Cedar", warmup_steps: 0, seed, save_initial: true,
    } });
    await wait(`/api/runs/${run.id}`, "finished");
    const saved = await get(`/api/runs/${run.id}`);
    const metrics = await get(`/api/runs/${run.id}/metrics`);
    const losses = await get(`/api/runs/${run.id}/losses`);
    expect(metrics.evals.at(-1).sample_settings.prompt).toBe("Cedar");
    expect(losses.evals.every((row: object) => !("sample_settings" in row))).toBe(true);
    runs.push({ saved, metrics, losses });
  }
  const [a, b] = runs;
  const saveFiles = runs.flatMap(({ saved }) => saved.checkpoints.map((step: number) => join(dataDir, "runs", saved.id, "checkpoints", `step_${step}.pt`)));
  const hashes = () => Promise.all(saveFiles.map(async (path: string) => createHash("sha256").update(await readFile(path)).digest("hex")));
  const before = await hashes();
  await page.goto(`/runs/compare?ids=${a.saved.id},${b.saved.id}`);
  await expect(main.getByRole("note", { name: "Before you compare" })).toContainText("different tokenisers");
  await expect(main.getByText(/Each chart shows its own run’s observations/)).toBeVisible();
  const samples = main.getByRole("region", { name: "Samples", exact: true });
  await expect(samples).toContainText(a.losses.evals.at(-1).sample);
  await expect(samples).toContainText(b.losses.evals.at(-1).sample);
  await expect(samples).toContainText("The comparison records do not include generation settings");
  await capture("different-tokenisers-and-contexts", samples);
  for (const [index, sample] of (await samples.locator("pre").all()).entries()) {
    observations.push({ sample: index, geometry: await sample.evaluate(node => ({ text: node.textContent,
      colour: getComputedStyle(node).color, scrollTop: node.scrollTop, scrollHeight: node.scrollHeight, clientHeight: node.clientHeight })) });
    await sample.screenshot({ path: info.outputPath(`actual-sample-${index}.png`) });
  }
  await samples.getByRole("slider", { name: "Evaluation step" }).press("Home");
  await expect(samples).toContainText(a.losses.evals[0].sample);
  const beforeOpen = calls.length;
  await samples.getByRole("link", { name: "Open run details" }).first().press("Enter");
  // It opens the run page's Samples tile, where the recorded settings are.
  await expect(page).toHaveURL(`/runs/${a.saved.id}#samples`);
  await expect(main.getByText(/The evaluation drew 200 tokens at temperature 0.8 with seed/)).toBeVisible();
  expect(calls).toHaveLength(beforeOpen);
  const loss = main.getByRole("region", { name: "Loss", exact: true });
  await loss.getByRole("group", { name: /Loss against step: use/ }).press("Home");
  await expect(loss.getByTestId("chart-readout")).toContainText("No measurement at this step");
  await capture("starting-save-without-evaluation", loss);
  const metricRoute = `**/api/runs/${a.saved.id}/metrics`;
  await context.route(metricRoute, route => {
    const legacy = { ...a.metrics, evals: a.metrics.evals.map(({ sample_settings: _, ...row }: { sample_settings?: object }) => row) };
    return route.fulfill({ json: legacy });
  });
  await page.reload();
  await expect(main.getByTestId("sample-text")).toHaveText(a.metrics.evals.at(-1).sample);
  await expect(main.getByText(/The evaluation drew/)).toHaveCount(0);
  await capture("legacy-sample-settings-absent-controlled", main.getByTestId("sample-text").locator(".."));
  await context.unroute(metricRoute);

  const missing = saveFiles.filter((path: string) => path.includes(b.saved.id));
  for (const file of missing) await rename(file, file + ".review-hold");
  try {
    await page.goto(`/runs/compare?ids=${a.saved.id},${b.saved.id}`);
    await expect(main.getByText("No saved weights are available for this run.")).toBeVisible();
    await capture("saved-weights-absent-native", main.getByText("No saved weights are available for this run.").locator(".."));
  } finally { for (const file of missing) await rename(file + ".review-hold", file); }

  const listRoute = "**/api/runs";
  await context.route(listRoute, async route => {
    const native = await (await route.fetch()).json();
    return route.fulfill({ json: native.map((run: { id: string }) => run.id === a.saved.id ? { ...run, last_val_loss: 0 } : run.id === b.saved.id ? { ...run, last_val_loss: null } : run) });
  });
  await page.goto("/runs");
  const rowFor = (id: string) => main.locator("li, tr").filter({ has: page.locator(`a[href="/runs/${id}"]`) });
  await expect(rowFor(a.saved.id).getByText("0.000", { exact: true })).toBeVisible();
  await expect(rowFor(b.saved.id).getByText("none yet", { exact: true })).toBeVisible();
  await capture("zero-versus-missing-validation-controlled", main);
  await context.unroute(listRoute);

  const message = "  Cedar trail  ";
  await page.goto(`/chat?run=${a.saved.id}&step=2`);
  await page.getByText("Reply settings (optional)", { exact: true }).press("Enter");
  await main.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("4");
  await main.getByRole("spinbutton", { name: "Temperature", exact: true }).fill("0");
  await main.getByRole("checkbox", { name: "Measure native inference for new replies" }).check();
  await main.getByRole("textbox", { name: "Your message" }).fill(message);
  let wire = "";
  await page.route("**/api/chat", async route => {
    const response = await route.fetch(); wire = await response.text(); await route.fulfill({ response, body: wire });
  }, { times: 1 });
  await main.getByRole("button", { name: "Send", exact: true }).press("Enter");
  await expect(main.getByRole("button", { name: "Explain this reply" })).toBeVisible();
  const stream = wire.split("\n").filter(line => line.startsWith("data: ")).map(line => JSON.parse(line.slice(6)));
  const prompt = stream[0], done = stream.at(-1), events = stream.slice(1,-1);
  expect(done.done).toBe(true);
  expect(prompt.generation.run_id).toBe(a.saved.id); expect(prompt.generation.step).toBe(2);
  expect(done.measurement.complete).toBe(true);
  expect(done.measurement.generated_tokens).toBe(events.length);
  expect(done.measurement.prompt_tokens).toBe(prompt.ids.length);
  await main.getByText("Native inference measurements", { exact: true }).press("Enter");
  const measurement = main.getByRole("table", { name: "Native CPU reply" });
  await expect(measurement).toContainText(`${prompt.ids.length} prompt · ${events.length} generated`);
  const milliseconds = (value: number) => `${value.toLocaleString("en-GB", { maximumFractionDigits: 3 })} ms`;
  await expect(measurement.getByRole("row", { name: /Lab process CPU time/ })).toContainText(milliseconds(done.measurement.process_cpu_ms));
  await expect(measurement.getByRole("row", { name: /Elapsed reply work/ })).toContainText(milliseconds(done.measurement.reply_work_wall_ms));
  await main.getByText("Read the retained RSS samples", { exact: true }).press("Enter");
  const rss = main.getByRole("table", { name: "Resident memory samples from the lab server process" });
  await expect(rss).toContainText(done.measurement.samples[0].rss_bytes.toLocaleString("en-GB"));
  await capture("actual-native-inference-measurements", measurement.locator("../.."));
  await main.getByRole("button", { name: "Explain this reply" }).press("Enter");
  // Opening the explanation moves focus to its heading. Wait for that, as a keyboard
  // user would, before the next key press.
  await expect(main.getByRole("region", { name: "Inside this reply" }).getByRole("heading", { name: "Inside this reply" })).toBeFocused();
  await main.getByRole("button", { name: "Open this token in Explore", exact: true }).press("Enter");
  const recorded = main.getByRole("region", { name: "Recorded reply", exact: true });
  await expect(main.getByLabel("Exact original message")).toHaveJSProperty("textContent", message);
  await expect(main.getByLabel("Exact formatted prompt")).toHaveJSProperty("textContent", prompt.prompt);
  const reply = await main.getByLabel("Exact reply text").textContent();
  await recorded.getByText("Raw recorded choice and input", { exact: true }).press("Enter");
  await expect(recorded.getByText(prompt.generation.revision, { exact: true })).toBeVisible();
  await expect(recorded.getByLabel("Exact retained input IDs")).toHaveText(prompt.ids.slice(-prompt.window).join(" "));
  await capture("exact-original-reply", recorded);
  await page.goBack();
  await expect(main.getByRole("link", { name: "Open this token in Explore" })).toBeFocused();
  await main.getByText("Save reply as JSON", { exact: true }).press("Enter");
  await main.getByRole("checkbox", { name: "I understand this file contains the conversation" }).check();
  const downloading = page.waitForEvent("download");
  await main.getByRole("button", { name: "Download reply JSON", exact: true }).press("Enter");
  const downloaded = await downloading;
  const file = info.outputPath("actual-reply.json"); await downloaded.saveAs(file);
  const serial = JSON.parse(await readFile(file, "utf8"));
  expect(serial.runId).toBe(a.saved.id); expect(serial.step).toBe(2);
  const modelTurn = serial.turns.find((turn: { role: string }) => turn.role === "model");
  expect(modelTurn.reply.measurement).toEqual(done.measurement);
  const beforeRead = calls.length;
  await page.reload();
  await expect(main.getByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  await capture("reload-loses-tab-record", main);
  await page.clock.install();
  await main.getByText("Open a saved reply file", { exact: true }).press("Enter");
  await main.getByLabel("Reply JSON file", { exact: true }).setInputFiles(file);
  await main.getByRole("checkbox", { name: "I have permission to open and read this file" }).check();
  await main.getByRole("button", { name: "Open reply JSON", exact: true }).press("Enter");
  const imported = main.getByRole("region", { name: "Imported reply record" });
  await expect(imported.getByLabel("Exact reply text")).toHaveJSProperty("textContent", reply);
  await expect(imported).toContainText("Its contents have no server authentication");
  await imported.getByText("Native inference measurements", { exact: true }).press("Enter");
  await expect(imported).toContainText("These measurements came from the imported file.");
  await capture("imported-original-evidence", imported);
  expect(calls).toHaveLength(beforeRead);
  await page.clock.fastForward(15 * 60 * 1000 + 1);
  await expect(main.getByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  await capture("expired-tab-reply", main);
  expect(calls).toHaveLength(beforeRead);
  await main.getByText("Open a saved reply file", { exact: true }).press("Enter");
  const invalidFile = info.outputPath("invalid-reply.json");
  await writeFile(invalidFile, JSON.stringify({ format: "not-a-chat-reply", version: 1 }));
  await main.getByLabel("Reply JSON file", { exact: true }).setInputFiles(invalidFile);
  await main.getByRole("checkbox", { name: "I have permission to open and read this file" }).check();
  await main.getByRole("button", { name: "Open reply JSON", exact: true }).press("Enter");
  await expect(main.getByRole("alert")).toContainText("does not match the supported Chat reply schema");
  await capture("invalid-local-reply-file", main.getByRole("alert").locator(".."));
  expect(calls).toHaveLength(beforeRead);
  expect(calls.filter(call => call.path === "/api/chat")).toHaveLength(1);
  expect(await hashes()).toEqual(before);
  expect(faults).toEqual([]);
  expect(consoleErrors.filter(line => !/Failed to load resource:.*404/.test(line))).toEqual([]);
  await writeFile(info.outputPath("observations.json"), JSON.stringify({ observations, calls, faults, consoleErrors, runs, prompt, events, done, before, after: await hashes() }, null, 2));
});
