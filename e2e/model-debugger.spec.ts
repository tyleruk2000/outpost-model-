import { expect, test, type Locator, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { CapturedStep } from "../web/src/features/microscope/debugger/debuggerApi";

async function waitForDebuggerSave(page: Page, panel: Locator, step: number) {
  const ready = panel.getByText(`This capture uses the primary saved step ${step}.`);
  const error = page.getByRole("alert").filter({ has: page.locator("code") });
  for (let attempt = 0; attempt < 3; attempt++) {
    await expect(ready.or(error).first()).toBeVisible();
    if (await ready.isVisible()) return;
    expect(await error.locator("code").textContent()).toBe("model_state_busy");
    await page.getByRole("button", { name: "Try selected save again", exact: true }).press("Enter");
  }
  await expect(ready).toBeVisible();
}

test("captures a real mature private CPU update and replays every stage locally with the keyboard", async ({ context, page, request, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const problems: string[] = [];
  const observationRequests: string[] = [];
  const observationConflicts: Promise<string | undefined>[] = [];
  let reportedConflicts = 0;
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("response", response => {
    if (response.status() === 409 && response.url().endsWith("/model-state")) {
      observationConflicts.push(response.json().then(body => body?.error?.code, () => undefined));
    }
  });
  page.on("console", message => {
    if (!["error", "warning"].includes(message.type())) return;
    if (message.location().url.endsWith("/model-state") &&
        /^Failed to load resource: the server responded with a status of 409\b/.test(message.text())) {
      reportedConflicts++;
    } else {
      problems.push(message.text());
    }
  });
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.startsWith("/api/model-debugger/") || path.endsWith("/model-state")) observationRequests.push(path);
  });

  const authored = Array.from({ length: 28 }, (_, index) =>
    `Estuary reading ${index}. Green reeds bend in the wind. A brass gauge marks high water.`).join("\n");
  const saved = await request.post("/api/datasets", { data: { name: "Authored private estuary notes", private: true,
    sources: [{ type: "text", title: "Estuary exercise", text: authored }] } });
  expect(saved.ok()).toBeTruthy();
  const dataset: DatasetInfo = await saved.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32, block_size: 16,
    batch_size: 2, dropout: 0.25, steps: 3, checkpoint_interval: 1, eval_interval: 1,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 0.07, sampling: "random", sample_prompt: "Estuary",
    warmup_steps: 2, seed: 71, save_initial: true,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/microscope?run=${run.id}&step=1&compare=3`);
  const accept = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(accept).not.toBeChecked();
  await page.getByRole("link", { name: "Training debugger" }).press("Enter");
  await expect(page).toHaveURL(/view=debugger$/);
  await expect(page.getByRole("heading", { name: "Private training debugger" })).toBeVisible();
  expect(observationRequests).toHaveLength(0);
  await accept.press("Space");
  const panel = page.getByRole("region", { name: "Training debugger", exact: true });
  await waitForDebuggerSave(page, panel, 1);
  await expect(panel.getByRole("button", { name: "Capture next update", exact: true })).toBeVisible();
  expect(observationRequests.filter(path => path.includes("/model-debugger/"))).toHaveLength(0);

  const ready = page.waitForResponse(async response => {
    if (!response.url().endsWith("/api/model-debugger/status") || !response.ok()) return false;
    return (await response.json()).phase === "ready";
  });
  await panel.getByRole("button", { name: "Capture next update", exact: true }).press("Enter");
  const response = await ready;
  expect(response.headers()["cache-control"]).toBe("no-store");
  const { capture }: { capture: CapturedStep } = await response.json();
  expect(capture.record.source.run_id).toBe(run.id);
  expect(capture.record.source.step).toBe(1);
  expect(capture.record.update).toBe(2);
  expect(capture.record.state_policy).toBe("saved_cpu_dropout_rng");
  expect(capture.record.prepare.batch.inputs).toHaveLength(2);
  expect(capture.record.prepare.batch.inputs[0]).toHaveLength(16);
  expect(capture.record.optimiser.learning_rate).toBe(0.003);
  expect(capture.record.optimiser.before?.step).toBe(1);
  expect(capture.record.optimiser.after?.step).toBe(2);
  expect(capture.record.gradient.clipped).toBe(true);
  expect(capture.record.weights.delta.some(value => value !== 0)).toBe(true);
  expect(capture.record.loss.per_position[0]![0]).toBeCloseTo(-Math.log(capture.record.prediction.target_probability), 5);
  const replay = panel.getByRole("region", { name: "Training capture replay" });
  await expect(replay.getByText("Training dropout used the recorded CPU random state.", { exact: false })).toBeVisible();
  const requestsAfterCapture = [...observationRequests];
  const names = ["Prepare the batch", "Read the embeddings", "Run the transformer", "Score the next token",
    "Measure the loss", "Backpropagate gradients", "Apply AdamW", "Compare the weights", "Check the same input"];
  for (const [index, name] of names.entries()) {
    if (index > 0) await replay.getByRole("button", { name: "Next stage" }).press("Enter");
    await expect(replay.getByRole("heading", { name, exact: true })).toBeVisible();
    if (index === 3) await expect(replay.getByRole("meter", { name: new RegExp(`^Probability for ID ${capture.record.prediction.target}, piece `) }))
      .toHaveAttribute("value", String(capture.record.prediction.target_probability));
    if (index === 5) {
      const gradient = replay.getByRole("group", { name: "Gradient before clipping" });
      await gradient.press("ArrowRight");
      await expect(gradient).toBeFocused();
      const readout = await gradient.getAttribute("aria-describedby");
      await expect(replay.locator(`[id=${JSON.stringify(readout)}]`)).toContainText(String(capture.record.gradient.before?.[1]));
    }
  }

  await expect(replay.getByText("The earlier training loss includes dropout.", { exact: false })).toBeVisible();
  await replay.getByRole("button", { name: "Previous stage" }).press("Enter");
  await expect(replay.getByRole("group", { name: "Weight differences" })).toBeVisible();
  const frame = replay.getByRole("region", { name: "Compare the weights" });
  for (const [width, height, theme, filename] of [
    [1440, 1000, "light", "debugger-weights-light.png"],
    [1440, 1000, "dark", "debugger-weights-dark-1440.png"],
    [390, 844, "dark", "debugger-weights-dark-390.png"],
    [390, 844, "light", "debugger-weights-light-390.png"],
  ] as const) {
    await page.setViewportSize({ width, height });
    await page.evaluate(theme => {
      document.documentElement.setAttribute("data-theme", theme);
      return new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    }, theme);
    await frame.screenshot({ path: info.outputPath(filename), animations: "disabled" });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
  }
  const sourceDetails = replay.getByText("Captured data and source", { exact: true });
  await sourceDetails.press("Enter");
  await expect(replay.getByText(capture.checksum, { exact: true })).toBeVisible();
  const raw = replay.getByLabel("Captured frame data");
  const original = await raw.textContent();
  expect(JSON.parse(original!)).toEqual(capture);
  await replay.getByRole("button", { name: "Replay", exact: true }).press("Enter");
  await expect(replay.getByRole("heading", { name: "Read the embeddings", exact: true })).toBeVisible();
  await replay.getByRole("button", { name: "Pause replay" }).press("Enter");
  await expect(raw).toHaveText(original!);
  expect(observationRequests).toEqual(requestsAfterCapture);

  const anotherReady = page.waitForResponse(async response => {
    if (!response.url().endsWith("/api/model-debugger/status") || !response.ok()) return false;
    return (await response.json()).phase === "ready";
  });
  await panel.getByRole("button", { name: "Run a new capture", exact: true }).press("Enter");
  const another = await (await anotherReady).json();
  expect(another.capture.checksum).toBe(capture.checksum);
  expect(observationRequests.filter(path => path === "/api/model-debugger/start")).toHaveLength(2);
  await expect(replay.getByRole("heading", { name: "Prepare the batch", exact: true })).toBeVisible();
  await page.getByRole("combobox", { name: "Saved step", exact: true }).selectOption("2");
  await expect(replay).toHaveCount(0);
  await waitForDebuggerSave(page, panel, 2);
  await accept.press("Space");
  await expect(replay).toHaveCount(0);
  await expect(page.getByText(capture.checksum, { exact: true })).toHaveCount(0);
  // Chromium reports these HTTP responses as console errors too. Each excluded
  // console message needs an actual named busy response from the save endpoint.
  const conflicts = await Promise.all(observationConflicts);
  expect(conflicts.every(code => code === "model_state_busy")).toBe(true);
  expect(reportedConflicts).toBeLessThanOrEqual(conflicts.length);
  expect(problems).toEqual([]);
});
