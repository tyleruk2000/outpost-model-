import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type BrowserContext, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { TargetData } from "../web/src/features/microscope/targets/targetsApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const endpoint = "/api/model-targets/read";
const title = "Training data and targets";

async function makeRun(request: APIRequestContext, privateData: boolean) {
  const texts = ["Buoy seven drifts by the tide. Black birds fly north.", "A brass gauge marks the shallows. Blue rope dries on deck."]
    .map(note => Array.from({ length: 22 }, (_, index) => `${note} Log ${index}.`).join("\n"));
  const created = await request.post("/api/datasets", { data: {
    name: privateData ? "Authored private harbour exercise" : "Authored public harbour exercise",
    private: privateData, sources: texts.map((text, index) => ({ type: "text", title: `Harbour note ${index}`, text })),
  } });
  expect(created.ok(), await created.text()).toBeTruthy();
  const dataset: DatasetInfo = await created.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16, block_size: 32,
    batch_size: 6, dropout: 0, steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "Buoy",
    warmup_steps: 0, seed: 71, save_initial: true, use_causal_mask: !privateData,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return { run, dataset, tokeniser, text: texts[0]! };
}

async function guard(context: BrowserContext, page: Page, baseURL: string) {
  const local = new URL(baseURL).origin;
  const problems: string[] = [];
  const reads: Record<string, unknown>[] = [];
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === local) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => {
    if (["error", "warning"].includes(message.type()) && !/Failed to load resource:.*422/.test(message.text())) {
      problems.push(message.text());
    }
  });
  page.on("request", request => {
    if (new URL(request.url()).pathname === endpoint) reads.push(request.postDataJSON());
  });
  const wait = () => page.waitForResponse(response => new URL(response.url()).pathname === endpoint);
  return { wait, reads, problems };
}

test("private authored training data requires consent and preserves the real mask-off build", async ({ context, page, request, baseURL }) => {
  const { run, text } = await makeRun(request, true);
  const { wait, reads, problems } = await guard(context, page, baseURL!);
  await page.goto(`/microscope?run=${run.id}&step=0&view=targets`);
  await expect(page).toHaveTitle("Model microscope · Model lab");
  const consent = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(consent).not.toBeChecked();
  await expect(page.getByRole("button", { name: "Read excerpt", exact: true })).toHaveCount(0);
  expect(reads).toHaveLength(0);
  await consent.press("Space");
  const panel = page.getByRole("region", { name: title });
  await expect(panel.getByRole("button", { name: "Read excerpt", exact: true })).toBeVisible();
  expect(reads).toHaveLength(0);

  const waiting = wait();
  await panel.getByRole("button", { name: "Read excerpt", exact: true }).press("Enter");
  const reply = await waiting;
  expect(reply.ok(), await reply.text()).toBeTruthy();
  const evidence: TargetData = await reply.json();
  expect(evidence.excerpt?.text).toBe(text.slice(0, 96));
  expect(evidence.mask.enabled).toBe(false);
  await expect(panel.getByText("Causal mask off · later inputs are also visible")).toBeVisible();
  await expect(panel.getByText("Position 0 can read input positions 0–11.")).toBeVisible();
  await expect(page).toHaveURL(new RegExp(`run=${run.id}&step=0&view=targets$`));
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage, ...sessionStorage }))).not.toContain("Buoy seven");
  await consent.press("Space");
  await expect(panel).toHaveCount(0);
  await expect(page.getByText("Causal mask off · later inputs are also visible")).toHaveCount(0);
  expect(problems).toEqual([]);
});

test("real saved steps show native shifted batches, a snapshot window and accessible public screenshots", async ({
  context, page, request, baseURL,
}, info) => {
  const { run, dataset, tokeniser } = await makeRun(request, false);
  const { wait, reads, problems } = await guard(context, page, baseURL!);
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const python = resolve("../server/.venv/bin/python");
  const native = JSON.parse(execFileSync(python, ["-c", [
    "import json, sys, torch",
    "from pathlib import Path",
    "from modellab.datasets.encoded import token_source",
    "from modellab.training.loop import get_batch",
    "data, run, dataset, tokeniser = sys.argv[1:]",
    "path = Path(data) / 'runs' / run / 'checkpoints' / 'step_0.pt'",
    "saved = torch.load(path, weights_only=True, map_location='cpu')",
    "source = token_source(Path(data), dataset, tokeniser, 'train')",
    "try:",
    "    starts = torch.randint(0, len(source) - 32, (6,), generator=torch.Generator().set_state(saved['batch_rng']))",
    "    inputs, targets = get_batch(source, 6, 32, torch.Generator().set_state(saved['batch_rng']))",
    "    print(json.dumps(dict(starts=starts.tolist(), inputs=inputs.tolist(), targets=targets.tolist(), tokens=len(source))))",
    "finally:",
    "    source.close()",
  ].join("\n"), data, run.id, dataset.id, tokeniser.id], {
    encoding: "utf8", env: { ...process.env, PYTHONPATH: resolve("../server") },
  })) as { starts: number[]; inputs: number[][]; targets: number[][]; tokens: number };

  // The page reads the saved step as it opens, and the server reads one saved model at a
  // time. Opening the targets view starts a new read; pressed while the first is still
  // being answered (a loaded computer, lab-44b), it was answered 409 model_state_busy and
  // retried, and the browser logged the 409. Wait for the first read, as a person would.
  const opened = page.waitForResponse(response => /\/api\/runs\/[0-9a-f]+\/model-state$/.test(new URL(response.url()).pathname));
  await page.goto(`/microscope?run=${run.id}&step=0`);
  expect((await opened).ok()).toBeTruthy();
  await page.getByRole("link", { name: title }).press("Enter");
  const panel = page.getByRole("region", { name: title });
  await expect(panel.getByRole("heading", { name: "Choose the data to read" })).toBeVisible();
  expect(reads).toHaveLength(0);
  const mode = panel.getByRole("combobox", { name: "Data to inspect" });
  const stream = panel.getByRole("combobox", { name: "Read from the stream" });
  await mode.selectOption("stream");
  await stream.selectOption("next_batch");
  const initial = wait();
  await panel.getByRole("button", { name: "Reproduce next batch", exact: true }).press("Enter");
  await expect(panel.getByText("Checking recorded input files…")).toBeVisible();
  const first = await initial;
  expect(first.ok(), await first.text()).toBeTruthy();
  const next: TargetData = await first.json();
  expect(next.saved_shape).toEqual([6, 32]);
  expect(next.shown_shape).toEqual([4, 24]);
  expect(next.rows.map(row => row.stream_start)).toEqual(native.starts.slice(0, 4));
  expect(next.rows.map(row => row.inputs)).toEqual(native.inputs.slice(0, 4).map(row => row.slice(0, 24)));
  expect(next.rows.map(row => row.targets)).toEqual(native.targets.slice(0, 4).map(row => row.slice(0, 24)));
  await info.attach("Native batch comparison", { contentType: "application/json",
    body: JSON.stringify({ native, observed: next }, null, 2) });
  await expect(panel.getByRole("heading", { name: "Batch for update 1" })).toBeVisible();
  const pos = panel.getByRole("button", { name: "Prediction at position 0", exact: true });
  await pos.focus();
  await pos.press("ArrowRight");
  await expect(panel.getByRole("button", { name: "Prediction at position 1", exact: true })).toBeFocused();
  await expect(panel.getByText("Position 1 can read input positions 0–1.")).toBeVisible();
  await panel.getByRole("button", { name: "Row 1", exact: true }).press("Enter");
  await expect(panel.getByRole("button", { name: "Row 1", exact: true })).toHaveAttribute("aria-pressed", "true");
  await panel.getByRole("button", { name: "Next prediction" }).press("Enter");
  await panel.getByRole("button", { name: "Next prediction" }).press("Enter");
  await expect(panel.getByText("Position 2 can read input positions 0–2.")).toBeVisible();

  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      const filename = info.outputPath(`training-targets-${width}-${theme.toLowerCase()}.png`);
      await panel.locator(".targets-readout").screenshot({ path: filename, animations: "disabled" });
      await info.attach(`Training targets ${width} ${theme}`, { path: filename, contentType: "image/png" });
    }
  }

  const paged = wait();
  await panel.getByRole("button", { name: "Next input positions" }).press("Enter");
  const later: TargetData = await (await paged).json();
  expect(later.rows[0]?.inputs).toEqual(native.inputs[0]?.slice(24));
  expect(later.rows[0]?.targets).toEqual(native.targets[0]?.slice(24));
  await expect(panel.getByText("24 readable inputs are outside this displayed window.")).toBeVisible();
  const rows = wait();
  await panel.getByRole("button", { name: "Next batch rows" }).press("Enter");
  const final: TargetData = await (await rows).json();
  expect(final.rows.map(row => row.batch_row)).toEqual([4, 5]);
  expect(final.rows.map(row => row.targets)).toEqual(native.targets.slice(4).map(row => row.slice(24)));
  await panel.getByText("Causal access matrix").press("Enter");
  await expect(panel.getByRole("table", { name: "Input access by prediction position" })).toBeVisible();
  await panel.getByText("Exact IDs and shapes").press("Enter");
  await expect(panel.getByRole("table", { name: "Exact input and target IDs" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await page.getByRole("combobox", { name: "Saved step" }).selectOption("2");
  await expect(panel.getByRole("heading", { name: "Batch for update 1" })).toHaveCount(0);
  await mode.selectOption("stream");
  await stream.selectOption("next_batch");
  await panel.getByRole("button", { name: "Reproduce next batch", exact: true }).press("Enter");
  await expect(panel.getByText(/This weights-only snapshot has no saved batch generator/)).toBeVisible();
  await panel.getByRole("button", { name: "Select a stream window" }).press("Enter");
  await panel.getByRole("button", { name: "Read stream window", exact: true }).press("Enter");
  await expect(panel.getByText(/verified stored IDs/)).toBeVisible();

  await page.getByRole("combobox", { name: "Saved step" }).selectOption("3");
  await expect(panel.getByText(/verified stored IDs/)).toHaveCount(0);
  await panel.getByRole("spinbutton", { name: "Characters", exact: true }).fill("1");
  await panel.getByRole("button", { name: "Read excerpt", exact: true }).press("Enter");
  await expect(panel.getByRole("heading", { name: "No next token in this selection" })).toBeVisible();
  await mode.selectOption("stream");
  await panel.getByRole("spinbutton", { name: "First token offset" }).fill(String(native.tokens + 1));
  await panel.getByRole("button", { name: "Read stream window", exact: true }).press("Enter");
  await expect(panel.getByRole("alert")).toContainText("The requested position is outside the saved data.");
  expect(problems).toEqual([]);
});
