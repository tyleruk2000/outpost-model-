import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { TensorWindow } from "../web/src/features/microscope/tensors/tensorApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test("opens exact private tensor values, checkpoint differences, a download and AdamW moments", async ({ context, page, request, baseURL }, info) => {
  const lab = new URL(baseURL!);
  const problems: string[] = [];
  const tensorRequests: { path: string; body: Record<string, unknown> }[] = [];
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === lab.origin || (url.protocol === "blob:" && url.pathname.startsWith(lab.origin))) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => { if (["error", "warning"].includes(message.type())) problems.push(message.text()); });
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.startsWith("/api/model-tensors/")) tensorRequests.push({ path, body: outgoing.postDataJSON() });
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
    batch_size: 2, dropout: 0.2, steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "Estuary",
    warmup_steps: 0, seed: 71, save_initial: true,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");

  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const python = resolve("../server/.venv/bin/python");
  const native = JSON.parse(execFileSync(python, ["-c", [
    "import json, sys, torch",
    "from pathlib import Path",
    "root = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "values = {}",
    "for step, directory in ((0, 'checkpoints'), (2, 'snapshots'), (3, 'checkpoints')):",
    "    saved = torch.load(root / directory / f'step_{step}.pt', weights_only=True, map_location='cpu')",
    "    weights = saved['model']['tok_emb.weight']",
    "    values[step] = dict(a=weights[:8,:8].reshape(-1).tolist(), full=weights.double().std(unbiased=False).item())",
    "    if step == 3:",
    "        adam = saved['optimiser']",
    "        state = adam['state'][adam['param_groups'][0]['params'][0]]",
    "        values[step].update(counter=int(state['step'].item()), first=state['exp_avg'][:8,:8].reshape(-1).tolist())",
    "print(json.dumps(values))",
  ].join("\n"), data, run.id], { encoding: "utf8" })) as Record<string, { a: number[]; full: number; counter?: number; first?: number[] }>;

  await page.goto(`/microscope?run=${run.id}&step=0&compare=3`);
  await expect(page).toHaveTitle("Model microscope · Model lab");
  const consent = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(consent).not.toBeChecked();
  await page.getByRole("link", { name: "Saved tensors" }).press("Enter");
  await expect(page).toHaveURL(/view=tensors$/);
  await expect(page.getByRole("heading", { name: "Private saved tensors" })).toBeVisible();
  expect(tensorRequests).toHaveLength(0);
  await consent.press("Space");
  const panel = page.getByRole("region", { name: "Saved tensors", exact: true });
  await expect(panel.getByRole("combobox", { name: "Tensor", exact: true })).toHaveValue("tok_emb.weight");
  await expect(panel.getByText("Also saved as head.weight")).toBeVisible();
  await expect(panel.getByText("No moment arrays are saved yet.")).toBeVisible();
  expect(tensorRequests.map(value => value.path)).toEqual(["/api/model-tensors/catalogue"]);

  const nextWindow = () => page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-tensors/window");
  const ready = nextWindow();
  await panel.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const compared = await ready;
  expect(compared.ok(), await compared.text()).toBeTruthy();
  const paired: TensorWindow = await compared.json();
  expect(paired.primary.values).toEqual(native["0"]!.a);
  expect(paired.comparison?.values).toEqual(native["3"]!.a);
  expect(paired.difference?.values).toEqual(native["3"]!.a.map((value, index) => value - native["0"]!.a[index]!));
  expect(paired.primary.statistics.population_stddev).toBeCloseTo(native["0"]!.full, 14);
  const grid = panel.getByRole("group", { name: /A · saved step 0/ });
  await grid.press("ArrowRight");
  await expect(grid).toBeFocused();
  // tok_emb.weight rows are token IDs, so the readout names the save's piece for row 0 too.
  const readout = panel.getByRole("region", { name: "A · saved step 0" }).getByRole("status");
  await expect(readout).toContainText("Row 0 (");
  await expect(readout).toContainText(`), column 1 = ${native["0"]!.a[1]}`);
  const vocabulary = tensorRequests.find(value => value.path === "/api/model-tensors/vocabulary");
  expect(vocabulary?.body).toEqual({ primary: tensorRequests[0]?.body.primary });
  await expect(panel.getByText("Shared signed scale for A and B")).toBeVisible();
  await expect(panel.getByText("Signed difference scale for this window")).toBeVisible();

  const downloading = page.waitForEvent("download");
  await panel.getByRole("button", { name: "Download window", exact: true }).press("Enter");
  const download = await downloading;
  expect(download.suggestedFilename()).toBe("step-0-tok_emb.weight-weight.npz");
  const filename = info.outputPath(download.suggestedFilename());
  await download.saveAs(filename);
  const bundle = JSON.parse(execFileSync(python, ["-c", [
    "import json, numpy as np, sys",
    "with np.load(sys.argv[1], allow_pickle=False) as data:",
    "    print(json.dumps(dict(a=data['a'].ravel().tolist(), b=data['b'].ravel().tolist(),",
    "        delta=data['delta_b_minus_a'].ravel().tolist(), metadata=json.loads(data['metadata'].item()))))",
  ].join("\n"), filename], { encoding: "utf8" }));
  expect(bundle.a).toEqual(paired.primary.values);
  expect(bundle.b).toEqual(paired.comparison?.values);
  expect(bundle.delta).toEqual(paired.difference?.values);
  expect(bundle.metadata.primary.source).toEqual(paired.primary.source);
  expect(bundle.metadata.comparison.source).toEqual(paired.comparison?.source);
  expect(JSON.stringify(bundle.metadata)).not.toContain("Estuary");
  expect(JSON.stringify(bundle.metadata)).not.toContain(data);
  const choices = tensorRequests.find(value => value.path === "/api/model-tensors/window")?.body;
  expect(choices?.primary).toMatchObject({ step: 0, expected_revision: paired.primary.source.revision, confirm_private: true });
  expect(choices?.comparison).toMatchObject({ step: 3, expected_revision: paired.comparison?.source.revision, confirm_private: true });
  expect(tensorRequests.find(value => value.path === "/api/model-tensors/export")?.body).toEqual({ ...choices, format: "npz" });

  const paging = nextWindow();
  await panel.getByRole("button", { name: "Next rows" }).press("Enter");
  const paged: TensorWindow = await (await paging).json();
  expect(paged.window).toEqual({ row: 8, column: 0, rows: 8, columns: 8 });
  await expect(panel.getByText("Rows 8–15, columns 0–7")).toBeVisible();
  const returning = nextWindow();
  await panel.getByRole("button", { name: "Previous rows" }).press("Enter");
  await returning;
  await expect(panel.getByText("Rows 0–7, columns 0–7")).toBeVisible();

  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await panel.locator(".tensor-readout").evaluate(element => {
        element.scrollIntoView({ block: "start" });
        const header = document.querySelector(".shell__header")?.getBoundingClientRect().height ?? 0;
        window.scrollBy(0, -(header + 12));
      });
      const path = info.outputPath(`saved-tensors-${width}-${theme.toLowerCase()}.png`);
      const clip = await page.getByRole("main").evaluate(main => {
        const rect = main.getBoundingClientRect();
        const header = document.querySelector(".shell__header")?.getBoundingClientRect();
        const y = Math.max(0, Math.ceil(rect.top), Math.ceil(header?.bottom ?? 0));
        const x = Math.max(0, Math.ceil(rect.left));
        return { x, y, width: Math.floor(Math.min(window.innerWidth - x, rect.width)), height: window.innerHeight - y };
      });
      await page.screenshot({ path, clip });
      await info.attach(`Tensors ${width} ${theme}`, { path, contentType: "image/png" });
      if (width === 390) {
        const summary = panel.locator("summary").filter({ hasText: /^Exact window values$/ });
        await summary.press("Enter");
        const table = panel.getByRole("region", { name: "Exact window values", exact: true });
        const widths = await table.evaluate(element => ({
          viewport: document.documentElement.clientWidth, document: document.documentElement.scrollWidth,
          client: element.clientWidth, scroll: element.scrollWidth,
          details: element.parentElement?.clientWidth, panel: element.closest(".tensor-panel")?.clientWidth,
        }));
        expect(widths.document, JSON.stringify(widths)).toBeLessThanOrEqual(width);
        expect(widths.scroll, JSON.stringify(widths)).toBeGreaterThan(widths.client);
        await expect(table).toHaveAttribute("tabindex", "0");
        await table.press("ArrowRight");
        await expect.poll(() => table.evaluate(element => element.scrollLeft)).toBeGreaterThan(0);
        await expect(table.getByRole("row")).toHaveCount(65);
        await summary.press("Enter");
      }
    }
  }

  await page.getByRole("combobox", { name: "Compare with" }).selectOption("2");
  await expect(grid).toHaveCount(0);
  await expect(panel.getByRole("combobox", { name: "Tensor", exact: true })).toBeVisible();
  const snapshotReady = nextWindow();
  await panel.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const snapshot: TensorWindow = await (await snapshotReady).json();
  expect(snapshot.comparison?.source.format).toBe("snapshot");
  expect(snapshot.comparison?.values).toEqual(native["2"]!.a);

  await page.getByRole("combobox", { name: "Saved step", exact: true }).selectOption("3");
  await expect(panel.getByText("No moment arrays are saved yet.")).toHaveCount(0);
  await panel.getByRole("combobox", { name: "Array", exact: true }).selectOption("first_moment");
  await expect(panel.getByText(/saves an AdamW counter of 3/)).toBeVisible();
  const momentReady = nextWindow();
  await panel.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const moment: TensorWindow = await (await momentReady).json();
  expect(moment.primary.values).toEqual(native["3"]!.first);
  expect(moment.primary.optimiser_step).toBe(native["3"]!.counter);
  expect(moment.comparison).toBeNull();
  const help = panel.getByText("How the lab reads these numbers", { exact: true });
  await help.press("Enter");
  await expect(panel.getByRole("link", { name: "Inspect saved numbers from the terminal" }))
    .toHaveAttribute("href", "/guides/inspect-model-numbers");
  await consent.press("Space");
  await expect(panel.getByRole("group", { name: /A · saved step 3/ })).toHaveCount(0);
  expect(problems).toEqual([]);
  writeFileSync(info.outputPath("tensor-browser-proof.json"), JSON.stringify({ native, paired, snapshot, moment, tensorRequests }, null, 2));
});
