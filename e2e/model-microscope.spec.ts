import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";
import type { ModelManifest } from "../web/src/features/microscope/modelState";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser } from "./helpers/records";

for (const isPrivate of [false, true]) test(`follows real saved ${isPrivate ? "private " : ""}GPT weights through the model microscope`, async ({ context, page, request, baseURL }, info) => {
  const lab = new URL(baseURL!);
  const errors: string[] = [];
  const modelReads: { step: number; confirm_private: boolean }[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === lab.origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (["error", "warning"].includes(message.type())) errors.push(message.text()); });
  page.on("request", outgoing => {
    if (outgoing.method() === "POST" && new URL(outgoing.url()).pathname.endsWith("/model-state")) {
      modelReads.push(outgoing.postDataJSON());
    }
  });

  await page.goto("/microscope");
  await expect(page).toHaveTitle("Model microscope · Model lab");
  // With no run in the address the microscope opens the newest saved GPT, or, with none,
  // offers training (changed on purpose: it no longer looks empty when a run exists).
  await expect(page.getByRole("link", { name: "Train a model" }).or(page.getByRole("combobox", { name: "Training run" })).first()).toBeVisible();
  // Opening the newest saved run reads that run's saved state (a run an earlier test made);
  // this test counts only the reads of its own run from here on.
  await page.waitForLoadState("networkidle");
  modelReads.length = 0;

  const text = Array.from({ length: 24 }, (_, index) =>
    `Harbour note ${index}. The oar slips into the water. Two gulls turn over the boats.`).join("\n");
  const datasetName = isPrivate ? "Authored private harbour notebook" : "Authored harbour notebook";
  const dataset = await createDataset(request, {
    name: datasetName, private: isPrivate, sources: [{ type: "text", title: "Harbour notes", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });

  const config = new URLSearchParams({
    dataset_id: dataset.id, tokeniser_id: tokeniser.id,
    device: "cpu", n_layer: "1", n_head: "2", n_embd: "32", block_size: "16", batch_size: "2", dropout: "0.35",
    steps: "3", checkpoint_interval: "3", snapshot_interval: "2", eval_interval: "3", warmup_steps: "0", seed: "71",
  });
  await page.goto(`/train?${config}`);
  await expect(page.getByRole("link", { name: "Open Model microscope" })).toHaveAttribute("href", "/microscope");
  await expect(page.getByRole("checkbox", { name: "Save starting weights" })).toBeChecked();
  const admitted = page.waitForResponse(response => new URL(response.url()).pathname === "/api/runs" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Start training", exact: true }).press("Enter");
  const started = await admitted;
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  expect(run.config).toMatchObject({ save_initial: true, device: "cpu", trained_on: { dataset_private: isPrivate } });
  await expect(page).toHaveURL(new RegExp(`/runs/${run.id}$`));
  await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
  const finished: RunInfo = await (await request.get(`/api/runs/${run.id}`)).json();
  expect(finished.checkpoints).toEqual([0, 3]);
  expect(finished.snapshots).toEqual([2]);

  const modelStateRoute = `/api/runs/${run.id}/model-state`;
  if (isPrivate) {
    const refused = await request.post(modelStateRoute, { data: { step: 0, confirm_private: false } });
    expect(refused.status()).toBe(403);
    expect(refused.headers()["cache-control"]).toBe("no-store");
    expect(await refused.json()).toMatchObject({ error: { code: "private_training_data" } });
  }

  // Read the fixture's native CPU tensors independently of the model-state route.
  const labData = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const native = JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "from pathlib import Path",
    "import hashlib, json, sys, torch",
    "run = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "rows = []",
    "for step, format in ((0, 'checkpoint'), (2, 'snapshot'), (3, 'checkpoint')):",
    "    path = run / (format + 's') / f'step_{step}.pt'",
    "    saved = torch.load(path, weights_only=True, map_location='cpu')",
    "    weights = {tensor.data_ptr(): tensor for tensor in saved['model'].values()}",
    "    assert all(tensor.dtype == torch.float32 for tensor in weights.values())",
    "    rows.append(dict(step=saved['step'], format=format, size=path.stat().st_size,",
    "        count=sum(tensor.numel() for tensor in weights.values()), values=saved['model']['tok_emb.weight'][0, :3].tolist(),",
    "        tokeniser_sha=hashlib.sha256(saved['tokeniser_bytes']).hexdigest(), vocab=saved['config']['vocab_size']))",
    "print(json.dumps(rows))",
  ].join("\n"), labData, run.id], { encoding: "utf8" })) as {
    step: number; format: string; size: number; count: number; values: number[]; tokeniser_sha: string; vocab: number;
  }[];
  expect(native.map(row => row.step)).toEqual([0, 2, 3]);
  expect(native[0]!.values).not.toEqual(native[2]!.values);

  const manifests: ModelManifest[] = [];
  for (const expected of native) {
    const observed = await request.post(modelStateRoute, { data: { step: expected.step, confirm_private: isPrivate } });
    expect(observed.ok(), await observed.text()).toBeTruthy();
    expect(observed.headers()["cache-control"]).toBe("no-store");
    const manifest: ModelManifest = await observed.json();
    expect(manifest).toMatchObject({
      run_id: run.id, step: expected.step, format: expected.format, file_bytes: expected.size,
      architecture: { parameter_count: expected.count, parameter_bytes: expected.count * 4, vocab_size: expected.vocab },
      tokeniser: { id: tokeniser.id, type: "char", sha256: expected.tokeniser_sha },
      settings: { seed: 71 },
    });
    manifests.push(manifest);
  }

  const initialLink = page.getByRole("link", { name: "Open step 0 in Model microscope" });
  await initialLink.press("Enter");
  await expect(page).toHaveTitle("Model microscope · Model lab");
  await expect(page).toHaveURL(new RegExp(`/microscope\\?run=${run.id}&step=0$`));
  const summary = page.getByRole("region", { name: "Saved model state" });
  const count = (value: number) => value.toLocaleString("en-GB");
  if (isPrivate) {
    const consent = page.getByRole("checkbox", { name: "Use this private model" });
    await expect(consent).not.toBeChecked();
    await expect(consent).toHaveAccessibleDescription(
      // The run's own warning, then the consent's explanation from the controls registry.
      `This run uses the private dataset “${datasetName}”. Any weights trained on it may retain parts of its writing. `
        + "Confirms that you want to use a model trained on a dataset marked private, which may repeat parts of that writing word for word. "
        + "Until it is ticked, the screen sends no request to that model.",
    );
    await expect(summary).toHaveCount(0);
    expect(modelReads).toEqual([]);
    const consentPath = info.outputPath("model-microscope-private-consent.png");
    await page.locator(".private-writing").screenshot({ path: consentPath });
    await info.attach("model-microscope-private-consent", { path: consentPath, contentType: "image/png" });
    await consent.press("Space");
    await expect(consent).toBeChecked();
  }
  await expect(summary.getByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
  await expect(summary.getByText(`${count(native[0]!.size)} bytes`)).toBeVisible();
  await expect(summary.getByText(count(native[0]!.count), { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Read the text in its dataset" })).toHaveAttribute("href", `/datasets/${dataset.id}`);

  const savedText = page.getByRole("tab", { name: "Saved text" });
  await savedText.focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Tokeniser" })).toBeFocused();
  await expect(page.getByRole("tabpanel", { name: "Tokeniser" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Open tokeniser catalogue entry" })).toHaveAttribute("href", `/tokenisers/${tokeniser.id}`);
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  const embeddings = page.getByRole("tab", { name: "Embeddings" });
  await expect(embeddings).toBeFocused();
  const embeddingLesson = page.getByRole("tabpanel", { name: "Embeddings" });
  await expect(embeddingLesson).toBeVisible();
  await expect(embeddingLesson.getByText(new RegExp(`The token table has ${native[0]!.vocab} rows with 32 values each`))).toBeVisible();

  await page.getByRole("combobox", { name: "Compare with" }).selectOption("2");
  const comparison = page.getByRole("table", { name: "Saved state comparison" });
  await expect(comparison.getByRole("cell", { name: "Weights-only snapshot" })).toBeVisible();
  await expect(comparison.getByRole("cell", { name: `${count(native[1]!.size)} bytes` })).toBeVisible();
  await page.getByRole("combobox", { name: "Compare with" }).selectOption("3");
  await expect(comparison.getByRole("columnheader", { name: "Finished model — saved step 3" })).toBeVisible();
  await expect(comparison.getByRole("cell", { name: `${count(native[2]!.size)} bytes` })).toBeVisible();
  await page.goBack();
  await expect(comparison.getByRole("cell", { name: "Weights-only snapshot" })).toBeVisible();
  await page.goForward();
  await expect(comparison.getByRole("columnheader", { name: "Finished model — saved step 3" })).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Saved step" })).toHaveValue("0");

  const raw = page.getByText("Raw manifest for step 0", { exact: true });
  await raw.press("Enter");
  const reference = raw.locator("..").locator("pre");
  await expect(reference).toBeVisible();
  expect(JSON.parse((await reference.textContent())!)).toEqual(manifests[0]);
  await raw.press("Enter");
  await expect(reference).toBeHidden();
  expect(Array.from(new URL(page.url()).searchParams.keys()).sort()).toEqual(["compare", "panel", "run", "step"]);
  expect([...new Set(modelReads.map(read => read.step))]).toEqual([0, 2, 3]);
  expect(modelReads.every(read => read.confirm_private === isPrivate)).toBe(true);

  // The reading mode joins the stage in the address; switching reads nothing again and keeps the stage and focus.
  const readsBeforeModes = modelReads.length;
  const explore = page.getByRole("group", { name: "How to read this model" }).getByRole("button", { name: "Explore" });
  await explore.focus();
  await page.keyboard.press("Enter");
  await expect(explore).toHaveAttribute("aria-pressed", "true");
  await expect(explore).toBeFocused();
  await expect.poll(() => new URL(page.url()).searchParams.get("mode")).toBe("explore");
  expect(new URL(page.url()).searchParams.get("panel")).toBe("embeddings");
  await expect(page.getByRole("heading", { name: "Embeddings in this model" })).toBeVisible();
  const learn = page.getByRole("group", { name: "How to read this model" }).getByRole("button", { name: "Learn" });
  await learn.press("Enter");
  await expect.poll(() => new URL(page.url()).searchParams.get("mode")).toBeNull();
  const order = page.getByRole("navigation", { name: "Stages in order" });
  await order.getByRole("button", { name: "Next stage: Transformer layers" }).press("Enter");
  await expect.poll(() => new URL(page.url()).searchParams.get("panel")).toBe("layers");
  await expect(order.getByRole("button", { name: "Next stage: Predictions" })).toBeFocused();
  await order.getByRole("button", { name: "Previous stage: Embeddings" }).press("Enter");
  await expect.poll(() => new URL(page.url()).searchParams.get("panel")).toBe("embeddings");
  expect(modelReads.length).toBe(readsBeforeModes);

  const observationPath = info.outputPath("actual-saved-step-observations.json");
  writeFileSync(observationPath, JSON.stringify({ native, manifests }, null, 2) + "\n");
  await info.attach("actual-saved-step-observations", { path: observationPath, contentType: "application/json" });
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await noPageOverflow(page, width);
      if (width === 390) {
        const scroll = page.getByRole("region", { name: "Saved state comparison" });
        await expect(scroll).toHaveAttribute("tabindex", "0");
        await scroll.focus();
        await page.keyboard.press("ArrowRight");
        await expect.poll(() => scroll.evaluate(element => element.scrollLeft)).toBeGreaterThan(0);
      }
      const frame = await page.getByRole("main").evaluate((main, narrow) => {
        if (narrow) main.querySelector(".microscope-flow")?.scrollIntoView({ block: "start" });
        else window.scrollTo(0, 0);
        const rect = main.getBoundingClientRect();
        // Capture the workspace, without the host address or disposable folder in the shared shell.
        const y = Math.max(0, Math.ceil(rect.top));
        return { x: Math.ceil(rect.left), y, width: Math.floor(rect.width), height: Math.floor(window.innerHeight - y) };
      }, width === 390);
      const name = `model-microscope-${width}-${theme.toLowerCase()}`;
      const path = info.outputPath(`${name}.png`);
      await page.screenshot({ path, clip: frame });
      await info.attach(name, { path, contentType: "image/png" });
    }
  }

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole("link", { name: "Open step 0 in Explore", exact: true }).click();
  await expect(page).toHaveTitle("Explore · Model lab");
  await expect(page.getByRole("link", { name: "Open in Model microscope" })).toHaveAttribute("href", `/microscope?run=${run.id}&step=0`);
  expect(errors).toEqual([]);
});
