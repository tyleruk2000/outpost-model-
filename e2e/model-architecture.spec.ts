import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext, type Page, type TestInfo } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { TensorWindow } from "../web/src/features/microscope/tensors/tensorApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

async function train(request: APIRequestContext, custom: boolean) {
  const text = Array.from({ length: 28 }, (_, index) =>
    `Tide journal ${index}. Three red boats turn slowly. The bell rings as the water rises.`).join("\n");
  const created = await request.post("/api/datasets", { data: {
    name: custom ? "Authored open tide journal" : "Authored private tide journal",
    private: !custom, sources: [{ type: "text", title: "Tide journal", text }],
  } });
  expect(created.ok(), await created.text()).toBeTruthy();
  const dataset: DatasetInfo = await created.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");

  const shape = custom ? {
    n_layer: 3, n_head: 4, n_embd: 48, block_size: 24, seed: 32, dropout: 0.25,
    use_position: false, use_causal_mask: false, use_residual: false, use_mlp: false, tie_weights: false,
  } : { n_layer: 2, n_head: 2, n_embd: 64, block_size: 64, seed: 71, dropout: 0.2 };
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", ...shape, use_layer_norm: true,
    batch_size: 2, steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3, save_initial: true,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "Tide", warmup_steps: 0, sampling: "random",
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  const finished: RunInfo = await (await request.get(`/api/runs/${run.id}`)).json();
  expect(finished.checkpoints).toEqual([0, 3]);
  expect(finished.snapshots).toEqual([2]);
  return run;
}

type NativeArray = { shape: number[]; values: number; bytes: number; window: number[] };
type Native = { tensors: Record<string, NativeArray>; tied: boolean; parameters: number; bytes: number; file: number };

function readNative(run: RunInfo) {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "import json, sys, torch",
    "from pathlib import Path",
    "root = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "frames = {}",
    "for step, folder in [(0,'checkpoints'), (2,'snapshots'), (3,'checkpoints')]:",
    "    path = root / folder / f'step_{step}.pt'",
    "    weights = torch.load(path, map_location='cpu', weights_only=True)['model']",
    "    unique = {tensor.data_ptr(): tensor for tensor in weights.values()}",
    "    arrays = {}",
    "    for name, tensor in weights.items():",
    "        assert tensor.dtype == torch.float32",
    "        window = tensor[:8, :8] if tensor.ndim == 2 else tensor[:8]",
    "        arrays[name] = dict(shape=list(tensor.shape), values=tensor.numel(), bytes=tensor.nbytes, window=window.flatten().tolist())",
    "    frames[step] = dict(tensors=arrays, tied=weights['tok_emb.weight'].data_ptr() == weights['head.weight'].data_ptr(),",
    "        parameters=sum(t.numel() for t in unique.values()), bytes=sum(t.nbytes for t in unique.values()), file=path.stat().st_size)",
    "print(json.dumps(frames))",
  ].join("\n"), data, run.id], { encoding: "utf8" })) as Record<number, Native>;
}

const count = (number: number) => number.toLocaleString("en-GB");

async function capture(page: Page, info: TestInfo, label: string) {
  const heading = page.getByRole("heading", { name: "Model architecture" });
  await heading.evaluate(element => element.scrollIntoView({ block: "start" }));
  const clip = await page.getByRole("region", { name: "Model architecture", exact: true }).evaluate(panel => {
    const box = panel.getBoundingClientRect();
    const top = Math.max(0, Math.ceil(box.top));
    return {
      x: Math.ceil(box.left), y: top, width: Math.floor(box.width),
      height: Math.floor(Math.min(innerHeight, box.bottom) - top),
    };
  });
  const path = info.outputPath(`${label}.png`);
  await page.screenshot({ clip, path });
  await info.attach(label, { path, contentType: "image/png" });
}

for (const custom of [false, true]) test(`inspects the saved ${custom ? "custom untied" : "Tiny tied"} GPT topology and its real arrays`,
  async ({ context, page, request, baseURL }, info) => {
    const local = new URL(baseURL!).origin;
    const problems: string[] = [];
    const catalogueReads: Record<string, unknown>[] = [];
    const numbers: string[] = [];
    await context.route("**/*", route => {
      const next = new URL(route.request().url());
      if (next.origin === local) return route.fallback();
      problems.push(`Outside the lab: ${next.origin}`);
      return route.abort("blockedbyclient");
    });
    page.on("pageerror", error => problems.push(error.message));
    page.on("console", message => { if (["error", "warning"].includes(message.type())) problems.push(message.text()); });
    page.on("request", outgoing => {
      const path = new URL(outgoing.url()).pathname;
      if (path === "/api/model-tensors/catalogue") catalogueReads.push(outgoing.postDataJSON());
      if (/^\/api\/(?:inspect|model-tensors\/(?:window|export))/.test(path)) numbers.push(path);
    });

    const run = await train(request, custom);
    const frames = readNative(run);
    const primary = frames[0]!;
    const snapshot = frames[2]!;
    expect(primary.tied).toBe(!custom);
    expect(primary.parameters).toEqual(snapshot.parameters);
    expect(primary.bytes).toEqual(snapshot.bytes);

    await page.goto(`/microscope?run=${run.id}&step=0&view=architecture`);
    await expect(page).toHaveTitle("Model microscope · Model lab");
    const consent = page.getByRole("checkbox", { name: "Use this private model" });
    if (!custom) {
      await expect(page.getByRole("heading", { name: "Private architecture" })).toBeVisible();
      expect(catalogueReads).toEqual([]);
      await consent.press("Space");
    }

    const panel = page.getByRole("region", { name: "Model architecture", exact: true });
    const map = panel.getByRole("region", { name: "Architecture map" });
    await expect(map.getByRole("button", { name: "Inspect Layer 2" })).toBeVisible();
    const saved = page.getByRole("region", { name: "Saved model state" });
    await expect(saved.getByRole("heading", { name: /Before training/ })).toBeVisible();
    await expect(panel.getByText(count(primary.parameters), { exact: true })).toBeVisible();
    await expect(panel.getByText(`${count(primary.bytes)} bytes`, { exact: true })).toBeVisible();
    await expect(saved.getByText(`${count(primary.file)} bytes`, { exact: true })).toBeVisible();
    expect(catalogueReads).toHaveLength(1);
    expect(catalogueReads[0]).toMatchObject({ primary: { run_id: run.id, step: 0, expected_revision: /^[a-f0-9]{64}$/, confirm_private: !custom } });
    expect(numbers).toEqual([]);

    if (custom) {
      await page.setViewportSize({ width: 1440, height: 1000 });
      await expect(map.getByRole("button", { name: "Inspect Layer 3" })).toBeVisible();
      await expect(map.getByText(/Feed forward|Add incoming rows|Token \+ position rows/)).toHaveCount(0);
      await capture(page, info, "architecture-custom-1440");
      await map.getByRole("button", { name: "Inspect Layer 3" }).press("Enter");
      const layer = page.locator("summary", { hasText: /^Layer 3$/ });
      await expect(layer).toBeFocused();
      const feedForward = panel.locator("summary", { hasText: /^Feed-forward layer/ });
      await expect(feedForward).toContainText("Off");
      await feedForward.press("Enter");
      const inactiveNorm = panel.locator("summary", { hasText: /^Feed-forward normalisation/ });
      await expect(inactiveNorm).toContainText("Stored but unused");
      await inactiveNorm.press("Enter");
      const actual = primary.tensors["blocks.2.ln_2.weight"]!;
      const tensorLink = panel.getByRole("link", { name: "Open blocks.2.ln_2.weight in Saved tensors" });
      const tensorMetadata = tensorLink.locator("..");
      await tensorMetadata.locator("summary").press("Enter");
      await expect(tensorMetadata.getByText(`${actual.shape.join(" × ")} · float32`)).toBeVisible();
      await expect(tensorMetadata.getByText(`${actual.values} values · ${actual.bytes} bytes`)).toBeVisible();
      await expect(panel.locator("summary", { hasText: /^Replace the incoming rows/ })).toBeVisible();
      await expect(panel.locator("summary", { hasText: /^Feed-forward output dropout/ })).toHaveCount(0);
      await panel.locator("summary", { hasText: /^Attention output dropout$/ }).press("Enter");
      await expect(panel.getByText(/before replacing the incoming rows.*saved rate 0\.25.*at inference/i)).toBeVisible();
      await panel.locator("summary", { hasText: /^Attention$/ }).press("Enter");
      const mask = panel.locator("summary", { hasText: /^Causal mask/ });
      await expect(mask).toContainText("Off");
      await mask.press("Enter");
      await expect(panel.getByText(/including later positions/)).toBeVisible();

      await map.getByRole("button", { name: "Inspect Vocabulary scores" }).press("Enter");
      const untied = panel.getByRole("link", { name: "Open head.weight in Saved tensors" });
      await expect(untied).toHaveAttribute("href", `/microscope?run=${run.id}&step=0&view=tensors&tensor=head.weight`);
      const headMetadata = untied.locator("..");
      await headMetadata.locator("summary").press("Enter");
      await expect(headMetadata.getByText(`${primary.tensors["head.weight"]!.shape.join(" × ")} · float32`)).toBeVisible();
      await untied.press("Enter");
      await expect(page.getByRole("combobox", { name: "Tensor", exact: true })).toHaveValue("head.weight");
      expect(numbers).toEqual([]);
      const read = page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-tensors/window");
      await page.getByRole("button", { name: "Show values" }).press("Enter");
      const result: TensorWindow = await (await read).json();
      expect(result.primary.values).toEqual(primary.tensors["head.weight"]!.window);
    } else {
      for (const width of [1440, 390]) {
        await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
        for (const theme of ["Light", "Dark"]) {
          await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
          await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
          await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
          if (width === 1440) {
            await expect.poll(() => map.evaluate(element => element.scrollWidth - element.clientWidth), { timeout: 2_000 })
              .toBeLessThanOrEqual(2);
          }
          await capture(page, info, `architecture-tiny-${width}-${theme.toLowerCase()}`);
        }
      }
      await map.press("ArrowRight");
      await expect.poll(() => map.evaluate(element => element.scrollLeft)).toBeGreaterThan(0);
      await map.press("ArrowLeft");
      await expect.poll(() => map.evaluate(element => element.scrollLeft)).toBe(0);
      const bounds = (await map.boundingBox())!;
      await page.mouse.move(bounds.x + bounds.width - 20, bounds.y + 8);
      await page.mouse.down();
      await page.mouse.move(bounds.x + 40, bounds.y + 8, { steps: 4 });
      await page.mouse.up();
      await expect.poll(() => map.evaluate(element => element.scrollLeft)).toBeGreaterThan(0);
      await map.press("+");
      await expect(panel.getByLabel("Map zoom")).toHaveText("125%");
      await map.press("0");
      await expect.poll(() => map.evaluate(element => element.scrollLeft)).toBe(0);
      await expect.poll(() => map.evaluate(element => element.scrollWidth - element.clientWidth)).toBeLessThanOrEqual(2);
      const expand = panel.getByRole("button", { name: "Expand map" });
      await expand.press("Enter");
      const dialog = page.getByRole("dialog", { name: "Expanded architecture map" });
      await expect(dialog.getByRole("button", { name: "Close map" })).toBeFocused();
      await page.keyboard.press("Escape");
      await expect(dialog).toBeHidden();
      await expect(expand).toBeFocused();
      // Some browsers leave the earlier element focused on pointer activation.
      await map.focus();
      await expand.evaluate(button => button.addEventListener("mousedown", event => event.preventDefault(), { once: true }));
      await expand.click();
      await expect(dialog.getByRole("button", { name: "Close map" })).toBeFocused();
      await page.keyboard.press("Escape");
      await expect(dialog).toBeHidden();
      await expect(expand).toBeFocused();

      await page.getByRole("combobox", { name: "Saved step" }).selectOption("2");
      await expect(saved.getByRole("heading", { name: /Saved step 2/ })).toBeVisible();
      await expect(panel.getByText(count(snapshot.parameters), { exact: true })).toBeVisible();
      expect(catalogueReads.at(-1)).toMatchObject({ primary: { run_id: run.id, step: 2, confirm_private: true } });
      await page.getByRole("combobox", { name: "Compare with" }).selectOption("0");
      await expect(panel.getByText(/Saved steps 2 and 0 use this build/)).toBeVisible();
      await map.getByRole("button", { name: "Inspect Layer 2" }).press("Enter");
      await expect(panel.locator("summary", { hasText: /^Layer 2$/ })).toBeFocused();
      await panel.locator("summary", { hasText: /^Attention$/ }).press("Enter");
      await panel.locator("summary", { hasText: /^Attention heads$/ }).press("Enter");
      await panel.locator("summary", { hasText: /^Head 2$/ }).press("Enter");
      await expect(panel.getByText("Query 32–63")).toBeVisible();
      await expect(panel.getByText("Key 96–127")).toBeVisible();
      await expect(panel.getByText("Value 160–191")).toBeVisible();
      await expect(panel.getByText(/B × T × 32 mixed values/)).toBeVisible();
      await panel.locator("summary", { hasText: /^Feed-forward layer$/ }).press("Enter");
      await panel.locator("summary", { hasText: /^Feed-forward output dropout$/ }).press("Enter");
      await expect(panel.getByText(/feed-forward projection output before adding the incoming rows.*saved rate 0\.2/i)).toBeVisible();
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

      await map.getByRole("button", { name: "Inspect Vocabulary scores" }).press("Enter");
      const tied = panel.getByRole("link", { name: "Open tok_emb.weight in Saved tensors" });
      const tiedMetadata = tied.locator("..");
      await tiedMetadata.locator("summary").press("Enter");
      await expect(tiedMetadata.getByText(/Alias for/)).toBeVisible();
      await expect(tied).toHaveAttribute("href", `/microscope?run=${run.id}&step=2&compare=0&view=tensors&tensor=tok_emb.weight`);
      await tied.press("Enter");
      await expect(page.getByRole("combobox", { name: "Tensor", exact: true })).toHaveValue("tok_emb.weight");
      expect(numbers).toEqual([]);
      const read = page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-tensors/window");
      await page.getByRole("button", { name: "Show values" }).press("Enter");
      const result: TensorWindow = await (await read).json();
      expect(result.primary.values).toEqual(snapshot.tensors["tok_emb.weight"]!.window);
      expect(result.comparison?.values).toEqual(primary.tensors["tok_emb.weight"]!.window);
      await page.goBack();
      await expect(map).toBeVisible();
      await consent.press("Space");
      await expect(panel).toHaveCount(0);
      await expect(page.getByRole("heading", { name: "Private architecture" })).toBeVisible();
    }
    expect(numbers).toEqual(["/api/model-tensors/window"]);
    expect(problems).toEqual([]);
    const proof = info.outputPath("architecture-native-evidence.json");
    writeFileSync(proof, JSON.stringify({ run: run.id, native: frames, catalogueReads }, null, 2) + "\n");
    await info.attach("architecture-native-evidence", { path: proof, contentType: "application/json" });
  });
