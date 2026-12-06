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
    await expect(map.getByRole("button", { name: "Inspect Layer 1" })).toBeVisible();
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
      await expect(map.getByRole("button", { name: "Inspect Layer 2" })).toBeVisible();
      await expect(map.getByText(/Feed forward|Add incoming rows|Token \+ position rows/)).toHaveCount(0);
      await capture(page, info, "architecture-custom-1440");
      await map.getByRole("button", { name: "Inspect Layer 2" }).press("Enter");
      const layer = page.locator("summary", { hasText: /^Layer 2$/ });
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
      await page.getByRole("button", { name: "Show values", exact: true }).press("Enter");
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
      await map.getByRole("button", { name: "Inspect Layer 1" }).press("Enter");
      await expect(panel.locator("summary", { hasText: /^Layer 1$/ })).toBeFocused();
      await panel.locator("summary", { hasText: /^Attention$/ }).press("Enter");
      await panel.locator("summary", { hasText: /^Attention heads$/ }).press("Enter");
      await panel.locator("summary", { hasText: /^Head 1$/ }).press("Enter");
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
      await page.getByRole("button", { name: "Show values", exact: true }).press("Enter");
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

test("follows a single saved occurrence through spatial attention, one exact weight and back", async ({ page, request }, info) => {
  const run = await train(request, false);
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const path = resolve(data, "runs", run.id, "checkpoints", "step_3.pt");
  const digest = () => execFileSync("shasum", ["-a", "256", path], { encoding: "utf8" }).split(" ")[0];
  const initialFile = digest();
  const reads: string[] = [];
  const pageErrors: string[] = [];
  page.on("pageerror", error => pageErrors.push(error.message));
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (/^\/api\/(model-prompt|model-tensors)\//.test(path)) reads.push(path);
  });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(`/runs/${run.id}`);
  const checkpoints = page.getByRole("table", { name: "Checkpoints" });
  await expect(checkpoints.getByRole("link", { name: "Open architecture at step 0" })).toHaveAttribute(
    "href", `/microscope?run=${run.id}&step=0&view=architecture`);
  await page.goto(`/explore?run=${run.id}&step=3`);
  await page.getByRole("link", { name: "Open model architecture" }).press("Enter");
  await expect(page.getByRole("heading", { name: "Private architecture" })).toBeVisible();
  expect(reads).toEqual([]);
  await page.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  const panel = page.getByRole("region", { name: "Model architecture", exact: true });
  await panel.getByRole("button", { name: "3D view", exact: true }).press("Enter");
  const spatial = panel.getByRole("img", { name: "Three-dimensional architecture" });
  const points = () => spatial.locator("polygon").evaluateAll(faces => faces.map(face => face.getAttribute("points")));
  const initial = await points();
  await spatial.press("ArrowRight");
  expect(await points()).not.toEqual(initial);
  await panel.getByRole("button", { name: "Reset camera", exact: true }).press("Enter");
  expect(await points()).toEqual(initial);
  const expand = panel.getByRole("button", { name: "Expand map" });
  await expand.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Expanded architecture map" });
  await expect(dialog.getByRole("img", { name: "Three-dimensional architecture" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(expand).toBeFocused();
  await panel.getByRole("button", { name: "Inspect Layer 1" }).press("Enter");
  await panel.getByRole("button", { name: "Inspect Attention", exact: true }).press("Enter");
  await panel.getByRole("button", { name: "Inspect Attention heads", exact: true }).press("Enter");
  await panel.getByRole("button", { name: "Inspect Head 1", exact: true }).press("Enter");
  await expect(panel.getByText("Head 1", { exact: true }).and(panel.locator("summary"))).toBeFocused();
  await panel.getByRole("combobox", { name: "Operation", exact: true }).selectOption("attention_softmax");
  await panel.getByRole("textbox", { name: "Input text" }).fill("a".repeat(70));
  await panel.getByRole("checkbox", { name: "If the input is longer, take the last tokens", exact: true }).check();
  await panel.getByRole("spinbutton", { name: "Position in the retained input" }).fill("2");
  await panel.getByRole("spinbutton", { name: "Key position" }).fill("3");
  expect(reads).toEqual(["/api/model-tensors/catalogue"]);
  const calculate = async () => {
    const response = page.waitForResponse(reply => new URL(reply.url()).pathname === "/api/model-prompt/observe");
    await panel.getByRole("button", { name: "Calculate this cell", exact: true }).press("Enter");
    const reply = await response;
    expect(reply.ok(), await reply.text()).toBeTruthy();
    const result = await reply.json();
    await expect(panel.getByRole("region", { name: "Calculated operation" })).toBeVisible();
    return result;
  };
  const mask = await calculate();
  expect(mask.input).toMatchObject({ first: 6, total: 70, position: 2, absolute_position: 8 });
  expect(new Set(mask.input.ids).size).toBe(1);
  expect(mask.primary.evidence).toMatchObject({
    view: { operation: "attention_softmax", layer: 1, head: 1, key: 3 },
    state: "masked", observed: 0, reconstructed: 0, facts: { permitted_keys: 3 },
  });
  expect(mask.primary.evidence.attention_weights.slice(3)).toEqual(Array(61).fill(0));
  await expect(panel.getByText(/the first 6 original positions/i)).toBeVisible();
  await expect(panel.getByText(/the mask excludes it from the softmax sum/i)).toBeVisible();
  expect(reads).toHaveLength(2);

  await panel.getByRole("button", { name: "Inspect Layer 1" }).press("Enter");
  await panel.getByRole("button", { name: "Inspect Attention", exact: true }).press("Enter");
  await panel.getByRole("button", { name: "Inspect Query, key and value projection", exact: true }).press("Enter");
  const calculation = panel.getByRole("region", { name: "Follow one calculation" });
  await expect(calculation.getByText("Using the same 64 retained token IDs.", { exact: false })).toBeVisible();
  await calculation.getByRole("spinbutton", { name: "Head index" }).fill("1");
  await calculation.getByRole("spinbutton", { name: "Output feature index" }).fill("4");
  const dot = await calculate();
  const { observed, reconstructed, terms, omitted_contribution: omitted, omitted_count: omittedCount, weight, facts } = dot.primary.evidence;
  expect(dot.input).toMatchObject({ first: 6, total: 70, position: 2, absolute_position: 8 });
  expect(dot.input.ids).toEqual(mask.input.ids);
  expect(weight).toEqual({ name: "blocks.1.attn.qkv.weight", row: 36, column: 0 });
  expect(terms.length).toBe(32);
  expect(omittedCount).toBe(32);
  expect(terms.reduce((sum: number, term: { contribution: number }) => sum + term.contribution, 0) + omitted + facts.bias)
    .toBeCloseTo(reconstructed, 12);
  expect(observed).toBeCloseTo(reconstructed, 5);
  const oracle = JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "import json, os, sys, torch",
    "sys.path.insert(0, os.path.abspath('../server'))",
    "from modellab.model.gpt import GPT",
    "from modellab.training.loop import model_config",
    "saved = torch.load(sys.argv[1], map_location='cpu', weights_only=True)",
    "build = saved['config']",
    "torch.set_num_threads(1)",
    "model = GPT(model_config(build, build['vocab_size'])).eval()",
    "model.load_state_dict(saved['model'])",
    "out = {}",
    "qkv = model.blocks[1].attn.qkv",
    "def observe(_, args, result):",
    "    out.update(observed=result[0,2,36].item(), input=args[0][0,2,:].tolist(), weights=qkv.weight[36].tolist())",
    "with torch.inference_mode():",
    "    handle = qkv.register_forward_hook(observe)",
    "    model(torch.tensor([json.loads(sys.argv[2])]))",
    "    handle.remove()",
    "print(json.dumps(out))",
  ].join("\n"), path, JSON.stringify(dot.input.ids)], { encoding: "utf8" }));
  expect(observed).toEqual(oracle.observed);
  expect(terms.map((term: { left: number; right: number }) => [term.left, term.right]))
    .toEqual(oracle.input.slice(0, 32).map((value: number, index: number) => [value, oracle.weights[index]]));
  const diagramScreenshot = info.outputPath("architecture-exact-spatial-1440.png");
  await panel.locator(".architecture-map").screenshot({ path: diagramScreenshot, animations: "disabled",
    style: ".shell__header { position: static !important; visibility: hidden !important; }" });
  await info.attach("architecture-exact-spatial-1440", { path: diagramScreenshot, contentType: "image/png" });
  const operationScreenshot = info.outputPath("architecture-exact-operation-1440.png");
  await calculation.screenshot({ path: operationScreenshot, animations: "disabled",
    style: ".shell__header { position: static !important; visibility: hidden !important; }" });
  await info.attach("architecture-exact-operation-1440", { path: operationScreenshot, contentType: "image/png" });

  for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
    await calculation.locator("summary", { hasText: /^Exact operands$/ }).press("Enter");
    await calculation.locator("summary", { hasText: /^Exact source and receipt$/ }).press("Enter");
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await calculation.locator("summary", { hasText: /^Exact source and receipt$/ }).press("Enter");
    await calculation.locator("summary", { hasText: /^Exact operands$/ }).press("Enter");
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
  const cell = calculation.getByRole("link", { name: "Open saved weight at row 36 · column 0" });
  await cell.press("Enter");
  await expect(page.getByRole("spinbutton", { name: "Start row" })).toHaveValue("36");
  await expect(page.getByRole("spinbutton", { name: "Start column" })).toHaveValue("0");
  expect(reads).toEqual(["/api/model-tensors/catalogue", "/api/model-prompt/observe", "/api/model-prompt/observe"]);
  const windowResponse = page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-tensors/window");
  await page.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const window: TensorWindow = await (await windowResponse).json();
  expect(window.name).toBe(weight.name);
  expect(window.window).toMatchObject({ row: 36, column: 0 });
  expect(window.primary.values[0]).toBe(oracle.weights[0]);
  await page.getByRole("link", { name: "Return to the calculated operation" }).press("Enter");
  await expect(panel.locator("summary", { hasText: /^Query, key and value projection$/ })).toBeFocused();
  await expect(calculation.getByText("Observed FP32 output")).toBeVisible();
  await expect(panel.getByRole("button", { name: "3D view", exact: true })).toHaveAttribute("aria-pressed", "true");
  await calculation.getByRole("link", { name: "Open the prompt inspector" }).press("Enter");
  await expect(page.getByRole("spinbutton", { name: "Token position" })).toHaveValue("2");
  expect(reads).toEqual(["/api/model-tensors/catalogue", "/api/model-prompt/observe", "/api/model-prompt/observe", "/api/model-tensors/window"]);
  const views = page.getByRole("navigation", { name: "Microscope views" });
  await views.getByRole("link", { name: "Architecture", exact: true }).press("Enter");
  await expect(calculation.getByText("Observed FP32 output")).toBeVisible();
  await page.getByRole("combobox", { name: "Saved step" }).selectOption("0");
  await expect(calculation.getByText("Using the same 64 retained token IDs.", { exact: false })).toBeVisible();
  await expect(calculation.getByRole("spinbutton", { name: "Position in the retained input" })).toHaveValue("2");
  await expect(calculation.getByRole("spinbutton", { name: "Head index" })).toHaveValue("1");
  await expect(calculation.getByText("Observed FP32 output")).toHaveCount(0);
  expect(reads.slice(4)).toEqual(["/api/model-tensors/catalogue"]);
  expect(digest()).toBe(initialFile);
  expect(pageErrors).toEqual([]);
  const evidence = info.outputPath("architecture-operation-proof.json");
  writeFileSync(evidence, JSON.stringify({ mask, dot, oracle, window, initialFile, reads }, null, 2) + "\n");
  await info.attach("architecture-operation-proof", { path: evidence, contentType: "application/json" });
});
