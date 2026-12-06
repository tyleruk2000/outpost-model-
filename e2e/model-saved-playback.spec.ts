import { execFileSync } from "node:child_process";
import { copyFileSync, renameSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { expect, test, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { ModelManifest } from "../web/src/features/microscope/modelState";
import type { PromptObservation, PromptRequest } from "../web/src/features/microscope/prompt/promptApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

async function fitPlaybackInputs(request: APIRequestContext, privateData: boolean) {
  const text = Array.from({ length: 24 }, (_, index) =>
    `Harbour note ${index}. The oar slips into the water. Two gulls turn over the boats.`).join("\n");
  const dataset = await request.post("/api/datasets", { data: {
    name: privateData ? "Authored private playback notebook" : "Authored saved playback notebook",
    private: privateData, sources: [{ type: "text", title: "Harbour notes", text }],
  } });
  expect(dataset.ok(), await dataset.text()).toBeTruthy();
  const data: DatasetInfo = await dataset.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${data.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: data.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  return { dataset_id: data.id, tokeniser_id: tokeniser.id };
}

test("plays actual saved GPT revisions, waits, and preserves the older history entry after reopening", async ({ context, page, request, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const inspected: { step: number; expected_frame?: string; expected_revision?: string }[] = [];
  const promptReads: (PromptRequest & { primary: { step: number; expected_revision: string } })[] = [];
  const promptEvidence: PromptObservation[] = [];
  let captureStarts = 0;
  let generated = 0;
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push("A request tried to leave the disposable lab.");
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (outgoing.method() === "POST" && path.endsWith("/model-state")) inspected.push(outgoing.postDataJSON());
    if (outgoing.method() === "POST" && path.includes("debugger") && path.endsWith("/start")) captureStarts++;
    if (outgoing.method() === "POST" && path.endsWith("/model-prompt/observe")) promptReads.push(outgoing.postDataJSON());
    if (outgoing.method() === "POST" && path.endsWith("/model-prompt/generate")) generated++;
  });
  page.on("response", async response => {
    if (response.ok() && response.url().endsWith("/model-prompt/observe")) promptEvidence.push(await response.json());
  });

  const inputs = await fitPlaybackInputs(request, false);
  const config = { ...inputs, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 16, batch_size: 2, dropout: 0.35, steps: 3, checkpoint_interval: 3, snapshot_interval: 2,
    eval_interval: 3, warmup_steps: 0, seed: 71 };
  await page.goto(`/train?${new URLSearchParams(Object.entries(config).map(([key, value]) => [key, String(value)]))}`);
  await expect(page.getByRole("checkbox", { name: "Save starting weights" })).toBeChecked();
  const admitted = page.waitForResponse(response => new URL(response.url()).pathname === "/api/runs" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Start training", exact: true }).press("Enter");
  const started = await admitted;
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
  const finished: RunInfo = await (await request.get(`/api/runs/${run.id}`)).json();
  expect(finished.steps_available).toEqual([0, 2, 3]);

  const labData = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const native = JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "from pathlib import Path",
    "import json, sys, torch",
    "run = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "rows = []",
    "for step, folder in ((0, 'checkpoints'), (2, 'snapshots'), (3, 'checkpoints')):",
    "    path = run / folder / f'step_{step}.pt'",
    "    state = torch.load(path, weights_only=True, map_location='cpu')",
    "    rows.append(dict(step=state['step'], bytes=path.stat().st_size, row=state['model']['tok_emb.weight'][0, :3].tolist()))",
    "print(json.dumps(rows))",
  ].join("\n"), labData, run.id], { encoding: "utf8" })) as { step: number; bytes: number; row: number[] }[];
  expect(native.map(frame => frame.step)).toEqual([0, 2, 3]);
  expect(new Set(native.map(frame => JSON.stringify(frame.row))).size).toBe(3);

  await page.getByRole("link", { name: "Open step 0 in Model microscope" }).press("Enter");
  const timeline = page.getByRole("region", { name: "Saved-step playback" });
  const slider = timeline.getByRole("slider", { name: "Saved step timeline" });
  const manifest = page.getByRole("region", { name: "Saved model state" });
  const heading = (label: string) => manifest.getByRole("heading", { name: label });
  await expect(heading("Before training — saved step 0")).toBeVisible();
  await expect(timeline.getByText(/Step 1 has no saved weights here/)).toBeVisible();
  await slider.press("ArrowRight");
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(manifest.getByText(`${native[1]!.bytes.toLocaleString("en-GB")} bytes`)).toBeVisible();
  await slider.press("ArrowLeft");
  await expect(heading("Before training — saved step 0")).toBeVisible();
  await page.getByRole("link", { name: "Training debugger" }).click();
  await expect(page.getByRole("button", { name: "Capture next update", exact: true })).toBeVisible();

  let resume!: () => void;
  const withheld = new Promise<void>(resolve => { resume = resolve; });
  await page.route(`**/api/runs/${run.id}/model-state`, async route => {
    const body = route.request().postDataJSON();
    if (body.step === 2 && body.expected_frame) await withheld;
    await route.fallback();
  });
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await expect.poll(() => inspected.some(frame => frame.step === 2 && frame.expected_frame)).toBe(true);
  await timeline.getByRole("button", { name: "Pause playback", exact: true }).press("Enter");
  resume();
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  expect(inspected.some(frame => frame.step === 3 && frame.expected_frame)).toBe(false);
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await expect(heading("Finished model — saved step 3")).toBeVisible();
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  expect(inspected.filter(frame => frame.expected_frame).map(frame => frame.step)).toEqual([0, 2, 2, 3]);
  expect(captureStarts).toBe(0);

  const snapshot = join(labData, "runs", run.id, "snapshots", "step_2.pt");
  copyFileSync(snapshot, `${snapshot}.new`);
  renameSync(`${snapshot}.new`, snapshot);
  await page.goBack();
  await expect(page.getByRole("alert")).toContainText("checkpoint_changed");
  await page.getByRole("button", { name: "Reopen step 2" }).click();
  await expect(heading("Saved step 2")).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("button", { name: "Reopen step 2" })).toBeVisible();
  await page.goForward();
  await expect(heading("Saved step 2")).toBeVisible();
  expect(new URL(page.url()).search).not.toMatch(/revision|stamp|confirm_private/);

  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await timeline.screenshot({ path: info.outputPath(`saved-playback-${width}-${theme.toLowerCase()}.png`) });
      await page.screenshot({ path: info.outputPath(`model-microscope-playback-${width}-${theme.toLowerCase()}.png`) });
    }
  }

  // At 390 px the microscope's view index is folded into one button.
  const views = page.getByRole("navigation", { name: "Microscope views" });
  if (await views.getByRole("button", { expanded: false }).isVisible()) await views.getByRole("button", { expanded: false }).click();
  await page.getByRole("link", { name: "Prompt inspector" }).click();
  await page.getByRole("textbox", { name: "Text for the model" }).fill("The oar");
  await page.getByRole("button", { name: "Follow the input", exact: true }).click();
  await expect.poll(() => promptEvidence.length).toBe(1);
  await timeline.getByRole("button", { name: "Previous saved step" }).press("Enter");
  await expect(heading("Before training — saved step 0")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Text for the model" })).toHaveValue("The oar");
  expect(promptReads).toHaveLength(1);
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await expect.poll(() => promptEvidence.length).toBe(4);
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  const retained = promptEvidence[0]!.input;
  expect(promptReads.slice(1).map(read => read.primary.step)).toEqual([0, 2, 3]);
  expect(promptReads.slice(1).every(read => read.input.kind === "ids"
    && JSON.stringify(read.input.ids) === JSON.stringify(retained.ids))).toBe(true);
  expect(promptEvidence.slice(1).map(value => value.primary.source.revision)).toEqual(
    promptReads.slice(1).map(read => read.primary.expected_revision),
  );
  expect(new Set(promptEvidence.slice(1).map(value => JSON.stringify(value.primary.evidence))).size).toBe(3);
  expect(generated).toBe(0);

  // Hold the first automatic observation. Stopping it also stops the shared
  // timeline, so it never opens the second frame of this play.
  let releasePrompt!: () => void;
  const promptHeld = new Promise<void>(resolve => { releasePrompt = resolve; });
  const observePath = "**/api/model-prompt/observe";
  await page.route(observePath, async route => {
    await promptHeld;
    // The browser cancels this request when Stop reading is pressed.
    await route.abort().catch(() => {});
  });
  const readsBeforeStop = inspected.length;
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Stop reading", exact: true }).click();
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  await expect(heading("Before training — saved step 0")).toBeVisible();
  expect(inspected.slice(readsBeforeStop).map(frame => frame.step)).toEqual([0]);
  releasePrompt();
  await page.unroute(observePath);

  // The workspace owns the deadline even while a delayed manifest leaves no
  // prompt panel mounted to run its own timer.
  await page.clock.install();
  const input = page.getByRole("textbox", { name: "Text for the model" });
  await input.fill("Short note");
  const enteredPrompt = page.waitForResponse(response => response.ok() && response.url().endsWith("/model-prompt/observe"));
  await page.getByRole("button", { name: "Follow the input", exact: true }).click();
  await enteredPrompt;
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  const statePath = `**/api/runs/${run.id}/model-state`;
  let releaseManifest!: () => void;
  const manifestHeld = new Promise<void>(resolve => { releaseManifest = resolve; });
  await page.route(statePath, async route => {
    const body = route.request().postDataJSON();
    if (body.step === 2 && body.expected_frame) await manifestHeld;
    await route.fallback();
  });
  const readsBeforeExpiry = inspected.length;
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await expect.poll(() => inspected.slice(readsBeforeExpiry).some(frame => frame.step === 2 && frame.expected_frame)).toBe(true);
  await expect(input).toHaveCount(0);
  const promptsBeforeExpiry = promptReads.length;
  await page.clock.fastForward(15 * 60 * 1000 + 100);
  await expect(page.getByText(/The retained prompt has expired/)).toBeVisible();
  releaseManifest();
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(input).toHaveValue("");
  await expect(timeline.getByRole("button", { name: "Play saved steps", exact: true })).toBeEnabled();
  expect(promptReads).toHaveLength(promptsBeforeExpiry);
  expect(inspected.slice(readsBeforeExpiry).map(frame => frame.step)).toEqual([0, 2]);

  writeFileSync(info.outputPath("exact-saved-playback.json"), JSON.stringify({
    native, inspected, promptReads, promptEvidence, captureStarts, generated, errors,
  }, null, 2));
  expect(errors).toEqual([]);
});

interface NativePrediction {
  step: number;
  format: ModelManifest["format"];
  bytes: number;
  file_sha256: string;
  revision: string;
  tokeniser_sha256: string;
  ids: number[];
  probabilities: number[];
}

function nativePredictions(runId: string, text: string, retained: PromptObservation["input"]): NativePrediction[] {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  // Reopen the training writer's files directly. Use the native GPT forward
  // pass and a double-precision softmax independently of the inspection route.
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "import hashlib, json, os, sys, torch",
    "from pathlib import Path",
    "from modellab.model.gpt import GPT",
    "from modellab.ngram.store import checked_tokeniser",
    "from modellab.training.loop import model_config",
    "torch.set_num_threads(1)",
    "run = Path(sys.argv[1]) / 'runs' / sys.argv[2]",
    "text, retained = sys.argv[3], json.loads(sys.argv[4])",
    "rows = []",
    "for folder, format in (('checkpoints', 'checkpoint'), ('snapshots', 'snapshot')):",
    "    for path in (run / folder).glob('step_*.pt'):",
    "        with path.open('rb') as stream:",
    "            stat = os.fstat(stream.fileno())",
    "            file_sha = hashlib.sha256(stream.read()).hexdigest()",
    "            stream.seek(0)",
    "            saved = torch.load(stream, weights_only=True, map_location='cpu')",
    "        step = int(path.stem.removeprefix('step_'))",
    "        assert saved['run_id'] == sys.argv[2] and saved['step'] == step",
    "        config = saved['config']",
    "        model = GPT(model_config(config, config['vocab_size'])).eval()",
    "        model.load_state_dict(saved['model'])",
    "        raw = saved['tokeniser_bytes']",
    "        tokeniser = checked_tokeniser(raw)",
    "        ids = tokeniser.encode(text)",
    "        assert ids == retained['ids']",
    "        version = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)",
    "        identity = json.dumps([version, tokeniser.to_json()], sort_keys=True, separators=(',', ':')).encode()",
    "        with torch.inference_mode():",
    "            logits = model(torch.tensor([retained['ids']], dtype=torch.long))[0][0, retained['position']]",
    "            probabilities = logits.double().softmax(dim=-1).tolist()",
    "        rows.append(dict(step=step, format=format, bytes=stat.st_size, file_sha256=file_sha,",
    "                         revision=hashlib.sha256(identity).hexdigest(),",
    "                         tokeniser_sha256=hashlib.sha256(raw).hexdigest(), ids=ids, probabilities=probabilities))",
    "print(json.dumps(sorted(rows, key=lambda row: row['step']), allow_nan=False))",
  ].join("\n"), data, runId, text, JSON.stringify(retained)], { encoding: "utf8" })) as NativePrediction[];
}

interface FrameInventory {
  run_id: string;
  frames: { step: number; format: ModelManifest["format"]; stamp: string }[];
}

test("plays only sparse native saves and reads their actual probabilities on one private input", async ({ context, page, request, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const manifests: ModelManifest[] = [];
  const inventories: FrameInventory[] = [];
  const manifestReads: { run: string; step: number; expected_frame?: string; confirm_private: boolean }[] = [];
  const inventoryReads: { run: string; steps: number[]; confirm_private: boolean }[] = [];
  const promptReads: (PromptRequest & { primary: {
    run_id: string; step: number; expected_revision: string; confirm_private: boolean;
  } })[] = [];
  const observations: PromptObservation[] = [];
  let generated = 0;
  let captureStarts = 0;
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push("A request tried to leave the disposable lab.");
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", outgoing => {
    if (outgoing.method() !== "POST") return;
    const path = new URL(outgoing.url()).pathname;
    const saved = /^\/api\/runs\/([^/]+)\/(model-state|model-frames)$/.exec(path);
    if (saved?.[2] === "model-state") manifestReads.push({ run: saved[1], ...outgoing.postDataJSON() });
    if (saved?.[2] === "model-frames") inventoryReads.push({ run: saved[1], ...outgoing.postDataJSON() });
    if (path === "/api/model-prompt/observe") promptReads.push(outgoing.postDataJSON());
    if (["/api/model-prompt/generate", "/api/generate", "/api/chat"].includes(path)) generated++;
    if (path === "/api/model-debugger/start") captureStarts++;
  });
  page.on("response", async response => {
    const path = new URL(response.url()).pathname;
    if (response.request().method() !== "POST" || !response.ok()) return;
    if (path.endsWith("/model-state")) manifests.push(await response.json());
    if (path.endsWith("/model-frames")) inventories.push(await response.json());
    if (path === "/api/model-prompt/observe") observations.push(await response.json());
  });

  const inputs = await fitPlaybackInputs(request, true);
  const text = "The oar";
  const config = { ...inputs, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 16, batch_size: 2, dropout: 0.35, steps: 10, checkpoint_interval: 10, snapshot_interval: 6,
    eval_interval: 10, warmup_steps: 0, seed: 71, learning_rate: 0.003, weight_decay: 0.1,
    grad_clip: 1, sampling: "random", sample_prompt: text };
  const train = async (settings: typeof config & { save_initial?: boolean }, steps: number[]) => {
    const started = await request.post("/api/runs", { data: { kind: "gpt", config: settings } });
    expect(started.ok(), await started.text()).toBeTruthy();
    const run: RunInfo = await started.json();
    await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
    const finished: RunInfo = await (await request.get(`/api/runs/${run.id}`)).json();
    expect(finished.steps_available).toEqual(steps);
    return finished;
  };
  const run = await train({ ...config, save_initial: true }, [0, 6, 10]);
  const older = await train(config, [6, 10]);
  const timeline = page.getByRole("region", { name: "Saved-step playback" });
  const slider = timeline.getByRole("slider", { name: "Saved step timeline" });
  const picker = page.getByRole("combobox", { name: "Saved step" });
  const play = timeline.getByRole("button", { name: "Play saved steps", exact: true });
  const view = page.getByRole("region", { name: "Saved model state" });
  const input = page.getByRole("textbox", { name: "Text for the model" });
  const consent = page.getByRole("checkbox", { name: "Use this private model" });
  const initial = "Before training — saved step 0";
  const middle = "Saved step 6";
  const final = "Finished model — saved step 10";
  const heading = (label: string) => view.getByRole("heading", { name: label, exact: true });
  const checkFrame = async (step: number, ordinal: number, total: number, label: string) => {
    await expect(heading(label)).toBeVisible();
    await expect(picker).toHaveValue(String(step));
    await expect(slider).toHaveValue(String(ordinal));
    await expect(slider).toHaveAttribute("aria-valuetext", `${label}, ${ordinal + 1} of ${total}`);
  };
  const numbers = page.getByRole("region", { name: "Scores and chances" });
  // The model evaluates in float32. The oracle applies softmax in float64.
  // Allow small rounding differences in the full vocabulary's normalisation.
  const tolerance = 1e-7;
  const replayPrompt = async (savedRun: RunInfo, expected: [number, ModelManifest["format"]][]) => {
    const offset = observations.length;
    await input.fill(text);
    await page.getByRole("button", { name: "Follow the input", exact: true }).press("Enter");
    await expect(numbers).toBeVisible();
    await expect.poll(() => observations.length).toBe(offset + 1);
    const retained = observations[offset]!.input;
    expect(retained).toMatchObject({ kind: "text", first: 0, total: text.length,
      position: text.length - 1, absolute_position: text.length - 1, inspector_crop: 0 });
    await play.press("Enter");
    await expect.poll(() => observations.length).toBe(offset + 1 + expected.length);
    await expect(play).toBeEnabled();
    await checkFrame(10, expected.length - 1, expected.length, final);

    const native = nativePredictions(savedRun.id, text, retained);
    expect(native.map(frame => [frame.step, frame.format])).toEqual(expected);
    expect(new Set(native.map(frame => frame.revision)).size).toBe(native.length);
    expect(new Set(native.map(frame => JSON.stringify(frame.probabilities))).size).toBe(native.length);
    const probabilityErrors = native.map((frame, index) => {
      const observation = observations[offset + 1 + index]!;
      const expectedSource = { run_id: savedRun.id, step: frame.step, revision: frame.revision, format: frame.format,
        tokeniser: { sha256: frame.tokeniser_sha256 } };
      expect(observation.primary.source).toMatchObject(expectedSource);
      expect(observation.input).toEqual({ ...retained, kind: "ids" });
      expect(promptReads[offset + 1 + index]).toMatchObject({
        input: { kind: "ids", ids: frame.ids, tokeniser_sha256: frame.tokeniser_sha256 },
        primary: { run_id: savedRun.id, step: frame.step, expected_revision: frame.revision, confirm_private: true },
        view: { kind: "prediction" }, position: null,
      });
      const matchingManifests = manifests.filter(value => value.run_id === savedRun.id && value.step === frame.step);
      expect(matchingManifests.length).toBeGreaterThan(0);
      for (const manifest of matchingManifests) {
        expect(manifest).toMatchObject({ ...expectedSource, file_bytes: frame.bytes, architecture: {
          n_layer: config.n_layer, n_head: config.n_head, n_embd: config.n_embd, block_size: config.block_size,
          dropout: config.dropout, vocab_size: frame.probabilities.length,
        } });
      }
      const evidence = observation.primary.evidence;
      if (evidence.kind !== "prediction") throw new Error(`Expected predictions for saved step ${frame.step}.`);
      expect(evidence.probabilities).toHaveLength(frame.probabilities.length);
      const largestError = Math.max(...evidence.probabilities.map((actual, id) => Math.abs(actual - frame.probabilities[id]!)));
      expect(largestError, `Largest probability error at saved step ${frame.step}`).toBeLessThanOrEqual(tolerance);
      return { step: frame.step, largestError };
    });
    const lastObservation = observations.at(-1)!;
    const displayed = await Promise.all(lastObservation.candidates!.ids.map(async id => {
      const meter = numbers.getByRole("meter", { name: `A probability for ID ${id}`, exact: true });
      await expect(meter).toBeVisible();
      const probability = Number(await meter.getAttribute("value"));
      expect(Math.abs(probability - native.at(-1)!.probabilities[id]!)).toBeLessThanOrEqual(tolerance);
      return { id, probability };
    }));
    return { run: savedRun.id, retained, native, probabilityErrors, displayed };
  };

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/microscope?run=${run.id}&step=0&panel=predictions&view=prompt`);
  await expect(consent).toBeVisible();
  await expect(consent).not.toBeChecked();
  await expect(timeline).toHaveCount(0);
  await expect(input).toHaveCount(0);
  expect([manifestReads.length, inventoryReads.length, promptReads.length]).toEqual([0, 0, 0]);
  await consent.press("Space");
  await checkFrame(0, 0, 3, initial);
  await expect(picker.getByRole("option")).toHaveText([initial, middle, final]);
  await expect(slider).toHaveAttribute("max", "2");
  await expect(timeline.getByText(/Steps 1–5 have no saved weights here/)).toBeVisible();
  await slider.press("ArrowRight");
  await checkFrame(6, 1, 3, middle);
  await expect(timeline.getByText(/Steps 7–9 have no saved weights here/)).toBeVisible();
  const theme = page.getByRole("group", { name: "Theme" });
  await theme.getByRole("button", { name: "Dark" }).click();
  await timeline.screenshot({ path: info.outputPath("sparse-playback-step-6-1440-dark.png") });
  await page.setViewportSize({ width: 390, height: 844 });
  await theme.getByRole("button", { name: "Light" }).click();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await timeline.screenshot({ path: info.outputPath("sparse-playback-step-6-390-light.png") });
  await slider.press("ArrowRight");
  await checkFrame(10, 2, 3, final);
  await slider.press("Home");
  await checkFrame(0, 0, 3, initial);
  const withInitial = await replayPrompt(run, [[0, "checkpoint"], [6, "snapshot"], [10, "checkpoint"]]);

  const readsBeforeOlder = [manifestReads.length, inventoryReads.length, promptReads.length];
  await page.goto(`/microscope?run=${older.id}&step=6&panel=predictions&view=prompt`);
  await expect(consent).toBeVisible();
  await expect(consent).not.toBeChecked();
  await expect(timeline).toHaveCount(0);
  await expect(input).toHaveCount(0);
  expect([manifestReads.length, inventoryReads.length, promptReads.length]).toEqual(readsBeforeOlder);
  await consent.press("Space");
  await checkFrame(6, 0, 2, middle);
  await expect(slider).toHaveAttribute("max", "1");
  await expect(picker.getByRole("option")).toHaveText([middle, final]);
  await expect(timeline.getByText(/Steps 7–9 have no saved weights here/)).toBeVisible();
  await expect(page.getByText(initial, { exact: true })).toHaveCount(0);
  const withoutInitial = await replayPrompt(older, [[6, "snapshot"], [10, "checkpoint"]]);
  expect(withoutInitial.retained).toEqual(withInitial.retained);

  for (const [index, { run: runId, native: frames }] of [withInitial, withoutInitial].entries()) {
    expect(inventoryReads[index]).toEqual({ run: runId, steps: frames.map(frame => frame.step), confirm_private: true });
    expect(inventories[index]?.run_id).toBe(runId);
    expect(inventories[index]?.frames.map(({ step, format }) => [step, format])).toEqual(frames.map(frame => [frame.step, frame.format]));
    const reads = manifestReads.filter(read => read.run === runId);
    expect(reads.every(read => read.confirm_private && frames.some(frame => frame.step === read.step))).toBe(true);
    expect(reads.filter(read => read.expected_frame).map(read => [read.step, read.expected_frame]))
      .toEqual(inventories[index]!.frames.map(({ step, stamp }) => [step, stamp]));
  }
  expect(inventoryReads).toHaveLength(2);
  expect(inventories).toHaveLength(2);
  expect(promptReads.map(read => [read.primary.run_id, read.primary.step, read.primary.confirm_private])).toEqual(
    [...[0, 0, 6, 10].map(step => [run.id, step, true]), ...[6, 6, 10].map(step => [older.id, step, true])],
  );
  expect(observations).toHaveLength(7);
  expect(generated).toBe(0);
  expect(captureStarts).toBe(0);
  expect(errors).toEqual([]);

  writeFileSync(info.outputPath("sparse-saved-playback.json"), JSON.stringify({
    settings: [{ run: run.id, config: { ...config, save_initial: true } }, { run: older.id, config }],
    withInitial, withoutInitial, tolerance,
    inventories, inventoryReads, manifests, manifestReads, promptReads, observations, captureStarts, generated, errors,
  }, null, 2));
});
