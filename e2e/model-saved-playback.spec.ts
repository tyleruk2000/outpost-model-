import { execFileSync } from "node:child_process";
import { copyFileSync, renameSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { expect, test } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { PromptObservation, PromptRequest } from "../web/src/features/microscope/prompt/promptApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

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

  const text = Array.from({ length: 24 }, (_, index) =>
    `Harbour note ${index}. The oar slips into the water. Two gulls turn over the boats.`).join("\n");
  const dataset = await request.post("/api/datasets", { data: {
    name: "Authored saved playback notebook", sources: [{ type: "text", title: "Harbour notes", text }],
  } });
  expect(dataset.ok(), await dataset.text()).toBeTruthy();
  const data: DatasetInfo = await dataset.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${data.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: data.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");

  const config = { dataset_id: data.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 16, batch_size: 2, dropout: 0.35, steps: 3, checkpoint_interval: 3, snapshot_interval: 2,
    eval_interval: 3, warmup_steps: 0, seed: 71 };
  await page.goto(`/train?${new URLSearchParams(Object.entries(config).map(([key, value]) => [key, String(value)]))}`);
  await expect(page.getByRole("checkbox", { name: "Save starting weights" })).toBeChecked();
  const admitted = page.waitForResponse(response => new URL(response.url()).pathname === "/api/runs" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Start training" }).press("Enter");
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
  await expect(page.getByRole("button", { name: "Capture next update" })).toBeVisible();

  let resume!: () => void;
  const withheld = new Promise<void>(resolve => { resume = resolve; });
  await page.route(`**/api/runs/${run.id}/model-state`, async route => {
    const body = route.request().postDataJSON();
    if (body.step === 2 && body.expected_frame) await withheld;
    await route.fallback();
  });
  await timeline.getByRole("button", { name: "Play saved steps" }).press("Enter");
  await expect.poll(() => inspected.some(frame => frame.step === 2 && frame.expected_frame)).toBe(true);
  await timeline.getByRole("button", { name: "Pause playback" }).press("Enter");
  resume();
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
  expect(inspected.some(frame => frame.step === 3 && frame.expected_frame)).toBe(false);
  await timeline.getByRole("button", { name: "Play saved steps" }).press("Enter");
  await expect(heading("Finished model — saved step 3")).toBeVisible();
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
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

  await page.getByRole("link", { name: "Prompt inspector" }).click();
  await page.getByRole("textbox", { name: "Text for the model" }).fill("The oar");
  await page.getByRole("button", { name: "Follow the input" }).click();
  await expect.poll(() => promptEvidence.length).toBe(1);
  await timeline.getByRole("button", { name: "Previous saved step" }).press("Enter");
  await expect(heading("Before training — saved step 0")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Text for the model" })).toHaveValue("The oar");
  expect(promptReads).toHaveLength(1);
  await timeline.getByRole("button", { name: "Play saved steps" }).press("Enter");
  await expect.poll(() => promptEvidence.length).toBe(4);
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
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
  await timeline.getByRole("button", { name: "Play saved steps" }).press("Enter");
  await page.getByRole("button", { name: "Stop reading" }).click();
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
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
  await page.getByRole("button", { name: "Follow the input" }).click();
  await enteredPrompt;
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
  const statePath = `**/api/runs/${run.id}/model-state`;
  let releaseManifest!: () => void;
  const manifestHeld = new Promise<void>(resolve => { releaseManifest = resolve; });
  await page.route(statePath, async route => {
    const body = route.request().postDataJSON();
    if (body.step === 2 && body.expected_frame) await manifestHeld;
    await route.fallback();
  });
  const readsBeforeExpiry = inspected.length;
  await timeline.getByRole("button", { name: "Play saved steps" }).press("Enter");
  await expect.poll(() => inspected.slice(readsBeforeExpiry).some(frame => frame.step === 2 && frame.expected_frame)).toBe(true);
  await expect(input).toHaveCount(0);
  const promptsBeforeExpiry = promptReads.length;
  await page.clock.fastForward(15 * 60 * 1000 + 100);
  await expect(page.getByText(/The retained prompt has expired/)).toBeVisible();
  releaseManifest();
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(input).toHaveValue("");
  await expect(timeline.getByRole("button", { name: "Play saved steps" })).toBeEnabled();
  expect(promptReads).toHaveLength(promptsBeforeExpiry);
  expect(inspected.slice(readsBeforeExpiry).map(frame => frame.step)).toEqual([0, 2]);

  const legacyConfig = { ...started.request().postDataJSON().config };
  delete legacyConfig.save_initial;
  const legacy = await request.post("/api/runs", { data: { kind: "gpt", config: legacyConfig } });
  expect(legacy.ok(), await legacy.text()).toBeTruthy();
  const older: RunInfo = await legacy.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${older.id}`)).json()).status).toBe("finished");
  await page.goto(`/microscope?run=${older.id}&step=2`);
  await expect(heading("Saved step 2")).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Saved step" }).locator("option")).toHaveCount(2);
  await expect(page.getByText("Before training — saved step 0")).toHaveCount(0);

  writeFileSync(info.outputPath("exact-saved-playback.json"), JSON.stringify({
    native, inspected, promptReads, promptEvidence, captureStarts, generated, errors,
  }, null, 2));
  expect(errors).toEqual([]);
});
