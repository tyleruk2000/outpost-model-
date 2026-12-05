import { execFileSync } from "node:child_process";
import { copyFileSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { Receipt, TokenEvidence } from "../web/src/features/microscope/embeddings/embeddingsApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

async function authoredRun(request: APIRequestContext, isPrivate: boolean) {
  const text = Array.from({ length: 32 }, (_, i) =>
    `Harbour note ${i}. The oar slips into the water. Two gulls turn over the boats.\n`).join("");
  const input = await request.post("/api/datasets", { data: {
    name: "Authored harbour notes", private: isPrivate, sources: [{ type: "text", title: "Harbour notes", text }],
  } });
  expect(input.ok(), await input.text()).toBeTruthy();
  const dataset: DatasetInfo = await input.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1,
    n_head: 2, n_embd: 32, block_size: 16, batch_size: 2, dropout: 0,
    steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "Harbour",
    warmup_steps: 0, seed: 71, save_initial: true, tie_weights: false,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  const finished: RunInfo = await (await request.get(`/api/runs/${run.id}`)).json();
  expect(finished.checkpoints).toEqual([0, 3]);
  expect(finished.snapshots).toEqual([2]);
  return run;
}

function independentCoordinates(runId: string, tokenId: number) {
  const dataDir = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  return JSON.parse(execFileSync(resolve("../server/.venv/bin/python"), ["-c", [
    "from pathlib import Path",
    "import hashlib, json, numpy as np, sys, torch",
    "root, token = Path(sys.argv[1]) / 'runs' / sys.argv[2], int(sys.argv[3])",
    "frames, tables = [], []",
    "for step, group in ((0, 'checkpoints'), (2, 'snapshots'), (3, 'checkpoints')):",
    "    path = root / group / f'step_{step}.pt'",
    "    saved = torch.load(path, weights_only=True, map_location='cpu')",
    "    assert saved['step'] == step",
    "    tables.append(saved['model']['tok_emb.weight'].numpy().astype(np.float64))",
    "    frames.append(dict(step=step, digest=hashlib.sha256(path.read_bytes()).hexdigest(),",
    "                       tokeniser=hashlib.sha256(saved['tokeniser_bytes']).hexdigest()))",
    "reference = tables[0]",
    "mean = reference.mean(axis=0)",
    "_, _, axes = np.linalg.svd(reference - mean, full_matrices=False)",
    "axes = axes[:3].copy()",
    "for axis in axes:",
    "    if axis[np.argmax(np.abs(axis))] < 0:",
    "        axis *= -1",
    "for frame, table in zip(frames, tables):",
    "    points = (table - mean) @ axes.T",
    "    local = points - points.mean(axis=0)",
    "    total = ((table - table.mean(axis=0))**2).sum()",
    "    normalized = table / np.linalg.norm(table, axis=1)[:,None]",
    "    scores = normalized @ normalized[token]",
    "    order = sorted((i for i in range(len(table)) if i != token), key=lambda i:(-scores[i],i))[:12]",
    "    frame.update(points=points.tolist(), row=table[token].tolist(), neighbours=[[i,float(scores[i])] for i in order],",
    "                 spread=[float((local[:,:d]**2).sum()/total) for d in (2,3)])",
    "print(json.dumps(frames))",
  ].join("\n"), dataDir, runId, String(tokenId)], { encoding: "utf8", env: {
    ...process.env, OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1", MKL_NUM_THREADS: "1", VECLIB_MAXIMUM_THREADS: "1",
  } })) as { step: number; digest: string; tokeniser: string; points: [number, number, number][];
    row: number[]; neighbours: [number, number][]; spread: [number, number] }[];
}

test("compares real saved vectors in 2D and 3D and plays only saved frames", async ({ page, context, request, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Unexpected browser origin ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (["error", "warning"].includes(message.type())) errors.push(message.text()); });

  const run = await authoredRun(request, false);
  const starts: { reference_step: number; sources: { step: number; expected_revision: string; confirm_private: boolean }[] }[] = [];
  const calls: string[] = [];
  let receipt: Receipt | undefined;
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.startsWith("/api/model-projections/")) {
      calls.push(path.split("/").at(-1)!);
      if (path.endsWith("/start")) starts.push(outgoing.postDataJSON());
    }
  });
  page.on("response", async incoming => {
    if (incoming.url().endsWith("/api/model-projections/status") && incoming.ok()) {
      const status = await incoming.json();
      if (status.phase === "ready") receipt = status.receipt;
    }
  });

  await page.goto(`/microscope?run=${run.id}&step=0&compare=3&view=embeddings`);
  const panel = page.getByRole("region", { name: "Embedding maps" });
  await expect(panel.getByRole("button", { name: "Analyse saved embeddings", exact: true })).toBeVisible();
  expect(calls).toEqual([]);
  await panel.getByRole("combobox", { name: "Another saved frame" }).selectOption("2");
  await panel.getByRole("button", { name: "Add frame" }).press("Enter");
  await panel.getByRole("button", { name: "Analyse saved embeddings", exact: true }).press("Enter");
  await expect.poll(() => receipt?.frames.length).toBe(3);
  const exact = receipt!;
  expect(starts).toHaveLength(1);
  expect(starts[0]!.reference_step).toBe(0);
  expect(starts[0]!.sources.map(source => source.step)).toEqual([0, 2, 3]);
  expect(starts[0]!.sources.map(source => source.expected_revision)).toEqual(exact.frames.map(frame => frame.source.revision));
  expect(starts[0]!.sources.every(source => !source.confirm_private)).toBeTruthy();
  expect(exact.frames.map(frame => frame.source.format)).toEqual(["checkpoint", "snapshot", "checkpoint"]);

  const tokenId = exact.pieces.find(piece => piece.text === " ")!.id;
  const independent = independentCoordinates(run.id, tokenId);
  for (const [index, frame] of exact.frames.entries()) {
    const expected = independent[index]!;
    expect(frame.source.step).toBe(expected.step);
    expect(exact.tokeniser.sha256).toBe(expected.tokeniser);
    for (const [row, coords] of frame.coordinates.entries()) {
      coords.forEach((value, component) => expect(value).toBeCloseTo(expected.points[row]![component]!, 11));
    }
    expect(frame.spread_2d.fraction).toBeCloseTo(expected.spread[0], 11);
    expect(frame.spread_3d.fraction).toBeCloseTo(expected.spread[1], 11);
  }

  await panel.getByRole("searchbox", { name: "Find a token" }).fill(`ID ${tokenId}`);
  const exactToken = panel.getByRole("button", { name: `Select token ID ${tokenId}, ␣` });
  const tokenReply = page.waitForResponse(response => response.url().endsWith("/api/model-projections/token"));
  await exactToken.press("Enter");
  const token: TokenEvidence = await (await tokenReply).json();
  expect(token.frames.map(frame => frame.source.step)).toEqual([0, 3]);
  for (const frame of token.frames) {
    const reference = independent.find(item => item.step === frame.source.step)!;
    expect(frame.row).toEqual(reference.row);
    expect(frame.neighbours.map(item => item.token_id)).toEqual(reference.neighbours.map(item => item[0]));
    frame.neighbours.forEach((item, i) => expect(item.cosine).toBeCloseTo(reference.neighbours[i]![1], 13));
  }
  await panel.getByRole("button", { name: "Add selected token to group 1" }).press("Enter");
  await expect(panel.getByRole("button", { name: `Remove ID ${tokenId} from group 1` })).toBeVisible();

  await panel.getByRole("button", { name: "Show raw coordinates" }).press("Enter");
  const table = panel.getByRole("table", { name: "Raw projected coordinates" });
  await expect(table.getByRole("cell").first()).toHaveText(String(exact.frames[0]!.coordinates[tokenId]![0]));
  const timeline = page.getByRole("region", { name: "Saved-step playback" });
  const picker = page.getByRole("combobox", { name: "Saved step", exact: true });
  const beforeFrameCalls = calls.length;
  await timeline.getByRole("button", { name: "Next saved step" }).press("Enter");
  await expect(panel.getByText("Active frame: Saved step 2")).toBeVisible();
  await expect(picker).toHaveValue("2");
  await expect(table.getByRole("cell").first()).toHaveText(String(exact.frames[1]!.coordinates[tokenId]![0]));
  await timeline.getByRole("button", { name: "Previous saved step" }).press("Enter");
  await expect(panel.getByText("Active frame: Before training — saved step 0")).toBeVisible();
  await expect(picker).toHaveValue("0");
  await expect(table.getByRole("cell").first()).toHaveText(String(exact.frames[0]!.coordinates[tokenId]![0]));
  await page.emulateMedia({ reducedMotion: "reduce" });
  await timeline.getByRole("button", { name: "Play saved steps", exact: true }).press("Enter");
  await expect(panel.getByText("Active frame: Saved step 2")).toBeVisible();
  await expect(panel.getByText("Active frame: Finished model — saved step 3")).toBeVisible();
  await expect(picker).toHaveValue("3");
  await expect(table.getByRole("cell").first()).toHaveText(String(exact.frames[2]!.coordinates[tokenId]![0]));
  await expect(panel.getByRole("button", { name: `Remove ID ${tokenId} from group 1` })).toBeVisible();
  expect(calls.slice(beforeFrameCalls)).toEqual(["verify", "verify", "verify", "verify", "verify"]);
  expect(starts).toHaveLength(1);

  const downloaded = page.waitForEvent("download");
  await panel.getByRole("button", { name: "Download coordinates as JSON", exact: true }).press("Enter");
  const saved = await downloaded;
  expect(JSON.parse(readFileSync((await saved.path())!, "utf8"))).toEqual(exact);

  for (const dimension of [2, 3]) {
    await panel.getByRole("button", { name: `${dimension}D`, exact: true }).press("Enter");
    const graph = panel.getByRole("img", { name: `${dimension}D map, Finished model — saved step 3` });
    await expect(graph).toBeVisible();
    if (dimension === 3) {
      const point = graph.locator(`[data-token-id="${tokenId}"]`);
      const initial = await point.getAttribute("transform");
      await graph.focus();
      await page.keyboard.press("ArrowLeft");
      await expect(point).not.toHaveAttribute("transform", initial!);
      await page.keyboard.press("Home");
      await expect(point).toHaveAttribute("transform", initial!);
      const expand = panel.getByRole("button", { name: "Expand embedding map" });
      await expand.press("Enter");
      await expect(page.getByRole("dialog", { name: "Expanded embedding map" })).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(expand).toBeFocused();
    }
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: width === 1440 ? 960 : 844 });
      for (const theme of ["Light", "Dark"]) {
        await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
        await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        const name = `embedding-map-${dimension}d-${width}-${theme.toLowerCase()}`;
        const path = info.outputPath(`${name}.png`);
        const charts = panel.locator(".embeddings-results > .embeddings-frame-grid");
        await charts.evaluate(element => element.scrollIntoView({ block: "center" }));
        // Keep the evidence crop clear of the sticky shell and its host display.
        await charts.screenshot({ path, style: ".shell__header { visibility: hidden !important; }" });
        await info.attach(name, { path, contentType: "image/png" });
      }
    }
  }
  const receiptPath = info.outputPath("actual-saved-embedding-evidence.json");
  writeFileSync(receiptPath, JSON.stringify({ run_id: run.id, receipt: exact, independent, token }, null, 2) + "\n");
  await info.attach("actual-saved-embedding-evidence", { path: receiptPath, contentType: "application/json" });

  await exactToken.press("Enter");
  const tensorRow = panel.getByRole("button", { name: `Open saved tensor row ${tokenId} at step 3` });
  await tensorRow.press("Enter");
  await expect(page.getByRole("heading", { name: "Saved tensors", exact: true })).toBeVisible();
  expect(new URL(page.url()).searchParams.get("step")).toBe("3");
  expect(new URL(page.url()).searchParams.get("tensor")).toBe("tok_emb.weight");
  expect(new URL(page.url()).searchParams.get("format")).toBe(exact.frames[2]!.source.format);
  expect(new URL(page.url()).searchParams.get("row")).toBeNull();
  await expect(page.getByRole("spinbutton", { name: "Start row" })).toHaveValue(String(tokenId));
  const linkedWindow = page.waitForResponse(response => response.url().endsWith("/api/model-tensors/window"));
  await page.getByRole("button", { name: "Show values", exact: true }).press("Enter");
  const shownWindow = await linkedWindow;
  expect(shownWindow.ok(), await shownWindow.text()).toBeTruthy();
  expect(shownWindow.request().postDataJSON().primary).toEqual({
    run_id: run.id, step: 3, expected_revision: exact.frames[2]!.source.revision,
    format: exact.frames[2]!.source.format, confirm_private: false,
  });
  expect(await shownWindow.json()).toMatchObject({
    name: "tok_emb.weight", window: { row: tokenId, column: 0, rows: 1, columns: exact.shape[1] },
    primary: { values: independent[2]!.row },
  });
  expect(errors).toEqual([]);
});

test("keeps the projection off until there is explicit private confirmation", async ({ page, request }) => {
  const run = await authoredRun(request, true);
  const projections: string[] = [];
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.includes("/api/model-projections/")) projections.push(path);
  });
  await page.goto(`/microscope?run=${run.id}&step=0&view=embeddings`);
  const permission = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(permission).not.toBeChecked();
  expect(projections).toEqual([]);
  expect(await page.getByRole("button", { name: "Analyse saved embeddings", exact: true }).count()).toBe(0);
  await permission.press("Space");
  await page.getByRole("button", { name: "Analyse saved embeddings", exact: true }).press("Enter");
  await expect(page.getByRole("img", { name: "2D map, Before training — saved step 0" })).toBeVisible();
  await permission.press("Space");
  await expect(page.getByRole("img", { name: "2D map, Before training — saved step 0" })).toHaveCount(0);
  await expect.poll(() => projections.at(-1)).toBe("/api/model-projections/cancel");
  expect(new URL(page.url()).searchParams.has("confirm_private")).toBeFalsy();
});

test("holds a new coordinate reveal and reopens only the replaced reference pin", async ({ page, request }) => {
  const run = await authoredRun(request, false);
  const route = "/api/model-projections";
  const pins: { step: number; expected_revision?: string }[] = [];
  const starts: { reference_step: number; sources: { step: number; expected_revision: string }[] }[] = [];
  page.on("request", outgoing => {
    const path = new URL(outgoing.url()).pathname;
    if (path.endsWith("/model-state")) pins.push(outgoing.postDataJSON());
    if (path === `${route}/start`) starts.push(outgoing.postDataJSON());
  });
  await page.goto(`/microscope?run=${run.id}&step=0&compare=3&view=embeddings`);
  const panel = page.getByRole("region", { name: "Embedding maps" });
  const reference = panel.getByRole("combobox", { name: "Reference saved step" });
  await reference.selectOption("2");
  const analyse = panel.getByRole("button", { name: "Analyse saved embeddings", exact: true });
  await analyse.press("Enter");
  await expect(panel.getByRole("img", { name: "2D map, Finished model — saved step 3" })).toBeVisible();

  await panel.getByRole("button", { name: "Show raw coordinates" }).press("Enter");
  const table = panel.getByRole("table", { name: "Raw projected coordinates" });
  await expect(table).toBeVisible();

  // Let the server perform its real check, then hold the response before the UI can use it.
  let revealPage!: () => void;
  const held = new Promise<void>(resolve => { revealPage = resolve; });
  let verificationArrived!: () => void;
  const checked = new Promise<void>(resolve => { verificationArrived = resolve; });
  await page.route(`**${route}/verify`, async pending => {
    const result = await pending.fetch();
    verificationArrived();
    await held;
    await pending.fulfill({ response: result });
  }, { times: 1 });
  const nextRows = panel.getByRole("button", { name: "Next rows" });
  await nextRows.press("Enter");
  await checked;
  try {
    await expect(nextRows).toBeDisabled();
    await expect(table.getByText("ID 12", { exact: true })).toHaveCount(0);
  } finally {
    revealPage();
  }
  await expect(table.getByText("ID 12", { exact: true })).toBeVisible();

  let checkReplacement!: () => void;
  const pendingCheck = new Promise<void>(resolve => { checkReplacement = resolve; });
  let metadataRequested!: () => void;
  const requested = new Promise<void>(resolve => { metadataRequested = resolve; });
  await page.route(`**${route}/verify`, async pending => {
    metadataRequested();
    await pendingCheck;
    await pending.continue();
  }, { times: 1 });
  await panel.getByRole("button", { name: "How the map was calculated" }).press("Enter");
  await requested;
  try {
    await expect(panel.getByText(/Reference rank/)).toHaveCount(0);
    const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
    const selected = resolve(data, "runs", run.id, "snapshots", "step_2.pt");
    const replacement = `${selected}.replacement`;
    copyFileSync(selected, replacement);
    renameSync(replacement, selected);
  } finally {
    checkReplacement();
  }
  const reopen = panel.getByRole("button", { name: "Reopen saved step 2" });
  await expect(reopen).toBeVisible();
  await expect(panel.getByRole("img")).toHaveCount(0);

  const stale = starts[0]!;
  await analyse.press("Enter");
  await expect(reopen).toBeVisible();
  expect(starts).toHaveLength(1);
  expect(pins.filter(pin => pin.step === 2)).toEqual([
    { step: 2, confirm_private: false }, { step: 2, confirm_private: false, expected_revision: stale.sources[1]!.expected_revision },
  ]);
  await reopen.press("Enter");
  await expect(reference).toHaveValue("2");
  await analyse.press("Enter");
  await expect(panel.getByRole("img", { name: "2D map, Finished model — saved step 3" })).toBeVisible();
  expect(starts).toHaveLength(2);
  const fresh = starts[1]!;
  expect(fresh.reference_step).toBe(2);
  expect(fresh.sources.filter(source => source.step !== 2)).toEqual(stale.sources.filter(source => source.step !== 2));
  expect(fresh.sources[1]!.expected_revision).not.toBe(stale.sources[1]!.expected_revision);
});
