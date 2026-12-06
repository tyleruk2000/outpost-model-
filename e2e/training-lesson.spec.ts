import { expect, test, type BrowserContext, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { AttributionResult, DatasetInfo, InspectResult, RunInfo, RunMetrics, TokeniserInfo } from "../web/src/api/types";
import type { LessonComparison } from "../web/src/features/runs/trainingLessonModel";

const firstText = "The birds near the river";
const updatedText = "The stones beside";
const lessonTitle = "From saved starting weights to trained weights";
const startPath = "/api/training-lesson/runs";

async function capture(target: Locator, info: TestInfo, name: string) {
  if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
  await target.evaluate(element => element.scrollIntoView({ block: "start", behavior: "instant" }));
  await target.screenshot({
    path: info.outputPath(`${name}.png`), animations: "disabled",
    style: ".shell__header { position: static !important; }",
  });
}

async function noPageOverflow(page: Page) {
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
}

async function keepTrafficLocal(context: BrowserContext, lab: URL, errors: string[]) {
  const socketOrigin = `${lab.protocol === "https:" ? "wss:" : "ws:"}//${lab.host}`;
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === lab.origin) return route.fallback();
    errors.push(`Request outside the lab: ${url.href}`);
    return route.abort("blockedbyclient");
  });
  await context.routeWebSocket(url => url.origin !== socketOrigin, socket => {
    errors.push(`Socket outside the lab: ${socket.url()}`);
    return socket.close();
  });
}

test("opens a saved tokeniser, trains one real CPU model and reads matched checkpoint evidence", async ({ context, page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  const lab = new URL(baseURL!);
  const errors: string[] = [];
  const expectedRefusals: string[] = [];
  await keepTrafficLocal(context, lab, errors);
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (message.type() !== "error") return;
    const expected = expectedRefusals.indexOf(message.location().url);
    if (expected >= 0 && message.text().includes("404")) expectedRefusals.splice(expected, 1);
    else errors.push(message.text());
  });

  let dataset!: DatasetInfo;
  let tokeniser!: TokeniserInfo;
  let run!: RunInfo;
  let metrics!: RunMetrics;
  let result!: LessonComparison;
  let path!: string;
  const panel = page.getByRole("region", { name: lessonTitle });
  const comparison = panel.getByRole("region", { name: "Comparison evidence" });
  const compareButton = panel.getByRole("button", { name: "Compare saved steps", exact: true });
  const later = panel.getByRole("combobox", { name: "Later checkpoint" });
  const textField = panel.getByRole("textbox", { name: "Text to continue" });

  const waitForPost = (pathname: string) => page.waitForResponse(response =>
    new URL(response.url()).pathname === pathname && response.request().method() === "POST");

  await test.step("prepare local authored text and fit its saved character tokeniser", async () => {
    const notes = [
      "The birds near the river are quiet in the afternoon. The stones beside the water hold the heat of the sun.",
      "The birds near the river return when the water falls. The stones beside the reeds take longer to dry.",
      "The birds near the river call in the cool evening. The stones beside the path are grey after the rain.",
    ];
    const text = Array.from({ length: 150 }, (_, index) => notes[index % notes.length]).join("\n");
    const saved = await request.post("/api/datasets", { data: {
      name: "River notebook", private: true, sources: [{ type: "text", title: "River notes", text }],
    } });
    expect(saved.ok(), await saved.text()).toBeTruthy();
    dataset = await saved.json();
    await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
    const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
    expect(fitted.ok(), await fitted.text()).toBeTruthy();
    tokeniser = await fitted.json();
    expect(tokeniser.dataset_id).toBe(dataset.id);
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  });

  await test.step("use the catalogue link and start training from Train with the keyboard", async () => {
    await page.setViewportSize({ width: 1440, height: 1080 });
    await page.goto(`/tokenisers/${tokeniser.id}`);
    await page.getByRole("link", { name: "Try the short training experiment with this tokeniser" }).press("Enter");
    await expect(page).toHaveURL(/\/train\/lesson$/);
    await expect(page).toHaveTitle("Watch training change a model · Model lab");
    await expect(page.getByRole("combobox", { name: "Saved dataset", exact: true })).toHaveValue(dataset.id);
    const savedTokeniser = page.getByRole("combobox", { name: "Saved tokeniser", exact: true });
    await expect(savedTokeniser).toHaveValue(tokeniser.id);
    const start = page.getByRole("button", { name: "Start short training run", exact: true });
    const setup = page.getByRole("region", { name: "Will 24 updates change the most likely next token?" });
    await page.getByRole("button", { name: "Light", exact: true }).click();
    await capture(setup, info, "training-setup-desktop-light");
    await page.setViewportSize({ width: 390, height: 844 });
    await noPageOverflow(page);
    await capture(setup, info, "training-setup-phone-light");
    await page.setViewportSize({ width: 1440, height: 1080 });
    const admission = waitForPost(startPath);
    await savedTokeniser.focus();
    // The field's help comes straight after it, then the start button.
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "Help with Saved tokeniser", exact: true })).toBeFocused();
    // Then the optional phrase and its help (added on purpose), then the start button.
    await page.keyboard.press("Tab");
    await expect(page.getByRole("textbox", { name: "Your phrase (optional)", exact: true })).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "Help with Your phrase (optional)", exact: true })).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(start).toBeFocused();
    await page.keyboard.press("Enter");
    const response = await admission;
    expect(response.ok(), await response.text()).toBeTruthy();
    expect(response.request().postDataJSON()).toEqual({ dataset_id: dataset.id, tokeniser_id: tokeniser.id });
    run = await response.json();
    expect(run.config).toMatchObject({
      dataset_id: dataset.id, tokeniser_id: tokeniser.id, training_lesson: 1,
      trained_on: { training_lesson: 1, dataset_private: true },
      device: "cpu", n_layer: 2, n_head: 2, n_embd: 64, block_size: 64, batch_size: 4, steps: 24,
    });
    await expect(page).toHaveURL(new RegExp(`/runs/${run.id}$`));
    await expect(panel).toBeVisible();
    await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible({ timeout: 45_000 });
    const finished = await (await request.get(`/api/runs/${run.id}`)).json();
    expect(finished.checkpoints).toEqual([0, 12, 24]);
    expect(finished.step).toBe(24);
    const rows = await request.get(`/api/runs/${run.id}/metrics`);
    expect(rows.ok()).toBeTruthy();
    metrics = await rows.json();
    expect(metrics.steps.map(row => row.step)).toEqual(Array.from({ length: 24 }, (_, index) => index + 1));
    expect(metrics.evals.map(row => row.step)).toEqual([0, 12, 24]);
    path = `/api/runs/${run.id}/training-lesson`;
  });

  await test.step("require private consent and recover from a missing-checkpoint refusal", async () => {
    const earlier = panel.getByRole("combobox", { name: "Earlier checkpoint" });
    await expect(earlier).toHaveValue("0");
    await expect(later).toHaveValue("24");
    await textField.fill(firstText);
    await expect(compareButton).toBeDisabled();
    await expect(comparison).toHaveCount(0);
    const submitted = { earlier_step: 0, later_step: 24, text: firstText };
    const privateResponse = await request.post(path, { data: submitted });
    expect(privateResponse.status()).toBe(403);
    expect(await privateResponse.json()).toMatchObject({ error: { code: "private_training_data" } });
    const consent = panel.getByRole("checkbox", { name: "Use this private model" });
    await consent.press("Space");
    await expect(consent).toBeChecked();
    await expect(compareButton).toBeEnabled();

    // Lose the requested checkpoint on one request. The actual server returns
    // its missing-file error, then the next request uses the selected pair.
    await page.route(`${lab.origin}${path}`, async route => {
      const body = route.request().postDataJSON();
      expect(body).toEqual({ ...submitted, confirm_private: true });
      const response = await route.fetch({ postData: { ...body, later_step: 23 } });
      expect(response.status()).toBe(404);
      expectedRefusals.push(route.request().url());
      await route.fulfill({ response });
    }, { times: 1 });
    await compareButton.press("Enter");
    await expect(panel.getByRole("alert")).toContainText("checkpoint_not_found");
    await expect(comparison).toHaveCount(0);
    await expect(later).toHaveValue("24");

    const measured = waitForPost(path);
    await compareButton.press("Enter");
    const response = await measured;
    expect(response.ok(), await response.text()).toBeTruthy();
    expect(response.headers()["cache-control"]).toBe("no-store");
    expect(response.request().postDataJSON()).toEqual({ ...submitted, confirm_private: true });
    result = await response.json();
    await expect(comparison.getByRole("heading", { name: "Step 0 to step 24" })).toBeFocused();
  });

  await test.step("match the comparison to the run's saved values and independent inspection", async () => {
    expect(result.run_id).toEqual(run.id);
    expect(result.inputs).toMatchObject({ dataset_id: dataset.id, tokeniser_id: tokeniser.id });
    expect(result.loss_windows).toMatchObject({ matched: true });
    const scope = comparison.getByRole("table", { name: "What stayed fixed and what was measured" });
    await expect(scope.getByRole("row", { name: /Both checkpoints read the same.*tokens/ })).toBeVisible();
    await expect(scope.getByRole("row", { name: /Prediction.*Calculated now/ })).toBeVisible();
    await expect(scope.getByRole("row", { name: /Loss.*Recorded during training.*held-back/ })).toBeVisible();
    await expect(scope.getByRole("row", { name: /Samples.*Saved during evaluation/ })).toBeVisible();
    const leaders = comparison.getByRole("table", { name: "Most likely next token at each step" });
    const firstLeader = result.candidates.find(candidate => candidate.earlier_rank === 1)!;
    const lastLeader = result.candidates.find(candidate => candidate.later_rank === 1)!;
    await expect(leaders.getByRole("row", { name: /Step 0/ })).toContainText(`ID ${firstLeader.id}`);
    await expect(leaders.getByRole("row", { name: /Step 24/ })).toContainText(`ID ${lastLeader.id}`);
    const shared = comparison.getByRole("region", { name: "Shared input tokens" });
    const pieces = shared.getByRole("list", { name: "Retained input tokens and IDs" });
    const renderedIds = await pieces.locator(".token__id").allTextContents();
    expect(renderedIds.map(Number)).toEqual(result.prompt.tokens.map(token => token.id));
    await shared.getByText("See the saved inputs").press("Enter");
    for (const id of [run.id, dataset.id, tokeniser.id]) await expect(shared.getByText(id, { exact: true })).toBeVisible();
    await shared.getByText("See the saved inputs").press("Enter");

    const losses = comparison.getByRole("region", { name: "Measured loss at each step" });
    const weights = comparison.getByRole("region", { name: "One weight before and after" });
    const odds = comparison.getByRole("region", { name: "Next-token chances" });
    const sides = ["earlier", "later"] as const;
    let inspectedWeight: number | undefined;
    for (const [column, side] of sides.entries()) {
      const checkpoint = result[side];
      const saved = metrics.evals.find(row => row.step === checkpoint.step)!;
      expect(checkpoint.evaluation).toEqual({
        train_loss: saved.train_loss, val_loss: saved.val_loss, sample: saved.sample, sample_settings: saved.sample_settings,
      });
      await expect(losses.getByRole("row", { name: /Training text/ }).getByRole("cell").nth(column)).toHaveAttribute("data-value", String(saved.train_loss));
      await expect(losses.getByRole("row", { name: /Held-back text/ }).getByRole("cell").nth(column)).toHaveAttribute("data-value", String(saved.val_loss));
      await expect(comparison.getByRole("region", { name: `Sample at step ${checkpoint.step}` })
        .getByTestId("training-lesson-sample")).toHaveJSProperty("textContent", saved.sample);

      const response = await request.post("/api/inspect", { data: {
        run_id: run.id, step: checkpoint.step, text: firstText, parts: ["embeddings", "odds"],
      } });
      expect(response.ok(), await response.text()).toBeTruthy();
      const independent: InspectResult = await response.json();
      expect(independent.tokens).toEqual(result.prompt.tokens);
      expect(independent.position).toBe(result.prompt.position);
      const weight = independent.embeddings!.token[independent.position]![0]!;
      // Explore quotes these tensors to four decimal places. The comparison
      // receipt keeps their full precision, which is also present in the panel.
      expect(weight).toBeCloseTo(result.weight[side], 4);
      await expect(weights.locator("dd").nth(column)).toHaveAttribute("data-value", String(result.weight[side]));
      expect(Number.isFinite(weight)).toBeTruthy();
      if (inspectedWeight !== undefined) expect(Math.abs(weight - inspectedWeight - result.weight.delta)).toBeLessThan(0.0001);
      inspectedWeight = weight;

      for (const candidate of result.candidates) {
        const rank = side === "earlier" ? candidate.earlier_rank : candidate.later_rank;
        if (rank !== null) expect(independent.odds!.raw[rank - 1]!.id).toBe(candidate.id);
        const raw = independent.odds!.raw.find(item => item.id === candidate.id);
        const probability = side === "earlier" ? candidate.earlier_prob : candidate.later_prob;
        expect(Number.isFinite(probability) && probability > 0 && probability <= 1).toBeTruthy();
        if (raw) expect(probability).toBeCloseTo(raw.prob, 4);
        else {
          // Explore's odds stop at twenty rows. Its per-token attribution can
          // check even a displayed candidate that ranks below those rows.
          const attribution = await request.post("/api/inspect/attribution", { data: {
            run_id: run.id, step: checkpoint.step, text: firstText, candidate: candidate.id,
          } });
          expect(attribution.ok(), await attribution.text()).toBeTruthy();
          const measured: AttributionResult = await attribution.json();
          expect(probability).toBeCloseTo(measured.prob, 4);
        }
        await expect(odds.locator(`[data-token-id="${candidate.id}"] [data-probability]`).nth(column)).toHaveAttribute("data-probability", String(probability));
      }
    }
    expect(result.weight.row).toBe(result.prompt.tokens.at(-1)!.id);
    expect(result.weight.delta).not.toBe(0);
    await expect(weights.locator("dd").nth(2)).toHaveAttribute("data-value", String(result.weight.delta));
    await expect(odds.getByText(/both columns use the same 0–/)).toBeVisible();
    const trackWidths = await odds.locator(".training-lesson__track").evaluateAll(tracks =>
      tracks.map(track => track.getBoundingClientRect().width));
    expect(Math.max(...trackWidths) - Math.min(...trackWidths)).toBeLessThan(1);
    await expect(page.locator("vite-error-overlay")).toHaveCount(0);
  });

  await test.step("read the real comparison in both themes at desktop and phone widths", async () => {
    for (const theme of ["Light", "Dark"] as const) {
      await page.setViewportSize({ width: 1440, height: 1080 });
      await page.getByRole("button", { name: theme, exact: true }).click();
      await capture(comparison, info, `training-comparison-desktop-${theme.toLowerCase()}`);
      await capture(panel.getByRole("list", { name: "Planned checkpoints" }), info, `training-steps-desktop-${theme.toLowerCase()}`);
      await page.setViewportSize({ width: 390, height: 844 });
      await noPageOverflow(page);
      for (const [caption, file] of [
        ["Most likely next token at each step", "training-leading-pieces"],
        ["What stayed fixed and what was measured", "training-measurement-scope"],
      ]) await capture(comparison.getByRole("table", { name: caption }), info, `${file}-390-${theme.toLowerCase()}`);
      await capture(comparison.getByRole("region", { name: "Next-token chances" }), info, `training-chances-phone-${theme.toLowerCase()}`);
      await capture(comparison.getByRole("region", { name: "One weight before and after" }), info, `training-weight-phone-${theme.toLowerCase()}`);
    }
  });

  await test.step("change the pair and edit the prompt without leaving earlier evidence visible", async () => {
    await panel.getByRole("combobox", { name: "Earlier checkpoint" }).focus();
    // Each checkpoint field is followed by its own help.
    await page.keyboard.press("Tab");
    await expect(panel.getByRole("button", { name: "Help with Earlier checkpoint", exact: true })).toBeFocused();
    await page.keyboard.press("Tab");
    await expect(later).toBeFocused();
    await later.selectOption("12");
    await expect(later).toHaveValue("12");
    await expect(comparison).toHaveCount(0);
    const intermediate = waitForPost(path);
    await compareButton.press("Enter");
    const response = await intermediate;
    expect(response.ok(), await response.text()).toBeTruthy();
    expect(response.request().postDataJSON()).toEqual({
      earlier_step: 0, later_step: 12, text: firstText, confirm_private: true,
    });
    await expect(comparison.getByRole("heading", { name: "Step 0 to step 12" })).toBeVisible();
    await textField.fill(updatedText);
    await expect(comparison).toHaveCount(0);
    await expect(later).toHaveValue("12");
    await noPageOverflow(page);
    await panel.getByRole("checkbox", { name: "Use this private model" }).press("Space");
    await expect(compareButton).toBeDisabled();
    expect(new URL(page.url()).search).toBe("");
  });

  expect(errors).toEqual([]);
});

test("contains one long piece from a saved byte-pair tokeniser at phone width", async ({ context, page, request, baseURL }, info) => {
  const errors: string[] = [];
  await keepTrafficLocal(context, new URL(baseURL!), errors);
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  const longPiece = "z".repeat(128);
  const datasetResponse = await request.post("/api/datasets", { data: {
    name: "Long-piece training text", sources: [{ type: "text", title: "Repeated labels", text: `${longPiece}\n`.repeat(800) }],
  } });
  expect(datasetResponse.ok(), await datasetResponse.text()).toBeTruthy();
  const dataset: DatasetInfo = await datasetResponse.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokeniserResponse = await request.post("/api/tokenisers", { data: {
    dataset_id: dataset.id, type: "bpe", vocab_size: 263,
  } });
  expect(tokeniserResponse.ok(), await tokeniserResponse.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await tokeniserResponse.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const admission = await request.post(startPath, { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id } });
  expect(admission.ok(), await admission.text()).toBeTruthy();
  const run: RunInfo = await admission.json();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/runs/${run.id}`);
  await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible({ timeout: 40_000 });
  const panel = page.getByRole("region", { name: lessonTitle });
  await expect(panel.getByRole("combobox", { name: "Later checkpoint" })).toHaveValue("24");
  await panel.getByRole("textbox", { name: "Text to continue" }).fill(longPiece);
  await panel.getByRole("button", { name: "Compare saved steps", exact: true }).press("Enter");
  const shared = panel.getByRole("region", { name: "Shared input tokens" });
  const strip = shared.getByRole("list", { name: "Retained input tokens and IDs" });
  const token = strip.getByRole("listitem");
  await expect(token).toHaveCount(1);
  await expect(token.locator(".token__text")).toHaveJSProperty("textContent", longPiece);
  const [stripBox, tokenBox] = await Promise.all([strip.boundingBox(), token.boundingBox()]);
  expect(tokenBox!.x).toBeGreaterThanOrEqual(stripBox!.x);
  expect(tokenBox!.x + tokenBox!.width).toBeLessThanOrEqual(stripBox!.x + stripBox!.width + 1);
  await token.locator(".token").focus();
  await expect(token.locator(".token")).toBeFocused();
  await noPageOverflow(page);
  await capture(shared, info, "training-long-piece-phone");
  expect(errors).toEqual([]);
});
