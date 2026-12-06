import { expect, test } from "@playwright/test";
import { randomBytes } from "node:crypto";
import { formatValue } from "../web/src/components/chart";
import { formatProbability } from "../web/src/components/format";
import type { CapturedStep } from "../web/src/features/microscope/debugger/debuggerApi";
import type { TargetData } from "../web/src/features/microscope/targets/targetsApi";

test("one verified example stays connected through captured arithmetic and inference", async ({ page, request, baseURL }, info) => {
  const created = await request.post('/api/tiny-laboratory/runs', { data: { request_id: randomBytes(16).toString('hex'), horizon: 3 } });
  expect(created.ok()).toBeTruthy();
  const id = (await created.json()).id;
  await expect.poll(async () => (await (await request.get(`/api/tiny-laboratory/runs/${id}`)).json()).status).toBe('stopped');
  const failures: string[] = [];
  const posts: string[] = [];
  let expectedRefusal = false;
  const origin = new URL(baseURL!).origin;
  page.on("pageerror", error => failures.push(error.message));
  page.on("console", message => {
    if (message.type() !== "error") return;
    if (expectedRefusal && message.location().url.endsWith("/api/model-debugger/start") && message.text().includes("409")) return;
    failures.push(message.text());
  });
  page.on("request", request => { if (request.method() === "POST") posts.push(new URL(request.url()).pathname); });
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    failures.push("Request outside the disposable lab");
    return route.abort();
  });
  await page.clock.install();
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto('/learn');
  await page.getByRole('link', { name: 'Follow one real example through the model' }).click();
  await page.getByRole('combobox', { name: 'Training run', exact: true }).selectOption(id);
  const example = page.getByRole('combobox', { name: 'Example', exact: true });
  await expect(page).toHaveTitle("Follow one example · Model lab");
  await expect(example).toHaveValue('stream_window');
  const start = page.getByLabel("Start at token", { exact: true });
  await expect(start).toHaveAccessibleDescription(/0 starts at the first piece/);
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 900 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_SCREENSHOTS_DIR) {
      await page.locator(".follow-setup").screenshot({ path: info.outputPath(`follow-setup-${width}-${theme.toLowerCase()}.png`) });
    }
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
  await start.fill("1");
  const open = page.getByRole('button', { name: 'Follow this example', exact: true });
  expect(posts).toEqual([]);
  const read = () => page.waitForResponse(response => new URL(response.url()).pathname === "/api/model-targets/read");
  const windowRead = read();
  await open.press("Enter");
  const chosen: TargetData = await (await windowRead).json();
  expect(chosen).toMatchObject({ mode: "stream_window", rows: [{ stream_start: 1 }] });
  const trainingExample = page.getByRole("region", { name: "Training example" });
  await expect(trainingExample).toContainText("Chosen passage from the training split · saved step 0 · starts at token 1");
  await expect(page.getByLabel("Decoded training window")).toHaveText(chosen.rows[0]!.decoded_text);
  await page.getByRole("button", { name: "Clear lesson", exact: true }).press("Enter");
  const beforeSelection = posts.length;
  await example.selectOption('next_batch');
  await expect(example).toHaveAccessibleDescription(/recreates the next batch from the checkpoint/);
  expect(posts.length).toBe(beforeSelection);
  const batchRead = read();
  await open.press("Enter");
  const batch: TargetData = await (await batchRead).json();
  expect(batch.next_batch).toMatchObject({ status: "reproduced", update: 1 });
  await expect(trainingExample).toContainText("Reproduced batch for update 1 from saved step 0");
  await expect(page.getByRole('heading', { name: 'Start with writing', exact: true })).toBeVisible();
  await page.getByRole('button', { name: '5. Make questions and answers', exact: true }).click();
  await page.getByRole('button', { name: 'Prediction at position 2', exact: true }).click();
  await expect(page.getByRole('combobox', { name: 'Prediction position', exact: true })).toHaveValue('2');
  await page.getByRole('button', { name: '10. Mix and transform information', exact: true }).click();
  const recording = page.waitForResponse(async response => new URL(response.url()).pathname === "/api/model-debugger/status"
    && response.ok() && (await response.json()).phase === "ready");
  const capture = page.getByRole('button', { name: 'Capture one isolated update', exact: true });
  await expect(capture).toHaveAccessibleDescription(/one update on a temporary copy.*reproduced batch for update 1/);
  await capture.press("Enter");
  const { record } = (await (await recording).json()).capture as CapturedStep;
  expect(record.prepare.batch.inputs[0]).toEqual(batch.rows[0]!.inputs);
  await expect(page.getByRole('heading', { name: 'Follow one attention connection' })).toBeVisible();
  await page.getByRole("button", { name: "13. Measure the prediction error" }).press("Enter");
  const loss = page.getByRole("table", { name: "From one answer to the batch loss" });
  await expect(loss.getByRole("row", { name: /Chance/ })).toContainText(formatProbability(record.prediction.target_probability));
  const position = record.probe.position;
  const recordingSummary = page.locator("p").filter({ has: page.getByText("Displayed recording:", { exact: true }) });
  await expect(recordingSummary).toContainText(`position ${position + 1} (stored index ${position})`, { timeout: 2_000 });
  await expect(loss.getByRole("row", { name: `Position ${position + 1} loss`, exact: false }))
    .toContainText(formatValue(record.loss.per_position[record.probe.batch_row]![position]!));
  await expect(loss.getByRole("row", { name: /Batch mean/ })).toContainText(`${formatValue(record.loss.mean_nats)} nats per token`);
  const readOnly = posts.length;
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 900 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_SCREENSHOTS_DIR) {
      await page.getByRole("region", { name: "From one answer to the batch loss" }).screenshot({
        path: info.outputPath(`follow-loss-${width}-${theme.toLowerCase()}.png`),
        style: ".shell__header { visibility: hidden !important }",
      });
    }
  }
  expect(posts.length).toBe(readOnly);
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.getByRole('button', { name: '10. Mix and transform information', exact: true }).press("Enter");
  await page.getByRole('combobox', { name: 'Position to compare with', exact: true }).selectOption('1');
  await page.getByText("Exact attention arithmetic", {exact:true}).click();
  await expect(page.getByRole("table", { name: "Query-key products", exact:true })).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.addStyleTag({ content: ".machine-name, .shell__data-dir { visibility: hidden !important; } .shell__header { position: static !important; }" });
    await page.getByRole("region", {name:"Actual attention and neuron arithmetic"}).screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/follow-example-light.png` });
    await page.getByRole('button', { name: 'Dark', exact: true }).click();
    await page.getByRole("region", {name:"Actual attention and neuron arithmetic"}).screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/follow-example-dark.png` });
  }
  await page.getByText('Choose a layer, attention head and weight to capture', { exact: true }).click();
  await page.getByRole('button', { name: 'Read saved weight names', exact: true }).click();
  await expect(page.getByRole('combobox', { name: 'Weight tensor', exact: true })).toBeVisible();
  await page.getByLabel('First weight column', { exact: true }).fill('2');
  expectedRefusal = true;
  await page.route('**/api/model-debugger/start', route => route.fulfill({ status: 409, contentType: 'application/json',
    body: JSON.stringify({ error: { code: 'debugger_busy', message: 'A replacement cannot start yet.' } }) }));
  await page.getByRole('button', { name: 'Replace recording with selected probe', exact: true }).click();
  await expect(page.getByText('A replacement cannot start yet.')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Follow one attention connection' })).toBeVisible();
  await expect(page.locator('p').filter({ has: page.getByText('Displayed recording:', { exact: true }) })).toContainText('column 0');
  await page.unroute('**/api/model-debugger/start');
  expectedRefusal = false;
  await page.getByRole('button', { name: '15. Make an AdamW update', exact: true }).click();
  await expect(page.getByText(/AdamW uses|optimiser/i).first()).toBeVisible();
  await page.getByRole('button', { name: '18. Generate with saved weights', exact: true }).click();
  await page.getByRole('button', { name: 'Generate three pieces', exact: true }).click();
  await page.getByText('Exact generation decisions', {exact:true}).click();
  await expect(page.getByRole('table', { name: 'Actual greedy decisions from the named saved model' })).toBeVisible();
  const detail = await (await request.get(`/api/tiny-laboratory/runs/${id}`)).json();
  expect(detail.step).toBe(0); // The isolated capture and inference never advance the saved run.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  for (const theme of ['Light', 'Dark']) {
    await page.getByRole('button', {name:theme, exact:true}).click();
    const stages = page.getByRole('navigation', {name:'Follow the data stages'}).getByRole('button');
    for (let stage = 0; stage < 18; stage++) {
      await stages.nth(stage).click();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
    }
  }
  const beforeExpiry = posts.length;
  await page.clock.fastForward(15 * 60_000);
  await expect(trainingExample).toHaveCount(0);
  await expect(open).toBeVisible();
  expect(posts.length).toBe(beforeExpiry);

  const finalRun = await request.post(`/api/tiny-laboratory/runs/${id}/advance`, {
    data: { request_id: randomBytes(16).toString("hex"), revision: detail.revision, count: 3 },
  });
  expect(finalRun.ok(), await finalRun.text()).toBeTruthy();
  await expect.poll(async () => (await (await request.get(`/api/tiny-laboratory/runs/${id}`)).json()).step).toBe(3);
  await page.goto(`/learn/follow?run=${id}&step=3`);
  await expect(page.getByRole("combobox", { name: "Saved step", exact: true })).toHaveValue("3");
  await example.selectOption("next_batch");
  await open.press("Enter");
  await expect(page.getByRole("alert")).toContainText("There is no next batch. Choose a short passage");
  await example.selectOption("stream_window");
  await open.press("Enter");
  await expect(trainingExample).toContainText("Chosen passage from the training split · saved step 3");
  await page.getByRole("button", { name: "7. Look up a token vector" }).press("Enter");
  await expect(page.getByRole("button", { name: "Capture one isolated update", exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Calculate this prediction", exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
  expect(failures).toEqual([]);
});
