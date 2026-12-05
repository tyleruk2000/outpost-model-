import { readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";

const local = process.env.MODELLAB_MINILM_TEST_INPUT;
test("trains the pinned MiniLM and follows exact saved weights into Inspect and Evaluate", async ({ page, request, baseURL }, info) => {
  test.skip(!local, "Needs the approved offline MiniLM model, Python environment and frozen pair bundle");
  test.setTimeout(150_000);
  const errors: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(route.request().url());
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", event => { if (event.type() === "error") errors.push(event.text()); });
  const imported = await request.post("/api/embeddings/bundles/import-jsonl", { data: readFileSync(join(local!, "bundle.jsonl")) });
  expect(imported.ok(), await imported.text()).toBe(true);
  const bundle = await imported.json();
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/train?kind=minilm&bundle=" + bundle.bundle_id);
  await expect(page.getByRole("heading", { name: "Adapt a pretrained embedding model" })).toBeVisible();
  await page.getByRole("button", { name: "Verify local MiniLM", exact: true }).press("Enter");
  await expect(page.getByText(/Pinned model verified/)).toBeVisible();
  await page.getByRole("spinbutton", { name: "Updates", exact: true }).fill("1");
  await page.getByRole("spinbutton", { name: "Checkpoint interval", exact: true }).fill("1");
  await page.getByRole("spinbutton", { name: "Questions per update", exact: true }).fill("1");
  await page.getByRole("button", { name: "Check training input", exact: true }).press("Enter");
  await expect(page.getByText(/eligible questions retained/)).toBeVisible();
  await page.getByRole("button", { name: "Start MiniLM run", exact: true }).press("Enter");
  await expect(page).toHaveURL(/\/runs\/[a-f0-9]+$/, { timeout: 30_000 });
  await expect(page.getByText("Finished", { exact: true })).toBeVisible({ timeout: 80_000 });
  await expect(page.getByRole("heading", { name: "Contrastive batch loss", exact: true })).toBeVisible();
  const run = page.url().split("/").at(-1)!;
  await expect(page.getByRole("link", { name: "Inspect encoder at update 1" })).toBeVisible();
  await page.getByRole("link", { name: "Inspect encoder at update 1" }).press("Enter");
  await expect(page.getByRole("heading", { name: "MiniLM at saved update 1" })).toBeVisible();
  await page.getByRole("button", { name: "Inspect MiniLM", exact: true }).press("Enter");
  await expect(page.getByRole("figure", { name: "How MiniLM makes a search vector" })).toBeVisible();
  const measured = page.getByRole("region", { name: "Measured MiniLM states" });
  await expect(measured.getByText(/6 layers · 12 attention heads · 384 coordinates/)).toBeVisible({ timeout: 20_000 });
  await expect(measured.getByRole("table", { name: "MiniLM pieces and attention weights" }).getByText("[CLS]", { exact: true })).toBeVisible();
  await expect(measured.getByRole("table", { name: "MiniLM pieces and attention weights" }).getByText("[SEP]", { exact: true })).toBeVisible();
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    const flow = page.getByRole("figure", { name: "How MiniLM makes a search vector" });
    await flow.evaluate(element => element.scrollIntoView({ block: "center" }));
    await flow.screenshot({ path: info.outputPath("minilm-search-vector.png") });
  }
  const chart = measured.getByLabel(/Measured value.*use the arrow keys/);
  await chart.focus();
  await chart.press("End");
  await measured.getByText("Read the layer values as numbers").press("Enter");
  await expect(measured.getByText(/After layer 6/)).toBeVisible();
  await page.emulateMedia({ reducedMotion: "reduce" });
  const themes = page.getByRole("group", { name: "Theme" });
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 920 });
    for (const theme of ["Light", "Dark"]) {
      await themes.getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      const firstId = measured.getByRole("cell", { name: "101", exact: true });
      expect(await firstId.evaluate(cell => { const range = document.createRange(); range.selectNodeContents(cell); return range.getClientRects().length; })).toBe(1);
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) await measured.screenshot({ path: info.outputPath("minilm-inspect-" + width + "-" + theme + ".png") });
    }
  }
  if (process.env.MODELLAB_MINILM_TEST_EXPORT === "1") {
    const exportView = page.getByRole("region", { name: "ONNX worker comparison" });
    await expect(exportView.getByRole("figure", { name: "From saved weights to a worker's rank" })).toBeVisible();
    await exportView.getByRole("button", { name: "Check saved export in the worker", exact: true }).press("Enter");
    await expect(exportView.getByText("Passed these frozen numerical checks", { exact: true })).toBeVisible({ timeout: 65_000 });
    await expect(exportView.getByText("46,881,792", { exact: true })).toBeVisible();
    await expect(exportView.getByText(/pairs changed order/)).toBeVisible();
    await exportView.getByText("Read the measured passage text", { exact: true }).press("Enter");
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 920 });
      for (const theme of ["Light", "Dark"]) {
        await themes.getByRole("button", { name: theme, exact: true }).press("Enter");
        await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
        if (process.env.MODELLAB_LEARNING_SCREENSHOTS) await exportView.screenshot({ path: info.outputPath("minilm-onnx-" + width + "-" + theme + ".png") });
      }
    }
    await exportView.getByRole("combobox", { name: "Quantised weight scale", exact: true }).selectOption("tensor");
    await expect(exportView.getByText("Passed these frozen numerical checks", { exact: true })).toHaveCount(0);
    await exportView.getByRole("button", { name: "Check saved export in the worker", exact: true }).press("Enter");
    await expect(exportView.getByText("Missed one or more frozen numerical checks", { exact: true })).toBeVisible({ timeout: 65_000 });
    await page.route("**/api/embeddings/minilm/onnx/setup", route => route.fulfill({ json: { configured: false } }));
    await page.reload();
    await expect(exportView.getByRole("heading", { name: "Local ONNX export tools required" })).toBeVisible();
    await expect(exportView.getByRole("button", { name: "Check saved export in the worker", exact: true })).toHaveCount(0);
    await exportView.getByRole("combobox", { name: "Quantised weight scale", exact: true }).selectOption("tensor");
    const requestPromise = page.waitForRequest(event => event.method() === "POST" && event.url().endsWith("/compare"));
    await exportView.getByRole("button", { name: "Open saved comparison", exact: true }).press("Enter");
    expect((await requestPromise).postDataJSON()).toMatchObject({ per_channel: false, reuse_only: true });
    await expect(exportView.getByText("Missed one or more frozen numerical checks", { exact: true })).toBeVisible();
  }
  await page.getByRole("navigation", { name: "Embeddings stages" }).getByRole("link", { name: "Evaluate" }).press("Enter");
  await expect(page).toHaveURL(new RegExp("/embeddings/evaluate\\?run=" + run + "&step=1"));
  await page.getByRole("button", { name: "Measure saved evaluation", exact: true }).press("Enter");
  const evaluation = page.getByRole("region", { name: "MiniLM held-back evaluation" });
  await expect(evaluation.getByRole("heading", { name: "Held-back validation" })).toBeVisible({ timeout: 35_000 });
  await expect(evaluation.getByText(/worsened/).first()).toBeVisible();
  const question = evaluation.getByRole("region", { name: "Question from the saved pair bundle" });
  await expect(question.getByRole("link", { name: "Open the saved question and grades" })).toHaveAttribute("href",
    new RegExp("^/embeddings/" + bundle.bundle_id + "\\?question="));
  await evaluation.getByText("Read saved passage text", { exact: true }).first().press("Enter");
  await expect(evaluation.locator("details[open] p").first()).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) await evaluation.screenshot({ path: info.outputPath("minilm-evaluate-390.png") });
  expect(errors).toEqual([]);
});
