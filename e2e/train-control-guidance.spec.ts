import { expect, test, type Locator, type TestInfo } from "@playwright/test";
import type { KindInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";

async function checkAdvice(row: Locator) {
  await expect(row.locator(".control-help__short").first()).toHaveText(/\S/);
  const help = row.getByRole("button", { name: /^Help with / }).first();
  await help.press("Enter");
  await expect(row.locator(".control-help__facts > div").first()).toBeVisible();
  await help.press("Enter");
}

test("explains the live settings for all three model kinds while keeping training deliberate", async ({ page, request, baseURL }, info: TestInfo) => {
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  assertDisposableDataDir((await system.json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const writes: string[] = [];
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  page.on("request", outgoing => {
    const resource = new URL(outgoing.url()).pathname;
    // Two POSTs only read: the size estimate, and the layer diagram asking the chosen
    // character tokeniser for its IDs of "c" and "a" (`/api/tokenisers/{id}/encode`).
    const reads = resource.endsWith("/estimate") || /^\/api\/tokenisers\/[^/]+\/encode$/.test(resource);
    if (outgoing.method() === "POST" && !reads) writes.push(resource);
  });
  const save = async (target: Locator, name: string) => {
    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 950 });
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await target.screenshot({ path: info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`),
          animations: "disabled", style: ".shell__header { position: static !important; }" });
      }
    }
  };
  const kinds = await (await request.get("/api/kinds")).json() as KindInfo[];
  const fields = (id: string) => kinds.find(kind => kind.id === id)!.settings.fields;
  const datasetResponse = await request.post("/api/datasets", { data: {
    name: "Train control example", sources: [{ type: "sample" }],
  } });
  expect(datasetResponse.ok(), await datasetResponse.text()).toBe(true);
  const dataset = await datasetResponse.json();
  const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char", vocab_size: null } });
  expect(tokeniser.ok(), await tokeniser.text()).toBe(true);
  const corpus = await request.post("/api/embeddings/bundles/authored");
  expect(corpus.ok(), await corpus.text()).toBe(true);
  const { bundle_id: bundleId } = await corpus.json();

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/train");
  await expect(page).toHaveTitle("Train · Model lab");
  await expect(page.locator("vite-error-overlay")).toHaveCount(0);
  const kind = page.getByRole("combobox", { name: "Model kind", exact: true });
  await expect(kind).toHaveValue("gpt");
  await expect(kind.getByRole("option", { name: "Embedding model from scratch" })).toHaveCount(1);
  await expect(kind.getByRole("option", { name: "Adapt a pretrained embedding model" })).toHaveCount(1);
  await expect(kind).toBeInViewport();
  await save(page.locator(".train-kind"), "train-model-kinds");

  // Every setting past the dataset, tokeniser and preset is one action away (changed on purpose).
  await page.locator("summary", { hasText: "Every setting, one line each" }).press("Enter");
  for (const field of fields("gpt")) {
    const control = page.locator(`[id="train-field-${field.name}"]`);
    await expect(control, field.name).toBeVisible();
    const row = control.locator(field.removes ? "xpath=ancestor::li[contains(@class, 'switch')]" : "xpath=ancestor::div[contains(@class, 'setting')][last()]");
    await checkAdvice(row);
  }
  const width = page.getByLabel("Width", { exact: true });
  const widthRow = width.locator("xpath=ancestor::div[contains(@class, 'setting')][last()]");
  await widthRow.getByRole("button", { name: "Help with Width", exact: true }).press("Enter");
  await expect(widthRow.getByText("Higher", { exact: true })).toBeVisible();
  await expect(widthRow.getByText("Lower", { exact: true })).toBeVisible();
  await expect(widthRow.getByText("Technical detail", { exact: true })).toBeVisible();
  await expect(widthRow.getByText(/weight tables grow with the width squared/)).toBeVisible();
  await save(widthRow, "train-width");
  await width.fill("96");
  await expect(page.getByRole("figure", { name: "What one practice batch will use" })).toContainText("vectors of 96 numbers");
  const removal = page.getByRole("checkbox", { name: "No causal mask", exact: true });
  await removal.press("Space");
  await expect(removal).toBeChecked();
  await page.getByRole("button", { name: "Help with No causal mask", exact: true }).press("Enter");
  await expect(page.getByText("Remove causal mask", { exact: true })).toBeVisible();
  await removal.press("Space");

  await kind.selectOption("embedding");
  await expect(page).toHaveURL(/\/train\?kind=embedding$/);
  await expect(page.getByRole("heading", { name: "Train an embedding model from scratch" })).toBeVisible();
  await page.getByRole("combobox", { name: "Saved corpus", exact: true }).selectOption(bundleId);
  await page.getByText("Training settings", { exact: true }).press("Enter");
  for (const field of fields("embedding").filter(field => !["pair_bundle_id", "preset", "device"].includes(field.name))) {
    const control = page.getByLabel(field.label, { exact: true });
    await expect(control, field.name).toBeVisible();
    await checkAdvice(control.locator("xpath=ancestor::div[contains(@class, 'setting')][last()]"));
  }
  const temperature = page.getByLabel("Training temperature", { exact: true });
  const scratchRow = temperature.locator("xpath=ancestor::div[contains(@class, 'setting')][last()]");
  await scratchRow.getByRole("button", { name: "Help with Training temperature", exact: true }).press("Enter");
  await expect(scratchRow.getByText(/flatter shares/i)).toBeVisible();
  await save(scratchRow, "train-scratch-temperature");

  await kind.selectOption("minilm");
  await expect(page).toHaveURL(/\/train\?kind=minilm$/);
  await expect(page.getByRole("heading", { name: "Adapt a pretrained embedding model" })).toBeVisible();
  await page.getByRole("combobox", { name: "Saved pair bundle", exact: true }).selectOption(bundleId);
  for (const field of fields("minilm").filter(field => !["base_id", "pair_bundle_id", "device"].includes(field.name))) {
    const control = field.name === "checkpoint_location_id" ? page.getByRole("combobox", { name: field.label, exact: true }) :
      page.getByRole("spinbutton", { name: field.label, exact: true });
    await expect(control, field.name).toBeVisible();
    await checkAdvice(control.locator("xpath=ancestor::div[contains(@class, 'setting')][last()]"));
  }
  const rate = page.getByLabel("Learning rate", { exact: true });
  await expect(rate).toHaveAccessibleDescription(/rate stays fixed/i);
  await expect(page.getByRole("button", { name: "Check training input", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Start MiniLM run", exact: true })).toBeDisabled();
  const checkpoint = page.getByRole("combobox", { name: "Checkpoint location", exact: true });
  await expect(checkpoint.getByRole("option", { name: "Lab data folder", exact: true })).toHaveCount(1);
  await save(rate.locator("xpath=ancestor::div[contains(@class, 'setting')][last()]"), "train-minilm-learning-rate");
  expect(writes).toEqual([]);
  expect(errors).toEqual([]);
});
