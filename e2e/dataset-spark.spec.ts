import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { DatasetInfo, DatasetProcessors, SparkDatasetReceipt } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const processorsPath = "/api/datasets/processors";
const fixtureName = "Private Spark sample";

async function watchLocalRequests(page: Page, baseURL: string) {
  const origin = new URL(baseURL).origin;
  const failures: string[] = [];
  const writes: string[] = [];
  page.on("pageerror", error => failures.push(error.message));
  page.on("console", msg => { if (msg.type() === "error" || msg.type() === "warning") failures.push(msg.text()); });
  await page.route("**/*", route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== origin) {
      failures.push(`Request outside the lab to ${url.origin}`);
      return route.abort();
    }
    if (request.method() !== "GET") writes.push(url.pathname);
    return route.continue();
  });
  return { failures, writes };
}

/** The processor choice sits in the new-dataset form's closed Advanced section. */
async function openAdvanced(page: Page) {
  await page.locator("summary", { hasText: "Advanced: split processor" }).press("Enter");
}

async function addSample(page: Page) {
  await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("sample");
  await page.getByRole("button", { name: "Add source", exact: true }).press("Enter");
  await page.getByRole("textbox", { name: "Name" }).fill(fixtureName);
  await page.getByRole("checkbox", { name: "Mark this dataset private" }).press("Space");
}

async function checkLayout(page: Page, width: number, theme: "Light" | "Dark") {
  await page.setViewportSize({ width, height: 900 });
  await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
  await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
}

async function capture(section: Locator, info: TestInfo, name: string) {
  if (process.env.MODELLAB_SPARK_UI_SCREENSHOTS !== "1") return;
  await section.evaluate(element => element.scrollIntoView({ block: "center" }));
  await section.screenshot({ path: info.outputPath(name + ".png") });
}

async function checkReceipt(page: Page, receipt: SparkDatasetReceipt) {
  const saved = page.getByRole("region", { name: "Saved Spark receipt" });
  await expect(saved.getByText(`Apache Spark ${receipt.engine_version}`, { exact: true })).toBeVisible();
  for (const [term, value] of [
    ["Retained documents", receipt.documents.toLocaleString("en-GB")],
    ["Training characters", receipt.train_chars.toLocaleString("en-GB")],
    ["Validation characters", receipt.validation_chars.toLocaleString("en-GB")],
    ["Spark stage", `${receipt.elapsed_seconds} s`],
  ]) {
    await expect(saved.getByText(term, { exact: true }).locator("xpath=following-sibling::dd[1]")).toHaveText(value);
  }
}

test("opens the real Spark split, follows background work and reloads its saved receipt", async ({ page, request, baseURL }, info) => {
  test.skip(process.env.MODELLAB_E2E_SPARK !== "1", "Requires the installed optional Spark environment and Java 21.");
  const { failures, writes } = await watchLocalRequests(page, baseURL!);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/datasets");
  await expect(page.getByRole("heading", { name: "Datasets", exact: true })).toBeVisible();
  const presence = page.waitForResponse(response => new URL(response.url()).pathname === processorsPath);
  await page.getByRole("button", { name: "New dataset" }).press("Enter");
  await openAdvanced(page);
  const capabilityResponse = await presence;
  expect(capabilityResponse.ok()).toBe(true);
  const capabilities: DatasetProcessors = await capabilityResponse.json();
  expect(capabilities.spark.available, `Spark setup check: ${capabilities.spark.reason}`).toBe(true);
  await expect(page.getByText(/The lab found the local Spark files/)).toBeVisible();
  expect((await (await request.get("/api/datasets")).json())).toEqual([]);
  const tasks = await (await request.get("/api/tasks")).json();
  expect(tasks.tasks.filter((task: { kind: string }) => task.kind === "dataset_build")).toEqual([]);
  expect(writes).toEqual([]);

  await addSample(page);
  const python = page.getByRole("radio", { name: "Python (default)" });
  const spark = page.getByRole("radio", { name: "Apache Spark (local)" });
  await expect(python).toBeChecked();
  await python.press("ArrowDown");
  await expect(spark).toBeChecked();
  const make = page.getByRole("button", { name: "Make dataset", exact: true });

  await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("export");
  const unusedPath = "/unused-spark-test-export";
  await page.getByRole("textbox", { name: "Exported dataset folder" }).fill(unusedPath);
  await page.getByRole("button", { name: "Add source", exact: true }).press("Enter");
  await expect(spark).toBeChecked();
  await expect(page.getByText(/Spark only accepts the built-in sample/)).toBeVisible();
  await expect(make).toBeDisabled();
  expect(writes).toEqual([]);
  await spark.press("ArrowUp");
  await expect(python).toBeChecked();
  await expect(make).toBeEnabled();
  await page.getByRole("button", { name: `Remove ${unusedPath}` }).press("Enter");
  await python.press("ArrowDown");
  await expect(spark).toBeChecked();
  await expect(make).toBeEnabled();

  const picker = page.getByRole("group", { name: "Split processor" });
  for (const width of [390, 1440]) {
    for (const theme of ["Light", "Dark"] as const) {
      await checkLayout(page, width, theme);
      await expect(spark).toBeChecked();
      await capture(picker, info, `spark-choice-${width}-${theme.toLowerCase()}`);
    }
  }
  expect(writes).toEqual([]);

  const response = page.waitForResponse(reply =>
    new URL(reply.url()).pathname === "/api/datasets" && reply.request().method() === "POST");
  await make.press("Enter");
  const started = await response;
  expect(started.ok()).toBe(true);
  const building: DatasetInfo = await started.json();
  expect(building).toMatchObject({ name: fixtureName, status: "building", processor: "spark", processor_receipt: null, private: true });
  const row = page.getByRole("row", { name: new RegExp(fixtureName) });
  await expect(row.getByText("Building", { exact: true })).toBeVisible();
  await row.getByRole("link", { name: fixtureName }).press("Enter");
  const progress = page.getByRole("region", { name: "Building the dataset" });
  await expect(page.getByRole("button", { name: "Cancel build", exact: true })).toBeVisible();
  await expect(progress.getByText("Splitting documents with Spark", { exact: true })).toBeVisible();
  await progress.getByRole("link", { name: "Downloads and tasks" }).press("Enter");
  const taskLink = page.getByRole("link", { name: `Making the dataset ${fixtureName}` });
  const task = page.getByRole("region", { name: "Tasks" }).getByRole("listitem").filter({ has: taskLink });
  await expect(task.getByText("Running · Splitting documents with Spark", { exact: true })).toBeVisible();
  await expect(task.getByRole("progressbar")).toHaveCount(0);
  await taskLink.press("Enter");
  await expect(page.getByText("Ready", { exact: true })).toBeVisible({ timeout: 90_000 });

  await page.getByRole("link", { name: "Pipeline", exact: true }).press("Enter");
  await expect(page).toHaveURL(`/datasets/${building.id}?view=pipeline`);
  await expect(page).toHaveTitle(/Model lab/i);
  const saved = await request.get(`/api/datasets/${building.id}`);
  expect(saved.ok()).toBe(true);
  const ready: DatasetInfo = await saved.json();
  expect(ready).toMatchObject({ status: "ready", processor: "spark", private: true });
  const receipt = ready.processor_receipt!;
  expect(receipt).toMatchObject({ engine: "spark", schema_version: 1, documents: 1, train_chars: 17802, validation_chars: 1977 });
  expect(receipt.elapsed_seconds).toBeGreaterThan(0);
  await info.attach("saved-spark-receipt", { body: JSON.stringify(receipt, null, 2), contentType: "application/json" });
  await checkReceipt(page, receipt);
  await page.reload();
  await expect(page.getByRole("heading", { name: fixtureName, exact: true })).toBeVisible();
  await checkReceipt(page, receipt);

  const diagram = page.getByRole("region", { name: "Text preparation" });
  for (const width of [390, 1440]) {
    for (const theme of ["Light", "Dark"] as const) {
      await checkLayout(page, width, theme);
      await expect(diagram.getByRole("list", { name: "Text preparation steps" })).toBeVisible();
      await capture(diagram, info, `spark-result-${width}-${theme.toLowerCase()}`);
    }
  }
  await expect(diagram.getByText(receipt.source_sha256)).toBeHidden();
  await diagram.getByText("Source and output digests", { exact: true }).press("Enter");
  await expect(diagram.getByText(receipt.source_sha256)).toBeVisible();
  await expect(diagram.getByText(receipt.output_sha256)).toBeVisible();
  expect(writes).toEqual(["/api/datasets"]);
  expect(failures).toEqual([]);
});

test("keeps Python available when the local Spark runtime is unconfigured", async ({ page, request, baseURL }, info) => {
  test.skip(process.env.MODELLAB_E2E_SPARK_UNCONFIGURED !== "1", "Requires an explicit run without a Java home in the lab environment.");
  const { failures, writes } = await watchLocalRequests(page, baseURL!);
  await page.goto("/datasets");
  const presence = page.waitForResponse(response => new URL(response.url()).pathname === processorsPath);
  await page.getByRole("button", { name: "New dataset" }).press("Enter");
  await openAdvanced(page);
  const capabilities: DatasetProcessors = await (await presence).json();
  expect(capabilities.spark.available).toBe(false);
  await expect(page.getByText(/Spark is unavailable.*Java 21/)).toBeVisible();
  await addSample(page);
  await expect(page.getByRole("radio", { name: "Python (default)" })).toBeChecked();
  await expect(page.getByRole("radio", { name: "Apache Spark (local)" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Make dataset", exact: true })).toBeEnabled();
  expect((await (await request.get("/api/datasets")).json())).toEqual([]);
  await capture(page.getByRole("group", { name: "Split processor" }), info, "spark-unconfigured");

  // The host's process environment stays fixed. Control the next two browser
  // responses to exercise a failed check followed by a successful one.
  let finishFailure!: () => void;
  const waitBeforeFailure = new Promise<void>(resolve => { finishFailure = resolve; });
  let checks = 0;
  await page.route("**" + processorsPath, async route => {
    checks++;
    if (checks === 1) {
      await waitBeforeFailure;
      await route.fulfill({ contentType: "application/json", body: "{" });
    } else {
      await route.fulfill({ json: { ...capabilities, spark: { ...capabilities.spark, available: true, reason: null } } });
    }
  });
  const recheck = page.getByRole("button", { name: "Check Spark setup again", exact: true });
  await recheck.press("Enter");
  await expect(recheck).toBeFocused();
  await expect(recheck).toHaveAttribute("aria-disabled", "true");
  await expect(page.getByRole("button", { name: "Make dataset", exact: true })).toBeEnabled();
  await capture(page.getByRole("group", { name: "Split processor" }), info, "spark-recheck-pending");
  await recheck.press("Enter");
  expect(checks).toBe(1);
  finishFailure();
  await expect(page.getByText("Could not check for local Spark.")).toBeVisible();
  await expect(recheck).toBeFocused();
  await recheck.press("Space");
  await expect(page.getByRole("radio", { name: "Apache Spark (local)" })).toBeEnabled();
  await expect(recheck).toBeFocused();
  expect(checks).toBe(2);

  await page.getByRole("link", { name: "Spark setup and terminal guide" }).press("Enter");
  await expect(page).toHaveURL("/guides/spark-processing");
  await expect(page.getByRole("heading", { name: "Set up the optional tools" })).toBeVisible();
  await expect(page.getByText(/25 MiB per encoded line/)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Repeat the calculation by hand" })).toBeVisible();
  expect(writes).toEqual([]);
  expect(failures).toEqual([]);
});

test("explains saved legacy, converted and mixed imported text using real records", async ({ page, request, baseURL }, info) => {
  const { failures, writes } = await watchLocalRequests(page, baseURL!);
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  const data = assertDisposableDataDir((await system.json()).data_dir);
  const legacyId = "ca1100000001";
  const legacy = join(data, "datasets", legacyId);
  const train = "0123456789abcd";
  const validation = "UVWXYZ";
  await mkdir(join(data, "datasets"), { recursive: true });
  await mkdir(legacy);
  await Promise.all([
    writeFile(join(legacy, "train.txt"), train, { flag: "wx" }),
    writeFile(join(legacy, "val.txt"), validation, { flag: "wx" }),
    writeFile(join(legacy, "info.json"), JSON.stringify({
      id: legacyId, name: "Legacy notebook", source_dir: null, files: [{ path: "Notebook.txt", chars: train.length + validation.length }],
      skipped: [], train_chars: train.length, val_chars: validation.length, preview: train, created_at: "2026-11-29",
    }), { flag: "wx" }),
  ]);
  const preparation = page.getByRole("region", { name: "Text preparation" });
  await page.goto(`/datasets/${legacyId}?view=pipeline`);
  await expect(preparation.getByText(/The original split rule is unavailable/)).toBeVisible();
  await expect(preparation.getByText("Split with Python", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Convert to Parquet", exact: true }).press("Enter");
  await expect(preparation.getByText(/Conversion kept the saved training and validation text/)).toBeVisible();
  await expect(preparation.getByText("Split with Python", { exact: true })).toHaveCount(0);

  const folder = await mkdtemp(join(await realpath(tmpdir()), "modellab-e2e-spark-import-"));
  try {
    const target = join(folder, "portable");
    const exported = await request.post(`/api/datasets/${legacyId}/export`, { data: { folder: target } });
    expect(exported.ok(), await exported.text()).toBe(true);
    const made = await request.post("/api/datasets", { data: { name: "Imported and new text", sources: [
      { type: "export", path: target }, { type: "text", title: "New", text: "abcdefghij" },
    ] } });
    const imported: DatasetInfo = await made.json();
    expect(made.ok(), JSON.stringify(imported)).toBe(true);
    const importedRoute = `/api/datasets/${imported.id}`;
    await expect.poll(async () => (await (await request.get(importedRoute)).json()).status).toBe("ready");
    expect((await (await request.get(importedRoute)).json()).split_rule.stored_split_rows).toBe(true);
    expect((await (await request.get(importedRoute + "/sample?split=train")).json()).text).toBe(train + "\n\nabcdefghi");
    expect((await (await request.get(importedRoute + "/sample?split=val")).json()).text).toBe(validation + "\n\nj");
    await page.goto(`/datasets/${imported.id}?view=pipeline`);
    await expect(preparation.getByText(/The lab kept the imported training and validation rows/)).toBeVisible();
    await expect(preparation.getByText(/Any new documents were split separately with Python/)).toBeVisible();
    await expect(preparation.getByText("Split with Python", { exact: true })).toHaveCount(0);
    await capture(preparation, info, "spark-mixed-import");
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
  expect(writes).toEqual([`/api/datasets/${legacyId}/convert`]);
  expect(failures).toEqual([]);
});
