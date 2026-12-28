import { readFileSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { expect, test } from "@playwright/test";
import type { DatasetInfo } from "../web/src/api/types";
import { formatBytes, formatCount, formatReading } from "../web/src/components/format";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";

// The exact samples table keeps six significant figures; every other reading is written with formatReading.
const numbers = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 6 });
const format = (exact: boolean) => exact ? numbers.format : formatReading;
// The flow's detail writes an offset in ms below a second, as its boxes do (BuildStagesFlow.tsx).
const offset = (ms: number) => ms < 1000 ? `${formatReading(ms)} ms` : `${formatReading(ms / 1000)} s`;
const seconds = (ms: number | null, exact = false) => ms === null ? "Unavailable" : `${format(exact)(ms / 1000)} s`;
const memory = (bytes: number | null, exact = false) => bytes === null ? "Unavailable" : `${format(exact)(bytes / 1024 ** 2)} MiB`;
const percentage = (value: number | null, exact = false) => value === null ? "Unavailable" : `${format(exact)(value)}%`;

type SavedDataset = DatasetInfo & { data_files: { bytes: number }[] };

test("reads a real dataset build report by keyboard and matches its saved measurements", async ({ page, request, baseURL }, info) => {
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  assertDisposableDataDir((await system.json()).data_dir);

  const created = await request.post("/api/datasets", { data: {
    name: "Field-station build report", private: true,
    sources: [
      { type: "text", title: "Receiving notes", text: "Record the station reading before opening the valve.\n\nCheck the incoming crates against the blue ledger." },
      { type: "text", title: "Shift handover", text: "Record the station reading before opening the valve.\n\nClose the shutters after writing the last observation." },
      { type: "text", title: "Desk label", text: "Spare key." },
    ],
    cleaning: [{ name: "exact_duplicates" }, { name: "min_length", min_chars: 30 }],
  } });
  expect(created.ok(), await created.text()).toBe(true);
  const setup = await created.json() as DatasetInfo;
  const uri = `/api/datasets/${setup.id}`;
  const receipt = await request.get(uri);
  expect(receipt.ok()).toBe(true);
  const dataset = await receipt.json() as SavedDataset;
  const evidence = dataset.build_report;
  if (!evidence) throw new Error("The authored build did not publish a report");
  expect(dataset.status).toBe("ready");
  expect(evidence).toMatchObject({ version: 1, outcome: "ready", processor: "python", gpu: "not_used",
    coverage: { children_started: 1, children_observed: 1, children_completed: 1, cpu: "complete" } });
  expect(evidence.wall_ms).toBeGreaterThanOrEqual(evidence.observed_ms);
  expect(evidence.cpu_ms).toBeGreaterThan(0);
  expect(evidence.child_cpu_ms).toBeGreaterThan(0);
  expect(evidence.orchestration_cpu_ms).toBeGreaterThan(0);
  expect(evidence.cpu_ms).toBeCloseTo(evidence.orchestration_cpu_ms! + evidence.child_cpu_ms!, 6);
  expect(evidence.output?.record_bytes).toBe(dataset.data_files.reduce((sum, file) => sum + file.bytes, 0));
  expect(dataset.files).toHaveLength(2);
  expect(dataset.skipped).toHaveLength(1);
  expect(dataset.cleaning?.passages_in).toBeGreaterThan(dataset.cleaning?.passages_out ?? 0);
  expect(evidence.stages.map(row => row.stage)).toEqual(["sources", "read", "publish"]);
  expect(evidence.samples.length).toBeGreaterThan(0);
  expect(evidence.samples.every(row => (row.rss_bytes === null) === (row.process_count === 0))).toBe(true);

  const errors: string[] = [];
  const writes: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Unexpected request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  page.on("request", outgoing => {
    if (!["GET", "HEAD"].includes(outgoing.method())) writes.push(`${outgoing.method()} ${outgoing.url()}`);
  });
  await page.setViewportSize({ width: 1440, height: 1040 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(`/datasets/${dataset.id}`);
  const read = page.getByRole("link", { name: "Build report", exact: true });
  await read.press("Enter");
  await expect(page).toHaveURL(`/datasets/${dataset.id}?view=report`);
  await expect(read).toHaveAttribute("aria-current", "page");
  const report = page.getByRole("region", { name: "Build report" });
  await expect(report.getByText("Preparation complete")).toBeVisible();

  const summary = report.getByRole("table", { name: "What this build used" });
  for (const [label, value] of [
    ["Elapsed time", seconds(evidence.wall_ms)],
    ["Observed processor time", seconds(evidence.cpu_ms)],
    ["Peak sampled worker memory", memory(evidence.peak_sampled_rss_bytes)],
    ["Saved record files", formatCount(evidence.output!.record_files)],
    ["Saved record bytes", formatBytes(evidence.output!.record_bytes)],
    ["GPU use", "Not used by this processor"],
  ]) {
    await expect(summary.getByRole("row").filter({ has: page.getByRole("rowheader", { name: label, exact: true }) })
      .getByRole("cell").first()).toHaveText(value);
  }
  await expect(report.getByText(/2 readable files recorded; 1 skipped/)).toBeVisible();
  await expect(report.getByText(new RegExp(`Cleaning recorded ${dataset.cleaning!.passages_in} input passages and ${dataset.cleaning!.passages_out} output passages`))).toBeVisible();
  const stages = report.getByRole("table", { name: "Recorded preparation stages" }).getByRole("row");
  await expect(stages).toHaveCount(evidence.stages.length + 1);
  for (const [index, stage] of evidence.stages.entries()) {
    const cells = stages.nth(index + 1).getByRole("cell");
    await expect(cells.nth(0)).toHaveText(seconds(stage.start_ms));
    await expect(cells.nth(1)).toHaveText(seconds(stage.end_ms));
  }

  // The same stages as a flow: one box each, its time from the report, selected by keyboard.
  const flow = report.getByRole("group", { name: /^The stages of this build: / });
  await expect(flow.getByRole("button")).toHaveCount(evidence.stages.length);
  const box = flow.getByRole("button", { name: /^Code\. Collect sources\. Done\. time: / });
  await box.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(flow.getByRole("button", { name: /^Code\. Extract, clean and split\. Done\. time: / })).toHaveAttribute("aria-pressed", "true");
  await expect(report.getByRole("region", { name: "Details of Extract, clean and split" })).toContainText(`ended after ${offset(evidence.stages[1]!.end_ms!)}`);
  await flowFits(page, "a finished build's stages");
  await page.setViewportSize({ width: 1440, height: 1040 });

  const firstCpu = evidence.samples.find(point => point.cpu_percent !== null);
  const plot = page.getByRole("group", { name: /^CPU \(%\) against seconds since build start/ });
  if (evidence.samples.filter(point => point.cpu_percent !== null).length > 1) {
    const figure = report.getByRole("figure").filter({ has: plot });
    await plot.focus();
    await plot.press("Home");
    await expect(figure.getByTestId("chart-readout")).toContainText(`Observed CPU ${percentage(firstCpu!.cpu_percent)}`);
    await expect(figure.locator("path.chart__line")).toHaveCount(0);
  } else if (firstCpu) {
    await expect(report.getByText(/One CPU observation/)).toContainText(percentage(firstCpu.cpu_percent));
  } else {
    await expect(report.getByText("No CPU samples were recorded.")).toBeVisible();
  }

  const toggleSamples = report.getByText("Exact recorded samples", { exact: true });
  await toggleSamples.press("Enter");
  const samples = report.getByRole("table", { name: "Recorded resource samples" }).getByRole("row");
  await expect(samples).toHaveCount(evidence.samples.length + 1);
  for (const [index, sample] of evidence.samples.entries()) {
    const row = samples.nth(index + 1);
    await expect(row.getByRole("rowheader")).toHaveText(seconds(sample.elapsed_ms, true));
    await expect(row.getByRole("cell")).toHaveText([percentage(sample.cpu_percent, true), memory(sample.rss_bytes, true), String(sample.process_count)]);
  }
  const toggleJson = report.getByText("Saved report JSON", { exact: true });
  await toggleJson.press("Enter");
  const raw = report.locator("pre.preview");
  await expect(raw).toBeVisible();
  expect(JSON.parse(await raw.innerText())).toEqual(evidence);

  for (const width of [1440, 390]) for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width, height: 1040 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
    await noPageOverflow(page, width);
    if (width === 390) {
      const scroll = report.getByRole("region", { name: "What this build used", exact: true });
      await expect(scroll).toHaveAttribute("tabindex", "0");
      await scroll.scrollIntoViewIfNeeded();
      await scroll.evaluate(node => { node.scrollLeft = 0; });
      await scroll.focus();
      await expect(scroll).toBeFocused();
      // Let the browser draw a frame first. A key press that lands before the frame
      // carrying the reset above, or the box's first overflow after the resize, can be
      // dropped by Chromium (its scroll animation never runs); a busy machine delays
      // that frame. Two animation frames mean the earlier one has been drawn.
      await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
      await page.keyboard.press("ArrowRight");
      await expect.poll(() => scroll.evaluate(node => node.scrollLeft)).toBeGreaterThan(0);
      await noPageOverflow(page, width);
    }
  }
  await toggleJson.press("Enter");
  await toggleSamples.press("Enter");
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await writeFile(info.outputPath("dataset-build-report.json"), JSON.stringify(evidence, null, 2));
    for (const width of [1440, 390]) for (const theme of ["Dark", "Light"]) {
      await page.setViewportSize({ width, height: 1040 });
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
      await report.screenshot({ path: info.outputPath(`dataset-build-report-${width}-${theme.toLowerCase()}.png`),
        animations: "disabled", style: ".shell__header { position: static !important; }" });
    }
  }

  await page.reload();
  await expect(report.getByText("Preparation complete")).toBeVisible();
  await report.getByRole("link", { name: "See how preparation fits the training pipeline" }).press("Enter");
  await expect(page).toHaveURL(`/datasets/${dataset.id}?view=pipeline`);
  await expect(page.getByRole("region", { name: "Dataset pipeline" })).toBeVisible();
  expect((await (await request.get(uri)).json()).build_report).toEqual(evidence);
  expect(errors).toEqual([]);
  expect(writes).toEqual([]);
});

// Builds the lab's own code made in the background, read at the start of each stage (server/tests/test_dataset_build_flow_fixture.py).
const flows = JSON.parse(readFileSync(new URL("../web/src/features/datasets/buildFlowFixture.json", import.meta.url), "utf-8"));

test("a build going now: its progress moving on reads the dataset again; finished stages keep their place, focus and times", async ({ page, baseURL }) => {
  const live = flows.live as DatasetInfo[];
  const id = live[0]!.id;
  let read = 0;
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort("blockedbyclient"));
  await page.route(url => url.pathname === `/api/datasets/${id}`, route => route.fulfill({ json: live[Math.min(read++, live.length - 2)] }));
  // The progress events, held until the page has drawn the first read; a long retry so the stream does not come back.
  let release!: () => void;
  const released = new Promise<void>(resolve => { release = resolve; });
  await page.route("**/api/events", async route => {
    await released;
    const events = [["decode", 1], ["read", 1], ["read", 2]].map(([stage, done]) =>
      `data: ${JSON.stringify({ type: "dataset.progress", dataset_id: id, stage, label: "Station log", done, total: 2 })}\n\n`).join("");
    await route.fulfill({ status: 200, contentType: "text/event-stream", body: `retry: 600000\n\n${events}` });
  });
  await page.setViewportSize({ width: 1440, height: 1040 });
  await page.goto(`/datasets/${id}`);
  const flow = page.getByRole("group", { name: /^The stages of this build: / });
  const first = flow.getByRole("button", { name: /^Code\. Collect sources\./ });
  await expect(first).toContainText("Running");
  // Its place within the drawing: the progress line above the report changes height as events arrive.
  const place = () => first.evaluate(el => { const r = el.getBoundingClientRect(), g = el.closest(".pf-grid")!.getBoundingClientRect();
    return { x: r.x - g.x, top: r.y - g.y }; });
  const at = await place();
  await first.focus();
  release();
  await expect(flow.getByRole("button", { name: /^Code\. Save records\. Running\./ })).toBeVisible();
  await expect(flow.getByRole("button", { name: /^Code\. Extract, clean and split\. Done\. time: / })).toBeVisible();
  expect(await place()).toEqual(at);
  await expect(first).toBeFocused();
  await flowFits(page, "a build going now");
  await page.setViewportSize({ width: 1440, height: 1040 });
  await page.unroute(url => url.pathname === `/api/datasets/${id}`);
  // A refused build: the failed stage in the server's words, and saving not reached.
  await page.route(url => url.pathname === `/api/datasets/${flows.failed.id}`, route => route.fulfill({ json: flows.failed }));
  await page.goto(`/datasets/${flows.failed.id}`);
  await expect(flow.getByRole("button", { name: /^Code\. Extract, clean and split\. Failed\. The fixture's reader refused the input\./ })).toBeVisible();
  await expect(flow.getByRole("button", { name: /^Code\. Save records\. Not reached\./ })).toBeVisible();
  await flowFits(page, "a refused build");
});
