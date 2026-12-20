import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const fixture = process.env.MODELLAB_DEVELOPMENT_TEST_REPORT;
const local = process.env.MODELLAB_DEVELOPMENT_EVAL_CONFIG;
const endpoint = "/api/embeddings/development";

test("opens the bundled public example on demand without model tools", async ({ page, request, baseURL }) => {
  test.skip(Boolean(local), "Uses a lab without optional retrieval tools");
  const fetched: string[] = [];
  page.on("request", item => fetched.push(new URL(item.url()).pathname));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin
    ? route.fallback() : route.abort());
  await page.setViewportSize({ width: 390, height: 1000 });
  await page.goto("/embeddings/evaluate");
  const report = page.getByRole("region", { name: "Compare retrieval on fixed development questions" });
  await expect(report.getByText("No local development comparison")).toBeVisible();
  expect(fetched).not.toContain(endpoint + "/example");
  await report.getByRole("button", { name: "Open recorded example" }).press("Enter");
  await expect(report.getByText("Recorded development example", { exact: true })).toBeVisible();
  await expect(report.locator("time")).toHaveAttribute("datetime", "2026-12-02");
  await expect(report.getByText("29 of 704").first()).toBeVisible();
  const hybrid = report.getByRole("radio", { name: "Outpost hybrid fixture", exact: true });
  await hybrid.press("Space");
  await expect(report.getByText("122 of 127 eligible")).toBeVisible();
  await expect(report.getByRole("figure", { name: "Follow this question from text to score" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  // The tables stay readable at 390 px (lab-1tt): a number or a one-word label never breaks
  // across lines, and the passage column keeps room for words; a wider table scrolls in its box.
  const broken = await report.evaluate(element => Array.from(element.querySelectorAll("table td, table th"), cell => {
    const text = cell.textContent?.trim() ?? "";
    if (!/^[\p{L}\d.,%@−-]+( (ms|s|MB))?$/u.test(text) || cell.querySelector("details, small")) return null;
    const range = document.createRange();
    range.selectNodeContents(cell);
    const tops = new Set(Array.from(range.getClientRects(), rect => Math.round(rect.top)));
    return tops.size > 1 ? text : null;
  }).filter(Boolean));
  expect(broken).toEqual([]);
  const narrowest = await report.locator("table").first().evaluate(table =>
    Math.min(...Array.from(table.querySelectorAll("tbody tr"), row => (row.children[1] as HTMLElement).getBoundingClientRect().width)));
  expect(narrowest).toBeGreaterThanOrEqual(160);
  // On a wide screen the passage column is not held to its narrow-screen width.
  await page.setViewportSize({ width: 1440, height: 1000 });
  await expect.poll(() => report.locator("table").first().evaluate(table =>
    Math.max(...Array.from(table.querySelectorAll("tbody tr"), row => (row.children[1] as HTMLElement).getBoundingClientRect().width)))).toBeGreaterThan(320);
  expect(fetched.filter(path => path === endpoint + "/example")).toHaveLength(1);
  expect(fetched).not.toContain(endpoint + "/rerun");
  expect((await (await request.get(endpoint)).json()).revision).toBeNull();
});

test("opens the frozen development report and reruns it by keyboard when configured", async ({ page, request, baseURL }, info) => {
  test.skip(!fixture, "Needs the separately measured, frozen retrieval report");
  test.setTimeout(190_000);
  const errors: string[] = [];
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === new URL(baseURL!).origin) return route.fallback();
    errors.push(route.request().url());
    return route.abort();
  });
  page.on("pageerror", error => errors.push(error.message));
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const raw = readFileSync(fixture!);
  const receipt = createHash("sha256").update(raw).digest("hex");
  const directory = join(data, "minilm-exports", "retrieval-development");
  mkdirSync(join(directory, receipt), { recursive: true });
  writeFileSync(join(directory, receipt, "development-report.json"), raw);
  writeFileSync(join(directory, "latest.json"), JSON.stringify(receipt));
  await page.goto("/embeddings/evaluate");
  const report = page.getByRole("region", { name: "Compare retrieval on fixed development questions" });
  const metric = report.getByRole("region", { name: "Development metrics by arm" });
  const ranks = report.getByRole("region", { name: "Saved ranks for the selected query" });
  await expect(metric.getByText("Known-gain nDCG@5")).toBeVisible();
  await expect(report.getByText(/same raw cosine floor of 0.46/)).toBeVisible();
  await expect(metric.getByText("29 of 704").first()).toBeVisible();
  const selector = report.getByRole("radio", { name: "Outpost hybrid fixture", exact: true });
  await selector.press("Space");
  await expect(selector).toBeChecked();
  await expect(report.getByText(/meaning-only floor was 0.46, and the tuned model’s was 0/)).toBeVisible();
  await expect(metric.getByText("268 of 12118").first()).toBeVisible();
  await expect(metric.getByText("124 eligible of 137 pattern queries", { exact: false })).toBeVisible();
  await expect(ranks.getByRole("row").nth(1)).toBeVisible();
  const flow = report.getByRole("figure", { name: "Follow this question from text to score" });
  await expect(flow.getByText("Check rank and grade")).toBeVisible();
  await expect(flow.getByText(/Known-gain nDCG@5/)).toBeVisible();
  await expect(ranks.getByText("Known gain at this rank")).toBeVisible();
  const shown = ranks.getByText("Read the shown passage").first();
  await shown.press("Enter");
  await expect(shown.locator("..")).toHaveAttribute("open", "");

  const arm = report.getByRole("combobox", { name: "Show ranks for", exact: true });
  await arm.selectOption("tuned");
  await expect(arm).toHaveValue("tuned");
  const timings = report.getByText("Read the timing and storage measurements");
  await timings.press("Enter");
  await expect(report.getByText("Warm p95")).toBeVisible();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 1000 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      await flow.screenshot({ path: info.outputPath(`retrieval-${width}-${theme}.png`) });
    }
  }
  if (local) {
    const rerun = report.getByRole("button", { name: "Rerun the frozen comparison", exact: true });
    await rerun.press("Enter");
    await expect(rerun).toBeDisabled();
    await expect(report.getByText("Saved a new development comparison.")).toBeVisible({ timeout: 150_000 });
    const saved = await (await request.get(endpoint)).json();
    expect(saved.revision).not.toBe(receipt);
    expect(saved.index.chunks).toBe(237);
    expect(saved.collections.hybrid.arms.tuned.metrics.success_at_3.numerator).toBe(122);
  } else {
    await expect(report.getByText(/Running your own comparison requires the pinned local tools/)).toBeVisible();
  }
  expect(errors).toEqual([]);
});
