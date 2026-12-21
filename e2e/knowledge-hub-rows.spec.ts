/**
 * A knowledge source reads a row-rule Hub split of 300 rows in row groups (three rows a
 * record, 100 records), names each record by its rows, and says how the rows were
 * grouped. The dataset is the server fixture `server/tests/fixtures/hub_row_groups_dataset/`
 * (the `lab/stories` train split, 270 rows training and 30 held back), copied into this
 * run's disposable data folder and read by the real server. By keyboard, at 390 px with
 * widened text and at 1440 px, in both themes. Nothing reaches the Hub.
 */

import { cpSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { overflow, widenText } from "./widen-text";

const FIXTURE = fileURLToPath(new URL("../server/tests/fixtures/hub_row_groups_dataset", import.meta.url));
const DATASET = JSON.parse(readFileSync(join(FIXTURE, "info.json"), "utf-8"));
const LABEL = "lab/stories (default, train)";

for (const theme of ["light", "dark"] as const) {
  test(`a Hub split of 300 rows is read three rows a record, each named by its rows (${theme})`, async ({ page, request, baseURL }) => {
    const data = assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
    cpSync(FIXTURE, join(data, "datasets", DATASET.id), { recursive: true });
    const external: string[] = [];
    await page.route("**/*", route => {
      if (new URL(route.request().url()).origin === new URL(baseURL!).origin) return route.continue();
      external.push(route.request().url());
      return route.abort();
    });
    await page.emulateMedia({ colorScheme: theme });
    await widenText(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/knowledge");
    const main = page.getByRole("main");

    const dataset = main.getByRole("combobox", { name: "Ready dataset", exact: true });
    await dataset.focus();
    await dataset.selectOption(DATASET.id);
    const preview = main.getByRole("button", { name: "Preview document snapshot", exact: true });
    await expect(preview).toBeEnabled();
    await preview.press("Enter");

    const evidence = main.getByRole("region", { name: "Document snapshot evidence" });
    await expect(evidence.getByText(/100 records/).first()).toBeVisible({ timeout: 30_000 });
    await expect(evidence.getByText(/each record holds 3 consecutive rows/)).toBeVisible();
    await expect(evidence.getByRole("link", { name: "row group" })).toBeVisible();
    expect(await overflow(page, 390), `snapshot preview (${theme})`).toBeNull();

    // Rows are numbered among the rows kept; the held-back rows follow the training rows.
    const record = evidence.getByRole("combobox", { name: /Prepared record/ });
    await expect(record.locator("option").first()).toHaveText(`1 · Training split · ${LABEL}, rows 1 to 3`);
    await expect(record.locator("option").last()).toHaveText(`100 · Validation split · ${LABEL}, rows 298 to 300`);
    await expect(evidence.getByText("Rows 1 to 3 of a Hugging Face Hub split", { exact: false })).toBeVisible();
    await record.focus();
    await expect(record).toBeFocused();
    await record.selectOption({ index: 90 });
    await expect(evidence.getByText("Rows 271 to 273 of a Hugging Face Hub split", { exact: false })).toBeVisible();
    expect(await overflow(page, 390), `held-back record (${theme})`).toBeNull();

    await page.setViewportSize({ width: 1440, height: 1000 });
    await expect(evidence.getByText(/each record holds 3 consecutive rows/)).toBeVisible();
    expect(await overflow(page, 1440), `snapshot preview at 1440 px (${theme})`).toBeNull();
    expect(external).toEqual([]);
  });
}
