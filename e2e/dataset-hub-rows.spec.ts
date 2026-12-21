/**
 * The row rule for Hugging Face Hub splits (lab-52o item 2), on the screen: the Hub part
 * of the New dataset form says each row is a document and whole rows are held back, with
 * no separator to choose; a dataset made before the rule is labelled with the old one and
 * why its scores stand apart; a new one is not. At 390 px with widened text, by keyboard,
 * in both themes. The old dataset is the server fixture made on main before the change
 * (`server/tests/fixtures/hub_one_document_dataset/`), copied into this run's disposable
 * data folder and served by the real server. The Hub's answers are fixtures: nothing
 * reaches the Hub.
 */

import { cpSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Page } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { overflow, widenText } from "./widen-text";

const FIXTURE = fileURLToPath(new URL("../server/tests/fixtures/hub_one_document_dataset", import.meta.url));
const OLD = JSON.parse(readFileSync(join(FIXTURE, "info.json"), "utf-8"));
const ROW_RULE = "The last 10% of each document, by characters, is held back for validation. Each row of a Hugging Face Hub split is a document of its own, and its rows are held back whole: the split is cut at the row boundary nearest the start of its last 10% of characters, and the rows after the cut go to validation.";

const id = "lab/stories";
const split = {
  name: "train", rows: 30, bytes: 400, parquet_files: 1, parquet_bytes: 500, first_file_bytes: 500, largest_file_bytes: 500,
  cap_bytes: 20e9, fetchable: true, needs_download: false, needs_confirmation: false, download_bytes_at_most: 500, reason: null,
};
const item = { id, licence: "CC0", description: "Short stories.", downloads: 40, likes: 12, rows: "n<1K", gated: false, url: `https://huggingface.co/datasets/${id}` };
const detail = {
  ...item, card: ["Short stories for readers."], revision: "a355b", usable: true, gated: false, partial: false,
  preview: { config: "en", split: "train", columns: ["text"], rows: [{ text: "It was raining." }], reason: null },
  configs: [{ name: "en", columns: [{ name: "text", type: "text", text: true }], splits: [split] }],
};

async function phone(page: Page, what: string) {
  expect(await overflow(page, 390), what).toBeNull();
}

for (const theme of ["light", "dark"] as const) {
  test(`the Hub form and a dataset's page say which row rule it uses (${theme})`, async ({ page, request }) => {
    const data = assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
    cpSync(FIXTURE, join(data, "datasets", OLD.id), { recursive: true });
    await page.emulateMedia({ colorScheme: theme });
    await widenText(page);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.route("**/api/hub/datasets?search=*", route => route.fulfill({ json: { results: [item], filtered: 0 } }));
    await page.route(`**/api/hub/datasets/${id}**`, route => route.fulfill({ json: detail }));

    // The form: the rule, and no separator to choose.
    await page.goto("/datasets");
    const main = page.getByRole("main");
    await main.getByRole("button", { name: "New dataset" }).press("Enter");
    await main.getByRole("tab", { name: "Files, text and websites" }).focus();
    await page.keyboard.press("ArrowRight");
    await expect(main.getByRole("tab", { name: "From Hugging Face" })).toBeFocused();
    const search = main.getByRole("searchbox", { name: /^Search Hugging Face datasets/ });
    await search.fill("stories");
    await search.press("Enter");
    await main.getByRole("button", { name: `Open a Hub dataset ${id}` }).press("Enter");
    await expect(main.getByText(/Each row you take becomes a document of its own/)).toBeVisible();
    await expect(main.getByText(/No row is cut between training and validation\./)).toBeVisible();
    await expect(main.getByLabel("Between rows")).toHaveCount(0);
    await phone(page, `Hub form (${theme})`);
    const add = main.getByRole("button", { name: "Add Hub source", exact: true });
    await add.focus();
    await page.keyboard.press("Enter");
    await expect(main.getByText("lab/stories · en/train · text").first()).toBeVisible();

    // A dataset made before the row rule, read from disk as it was made: labelled with the old rule.
    await page.goto(`/datasets/${OLD.id}`);
    const label = main.getByText("Hub split as one document.");
    await expect(label).toBeVisible();
    await expect(label.locator("xpath=..")).toContainText("Its validation scores are not comparable with a dataset made from the same Hub split with whole rows held back");
    const shown = await (await request.get(`/api/datasets/${OLD.id}`)).json();
    expect(shown.fingerprint).toBe(OLD.fingerprint);
    expect(shown.split_rule).toEqual(OLD.split_rule);
    await phone(page, `old Hub dataset (${theme})`);

    // A dataset made with the row rule: its rule in words, and no old-rule label.
    const rows = { ...OLD, id: "0123456789ab", name: "Hub stories, rows", split_rule: { ...OLD.split_rule, rule: ROW_RULE, hub_unit: "row" } };
    await page.route("**/api/datasets/0123456789ab", route => route.fulfill({ json: rows }));
    await page.goto("/datasets/0123456789ab");
    await expect(main.getByText(ROW_RULE)).toBeVisible();
    await expect(main.getByText("Hub split as one document.")).toHaveCount(0);
    await phone(page, `row-rule Hub dataset (${theme})`);
  });
}
