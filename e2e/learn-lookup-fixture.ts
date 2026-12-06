/**
 * A saved learn-or-look-up comparison for the browser checks: the record of a real run
 * with a tiny recipe (the web tests' fixture), served in place of the lab's own list so
 * a spec need not wait for the full comparison to train.
 */
import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

const folder = new URL("../web/src/features/learnLookup/", import.meta.url);
export const record = JSON.parse(readFileSync(new URL("testRecord.json", folder), "utf8"));

/** Answer the overview with one saved comparison listed, and that record when it is opened. */
export async function savedComparison(page: Page) {
  await page.route("**/api/learn-lookup", async route => {
    const response = await route.fetch();
    const body = await response.json();
    await route.fulfill({ response, json: { ...body, runs: [{ id: record.id, created_at: record.created_at, wall_ms: 61_000, right: {} }], runs_total: 1 } });
  });
  await page.route(`**/api/learn-lookup/runs/${record.id}`, route => route.fulfill({ json: record }));
}
