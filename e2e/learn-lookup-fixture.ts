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
    await route.fulfill({ response, json: { ...body, runs: [summary], runs_total: 1 } });
  });
  await page.route(`**/api/learn-lookup/runs/${record.id}`, route => route.fulfill({ json: record }));
}

const counts = (rows: { arm: string; check: { verdict: "right" | "wrong" | "unchecked" } }[]) => {
  const out: Record<string, Record<string, number>> = {};
  for (const row of rows) { out[row.arm] ??= { right: 0, wrong: 0, unchecked: 0 }; out[row.arm]![row.check.verdict]! += 1; }
  return out;
};
const changed = record.after.find((row: { arm: string; kind: string }) => row.arm === "retrieval" && row.kind === "changed");
const summary = { id: record.id, created_at: record.created_at, wall_ms: 61_000, seed: record.recipe.seed,
  threads: record.machine.torch_threads, right: counts(record.before), right_after: counts(record.after),
  retrieval_after_changed: changed.check.verdict };

/** Answer the overview as if a comparison were training its base model, and keep its job running. */
export async function runningComparison(page: Page) {
  const job = { id: "f".repeat(32), state: "running", stage: "base", done: 300, total: 1500, seed: 0,
    started_at: record.created_at, run_id: null, error: null };
  await page.route("**/api/learn-lookup", async route => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), active: job } });
  });
  await page.route(`**/api/learn-lookup/jobs/${job.id}`, route => route.fulfill({ json: job }));
}

export const qwenRecord = JSON.parse(readFileSync(new URL("testQwenRecord.json", folder), "utf8"));

/** Answer the overview as if the Qwen arms could run here, with one saved Qwen run. */
export async function savedQwenRun(page: Page) {
  const summary = { id: qwenRecord.id, created_at: qwenRecord.created_at, seed: qwenRecord.recipe.seed,
    wall_ms: qwenRecord.timing.wall_ms, learning_ms: qwenRecord.learning.trained.wall_ms, base_unchanged: true,
    right: counts(qwenRecord.before), right_after: counts(qwenRecord.after) };
  await page.route("**/api/learn-lookup", async route => {
    const response = await route.fetch();
    const body = await response.json();
    await route.fulfill({ response, json: { ...body, qwen: { ...body.qwen, bundle_present: true, assets: "ready",
      training_tools: "ready", runnable: true, runs: [summary], runs_total: 1 } } });
  });
  await page.route(`**/api/learn-lookup/runs/${qwenRecord.id}`, route => route.fulfill({ json: qwenRecord }));
}
