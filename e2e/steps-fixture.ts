/**
 * A labelled fake of the worked-steps routes for screens that need a finished run or one in
 * progress without training for minutes. The record was made by the lab's own training code
 * with 20 updates (web/src/features/thinking/stepsTestRecord.json): real output, not a result.
 */
import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

interface Final { checked: number; right: number }
interface Arm { form: string; seed: number; curve: Final[]; final: Final; answers: { a: number; b: number }[] }
export const record: { id: string; created_at: string; steps: number; seeds: number[]; arms: Arm[] } =
  JSON.parse(readFileSync(new URL("../web/src/features/thinking/stepsTestRecord.json", import.meta.url), "utf-8")).record;

/** Serve the real overview with one saved run added, and a Train that finishes on the next poll. */
export async function fakeSteps(page: Page): Promise<string[]> {
  const posts: string[] = [];
  let polled = 0;
  let trained = false;
  const row = { id: record.id, created_at: record.created_at, steps: record.steps, seeds: record.seeds, right: { direct: 0, steps: 0, filler: 0 } };
  await page.route("**/api/thinking/steps", async route => {
    const real = await (await route.fetch()).json();
    await route.fulfill({ json: { ...real, runs: trained ? [row] : [], runs_total: trained ? 1 : 0 } });
  });
  await page.route(`**/api/thinking/steps/runs/${record.id}`, route => route.fulfill({ json: record }));
  await page.route("**/api/thinking/steps/runs", async route => {
    posts.push(route.request().postData() ?? "");
    await route.fulfill({ status: 202, json: job("running") });
  });
  await page.route("**/api/thinking/steps/jobs/fixture-job", async route => {
    polled += 1;
    trained = polled > 1;
    await route.fulfill({ json: job(trained ? "complete" : "running") });
  });
  return posts;
}

function job(state: "running" | "complete") {
  const arm = record.arms[1]!;
  return { id: "fixture-job", state, started_at: record.created_at, steps: 1000, seeds: [0], arm: 1, arms: 3, form: "steps", seed: 0,
    curve: arm.curve, done: [{ form: "direct", seed: 0, ...record.arms[0]!.final }], run_id: state === "complete" ? record.id : null, error: null };
}
