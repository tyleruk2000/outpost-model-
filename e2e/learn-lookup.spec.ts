import { expect, test } from "@playwright/test";
import { qwenRecord, record, savedComparison, savedQwenRun } from "./learn-lookup-fixture";

test("opening Learn or look up trains nothing and shows the notes and questions", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", request => { if (request.method() === "POST") posts.push(request.url()); });
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("heading", { name: "Learn the notes or look them up", exact: true })).toBeVisible();
  await expect(page.getByRole("table", { name: "The seven fixed questions", exact: true })).toBeVisible();
  await expect(page.getByText("No comparison yet")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run the comparison", exact: true })).toBeEnabled();
  expect(posts).toEqual([]);
});

for (const moveAway of [false, true]) {
  test(`a comparison ending ${moveAway ? "preserves another control's focus" : "restores focus after Stop disappears"}`, async ({ page }) => {
    let ended = false;
    const job = { id: "f".repeat(32), state: "running", stage: "base", done: 3, total: 3000, seed: 0,
      started_at: new Date().toISOString(), run_id: null, error: null };
    // Control only the long-running job boundary; no training is started by this test.
    await page.route("**/api/learn-lookup/runs", route => route.fulfill({ status: 202, json: job }));
    await page.route(`**/api/learn-lookup/jobs/${job.id}`, route => route.fulfill({
      json: ended ? { ...job, state: "stopped" } : job,
    }));
    await page.goto("/knowledge/learn-or-look-up");
    await page.getByRole("button", { name: "Run the comparison", exact: true }).press("Enter");
    await expect(page.getByRole("button", { name: "Stop the comparison", exact: true })).toBeFocused();
    const other = page.getByRole("link", { name: "Learn or look up guide", exact: true }).first();
    if (moveAway) await other.focus();
    ended = true;
    const outcome = page.getByText("Stopped: nothing was saved", { exact: true });
    await expect(outcome).toBeVisible();
    await expect(moveAway ? other : outcome.locator("..")).toBeFocused();
  });
}

test("a saved comparison's answer opens by keyboard with its exact input in view and focused", async ({ page }) => {
  await savedComparison(page);
  await page.goto("/knowledge/learn-or-look-up");
  const first = page.getByRole("table", { name: "Answers against snapshot 1", exact: true });
  await expect(first).toBeVisible();
  const cell = first.getByRole("button", { name: /^B\. Base model alone, Which city is Falcon in\?/ });
  await cell.focus();
  await page.keyboard.press("Enter");
  await expect(cell).toHaveAttribute("aria-pressed", "true");
  const detail = page.getByRole("region", { name: /^B\. Base model alone: “Which city is Falcon in\?”/ });
  await expect(detail).toBeFocused();
  await expect(detail).toBeInViewport();
  const row = record.before.find((item: { arm: string; question_id: string }) => item.arm === "base" && item.question_id === "city");
  await expect(detail.getByLabel("The exact input text")).toHaveText(row.prompt + row.answer.output);
});

test("Storage lists saved learn-or-look-up comparisons for deletion", async ({ page }) => {
  await page.goto("/storage");
  await expect(page.getByRole("heading", { name: "Learn-or-look-up comparisons", exact: true })).toBeVisible();
});

test("a saved Qwen run fits 390 pixels and its exact inputs open by keyboard", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await savedQwenRun(page);
  await page.goto("/knowledge/learn-or-look-up");
  await expect(page.getByRole("table", { name: "Qwen answers against snapshot 2", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run the Qwen arms", exact: true })).toBeEnabled();
  const all = page.getByText("Every answer with its exact input", { exact: true });
  await all.focus();
  await page.keyboard.press("Enter");
  const first = qwenRecord.before[0];
  await expect(page.getByLabel("The exact input text").first()).toBeAttached();
  const one = page.locator("summary", { hasText: "B. Qwen3-0.6B alone, snapshot 1" }).first();
  await one.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByLabel("The exact input text").first()).toHaveText(first.answer.rendered_input + first.answer.output);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
