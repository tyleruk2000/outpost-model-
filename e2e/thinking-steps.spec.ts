import { expect, test } from "@playwright/test";
import { fakeSteps, record } from "./steps-fixture";

/**
 * Can a small model learn to show its working? The real lab serves the page and its fixed
 * settings; training a run takes minutes, so the finished run comes from a labelled fake
 * whose record the lab's own training code made (steps-fixture.ts).
 */
for (const theme of ["Light", "Dark"] as const) {
  for (const width of [390, 1280]) {
    test(`the worked-steps exercise opens with nothing trained at ${width}px in ${theme.toLowerCase()}`, async ({ page }) => {
      const errors: string[] = [];
      page.on("pageerror", error => errors.push(error.message));
      const posts: string[] = [];
      page.on("request", request => { if (request.method() === "POST") posts.push(request.url()); });
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/knowledge/thinking/steps");
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
      await expect(page.getByRole("heading", { name: "Can a small model learn to show its working?", exact: true })).toBeVisible();
      await expect(page.getByText("7+8=15, 4+3+1=8", { exact: true })).toBeVisible();
      await expect(page.getByText(/You have not trained it yet|Recorded on/).first()).toBeVisible();
      expect(posts).toEqual([]);
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      expect(errors).toEqual([]);
    });
  }
}

test("training by keyboard shows progress, then the finished run with its heading focused", async ({ page }) => {
  const posts = await fakeSteps(page);
  await page.goto("/knowledge/thinking/steps");
  await page.getByRole("combobox", { name: "Updates per model", exact: true }).selectOption("1000");
  await page.getByRole("button", { name: "Train the three models", exact: true }).press("Enter");
  await expect(page.getByRole("status").filter({ hasText: "Training model 2 of 3" })).toBeVisible();
  expect(posts).toEqual([JSON.stringify({ seeds: 1, steps: 1000 })]);
  await expect(page.getByRole("heading", { name: "2. What happened", exact: true })).toBeFocused({ timeout: 10_000 });
  await expect(page.getByRole("region", { name: "Share right on problems never trained on", exact: true })).toBeVisible();
  const first = record.arms[0]!.answers[0]!;
  await expect(page.getByRole("table", { name: "What each model wrote", exact: true })
    .getByRole("rowheader", { name: `${first.a}+${first.b} = ${first.a + first.b}`, exact: true })).toBeVisible();
});

test("the thinking lesson links to the exercise", async ({ page }) => {
  await page.goto("/knowledge/thinking");
  await page.getByRole("link", { name: "Open the worked-steps exercise", exact: true }).click();
  await expect(page).toHaveURL(/\/knowledge\/thinking\/steps$/);
});
