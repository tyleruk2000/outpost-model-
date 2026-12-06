/**
 * Own Qwen chat examples (Train → Fine-tune → Own chat examples for Qwen), by keyboard:
 * the worked example is checked, the result heading takes focus, the template text marks
 * prompt and answer, and in this test lab (switch off) preparation says why it is
 * unavailable and offers no button. Nothing is prepared or downloaded.
 */
import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test("checks the worked example by keyboard and says why preparation is unavailable", async ({ page, request }) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  await page.goto("/train/fine-tune");
  await page.getByRole("button", { name: "Own chat examples for Qwen", exact: true }).press("Enter");
  await expect(page).toHaveURL(/origin=qwen/);
  await page.getByRole("button", { name: "Use the worked example", exact: true }).press("Enter");
  await expect(page.getByLabel("Examples (JSON Lines)", { exact: true })).toHaveValue(/"id":"tea-steep"/);
  await page.getByRole("button", { name: "Check examples", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "All 3 rows can be saved", exact: true })).toBeFocused();
  const template = page.getByLabel("Template text for tea-steep", { exact: true });
  await expect(template.locator(".qwen-piece--reference")).toHaveText("Two to three minutes.");
  await expect(page.getByRole("img", { name: /train: 1 rows in 1 families/ })).toBeVisible();
  await expect(page.getByText("Preparation is not available in this lab.", { exact: true })).toBeVisible();
  await expect(page.getByText(/^Preparation is off\./)).toBeVisible();
  await expect(page.getByRole("button", { name: "Prepare examples", exact: true })).toHaveCount(0);
});
