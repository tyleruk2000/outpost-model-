import { expect, test } from "@playwright/test";
import { digest, fake } from "./thinking-fixture";

/**
 * Thinking on and off, against a labelled fake of the lab's /api/thinking routes: no Ollama,
 * no model. The rest of the app (source excerpts, guides) is the real built lab.
 */
for (const theme of ["Light", "Dark"] as const) {
  for (const width of [390, 1280]) {
    test(`thinking on and off against a fake /api/thinking at ${width}px in ${theme.toLowerCase()}`, async ({ page, baseURL }) => {
      const errors: string[] = [];
      page.on("pageerror", error => errors.push(error.message));
      const posts = await fake(page, baseURL!);
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/knowledge/thinking");
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
      await expect(page.getByRole("heading", { name: "Thinking on and off", exact: true })).toBeVisible();
      await expect(page.getByText("Not run yet", { exact: true })).toHaveCount(2);
      expect(posts).toEqual([]);
      await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
      await page.getByRole("combobox", { name: "Installed Ollama model", exact: true }).selectOption(`fixture:thinking@${digest}`);
      await expect(page.getByRole("list", { name: "Chat template lines", exact: true })).toBeVisible();
      await page.getByRole("button", { name: "Run with thinking", exact: true }).press("Enter");
      await expect(page.getByLabel("Thinking text so far", { exact: true })).toContainText("Synthetic fixture thinking so far");
      await expect(page.getByLabel("With thinking: thinking text", { exact: true })).toHaveText("Synthetic fixture thinking.");
      await page.getByRole("button", { name: "Run without thinking", exact: true }).press("Enter");
      await expect(page.getByLabel("Without thinking: answer text", { exact: true })).toHaveText("418");
      const withThinking = page.getByRole("region", { name: "With thinking", exact: true });
      await expect(withThinking.getByText("Right", { exact: true })).toBeVisible();
      await expect(page.getByRole("region", { name: "Without thinking", exact: true }).getByText("Wrong", { exact: true })).toBeVisible();
      await expect(withThinking.getByRole("img", { name: /of the 4,096-token window/ })).toBeVisible();
      await expect(page.getByText(/Only the answer with thinking was right/)).toBeVisible();
      await expect(page.getByRole("table", { name: "Saved thinking runs", exact: true })).toBeVisible();
      expect(posts.filter(item => item.endsWith("/runs"))).toHaveLength(2);
      // The run button keeps a visible focus ring after keyboard use, and nothing scrolls sideways.
      await page.getByRole("button", { name: "Run with thinking", exact: true }).focus();
      await expect(page.getByRole("button", { name: "Run with thinking", exact: true })).toBeFocused();
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      expect(errors).toEqual([]);
    });
  }
}

test("says so on screen when the fake /api/thinking reports Ollama not running", async ({ page, baseURL }) => {
  await fake(page, baseURL!, { ollamaDown: true });
  await page.setViewportSize({ width: 390, height: 900 });
  await page.goto("/knowledge/thinking");
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await expect(page.getByText("The lab could not read from local Ollama.", { exact: true })).toBeVisible();
  await expect(page.getByText(/If Ollama is not running, start it/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Run with thinking", exact: true })).toBeDisabled();
});
