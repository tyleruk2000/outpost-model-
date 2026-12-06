import { expect, test } from "@playwright/test";

/**
 * The Map's Patterns tab against the real built lab and its own server, on the suite's
 * fresh data folder: every pattern is listed, a row opens its card by keyboard with the
 * card brought into view and focused, the latest-measurement reader answers from the
 * real runs route (nothing saved on a fresh lab), the phone width has no page scroll,
 * and the tab sends nothing but reads.
 */
test.describe("Map, Patterns tab", () => {
  for (const width of [1440, 390]) {
    test(`opens a pattern by keyboard and reads only saved records (${width} px)`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      const writes: string[] = [];
      page.on("request", request => { if (request.method() !== "GET") writes.push(`${request.method()} ${request.url()}`); });
      await page.goto("/map");
      const main = page.getByRole("main");
      await main.getByRole("link", { name: "Engineering patterns", exact: true }).click();
      await expect(page).toHaveURL(/\/map\?view=patterns$/);
      const table = main.getByRole("table", { name: "Engineering patterns" });
      await expect(table.getByRole("button", { name: "Guardrails", exact: true })).toBeVisible();
      await expect(main.getByRole("figure", { name: "What the lab covers" })).toContainText("Not in the lab yet");

      const row = table.getByRole("button", { name: "Checkpoints and carrying on", exact: true });
      await row.focus();
      await page.keyboard.press("Enter");
      const heading = main.getByRole("heading", { level: 2, name: "Checkpoints and carrying on", exact: true });
      await expect(heading).toBeFocused();
      await expect(heading).toBeInViewport();
      await expect(page).toHaveURL(/pattern=checkpoints/);
      const card = main.getByRole("region", { name: "Checkpoints and carrying on", exact: true });
      await expect(card.getByRole("heading", { name: "Nothing saved yet" })).toBeVisible();
      await expect(card.getByRole("link", { name: "Train a GPT", exact: true })).toHaveAttribute("href", "/train");

      await main.getByRole("button", { name: /^Not in the lab yet \(\d+\)$/ }).click();
      await expect(table.getByRole("button")).toHaveCount(3);

      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      expect(writes).toEqual([]);
    });
  }
});
