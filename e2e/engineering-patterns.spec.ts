import { expect, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

/**
 * The Map's Patterns tab against the real built lab and its own server, on the suite's
 * shared data folder: every pattern is listed, a row opens its card by keyboard with the
 * card brought into view and focused, the latest-measurement reader answers from the
 * real runs route (nothing saved, or the run an earlier spec saved), the phone width has
 * no page scroll, and the tab sends nothing but reads.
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
      // The suite shares one data folder, so a spec that ran before (courses.spec.ts, for one)
      // may have saved a GPT run. Either answer is checked against the real runs route.
      const nothing = card.getByRole("heading", { name: "Nothing saved yet" });
      const latest = card.getByRole("link", { name: /^Open run [0-9a-f]{6}$/ });
      await expect(nothing.or(latest)).toBeVisible();
      const runs = await (await page.request.get("/api/runs?read_only=true")).json() as { id: string; kind: string }[];
      const gpt = runs.filter(run => run.kind === "gpt").map(run => `/runs/${run.id}`);
      if (await nothing.isVisible()) {
        await expect(card.getByRole("link", { name: "Train a GPT", exact: true })).toHaveAttribute("href", "/train");
      } else {
        expect(gpt).toContain(await latest.getAttribute("href"));
        await expect(card).toContainText("Full checkpoints at steps");
      }

      // The filter's own label says how many patterns are not in the lab yet; the table must
      // then list that many. (The count fell from 4 to 3 when the gateway's cache began to run.)
      const filter = main.getByRole("button", { name: /^Not in the lab yet \(\d+\)$/ });
      const stated = Number(/\((\d+)\)$/.exec((await filter.textContent()) ?? "")?.[1]);
      expect(stated).toBeGreaterThan(0);
      await filter.click();
      await expect(table.getByRole("button")).toHaveCount(stated);

      await noPageOverflow(page, width);
      expect(writes).toEqual([]);
    });
  }
});
