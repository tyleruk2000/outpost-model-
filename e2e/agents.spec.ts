import { expect, test, type Page } from "@playwright/test";
import { evidence, guard } from "./agents-fixture";
import { noPageOverflow } from "./helpers/layout";

/**
 * Agents lab on the real built lab. The page's own overview comes from the real server; a
 * saved run, its context and the team run are served from evidence recorded from a real run
 * on the owner's Mac (web/src/features/agents/testEvidence.json). Connect is faked as
 * "Ollama not running", so no model is contacted.
 */
async function noSideScroll(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    await noPageOverflow(page, width);
  }
}

test("opens without contacting Ollama, says when Ollama is not running, and fits a phone", async ({ page, baseURL }) => {
  const posts = await guard(page, baseURL!);
  await page.goto("/agents");
  await expect(page.getByRole("heading", { name: "Agents lab", level: 1 })).toBeVisible();
  await expect(page.getByText("No run chosen")).toBeVisible();
  expect(posts).toEqual([]);
  const connect = page.getByRole("button", { name: "Connect to local Ollama", exact: true });
  await connect.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run this pattern", exact: true })).toBeDisabled();
  await noSideScroll(page);
});

test("a saved run, step by step, and the context of one call by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents?task=seed-cost&run=${evidence.record.id}`);
  await expect(page.getByText("Passed the check")).toBeVisible();
  // The open run's row keeps its selected look under the pointer (tables have a hover row).
  const open = page.locator('.ag-table tr[aria-selected="true"]').first();
  const selected = await open.evaluate(row => getComputedStyle(row).backgroundColor);
  await open.hover();
  await expect(open).toHaveCSS("background-color", selected);
  await page.mouse.move(0, 0);
  const inspect =page.getByRole("button", { name: "Inspect the context of call 2", exact: true });
  await inspect.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "6. What was in the context of a call" })).toBeFocused();
  await expect(page.getByText("This request inside its 4,096-token context window")).toBeVisible();
  await expect(page.getByRole("heading", { name: "What this call added" })).toBeVisible();
  await noSideScroll(page);
});

test("a saved team run: the timeline opens a call's context from the keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/team?run=${evidence.team.id}`);
  await expect(page.getByRole("heading", { name: "The plan" })).toBeVisible();
  const bar = page.getByRole("button", { name: /^Call 1, planner, / });
  await bar.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await noSideScroll(page);
});
