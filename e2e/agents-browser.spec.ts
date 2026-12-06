/**
 * The Agents lab's Browser agent tab on the real built lab. The fixed script runs for real
 * on the server's authored shop (no model); saved model runs are served from evidence
 * recorded from real qwen3 runs (browser-fixture.ts). No model is contacted.
 */
import { expect, test, type Page } from "@playwright/test";
import { evidence, guard } from "./browser-fixture";

async function noSideScroll(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
}

test("opens without contacting Ollama, shows the first page as the model reads it, and fits a phone", async ({ page, baseURL }) => {
  const sent = await guard(page, baseURL!);
  await page.goto("/agents/browser");
  await expect(page.getByRole("heading", { name: "2. An agent that uses a browser" })).toBeVisible();
  await expect(page.getByLabel("The first page's observation", { exact: true })).toContainText('- [3] link "Tools"');
  await expect(page.getByText("No browser run chosen")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run this browser task", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await expect(page.getByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
  expect(sent).toEqual(["POST /api/agents/connect"]);
  await noSideScroll(page);
});

test("the fixed script places an order that waits for approval across a reload, approved by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!);
  await page.goto("/agents/browser");
  const script = page.getByRole("button", { name: "Fixed script", exact: true });
  await script.focus();
  await page.keyboard.press("Enter");
  await expect(script).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("combobox", { name: "Browser task", exact: true }).selectOption("order-tomato");
  await page.getByRole("button", { name: "Run this browser task", exact: true }).press("Enter");
  const waiting = page.getByRole("heading", { name: "This run is waiting for your approval" });
  await expect(waiting).toBeFocused();
  await expect(page.getByLabel("The action waiting for approval", { exact: true })).toContainText("Place an order for 2 × Tomato seeds");
  await page.reload();
  await expect(waiting).toBeVisible();
  const approve = page.getByRole("button", { name: "Approve the order", exact: true });
  await approve.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("Passed the site check", { exact: true })).toBeVisible();
  await expect(page.getByText(/order 1: 2 × Tomato seeds for Sam Lee, 5\.00 pounds/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Approve the order", exact: true })).toHaveCount(0);
  await noSideScroll(page);
});

test("a real model run: refused actions, the page it saw and a call's context, by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/browser?run=${evidence.failed.id}`);
  await expect(page.getByRole("heading", { name: "5. The run, action by action" })).toBeFocused();
  const first = page.getByRole("button", { name: "Action 1", exact: true });
  await first.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("figure", { name: "The page when the action was chosen (/)" })).toContainText("acted on");
  await page.getByRole("button", { name: "Action 2", exact: true }).press("Enter");
  await expect(page.getByText(/an earlier action in this reply opened a page or was refused/i).first()).toBeVisible();
  await expect(page.getByText("Failed the site check", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Inspect the context of call 1", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await noSideScroll(page);
});
