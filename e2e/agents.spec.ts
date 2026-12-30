import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { evidence, guard } from "./agents-fixture";
import { flowFits } from "./helpers/flowFits";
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

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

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
  await expect(page.getByRole("list", { name: "Every step, in order" }).getByText("Passed the check")).toBeVisible();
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

/**
 * Runs the lab's own server code made against the tests' scripted stand-in for Ollama
 * (web/src/features/agents/patternFixture.json, server/tests/test_agents_pattern_fixture.py):
 * served for the saved runs, and the live reads served one poll at a time as a batch going.
 */
const patterns = JSON.parse(readFileSync(new URL("../web/src/features/agents/patternFixture.json", import.meta.url), "utf-8"));

async function servePatterns(page: Page, baseURL: string) {
  const posts = await guard(page, baseURL);
  const live: { id: string }[] = patterns.live;
  let poll = 0;
  await page.route(url => url.pathname.startsWith("/api/agents"), async route => {
    const path = new URL(route.request().url()).pathname;
    const saved = Object.values(patterns.runs as Record<string, { id: string }>).find(r => path === `/api/agents/runs/${r.id}`);
    if (saved) return route.fulfill({ json: saved });
    // The run going now: each read is the next the server saved while the run went, the last one finished.
    if (path === `/api/agents/runs/${live[0]!.id}`) return route.fulfill({ json: live[Math.min(poll++, live.length - 1)] });
    if (path === "/api/agents" && new URL(page.url()).searchParams.get("live")) {
      const overview = await (await route.fetch()).json();
      return route.fulfill({ json: { ...overview, active: { group: "g", kind: "pattern", task_id: "plants-total", pattern: "tool_loop",
        model: "qwen3:1.7b", state: "running", done: 0, total: 1, run_ids: [live[0]!.id], error: null, current: live[0]!.id, live: null } } });
    }
    return route.fallback();
  });
  return posts;
}

test("the server's own runs as flows: the code's tools in a row, a loop's tools side by side, each box linked to its row", async ({ page, baseURL }) => {
  const posts = await servePatterns(page, baseURL!);
  const flow = (page: Page) => page.getByRole("group", { name: /^The steps of this run: / });
  await page.goto(`/agents?task=plants-total&pattern=fixed&run=${patterns.runs.fixed.id}`);
  await expect(flow(page).getByRole("button", { name: /^Tool\. lookup_note\(.*Done\. Ran; called by the code\./ }).first()).toBeVisible();
  await expect(flow(page).getByRole("button", { name: /^End\. Gave an answer\. Done\./ })).toBeVisible();
  await flowFits(page, "fixed workflow");

  await page.goto(`/agents?task=plants-total&run=${patterns.runs.tool_loop.id}`);
  const first = flow(page).getByRole("button", { name: /^Model call\. Call 1, agent\. Done\. Asked for 2 tools\./ });
  await first.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowRight");
  const refused = flow(page).getByRole("button", { name: /^Tool\. run_shell\(.*Failed\. Refused: no such tool\./ });
  for (let i = 0; i < 4 && !(await refused.evaluate(el => el === document.activeElement)); i++) await page.keyboard.press("ArrowRight");
  await expect(refused).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(refused).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Show this step in the list", exact: true }).click();
  const row = page.getByRole("list", { name: "Every step, in order" }).getByRole("listitem").filter({ hasText: "run_shell" });
  await expect(row).toBeFocused();
  await flowFits(page, "tool-use loop");
  expect(posts).toEqual([]);
});

test("a tool-use loop going now: each poll adds a box below the others, which do not move, and the keyboard stays put", async ({ page, baseURL }) => {
  await servePatterns(page, baseURL!);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/agents?task=plants-total&live=1");
  const going = page.getByRole("group", { name: /^The run going now, step by step: / });
  const first = going.getByRole("button", { name: /^Model call\. Call 1, agent\./ });
  await expect(first).toBeVisible();
  // Where the box starts on the page (its height grows once its reply is in: the time is added).
  const place = () => first.evaluate(el => { const r = el.getBoundingClientRect(); return { x: r.x + scrollX, top: r.y + scrollY }; });
  const at = await place();
  await first.focus();
  await expect(going.getByRole("button", { name: /^Model call\. Call 3, agent\. Running\. Sent; waiting for the reply\./ })).toBeVisible();
  await expect(going.getByRole("button", { name: /^End\. Gave an answer\./ })).toBeVisible();
  expect(await place()).toEqual(at);
  await expect(first).toBeFocused();
  await flowFits(page, "a run going now");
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
