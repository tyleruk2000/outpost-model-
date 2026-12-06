import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

/**
 * Agents lab on the real built lab. The page's own overview comes from the real server; a
 * saved run, its context and the team run are served from evidence recorded from a real run
 * on the owner's Mac (web/src/features/agents/testEvidence.json). Connect is faked as
 * "Ollama not running", so no model is contacted.
 */
const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/testEvidence.json", import.meta.url), "utf-8"));
const root = "/api/agents";

async function guard(page: Page, baseURL: string, saved = false) {
  const origin = new URL(baseURL).origin;
  const posts: string[] = [];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") posts.push(`${req.method()} ${path}`);
    if (path === `${root}/connect`) return route.fulfill({ status: 502, json: { error: { code: "ollama_connection",
      message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } });
    if (!saved) return route.fallback();
    const record = evidence.record, team = evidence.team;
    const summary = (r: typeof record, passed: boolean) => ({ id: r.id, group: r.group, repeat: r.repeat, of: r.of, kind: r.kind, pattern: r.pattern,
      created_at: r.created_at, state: r.state, ended: r.ended, settings: r.settings, totals: r.totals, task_id: r.task.id, model: r.model.name, passed });
    if (path === root) return route.fulfill({ json: { ...evidence.overview, runs: [summary(record, true), summary(team, false)], runs_total: 2 } });
    if (path === `${root}/runs/${record.id}`) return route.fulfill({ json: record });
    if (path === `${root}/runs/${team.id}`) return route.fulfill({ json: team });
    if (path.endsWith("/context")) return route.fulfill({ json: evidence.context });
    return route.fallback();
  });
  return posts;
}

async function noSideScroll(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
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
  const inspect = page.getByRole("button", { name: "Inspect the context of call 2", exact: true });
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
