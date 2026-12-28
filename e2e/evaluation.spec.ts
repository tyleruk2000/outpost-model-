/**
 * The Evaluation lab (lab-asr.1 phase 4) on the real built lab. Every `/api/evaluation`
 * request is answered here with what the lab's own routes answered the tests' scripted
 * stand-in for Ollama (web/src/features/evaluation/evaluationFixture.json,
 * server/tests/test_evaluation_fixture.py), so nothing reaches the real server's evaluation
 * store or any model. The replies, counts and pass rates are the scripted stand-in's, not a
 * real model's. Every other origin is aborted.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/evaluation/evaluationFixture.json", import.meta.url), "utf-8"));
const B = "/api/evaluation";
const unlooked = (overview: { sets: { held_out_looks?: number }[] }) => ({ ...overview, sets: overview.sets.map(s => ({ ...s, held_out_looks: 0 })) });

/** Fakes the lesson's routes from the fixture; `empty` starts with no set, `plan` is the plan answered. */
async function fake(page: Page, baseURL: string, { empty = false, plan = fixture.plan } = {}) {
  const origin = new URL(baseURL).origin;
  const state = { started: false, reads: 0, looks: 0, posts: [] as string[], elsewhere: [] as string[], made: !empty };
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    state.elsewhere.push(route.request().url());
    return route.abort();
  });
  const runs = new Map([fixture.run_complete, fixture.run_stopped, fixture.run_resumed, fixture.run_failed, fixture.held_out_run, fixture.judge_run]
    .map(run => [run.id, run]));
  await page.route(url => url.pathname.startsWith(B), route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const method = req.method();
    if (method !== "GET") state.posts.push(`${method} ${path}`);
    if (method === "GET" && path === B) {
      if (!state.made) return route.fulfill({ json: fixture.overview_empty });
      const going = state.started && state.reads < 3;
      return route.fulfill({ json: going ? fixture.overview_going : unlooked(fixture.overview) });
    }
    if (method === "POST" && path === `${B}/sets`) { state.made = true; return route.fulfill({ json: fixture.set }); }
    if (path === `${B}/sets/garden`) return route.fulfill({ json: fixture.set });
    if (path === `${B}/sets/garden/report`) return route.fulfill({ json: fixture.report });
    if (path.startsWith(`${B}/sets/garden/calls/`)) return route.fulfill({ json: fixture.call });
    if (path === `${B}/plans`) return route.fulfill({ json: plan });
    if (path === `${B}/runs` && method === "POST") { state.started = true; return route.fulfill({ json: fixture.run_started }); }
    if (path === `${B}/sets/garden/held-out`) {
      state.looks += 1;
      return route.fulfill({ status: state.looks === 1 ? 202 : 200, json: state.looks === 1 ? fixture.held_out_started : fixture.held_out_look });
    }
    const id = path.match(/^\/api\/evaluation\/runs\/([^/]+)$/)?.[1];
    if (id === fixture.run_complete.id && state.started) {
      state.reads += 1;
      return route.fulfill({ json: state.reads < 3 ? fixture.run_going : fixture.run_complete });
    }
    if (id && runs.has(id)) return route.fulfill({ json: runs.get(id) });
    return route.fulfill({ status: 404, json: { error: { code: "not_in_spec", message: `No fake for ${method} ${path}`, hint: null } } });
  });
  return state;
}

async function fits(page: Page, label: string) {
  for (const [width, theme] of [[390, "dark"], [390, "light"], [1440, "light"], [1440, "dark"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
    await noPageOverflow(page, width, `${label}, ${width} px ${theme}`);
  }
  await page.setViewportSize({ width: 390, height: 900 });
  for (const [name, css] of [["twice the text size", "html { font-size: 200% !important; }"], ["wider text at twice the size", `${WIDER}\nhtml { font-size: 200% !important; }`]] as const) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `${label}, ${name}`);
    await tag.evaluate(node => node.remove());
  }
  await page.setViewportSize({ width: 1440, height: 900 });
}

const press = async (page: Page, name: string) => {
  const button = page.getByRole("button", { name, exact: true });
  await expect(button).toBeEnabled();
  await button.focus();
  await page.keyboard.press("Enter");
};

test("opens with no set and nothing sent, opens the garden set by keyboard and lists its cases within 390 px", async ({ page, baseURL }) => {
  const state = await fake(page, baseURL!, { empty: true });
  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: "No set yet" })).toBeVisible();
  expect(state.posts).toEqual([]);
  await fits(page, "no set");
  await press(page, "Open the garden set");
  await expect(page.getByRole("table", { name: /The cases of Garden watering/ })).toBeVisible();
  expect(state.posts).toEqual([`POST ${B}/sets`]);
  await page.getByRole("button", { name: "Edit case t001" }).click();
  await expect(page.getByRole("heading", { name: "Case t001" })).toBeFocused();
  await fits(page, "the cases with one open");
  expect(state.elsewhere).toEqual([]);
});

test("a refused plan names each reason and keeps Start off, within 390 px", async ({ page, baseURL }) => {
  await fake(page, baseURL!, { plan: fixture.plan_over_limit });
  await page.goto("/evaluation/score");
  await expect(page.getByText("This plan cannot start:")).toBeVisible();
  await expect(page.getByText(/this plan is 2,400 calls/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Start", exact: true })).toBeDisabled();
  await fits(page, "a refused plan");
});

test("starts a run by keyboard, follows it to the end, opens a reply from the grid and looks once at the held-out cases", async ({ page, baseURL }) => {
  test.setTimeout(120_000);
  const state = await fake(page, baseURL!);
  await page.goto("/evaluation/score");
  await expect(page.getByText(/48 calls planned/)).toBeVisible();
  expect(state.posts.every(post => post === `POST ${B}/plans`)).toBe(true);
  await fits(page, "the plan");
  await press(page, "Start");
  await expect(page.locator(".ev-status")).toBeFocused();
  await expect(page.locator(".ev-status")).toContainText("Running.");
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await flowFits(page, "a run going");
  await expect(page.locator(".ev-status")).toContainText("Complete.", { timeout: 20_000 });
  await flowFits(page, "a run complete");

  const grid = page.getByRole("table", { name: /Each call’s outcome/ });
  const first = grid.getByRole("button").first();
  await first.focus();
  await page.keyboard.press("ArrowRight");
  await expect(grid.getByRole("button").nth(1)).toBeFocused();
  await page.keyboard.press("Home");
  await page.keyboard.press("Enter");
  await expect(page.getByText(/The plants need water\./)).toBeVisible();
  await expect(page.getByRole("heading", { name: /^Case t\d+, prompt/ })).toBeFocused();
  await expect(page.getByText(/12 of 12 cases/).first()).toBeVisible();
  await fits(page, "a reply open, the scorer table");

  await expect(page.getByText(/Looks at the held-out cases of Garden watering so far: 0\./)).toBeVisible();
  await press(page, "Check on the held-out cases");
  await expect(page.getByText(/No look is counted\./)).toBeFocused();
  await expect(page.getByText(/100 of 100 cases/)).toHaveCount(0);
  await fits(page, "the held-out run started");
  await press(page, "Check on the held-out cases");
  await expect(page.getByRole("heading", { name: /^Look 1 at the held-out cases/ })).toBeFocused();
  await expect(page.getByText(/100 of 100 cases/)).toBeVisible();
  await fits(page, "after the look");
  expect(state.elsewhere).toEqual([]);
});
