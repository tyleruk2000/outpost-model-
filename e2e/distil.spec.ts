/**
 * Teach a small model (/distil, lab-asr.4 phase 4) on the real built lab.
 *
 * The first tests run against the suite's own server and data folder, for everything that
 * needs no model: the recorded result the page leads with, the lesson's overview, a set's
 * plan and its refusals (worked out by the server, sending nothing) and the empty lists.
 * Nothing that would reach Ollama is pressed: the suite's server has no scripted stand-in
 * for it, and the lab would call the Ollama service on this computer.
 *
 * The others answer every `/api/distil` request with what the lesson's own routes answered
 * the tests' scripted stand-in for Ollama (web/src/features/distil/distilFixture.json, made by
 * server/tests/test_distil_fixture.py): a set's funnel and kept lines, a student and its
 * scoring. Their counts are the stand-in's, not a real model's. Every other origin is aborted.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/distil/distilFixture.json", import.meta.url), "utf-8"));
const B = "/api/distil";
const SET = fixture.set_cleaned;
const STUDENT = fixture.student_evaluated;

async function fits(page: Page, label: string) {
  for (const width of [1440, 390]) {
    for (const theme of ["light", "dark"] as const) {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
      await noPageOverflow(page, width, `${label}, ${width} px ${theme}`);
    }
  }
}

/** Answers the lesson's routes from the fixture; records anything that is not a read. */
async function fake(page: Page, baseURL: string) {
  const origin = new URL(baseURL).origin;
  const state = { posts: [] as string[], elsewhere: [] as string[] };
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    state.elsewhere.push(route.request().url());
    return route.abort();
  });
  await page.route(url => url.pathname.startsWith(B), route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const method = req.method();
    if (method !== "GET") state.posts.push(`${method} ${path}`);
    if (path === `${B}/overview`) return route.fulfill({ json: fixture.overview });
    if (path === `${B}/sets`) return route.fulfill({ json: fixture.sets });
    if (path === `${B}/students`) return route.fulfill({ json: fixture.students });
    if (path === `${B}/plan`) return route.fulfill({ json: fixture.plan_default });
    if (path === `${B}/sets/${SET.id}`) return route.fulfill({ json: SET });
    if (path === `${B}/sets/${SET.id}/lines`) return route.fulfill({ json: fixture.set_lines });
    if (path === `${B}/students/${STUDENT.id}`) return route.fulfill({ json: STUDENT });
    if (path === `${B}/students/${STUDENT.id}/evaluate`) return route.fulfill({ status: 409, json: fixture.refusals.evaluate_again.body });
    return route.fulfill({ status: 404, json: { error: { code: "not_in_fixture", message: `No fixture for ${method} ${path}`, hint: null } } });
  });
  return state;
}

test("leads with the recorded result from the real server, as recorded, within 390 px", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", request => { if (request.method() !== "GET" && request.url().includes(B)) posts.push(request.url()); });
  await page.goto("/distil");
  await expect(page.getByRole("heading", { level: 1, name: "Teach a small model" })).toBeVisible();
  await expect(page.getByText(/Not this computer’s run today/)).toBeVisible();
  await expect(page.getByText(/the teacher was right on 175/)).toBeVisible();
  await expect(page.getByRole("table", { name: /Right on the 210 authored test queries/ })).toBeAttached();
  await flowFits(page, "the recorded result");
  expect(posts).toEqual([]);
});

test("the real server's overview, plan and refusals, and its empty lists, by keyboard", async ({ page }) => {
  await page.goto("/distil?section=job");
  await expect(page.getByRole("table", { name: "The seven labels and the label guide" })).toBeVisible();
  await fits(page, "the job");
  await page.getByRole("link", { name: "4. Write the data" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 2, name: "Write the data" })).toBeFocused();
  await expect(page.getByText("336 calls")).toBeVisible();
  await flowFits(page, "the plan");
  const repeats = page.getByRole("spinbutton", { name: "Repeats" });
  await repeats.fill("20");
  await expect(page.getByText("This plan cannot run:")).toBeVisible();
  await expect(page.getByText(/a set may make at most 600 calls; this plan makes 840/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Start", exact: true })).toBeDisabled();
  await fits(page, "a refused plan");
  await page.goto("/distil?section=kept");
  await expect(page.getByText("No sets yet")).toBeVisible();
  await expect(page.getByText("No students yet")).toBeVisible();
  await page.goto("/distil?section=teacher");
  await expect(page.getByText(/has not been checked in this lab yet/)).toBeVisible();
  await fits(page, "the teacher check, not run");
});

test("from the fixture: the funnel, its protect pairs and a page of kept lines, within 390 px", async ({ page, baseURL }) => {
  const state = await fake(page, baseURL!);
  await page.goto(`/distil?section=clean&set=${SET.id}`);
  await expect(page.getByRole("table", { name: /Lines removed as close to a held-back query/ })).toBeVisible();
  await expect(page.getByText(/caught every copy of the 70 development queries/)).toBeVisible();
  await expect(page.getByRole("table", { name: /Lines 1 to 50 of 1,067/ })).toBeVisible();
  await flowFits(page, "a cleaned set");
  expect(state.posts).toEqual([]);
  expect(state.elsewhere).toEqual([]);
});

test("from the fixture: training's estimate and warning, and a scored student beside the recorded result", async ({ page, baseURL }) => {
  const state = await fake(page, baseURL!);
  await page.goto(`/distil?section=teach&set=${SET.id}&student=${STUDENT.id}`);
  await expect(page.getByText(/Time, worked out from measured runs/)).toBeVisible();
  await page.getByRole("spinbutton", { name: "Updates" }).fill("5000");
  await expect(page.getByText(/would pass the limit of 50 minutes for one arm/)).toBeVisible();
  await flowFits(page, "a trained student");
  await page.goto(`/distil?section=score&student=${STUDENT.id}`);
  await expect(page.getByText(/not one measurement repeated/)).toBeVisible();
  await flowFits(page, "a scored student");
  await page.getByRole("button", { name: "Score on the test split", exact: true }).focus();
  await page.keyboard.press("Enter");
  const refusal = page.getByRole("alert").filter({ hasText: fixture.refusals.evaluate_again.body.error.message });
  await expect(refusal).toBeFocused();
  expect(state.elsewhere).toEqual([]);
});
