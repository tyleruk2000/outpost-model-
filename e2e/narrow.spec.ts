/**
 * A narrow model for a search box (/narrow, lab-6t3 phase 4) on the real built lab.
 *
 * The first tests run against the suite's own server and data folder: the recorded read the
 * page leads with, the real overview and the baselines (worked out by the server on the
 * built-in sample, sending nothing outside), each section within 390 px in both themes. No run
 * is trained here.
 *
 * The others answer every `/api/narrow/runs` request with what the lesson's own routes
 * answered (web/src/features/narrow/narrowFixture.json, made by server/tests/test_narrow_fixture.py:
 * Tiny trained for 20 updates, scored on four stand-in items), so their counts mean nothing.
 * Every other origin is aborted.
 *
 * The last test starts a lab of its own beside the server tests' scripted stand-in for Ollama
 * (e2e/fleet-processes.mjs `startMachineLab` and `startFakeOllama`, which answers the lesson's
 * correction requests with server/tests/narrow_script.py), and drives the reference arm through it:
 * nothing is sent until a press, then one call a development slip. No reply is a real model's.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { startFakeOllama, startMachineLab, stopAll } from "./fleet-processes.mjs";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/narrow/narrowFixture.json", import.meta.url), "utf-8"));
const B = "/api/narrow";
const RUN = fixture.run_scored;
/** A run trained on the lines of 28 December 2026, as one saved before 29 December 2026 was (lab-jr5). */
const BEFORE = fixture.run_before;

async function fits(page: Page, label: string) {
  for (const width of [1440, 390]) {
    for (const theme of ["light", "dark"] as const) {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
      await noPageOverflow(page, width, `${label}, ${width} px ${theme}`);
    }
  }
}

/** Answers the run routes from the fixture; the overview and baselines come from the real server. */
async function fakeRuns(page: Page, baseURL: string) {
  const origin = new URL(baseURL).origin;
  const state = { posts: [] as string[], elsewhere: [] as string[] };
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    state.elsewhere.push(route.request().url());
    return route.abort();
  });
  await page.route(url => url.pathname.startsWith(`${B}/runs`), route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const method = req.method();
    if (method !== "GET") state.posts.push(`${method} ${path}`);
    if (path === `${B}/runs` && method === "GET") return route.fulfill({ json: [fixture.runs.find((entry: { id: string }) => entry.id === RUN.id) ?? { id: RUN.id }] });
    if (path === `${B}/runs/${RUN.id}`) return route.fulfill({ json: RUN });
    if (path === `${B}/runs/${RUN.id}/answer`) return route.fulfill({ json: fixture.answer });
    if (path === `${B}/runs/${RUN.id}/score`) return route.fulfill({ status: 409, json: fixture.refused_second_read });
    if (path === `${B}/runs/${BEFORE.id}`) return route.fulfill({ json: BEFORE });
    return route.fulfill({ status: 404, json: { error: { code: "not_in_fixture", message: `No fixture for ${method} ${path}`, hint: null } } });
  });
  return state;
}

test("leads with the recorded read from the real build, within 390 px in both themes", async ({ page }) => {
  const sent: string[] = [];
  page.on("request", request => { if (request.url().includes(B)) sent.push(request.url()); });
  await page.goto("/narrow");
  await expect(page.getByRole("heading", { level: 1, name: "A narrow model for a search box" })).toBeVisible();
  await expect(page.getByText(/Not this computer’s run today/)).toBeVisible();
  await expect(page.getByText(/the rule was right more often than the small GPT at each of its 3 seeds: 204 of 260/)).toBeVisible();
  await fits(page, "the recorded read");
  await flowFits(page, "the recorded read");
  expect(sent).toEqual([]);
});

test("the real server's overview and baselines, each section by keyboard within 390 px", async ({ page }) => {
  await page.goto("/narrow?section=job");
  await expect(page.getByRole("table", { name: "The rule’s steps" })).toBeVisible();
  await fits(page, "the job");
  await page.goto("/narrow?section=before");
  await expect(page.getByRole("table", { name: /topic task/ })).toBeVisible();
  await fits(page, "measured before");
  await page.goto("/narrow?section=examples");
  await expect(page.getByRole("table", { name: "Slips by kind in the new-words lines" })).toBeVisible();
  await expect(page.getByText(/1,056 words in 82 lines/)).toBeVisible();
  await fits(page, "the examples");
  await page.goto("/narrow?section=baselines");
  const score = page.getByRole("button", { name: "Score the baselines", exact: true });
  await score.focus();
  await page.keyboard.press("Enter");
  const result = page.getByLabel("The baselines’ result");
  await expect(result).toBeFocused({ timeout: 60_000 });
  await expect(result.getByText(/The rule: right on 361 of 441/)).toBeVisible();
  await fits(page, "the baselines");
  // The real server has no run: train and score say so.
  await page.goto("/narrow?section=score");
  await expect(page.getByText("No run to score")).toBeVisible();
  await fits(page, "score, no run");
});

test("a run from the routes' fixture: its curve, its read, a refused second read and an answer", async ({ page, baseURL }) => {
  const state = await fakeRuns(page, baseURL!);
  await page.goto(`/narrow?section=train&run=${RUN.id}`);
  await expect(page.getByText(/It is complete/)).toBeVisible();
  await fits(page, "train, a complete run");
  await page.goto(`/narrow?section=score&run=${RUN.id}`);
  await expect(page.getByText(/This run read the test once/)).toBeVisible();
  await page.getByLabel("Why read the test again", { exact: true }).fill("checking the page");
  await page.getByRole("button", { name: "Read the authored test", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: fixture.refused_second_read.error.message })).toBeFocused();
  await fits(page, "score, a read");
  await page.goto(`/narrow?section=costs&run=${RUN.id}`);
  await expect(page.getByText("This lesson measures a model in the lab. Nothing here is in Outpost, and nothing here sends a model to it.")).toBeVisible();
  await fits(page, "costs");
  await page.goto(`/narrow?section=read&run=${RUN.id}`);
  await page.getByLabel("A typed word", { exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("table", { name: /offer for/ })).toBeVisible();
  await fits(page, "read it");
  expect(state.posts).toEqual([`POST ${B}/runs/${RUN.id}/score`, `POST ${B}/runs/${RUN.id}/answer`]);
  expect(state.elsewhere).toEqual([]);
});

test("a run trained on the earlier lines says so, and one trained now does not", async ({ page, baseURL }) => {
  const state = await fakeRuns(page, baseURL!);
  await page.goto(`/narrow?section=train&run=${BEFORE.id}`);
  await expect(page.getByText(/It is complete/)).toBeVisible();
  await expect(page.getByText(/^Trained on the lines of 28 December 2026, before every word of a query the test scores was left out of them/)).toBeVisible();
  await fits(page, "train, a run on the earlier lines");
  await page.goto(`/narrow?section=train&run=${RUN.id}`);
  await expect(page.getByText(/It is complete/)).toBeVisible();
  await expect(page.getByText(/^Trained on the lines of 28 December 2026/)).toHaveCount(0);
  expect(state.posts).toEqual([]);
  expect(state.elsewhere).toEqual([]);
});

test("the reference section from the real build: the recorded measurement, labelled, and nothing sent", async ({ page }) => {
  const posts: string[] = [];
  page.on("request", request => { if (request.method() !== "GET" && request.url().includes(B)) posts.push(request.url()); });
  await page.goto("/narrow?section=reference");
  await expect(page.getByRole("table", { name: "A prompted local model on the development slips, beside the rule (recorded)" })).toBeVisible();
  await expect(page.getByText(/^Measured on the development slips only, never on the authored test\./)).toBeVisible();
  await fits(page, "the reference arm");
  await flowFits(page, "the reference arm");
  expect(posts).toEqual([]);
});

test.afterAll(async () => { await stopAll(); });

test("against a lab of its own with the scripted stand-in for Ollama: list the models, then ask one about every development slip", async ({ page }) => {
  test.setTimeout(300_000);
  const ollama = await startFakeOllama();
  const lab = await startMachineLab({ fleet: false, environment: { MODELLAB_OLLAMA_URL: ollama.address, MODELLAB_OLLAMA_LOCAL_ONLY: "1" } });
  const origin = new URL(lab.address).origin;
  const elsewhere: string[] = [];
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    elsewhere.push(route.request().url());
    return route.abort();
  });
  await page.goto(`${lab.address}/narrow?section=reference`);
  const start = page.getByRole("button", { name: "Ask it to correct the 441 development slips", exact: true });
  await expect(start).toBeDisabled();
  expect(await ollama.requests()).toEqual([]);
  const list = page.getByRole("button", { name: "List local models", exact: true });
  await list.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByLabel("The local models")).toBeFocused();
  await expect(page.getByRole("radio", { name: /qwen3:0\.6b/ })).toBeChecked();
  expect(await ollama.chats()).toEqual([]);
  // Each scripted reply waits a little, so the measurement is seen going and polls land with focus kept.
  await ollama.delay(0.02);
  await start.focus();
  await page.keyboard.press("Enter");
  const status = page.locator(".nm-status");
  await expect(status).toContainText("Asking qwen3:0.6b:");
  await expect(status).toBeFocused();
  await expect(status).toContainText("Not asking now.", { timeout: 120_000 });
  await expect(status).toBeFocused();
  await expect(page.getByRole("table", { name: "qwen3:0.6b on the development slips, measured here" })).toBeVisible();
  const chats = await ollama.chats() as { model: string }[];
  expect(chats.length).toBe(441 + 5);
  expect(new Set(chats.map(chat => chat.model))).toEqual(new Set(["qwen3:0.6b"]));
  await fits(page, "a reference measurement made here");
  await flowFits(page, "a reference measurement made here");
  expect(elsewhere).toEqual([]);
});
