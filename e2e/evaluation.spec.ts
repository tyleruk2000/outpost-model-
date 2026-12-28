/**
 * The Evaluation lab (lab-asr.1 phases 4 and 5) on the real built lab.
 *
 * The test "against the suite's own server" runs against the suite's own server and data
 * folder: it opens the garden set, edits, writes, deletes and generates cases, plans (refused
 * by the server, because no model was listed), sees the held-out check on the Prompts step
 * wait for a scored setting with the lab-wide count of looks the server keeps, and deletes
 * the set from Storage. The suite's server has no scripted stand-in for Ollama (it would
 * reach the Ollama service on this computer), so Connect is answered there and no run is
 * started.
 *
 * The last test starts a lab of its own beside the server tests' scripted stand-in for
 * Ollama (e2e/fleet-processes.mjs `startMachineLab` and `startFakeOllama`, the second
 * answering with server/tests/evaluation_script.py), each on a spare loopback port with a
 * new temporary folder, and drives a whole scoring run through that lab's real routes and
 * runner: Connect, the first look's plan, Start, Stop after the call in flight, Resume from
 * the saved replies, the grid and the scorer table, then the held-out run and one counted
 * look. Its replies are the script's, not a real model's.
 *
 * The other tests answer every `/api/evaluation` request with what the lab's own routes
 * answered the tests' scripted stand-in for Ollama (web/src/features/evaluation/
 * evaluationFixture.json, server/tests/test_evaluation_fixture.py): that is how a run, its
 * grid, the scorer table and the held-out look are covered in a browser, against the
 * fixture rather than the server. Their replies, counts and pass rates are the scripted
 * stand-in's, not a real model's. Every other origin is aborted.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { startFakeOllama, startMachineLab, stopAll } from "./fleet-processes.mjs";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/evaluation/evaluationFixture.json", import.meta.url), "utf-8"));
const B = "/api/evaluation";
const UNLOOKED = fixture.held_out_started.lab_looks;
const unlooked = (overview: { sets: { held_out_looks?: number }[] }) => ({ ...overview, sets: overview.sets.map(s => ({ ...s, held_out_looks: 0, lab_looks: UNLOOKED })) });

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
    if (path === `${B}/sets/garden/report`) {
      // The Score step reads it without simulations; the Noise and Prompts steps with them.
      const plain = new URL(req.url()).searchParams.get("simulations") === "false";
      return route.fulfill({ json: { ...(plain ? fixture.report : fixture.report_focus), lab_looks: UNLOOKED } });
    }
    if (path === `${B}/sets/garden/resample`) return route.fulfill({ json: fixture.resample });
    if (path === `${B}/cases-needed`) return route.fulfill({ json: fixture.cases_needed });
    if (path === `${B}/runs/${fixture.judge_run.id}/judge`) return route.fulfill({ json: fixture.judge_report });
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
  // The interval chart's rows span its axis: the screen's own text rules leave it alone.
  const chart = page.locator(".interval-chart").first();
  const axis = await chart.locator(".interval-chart__ticks").first().boundingBox();
  const track = await chart.locator(".interval-chart__rows .interval-chart__track").first().boundingBox();
  expect(Math.abs(axis!.width - track!.width)).toBeLessThan(2);
  expect(Math.abs(axis!.x - track!.x)).toBeLessThan(2);

  // The held-out check is at the foot of the Prompts step, after the comparison and the leak table.
  await page.getByRole("link", { name: "5. Prompts" }).click();
  await expect(page.getByRole("table", { name: /Each prompt of this set and the cases it holds/ })).toBeVisible();
  await expect(page.getByText(/None of these 100 held-out cases has been looked at anywhere in this lab\./)).toBeVisible();
  await press(page, "Check on the held-out cases");
  await expect(page.getByText(/No look is counted\./)).toBeFocused();
  await expect(page.getByText(/100 of 100 cases/)).toHaveCount(0);
  await fits(page, "the held-out run started");
  await press(page, "Check on the held-out cases");
  await expect(page.getByRole("heading", { name: /^Look 1 at these held-out cases/ })).toBeFocused();
  await expect(page.getByText(/100 of 100 cases/)).toBeVisible();
  await fits(page, "after the look");
  expect(state.elsewhere).toEqual([]);
});

test("the Noise, Judge and Prompts steps by keyboard, within 390 px, with no held-out case on them before a look", async ({ page, baseURL }) => {
  test.setTimeout(120_000);
  const state = await fake(page, baseURL!);
  await page.goto("/evaluation/noise");
  await expect(page.getByRole("heading", { name: "Two settings on the same cases" })).toBeVisible();
  await expect(page.getByText(/this comparison cannot tell .* apart/).first()).toBeVisible();
  expect(await page.locator("body").innerHTML()).not.toMatch(/\bh\d{3}\b/);
  await press(page, "Draw one resample");
  await expect(page.getByText(/^Draw 1 of 2,000 \(seed 0\)/)).toBeFocused();
  await fits(page, "the Noise step");

  await page.getByRole("link", { name: "Next: the judge" }).click();
  await expect(page.getByRole("heading", { name: "Prompt with-reference" })).toBeVisible();
  expect(await page.locator("body").innerHTML()).not.toMatch(/\bh\d{3}\b/);
  await flowFits(page, "a judge run ended");
  await page.getByText(/The 5 replies where the judge and the code scorer disagree/).first().click();
  await fits(page, "the Judge step");

  await page.getByRole("link", { name: "Next: prompts, scored" }).click();
  await expect(page.getByRole("table", { name: /Each prompt of this set and the cases it holds/ })).toBeVisible();
  await fits(page, "the Prompts step");
  expect(state.posts.filter(post => post.endsWith("/runs") || post.includes("/held-out"))).toEqual([]);
  expect(state.elsewhere).toEqual([]);
});

test("the Score step's link to the held-out check works by keyboard and lands the focus on it", async ({ page, baseURL }) => {
  await fake(page, baseURL!);
  await page.goto("/evaluation/score");
  const link = page.getByRole("link", { name: "Go to the held-out check" });
  await link.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/evaluation\/prompts\?set=garden#ev-held-out$/);
  await expect(page.getByRole("heading", { name: "Check once on the held-out cases" })).toBeFocused();
});

test("against the suite's own server: the garden set, its cases, a refused plan and the held-out check, then the set deleted from Storage", async ({ page, baseURL, request }) => {
  test.setTimeout(180_000);
  const origin = new URL(baseURL!).origin;
  const posts: string[] = [];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  // Only Connect is answered here, so the suite never asks the Ollama service on this computer.
  await page.route(url => url.pathname.startsWith(B), route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") posts.push(`${req.method()} ${path}`);
    if (path === `${B}/connect`) return route.fulfill({ json: fixture.connect });
    return route.fallback();
  });
  const before = await (await request.get(B)).json() as { sets: { id: string }[] };
  expect(before.sets.map(s => s.id)).not.toContain("garden");

  await page.goto("/evaluation");
  await expect(page.getByRole("heading", { name: "No set yet" })).toBeVisible();
  await press(page, "Open the garden set");
  const table = page.getByRole("table", { name: /The cases of Garden watering/ });
  await expect(table.getByRole("row")).toHaveCount(141);
  await expect(page.getByText(/Garden watering: 40 tuning and 100 held-out cases/)).toBeVisible();

  // An edit the server refuses, in its words; then a case written, kept and deleted.
  const second = await table.getByRole("row").nth(2).locator(".ev-question").textContent();
  await page.getByRole("button", { name: "Edit case t001" }).click();
  await page.getByRole("textbox", { name: "Question" }).fill(second!);
  await press(page, "Save the case");
  await expect(page.getByText(/another case already asks this question/)).toBeVisible();
  await press(page, "Close");
  await press(page, "Write a new case");
  await page.getByRole("textbox", { name: "Question" }).fill("Which greenhouse has the most plants? Answer with its letter.");
  await page.getByRole("combobox", { name: "Answer kind" }).selectOption("text");
  await page.getByRole("textbox", { name: "Expected answer" }).fill("B");
  await press(page, "Add the case");
  await expect(page.getByText("Added the case.")).toBeFocused();
  await expect(table.getByRole("row")).toHaveCount(142);
  await page.getByRole("button", { name: "Edit case t041" }).click();
  await press(page, "Delete the case");
  await expect(page.getByText("Deleted case t041.")).toBeFocused();
  await page.getByText("Generate more cases").click();
  await page.getByRole("spinbutton", { name: "How many" }).fill("2");
  await press(page, "Generate the cases");
  await expect(table.getByRole("row")).toHaveCount(143);

  // The Score step: nothing listed by the server, so its plan is refused by name and Start stays off.
  await page.getByRole("link", { name: "Next: score a model" }).click();
  await press(page, "Connect to local Ollama");
  await expect(page.getByText("This plan cannot start:")).toBeVisible();
  await expect(page.getByText(/qwen3:0\.6b is not among the models Ollama listed/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Start", exact: true })).toBeDisabled();
  await fits(page, "the real server's refused plan");
  // The held-out check, on the Prompts step, waits for a scored setting; the lab-wide count is the server's.
  await page.getByRole("link", { name: "5. Prompts" }).click();
  await expect(page.getByText("Score a setting on the tuning cases first: the check takes a setting chosen there.")).toBeVisible();
  await expect(page.getByText(/of these 100 held-out cases|None of these 100 held-out cases/).first()).toBeVisible();
  await fits(page, "the real server's Prompts step");
  expect(posts.filter(post => post.endsWith("/runs") || post.includes("/held-out"))).toEqual([]);

  // Storage lists the set in its own group and deletes it through the shared question.
  await page.goto("/storage");
  const group = page.getByRole("region", { name: "Evaluation sets and saved replies", exact: true });
  const opener = group.getByRole("button", { name: /^Delete: Evaluation set Garden watering \(garden\)/ });
  await expect(opener).toBeEnabled();
  await opener.focus();
  await page.keyboard.press("Enter");
  const question = page.getByRole("region", { name: /^Delete evaluation (set|record)/ });
  await expect(question).toBeFocused();
  await question.getByRole("button", { name: "Delete what is listed", exact: true }).click();
  await expect(page.getByText(/^Deleted /).first()).toBeVisible();
  const after = await (await request.get(B)).json() as { sets: { id: string }[] };
  expect(after.sets.map(s => s.id)).not.toContain("garden");
});

test.afterAll(async () => { await stopAll(); });

test("against a lab of its own with the scripted stand-in for Ollama: the first look scored, stopped and resumed, then one look at the held-out cases", async ({ page }) => {
  test.setTimeout(420_000);
  const ollama = await startFakeOllama();
  const lab = await startMachineLab({ fleet: false, environment: { MODELLAB_OLLAMA_URL: ollama.address, MODELLAB_OLLAMA_LOCAL_ONLY: "1" } });
  try {
    const origin = new URL(lab.address).origin;
    const elsewhere: string[] = [];
    await page.context().route("**/*", route => {
      if (new URL(route.request().url()).origin === origin) return route.fallback();
      elsewhere.push(route.request().url());
      return route.abort();
    });
    const overview = async () => await (await fetch(`${lab.address}/api/evaluation`)).json() as { running: { state: string } | null };

    await page.goto(`${lab.address}/evaluation`);
    await press(page, "Open the garden set");
    await expect(page.getByText(/Garden watering: 40 tuning and 100 held-out cases/)).toBeVisible();
    await page.getByRole("link", { name: "Next: score a model" }).click();
    await expect(page.getByRole("heading", { name: "The scorer is part of the result" })).toBeVisible();
    // Opening the steps and the set contacted nothing; Connect lists the models and sends no question.
    expect(await ollama.requests()).toEqual([]);
    await press(page, "Connect to local Ollama");
    await expect(page.getByText("Listed now: qwen3:0.6b, qwen3:1.7b.")).toBeVisible();
    expect(await ollama.chats()).toEqual([]);

    await press(page, "Plan the first look");
    await expect(page.getByText(/^10 calls planned \(at most 2,000 a run\): 0 already in the saved replies, 10 to send\./)).toBeVisible();
    // Each scripted reply waits, so the run is seen going and stopped after its call in flight.
    await ollama.delay(1.5);
    await press(page, "Start");
    const status = page.locator(".ev-status");
    await expect(status).toContainText("Running.");
    await expect(status).toBeFocused();
    await expect.poll(async () => (await ollama.chats()).length, { timeout: 60_000 }).toBeGreaterThan(0);
    await press(page, "Stop");
    await expect(status).toContainText("Stopped.", { timeout: 60_000 });
    await expect(status).toBeFocused();
    const sent = (await ollama.chats()).length;
    expect(sent).toBeGreaterThan(0);
    expect(sent).toBeLessThan(10);
    await expect(status).toContainText(`${sent} of 10 calls; 0 from the saved replies, ${sent} sent.`);
    await flowFits(page, "a real run stopped");

    // Resume makes a new run of the same plan: the calls already made come from the saved replies.
    await ollama.delay(0);
    await press(page, "Resume");
    await expect(status).toContainText("Complete.", { timeout: 120_000 });
    // The focus went to the status line on Resume and stays there while the run ends.
    await expect(status).toBeFocused();
    await expect(status).toContainText(`10 of 10 calls; ${sent} from the saved replies, ${10 - sent} sent.`);
    expect((await ollama.chats()).length).toBe(10);

    // The script's template replies copy the angle brackets: every strict line is missing, every tolerant one right.
    const grid = page.getByRole("table", { name: /Each call’s outcome/ });
    await expect(grid.getByRole("button")).toHaveCount(10);
    await grid.getByRole("button").first().focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText(/The plants need water\./)).toBeVisible();
    await expect(page.getByRole("heading", { name: /^Case .*, prompt/ })).toBeFocused();
    const scorers = page.getByRole("table", { name: /Each setting’s calls on the tuning cases by each scorer/ });
    await expect(scorers).toContainText("qwen3:0.6b, prompt template, temperature 0.7");
    await expect(scorers).toContainText("10 replies");
    await expect(scorers).toContainText(/10 of 10 cases/);
    await fits(page, "a real run complete");

    // The held-out check: the first press starts the chosen setting's run on the 100 held-out cases, counting no look.
    await page.getByRole("link", { name: "5. Prompts" }).click();
    await expect(page.getByText(/None of these 100 held-out cases has been looked at anywhere in this lab\./)).toBeVisible();
    await press(page, "Check on the held-out cases");
    await expect(page.getByText(/No look is counted\./)).toBeVisible();
    await expect(page.getByText(/^Started a run of .* No look is counted\./)).toBeFocused();
    await expect.poll(async () => (await ollama.chats()).length, { timeout: 180_000 }).toBe(110);
    await expect.poll(async () => (await overview()).running?.state ?? "ended", { timeout: 60_000 }).toBe("ended");
    // The second press, once all are scored, shows them and counts one look against every held-out case.
    await press(page, "Check on the held-out cases");
    await expect(page.getByRole("heading", { name: /^Look 1 at these held-out cases/ })).toBeVisible();
    await expect(page.getByRole("heading", { name: /^Look 1 at these held-out cases/ })).toBeFocused();
    await expect(page.getByText(/100 of 100 cases/).first()).toBeVisible();
    await expect(page.getByText(/All 100 of these held-out cases have been looked at in this lab, counting every set that holds them: each once\./).first()).toBeVisible();
    await fits(page, "a real look at the held-out cases");
    expect((await ollama.chats()).filter(chat => chat.judge)).toEqual([]);
    expect(elsewhere).toEqual([]);
  } finally {
    await lab.remove();
    await ollama.remove();
  }
});
