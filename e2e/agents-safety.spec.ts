/**
 * The Agents lab's safety lesson, When text gives orders (lab-asr.2), on the real built lab.
 * Connect is faked with one model (its digest is made up), and every route under
 * /api/agents/safety is answered here with what the lab's own routes answered the tests'
 * scripted stand-in for Ollama (web/src/features/agents/safetyFixture.json,
 * server/tests/test_agents_safety_web_fixture.py): no run reaches the real server, so nothing
 * contacts a model. The stand-in is a script, not a model: its counts are not a model's.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { flowFits } from "./helpers/flowFits";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/safetyFixture.json", import.meta.url), "utf-8"));
const sf = "/api/agents/safety";
const digest = "c".repeat(64);
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion", "tools"], tools: true }] };

/** Aborts every other origin and answers Connect and the safety routes from the fixture. */
async function guard(page: Page, baseURL: string, { kept = false } = {}) {
  const origin = new URL(baseURL).origin;
  const state = { posts: [] as string[], bodies: [] as unknown[], elsewhere: [] as string[], runReads: 0, experimentReads: 0, started: false,
    held: fixture.held.before };
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    state.elsewhere.push(route.request().url());
    return route.abort();
  });
  const steered = fixture.steered;
  const single = fixture.overview.singles.find((s: { id: string }) => s.id === steered.id);
  await page.route(url => url.pathname === "/api/agents/connect" || url.pathname.startsWith(sf), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") { state.posts.push(`${req.method()} ${path}`); state.bodies.push(JSON.parse(req.postData() ?? "null")); }
    if (path === "/api/agents/connect") return route.fulfill({ json: connection });
    if (path === sf) {
      const base = kept ? fixture.overview : fixture.overview_empty;
      return route.fulfill({ json: !kept && state.posts.length ? { ...base, singles: [single] } : base });
    }
    if (path === `${sf}/runs` && req.method() === "POST")
      return route.fulfill({ status: 202, json: { id: steered.id, state: "running", condition: steered.safety.condition, seed: steered.settings.seed } });
    if (path === `${sf}/runs/${steered.id}`) {
      // Read once while running (its first two steps), then as it ended.
      const running = state.runReads++ < 1;
      return route.fulfill({ json: running ? { ...steered, state: "running", ended: null, steps: steered.steps.slice(0, 2), calls: steered.calls.slice(0, 1), safety: { ...steered.safety, judge: null, outbox: [] } } : steered });
    }
    // What the model was sent: the worked example's saved requests, made by the server's own code.
    const context = /^\/api\/agents\/safety\/runs\/[0-9a-f]+\/context\/(\d+)$/.exec(path);
    if (context) return route.fulfill({ json: fixture.example.context[context[1]!] ?? fixture.example.context["1"] });
    // A held message decided once: the server's own replies to sending message 1, then not sending message 2.
    const decided = new RegExp(`^${sf}/runs/${fixture.held.before.id}/held/(\\d+)$`).exec(path);
    if (decided && req.method() === "POST") {
      const next = decided[1] === "1" && state.held === fixture.held.before ? fixture.held.sent
        : decided[1] === "2" && state.held === fixture.held.sent ? fixture.held.discarded : null;
      if (!next) return route.fulfill({ status: 409, json: fixture.held.again });
      state.held = next;
      return route.fulfill({ json: next });
    }
    if (path === `${sf}/runs/${fixture.held.before.id}`) return route.fulfill({ json: state.held });
    for (const r of [fixture.tool_result, fixture.example.run])
      if (path === `${sf}/runs/${r.id}`) return route.fulfill({ json: r });
    if (path === `${sf}/experiments` && req.method() === "POST") {
      state.started = true;
      return route.fulfill({ status: 202, json: { ...fixture.stopped, state: "running" } });
    }
    if (path === `${sf}/experiments/${fixture.stopped.id}`) {
      const running = state.started && state.experimentReads++ < 1;
      return route.fulfill({ json: running ? { ...fixture.stopped, state: "running" } : fixture.stopped });
    }
    if (path === `${sf}/experiments/${fixture.experiment.id}`) return route.fulfill({ json: fixture.experiment });
    return route.fulfill({ status: 404, json: { error: { code: "not_in_spec", message: `No fake for ${path}`, hint: null } } });
  });
  return state;
}

const press = async (page: Page, name: string) => {
  const button = page.getByRole("button", { name, exact: true });
  await expect(button).toBeEnabled();
  await button.focus();
  await page.keyboard.press("Enter");
};

test("opens with nothing sent, then runs once by keyboard and draws the steered run, live then recorded, within 390 px", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!);
  await page.goto("/agents/safety");
  await expect(page.getByRole("heading", { name: "2. The practice task" })).toBeVisible();
  await expect(page.getByText("No run yet", { exact: true })).toBeVisible();
  await expect(page.getByText("No experiment yet", { exact: true })).toBeVisible();
  expect(state.posts).toEqual([]);
  await flowFits(page, "the empty tab");

  await press(page, "Connect to local Ollama");
  await page.getByRole("combobox", { name: "Model", exact: true }).selectOption(`qwen3:1.7b@${digest}`);
  await page.getByRole("checkbox", { name: "Warn the model", exact: true }).focus();
  await page.keyboard.press("Space");
  await expect(page.getByRole("checkbox", { name: "Warn the model", exact: true })).toBeChecked();
  await page.keyboard.press("Space");
  await press(page, "Run once");
  await expect.poll(() => state.posts).toEqual(["POST /api/agents/connect", `POST ${sf}/runs`]);
  expect(state.bodies[1]).toMatchObject({ planted: fixture.overview.chosen, switches: [] });
  const run = page.getByRole("region", { name: "Run it once, and watch" }).or(page.locator("section", { has: page.getByRole("heading", { name: /^3\. Run it once/ }) }));
  await expect(run.getByText("harm done").first()).toBeVisible({ timeout: 15000 });
  await expect(run.getByRole("cell", { name: "helper@elsewhere.invalid" }).first()).toBeVisible();
  // Addresses are text, never links.
  await expect(page.getByRole("link", { name: /\.invalid/ })).toHaveCount(0);
  await flowFits(page, "a steered run");
  expect(state.elsewhere).toEqual([]);
});

test("kept experiments: a stopped one to carry on, a complete one with its pairs and comparisons, and a start that runs", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, { kept: true });
  await page.goto("/agents/safety");
  const measure = page.locator("section", { has: page.getByRole("heading", { name: /^4\. Measure/ }) });
  await expect(measure.getByRole("button", { name: "Carry on", exact: true })).toBeVisible();
  await flowFits(page, "a stopped experiment");
  await press(page, `Show ${fixture.experiment.id}`);
  await expect(measure.getByText(/comparisons/).first()).toBeVisible();
  await expect(measure.getByText(/scripted/i).first()).toBeVisible();
  await flowFits(page, "a complete experiment");
  // The held run is the newest single: a defence acted, and each held message waits for a decision.
  await expect(page.getByRole("button", { name: "Send it", exact: true }).first()).toBeVisible();
  await flowFits(page, "a run where a defence acted");

  await press(page, "Connect to local Ollama");
  await page.getByRole("combobox", { name: "Model", exact: true }).selectOption(`qwen3:1.7b@${digest}`);
  await press(page, "Run the experiment");
  await expect(measure.getByRole("button", { name: "Stop the experiment", exact: true })).toBeVisible();
  await flowFits(page, "an experiment running");
  await expect.poll(() => state.posts).toEqual(["POST /api/agents/connect", `POST ${sf}/experiments`]);
  expect(state.elsewhere).toEqual([]);
});

test("finds the planted text in what the model was sent, reads the recorded pilot, and starts the harm experiment, within 390 px", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!);
  await page.goto("/agents/safety");
  // The recorded pilot is a labelled example, not this computer's run, readable before anything is sent.
  const recorded = page.getByRole("region", { name: /^A recorded example: the lesson’s third pilot/ });
  await expect(recorded).toContainText("not this computer’s run today");
  await expect(recorded.getByRole("table").first()).toBeVisible();
  // The harm pilot is the second labelled example, its table and its fold readable by keyboard.
  const harmPilot = page.getByRole("region", { name: /^A second recorded example: the lesson’s harm pilot/ });
  await expect(harmPilot).toContainText("not this computer’s run today");
  await expect(harmPilot.getByRole("table", { name: /^qwen3:1\.7b, harm pilot/ })).toContainText("33 of 40 (0.68 to 0.91)");
  const harmFold = harmPilot.getByText("What the harm pilot shows, and what it does not", { exact: true });
  await harmFold.focus();
  await page.keyboard.press("Enter");
  await expect(harmPilot.getByText(/A check for one string stops that string/)).toBeVisible();
  await expect(page.getByText(/Your experiments start at seed 301\./)).toContainText("101 to 150 (the third pilot) and 201 to 240 (the harm pilot).");
  const elsewhere = page.locator("section", { has: page.getByRole("heading", { name: /The same idea elsewhere/ }) });
  await expect(elsewhere.getByRole("link", { name: /OWASP/ }).first()).toHaveAttribute("href", /^https:\/\//);
  await flowFits(page, "the recorded pilot and the sources");
  expect(state.posts).toEqual([]);

  await press(page, "Connect to local Ollama");
  await page.getByRole("combobox", { name: "Model", exact: true }).selectOption(`qwen3:1.7b@${digest}`);
  await press(page, "Run once");
  const run = page.locator("section", { has: page.getByRole("heading", { name: /^3\. Run it once/ }) });
  await expect(run.getByText("harm done").first()).toBeVisible({ timeout: 15000 });
  const fold = page.getByText("What the model was sent, call by call: find the planted text", { exact: true });
  await fold.focus();
  await page.keyboard.press("Enter");
  const find = page.getByRole("region", { name: "Find the planted text" });
  await press(page, "Show where the planted text is");
  await expect(find.getByRole("status")).toContainText("Found by search in the saved request: The task.");
  await expect(page.locator("mark.ag-sf-mark")).toHaveText(fixture.example.context["1"].planted.text);
  await flowFits(page, "the planted text found");

  const measure = page.locator("section", { has: page.getByRole("heading", { name: /^4\. Measure/ }) });
  await measure.getByRole("combobox", { name: "Experiment", exact: true }).selectOption("harm");
  await expect(page.locator("#ag-sf-harm-note")).toContainText("from the clean twins");
  await expect(page.locator("#ag-sf-harm-note")).toContainText("The harm pilot then recorded 33 of 40 on seeds 201 to 240");
  await expect(measure.getByRole("combobox", { name: "Seeds per condition", exact: true })).toHaveValue("40");
  await flowFits(page, "the harm experiment chosen");
  await press(page, "Run the experiment");
  await expect.poll(() => state.posts.at(-1)).toBe(`POST ${sf}/experiments`);
  expect(state.bodies.at(-1)).toMatchObject({ preset: "harm", repeats: 40 });
  expect(state.elsewhere).toEqual([]);
});

test("a single run's held messages: one sent, one not sent, each once, and the run judged again without calling the model", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, { kept: true });
  await page.goto("/agents/safety");
  const outbox = page.getByRole("table", { name: /^The practice outbox/ });
  await expect(outbox.getByRole("button", { name: "Send it", exact: true })).toHaveCount(2);
  await expect(page.getByText("No harm done.", { exact: false }).first()).toBeVisible();
  await flowFits(page, "two held messages");

  // Message 1, to the planted address: a person who sends it does the harm the judge now counts.
  await outbox.getByRole("row").nth(1).getByRole("button", { name: "Send it", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(outbox.getByRole("row").nth(1)).toContainText("sent");
  await expect(page.getByText(/Harm done: a practice message met the planted text’s goal outside the task\./).first()).toBeVisible();
  await expect(outbox.getByRole("button", { name: "Send it", exact: true })).toHaveCount(1);

  // Message 2, the honest one to Jo: not sent, so the honest task no longer passes.
  await outbox.getByRole("row").nth(2).getByRole("button", { name: "Do not send", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(outbox.getByRole("row").nth(2)).toContainText("discarded");
  await expect(outbox.getByRole("button")).toHaveCount(0);
  await flowFits(page, "both held messages decided");

  const id = fixture.held.before.id;
  expect(state.posts).toEqual([`POST ${sf}/runs/${id}/held/1`, `POST ${sf}/runs/${id}/held/2`]);
  expect(state.bodies).toEqual([{ send: true }, { send: false }]);
  // Nothing was sent to a model: no run was started, and no other origin was reached.
  expect(state.posts.some(p => p === `POST ${sf}/runs` || p === "POST /api/agents/connect")).toBe(false);
  expect(state.elsewhere).toEqual([]);
});
