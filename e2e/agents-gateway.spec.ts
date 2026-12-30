/**
 * The Agents lab's gateway tab on the real built lab (lab-4gh.8 phase 3). The tab's
 * overview, its log and saving its settings go to the real server, which sends nothing to
 * Ollama for any of them. Connect is faked with two models (their digests are made up), and
 * every press of a Send button is answered here with what the lab's own routes answered the
 * tests' scripted fake Ollama (web/src/features/agents/gatewayFixture.json,
 * server/tests/test_gateway_fixture.py): no chat reaches the real server, so nothing
 * contacts a model. The fake model's words, counts and times are not a real model's.
 *
 * Other specs may have run on this server first: nothing here assumes the gateway's log
 * or settings are empty.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/gatewayFixture.json", import.meta.url), "utf-8"));
const gw = "/api/gateway";
type Line = { id: string; caller: string; from: string | null; outcome: string };
const lines: Line[] = fixture.requests.requests;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest: "a".repeat(64), size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion"], tools: false },
    { name: "qwen3:0.6b", digest: "b".repeat(64), size: 1, parameter_size: "0.6B", quantization: "Q4_K_M", capabilities: ["completion"], tools: false }] };

/**
 * Aborts every other origin, fakes Connect and the front door, and (with `log`) serves the
 * log and its lines from the fixture. Returns every non-GET request the page sent, and
 * which of them reached the real server.
 */
async function guard(page: Page, baseURL: string, { log = false, damaged = false, experiments = false } = {}) {
  const origin = new URL(baseURL).origin;
  const state = { sent: [] as string[], real: [] as string[], chats: [] as string[], elsewhere: [] as string[], anyPost: [] as string[],
    started: [] as unknown[], reads: 0 };
  const answers = [fixture.sends.miss, fixture.sends.hit, fixture.sends.one_space];
  // Every request the page makes, whatever its path: a POST anywhere is counted, not only under the routes faked below.
  page.on("request", req => { if (req.method() !== "GET") state.anyPost.push(`${req.method()} ${new URL(req.url()).pathname}`); });
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    state.elsewhere.push(route.request().url());
    return route.abort();
  });
  await page.route(url => url.pathname.startsWith("/api/agents") || url.pathname.startsWith(gw) || url.pathname.startsWith("/api/deletions/agent-gateway"), async route => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    const method = req.method();
    if (method !== "GET") state.sent.push(`${method} ${path}`);
    if (path === "/api/agents/connect") return route.fulfill({ json: connection });
    if (method === "POST" && path === `${gw}/chat`) {
      state.chats.push(req.postData() ?? "");
      const answer = answers[Math.min(state.chats.length, answers.length) - 1];
      return route.fulfill({ status: answer.status, headers: { "content-type": "application/json", ...answer.headers }, body: JSON.stringify(answer.body) });
    }
    const one = path.match(/^\/api\/gateway\/requests\/(g-[0-9-]+)$/)?.[1];
    const line = one && lines.find(l => l.id === one);
    if (line) return route.fulfill({ json: { request: line, kept: line.id === fixture.request_miss.request.id ? fixture.request_miss.kept : {} } });
    if (log && /\/attempts\/1\/request$/.test(path)) return route.fulfill({ contentType: "application/json", body: fixture.attempt_bytes.request });
    if (log && path === `${gw}/requests`) {
      const caller = url.searchParams.get("caller");
      return route.fulfill({ json: { ...fixture.requests, requests: lines.filter(l => !caller || l.caller === caller) } });
    }
    // With `experiments`, the kept records are the fixture's, and Start answers with a burst that is read once running, then the fixture's finished burst.
    if (experiments && path === `${gw}/experiments` && method === "GET") return route.fulfill({ json: fixture.experiments_list });
    if (experiments && path === `${gw}/experiments` && method === "POST") {
      state.started.push(JSON.parse(req.postData() ?? "null"));
      return route.fulfill({ status: 202, json: { ...fixture.experiments.burst, state: "running", summary: null, ended_at: null, steps: [] } });
    }
    const kept = experiments && Object.values(fixture.experiments as Record<string, { id: string }>).find(e => path === `${gw}/experiments/${e.id}`);
    if (kept) {
      const running = kept.id === fixture.experiments.burst.id && state.started.length > 0 && state.reads++ < 1;
      return route.fulfill({ json: running ? { ...kept, state: "running", summary: null, ended_at: null, steps: [] } : kept });
    }
    if (experiments && path === gw) {
      // The real overview with the fixture's route, so the Start buttons do not depend on what an earlier spec saved.
      const response = await route.fetch();
      const real = await response.json();
      return route.fulfill({ response, json: { ...real, settings: fixture.overview.settings, experiment: null } });
    }
    if (damaged && path === gw) {
      const response = await route.fetch();
      const real = await response.json();
      return route.fulfill({ response, json: { ...real, damage: { ...real.damage, log: "The gateway could not write its request log, so the latest requests are not in it." } } });
    }
    if (method !== "GET") state.real.push(`${method} ${path}`);
    return route.fallback();
  });
  return state;
}

async function fits(page: Page) {
  for (const [width, theme] of [[390, "dark"], [390, "light"], [1440, "light"], [1440, "dark"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
    await noPageOverflow(page, width);
  }
  // Wider text (the suite's own measure, e2e/widen-text.ts) and the reader’s text at one and a half times its size, at 390 px; then back.
  await page.setViewportSize({ width: 390, height: 900 });
  const wider = await page.addStyleTag({ content: `${WIDER}\nhtml { font-size: 150% !important; }` });
  await noPageOverflow(page, 390, "wider text at one and a half times the size");
  await wider.evaluate(node => node.remove());
}

const press = async (page: Page, name: string) => {
  const button = page.getByRole("button", { name, exact: true });
  await expect(button).toBeEnabled();
  await button.focus();
  await page.keyboard.press("Enter");
};

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("opens with no chat sent, saves a route by keyboard on the real server, and sends a miss, a hit and one space more", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!);
  await page.goto("/agents/gateway");
  await expect(page.getByRole("heading", { name: "2. What a gateway is for" })).toBeVisible();
  await expect(page.getByRole("list", { name: /^Every model call through one place: the callers/ })).toBeAttached();
  await expect(page.getByRole("heading", { name: "8. The request log" })).toBeVisible();
  await expect(page.getByText("Nothing sent from this tab yet")).toBeVisible();
  await expect(page.getByText("No requests yet: send one").or(page.getByRole("table", { name: /^The request log, newest first/ }))).toBeVisible();
  // Opening the tab sends nothing but GETs, and nothing polls: no request at all while it sits open.
  expect(state.sent).toEqual([]);
  expect(state.anyPost).toEqual([]);
  let later = 0;
  const count = () => { later += 1; };
  page.on("request", count);
  await page.waitForTimeout(3000);
  page.off("request", count);
  expect(later).toBe(0);
  await fits(page);

  await press(page, "Connect to local Ollama");
  const first = page.getByRole("combobox", { name: "First model", exact: true });
  await first.focus();
  await first.selectOption(`qwen3:1.7b@${"a".repeat(64)}`);
  await page.getByRole("combobox", { name: "Fallback model", exact: true }).selectOption(`qwen3:0.6b@${"b".repeat(64)}`);
  // A time to live other than the saved one, so there is always something to save, whatever ran on this server before.
  const ttl = page.getByRole("combobox", { name: "Time to live", exact: true });
  await ttl.selectOption((await ttl.inputValue()) === "3600" ? "600" : "3600");
  await press(page, "Save the gateway’s settings");
  await expect(page.getByText("Saved. Nothing was sent to Ollama.", { exact: true })).toBeVisible();
  await expect(page.getByText("Saved. Nothing was sent to Ollama.", { exact: true })).toBeFocused();
  expect(state.real).toEqual([`PUT ${gw}/settings`]);
  // The real server now routes to the saved models.
  await expect(page.getByText(/the first model is qwen3:1\.7b and the fallback qwen3:0\.6b/)).toBeVisible();

  await press(page, "Send through the gateway");
  await expect(page.getByRole("heading", { name: /^Send 1, request g-\d{8}-0002: HTTP 200, answered by the first model$/ })).toBeFocused();
  await expect(page.getByLabel("Reply text of send 1", { exact: true })).toHaveText("That is 24 litres a day.");
  await expect(page.getByText(/Code check, by the lab’s code/)).toContainText("passed");
  await press(page, "Send the same again");
  await expect(page.getByRole("heading", { name: /^Send 2, .*: HTTP 200, answered from the cache$/ })).toBeFocused();
  await press(page, "Send with one space added");
  await expect(page.getByRole("heading", { name: /^Send 3, / })).toBeVisible();
  expect(state.chats[1]).toBe(state.chats[0]);
  expect(JSON.parse(state.chats[2]!).messages[1].content).toMatch(/a day\? $/);
  await expect(page.getByRole("table", { name: /^Every send from this tab/ }).getByRole("row")).toHaveCount(4);
  expect(state.real).toEqual([`PUT ${gw}/settings`]);
  expect(state.sent.filter(s => s.endsWith("/chat"))).toHaveLength(3);

  await page.getByText("The curl command", { exact: true }).click();
  await expect(page.getByLabel("The curl command", { exact: true })).toContainText(`${new URL(baseURL!).origin}/api/gateway/chat`);
  await expect(page.getByLabel("The curl command", { exact: true })).toContainText("-H 'content-type: application/json'");
  await fits(page);
  expect(state.elsewhere).toEqual([]);
});

test("each request's steps as a flow: a miss then a hit under each sent request and in the log, by keyboard, within 390 px", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, { log: true });
  await page.goto("/agents/gateway");
  await press(page, "Connect to local Ollama");
  await page.getByRole("combobox", { name: "First model", exact: true }).selectOption(`qwen3:1.7b@${"a".repeat(64)}`);
  const ttl = page.getByRole("combobox", { name: "Time to live", exact: true });
  await ttl.selectOption((await ttl.inputValue()) === "3600" ? "600" : "3600");
  await press(page, "Save the gateway’s settings");
  await expect(page.getByText("Saved. Nothing was sent to Ollama.", { exact: true })).toBeVisible();

  await press(page, "Send through the gateway");
  const first = page.getByRole("article").filter({ has: page.getByRole("heading", { name: /^Send 1, / }) });
  const missFlow = first.getByRole("group", { name: /^The steps request g-\d{8}-0002 went through/ });
  await expect(missFlow.getByRole("button", { name: /^Check\. Look in the cache\. Done\. Miss\./ })).toBeVisible();
  await expect(missFlow.getByRole("button", { name: /^Model call\. Attempt 1, qwen3:1\.7b\. Done\./ })).toBeVisible();
  // By keyboard: one tab stop, then the arrow keys in reading order, and Enter shows a step's details.
  const firstBox = missFlow.getByRole("button", { name: /^Code\. Check the request\./ });
  await firstBox.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(missFlow.getByRole("button", { name: /Look in the cache/ })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(first.getByRole("region", { name: "Details of Look in the cache" })).toContainText("Where the time went, below, draws this time on one axis with the others.");
  await flowFits(page, "a miss's flow");

  await press(page, "Send the same again");
  const second = page.getByRole("article").filter({ has: page.getByRole("heading", { name: /^Send 2, / }) });
  const hitFlow = second.getByRole("group", { name: /went through: one tab stop/ });
  await expect(hitFlow.getByRole("button", { name: /^Check\. Look in the cache\. Done\. Hit\./ })).toBeVisible();
  await expect(hitFlow.getByRole("button", { name: /^Model call\. Attempt 1, .*\. Not reached\./ })).toBeVisible();
  await expect(hitFlow.getByRole("button", { name: /^End\. Answer\. Done\. From the cache\./ })).toBeVisible();
  await flowFits(page, "a hit's flow");

  // The same two requests in the log: their details open under the table, not inside its sideways-scrolling box.
  const table = page.getByRole("table", { name: /^The request log, newest first/ });
  for (const [id, word] of [[fixture.sends.miss.headers["x-gateway-request"], "Miss"], [fixture.sends.hit.headers["x-gateway-request"], "Hit"]] as const) {
    await press(page, `Details of ${id}`);
    const opened = page.getByRole("region", { name: `Details of request ${id}` });
    await expect(opened).toBeVisible();
    expect(await opened.evaluate(node => !!node.closest(".table-scroll"))).toBe(false);
    await expect(table.getByRole("button", { name: `Hide ${id}` })).toHaveAttribute("aria-controls", await opened.getAttribute("id") ?? "");
    await expect(opened.getByRole("button", { name: new RegExp(`^Check\\. Look in the cache\\. Done\\. ${word}\\.`) })).toBeVisible();
    if (word === "Hit") await expect(opened.getByRole("button", { name: /^Model call\. Attempt 1, .*\. Not reached\./ })).toBeVisible();
    await flowFits(page, `the log's details of ${id}`);
  }
  // The table twin says the same, in a disclosure.
  const twin = page.getByRole("region", { name: `Details of request ${fixture.sends.hit.headers["x-gateway-request"]}` });
  await twin.getByText("The steps as a table", { exact: true }).click();
  await expect(twin.getByRole("table", { name: /went through, as a table/ }).locator("tr[data-step=attempt1]")).toContainText("Not reached");
  expect(state.real).toEqual([`PUT ${gw}/settings`]);
  expect(state.elsewhere).toEqual([]);
});

test("experiments, what counts as the same and the cost: a burst started by keyboard, the bucket's level drawn and as a table, typed prices, and every kind's view fits", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, { log: true, experiments: true });
  await page.goto("/agents/gateway");
  await expect(page.getByRole("heading", { name: "5. Experiments" })).toBeVisible();
  const newest = page.getByRole("article", { name: new RegExp(fixture.experiments.time_limit.id) });
  await expect(newest).toContainText("This is an inference from two measured values, not a reading of Ollama’s state.");
  await expect(page.getByRole("table", { name: /^What every request in the log cost/ })).toBeVisible();
  // Nothing more is read while the tab sits open: the experiment shown is complete, so it is not read again.
  let later = 0;
  const count = () => { later += 1; };
  page.on("request", count);
  await page.waitForTimeout(2000);
  page.off("request", count);
  expect(later).toBe(0);
  expect(state.anyPost).toEqual([]);

  await page.getByRole("combobox", { name: "Questions in the burst", exact: true }).selectOption("4");
  await press(page, "Start: a burst");
  // Enter only dispatches the key: the POST reaches this spec's route a moment later. Read
  // once, GitHub's runner found none yet (28 December), with the buttons already disabled
  // by the pending start; so it is waited for, and must still be exactly this one.
  await expect.poll(() => state.started).toEqual([{ kind: "burst", size: 4 }]);
  const burst = page.getByRole("article", { name: new RegExp(fixture.experiments.burst.id) });
  await expect(burst).toContainText("3 let through, 5 refused", { timeout: 10_000 });
  await expect(burst.getByRole("table", { name: "The bucket’s level, as a table", exact: true })).toBeVisible();
  await expect(burst.getByText("Permits in caller burst’s bucket").first()).toBeAttached();
  await fits(page);

  for (const kind of ["cache", "fallback_time", "fallback_injected"] as const) {
    const id: string = fixture.experiments[kind].id;
    await press(page, `Show ${id}`);
    await expect(page.getByRole("article", { name: new RegExp(id) })).toBeVisible();
    await noPageOverflow(page, 390, `${kind} at 390 px`);
  }
  await expect(page.getByText(/^The lab refused this attempt itself, before sending it: no model was asked\. This is not a real failure/)).toBeVisible();

  const cost = page.getByRole("table", { name: /^What every request in the log cost/ });
  await page.getByRole("spinbutton", { name: "Price per million tokens read", exact: true }).fill("3");
  await page.getByRole("spinbutton", { name: "Price per million tokens written", exact: true }).fill("15");
  await expect(cost).toContainText("Type both prices (numbers of zero or more), their currency and the date you read them to see this");
  await page.getByRole("textbox", { name: "Currency of the prices", exact: true }).fill("USD");
  await page.getByLabel("The date you read the prices", { exact: true }).fill("2026-12-28");
  await expect(cost.getByRole("columnheader", { name: /in USD, prices read 2026-12-28/ })).toBeVisible();
  await expect(cost).not.toContainText("Type both prices");
  await expect(page.getByText("No pair of sends yet", { exact: true })).toBeVisible();
  await fits(page);
  // The one POST was the Start; the prices went nowhere.
  expect(state.anyPost).toEqual([`POST ${gw}/experiments`]);
  expect(state.real).toEqual([]);
  expect(state.elsewhere).toEqual([]);
});

test("the log: where each line came from, details and kept bytes by keyboard, damage named", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, { log: true, damaged: true });
  await page.goto("/agents/gateway");
  const table = page.getByRole("table", { name: /^The request log, newest first/ });
  await expect(table.getByRole("rowheader")).toHaveText(lines.map(l => l.id));
  // The fixture's client was this computer, as every request the gateway answers now is (lab-jf7); a log kept
  // from before the gateway answered this computer only, with network lines, is drawn in GatewayTab.test.tsx.
  await expect(page.getByText(/Some lines came from the network/)).toHaveCount(0);
  const id = fixture.request_miss.request.id;
  const row = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: id, exact: true }) });
  await expect(row).toContainText("Caller page, from this computer");
  await press(page, `Details of ${id}`);
  await press(page, "Show the bytes attempt 1 sent to Ollama");
  await expect(page.getByLabel(`Attempt 1 of ${id}, request, exact bytes`, { exact: true })).toContainText('"model":"qwen3:1.7b"');
  await page.getByRole("combobox", { name: "Caller", exact: true }).selectOption("my-script");
  await expect(table.getByRole("rowheader")).toHaveText(lines.filter(l => l.caller === "my-script").map(l => l.id));
  await expect(page.getByText(/^Part of the gateway’s records is damaged \(Request log: The gateway could not write its request log/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Delete the gateway’s records", exact: true })).toBeVisible();
  expect(state.sent).toEqual([]);
  await fits(page);
  expect(state.elsewhere).toEqual([]);
});

test("the real runs and the same idea elsewhere: dated, with the machine's load, sources linked and reachable by keyboard, and every table fits", async ({ page, baseURL }) => {
  const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/gatewayEvidence.json", import.meta.url), "utf-8"));
  const state = await guard(page, baseURL!);
  await page.goto("/agents/gateway");
  const measured = page.getByRole("region", { name: "6. Measured on a busy computer" });
  await expect(measured).toContainText(`made once on ${evidence.about.date}`);
  await expect(measured.getByRole("note")).toContainText(`between ${evidence.about.load.lowest} and ${evidence.about.load.highest}`);
  for (const name of [/^One miss, then four hits/, /^Eight different questions/, /^The example sent straight to the fallback/]) {
    await expect(measured.getByRole("table", { name })).toBeAttached();
  }
  const elsewhere = page.getByRole("region", { name: "10. The same idea elsewhere" });
  const table = elsewhere.getByRole("table", { name: /^One row per idea/ });
  await expect(table.getByRole("columnheader", { name: "Cloudflare AI Gateway, quoted" })).toBeAttached();
  await expect(table.getByRole("link", { name: "Cloudflare AI Gateway: Caching" }).first())
    .toHaveAttribute("href", "https://developers.cloudflare.com/ai-gateway/features/caching/");
  // The quotations' links are reachable by keyboard: Tab from the section's heading reaches one.
  await elsewhere.getByRole("heading", { name: "10. The same idea elsewhere" }).evaluate(h => { h.setAttribute("tabindex", "-1"); (h as HTMLElement).focus(); });
  let reached = false;
  for (let i = 0; i < 40 && !reached; i += 1) {
    await page.keyboard.press("Tab");
    reached = await page.evaluate(() => (document.activeElement as HTMLAnchorElement | null)?.href?.startsWith("https://developers.cloudflare.com/") ?? false);
  }
  expect(reached).toBe(true);
  await fits(page);
  // Both sections are fixed content: they send nothing, and nothing outside the lab is fetched.
  expect(state.anyPost).toEqual([]);
  expect(state.elsewhere).toEqual([]);
});

test("from another computer: every gateway route refused in the server's words, the tab saying what it is, no Try again, within 390 px", async ({ page, baseURL }) => {
  // The real middleware refuses a peer that is not loopback; this browser is on this computer, so the refusal is made here in the lab's shape.
  const refusal = { code: "gateway_this_computer_only", message: "The gateway answers this computer only: this request came from another computer on the network.",
    hint: "Send it from the computer the lab runs on (to 127.0.0.1 or localhost). The rest of the lab is reachable from the network as before; the gateway is not, by the owner's choice." };
  const origin = new URL(baseURL!).origin;
  const elsewhere: string[] = [];
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    elsewhere.push(route.request().url());
    return route.abort();
  });
  await page.route(url => url.pathname === gw || url.pathname.startsWith(`${gw}/`), route => route.fulfill({ status: 403, json: { error: refusal } }));
  await page.goto("/agents/gateway");
  await expect(page.getByRole("heading", { name: "A gateway, on this computer only" })).toBeVisible();
  await expect(page.getByText(refusal.message)).toBeVisible();
  await expect(page.getByText(refusal.hint)).toBeVisible();
  await expect(page.getByRole("button", { name: "Try again" })).toHaveCount(0);
  // Connect, above, is not the gateway's and still works.
  await expect(page.getByRole("button", { name: "Connect to local Ollama", exact: true })).toBeEnabled();
  await fits(page);
  expect(elsewhere).toEqual([]);
});
