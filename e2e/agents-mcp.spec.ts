/**
 * The Agents lab's MCP and code mode tab on the real built lab. The tab's overview and the
 * tool listing come from the real server (the practice records, through the lab's own MCP
 * handler, no model). Saved runs, their exchange bytes, contexts and the comparison are
 * served from web/src/features/agents/mcpFixture.json: runs made by the server's own routes
 * against the tests' SCRIPTED fake Ollama (server/tests/test_agents_mcp_fixture.py), whose
 * token counts are not a real model's. Connect is faked as "Ollama not running", so no
 * model is contacted; every other origin is refused.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/mcpFixture.json", import.meta.url), "utf-8"));
// Two batches of both methods and one batch's reads while each call was out (server/tests/test_agents_mcp_flow_fixture.py).
const flows = JSON.parse(readFileSync(new URL("../web/src/features/agents/mcpFlowFixture.json", import.meta.url), "utf-8"));
const root = "/api/agents";
const runs: Record<string, { id: string }> = fixture.runs;

// A poll one of this spec's routes is still answering when a test ends would otherwise
// fail the whole run with "route.fetch: Test ended", and leave the next spec not run.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

type Pair = Record<"tool_loop" | "code_mode", { id: string; pattern: string }>;

/** The pair fixture's runs, and with `live` its code-mode run going now: each read the next the server saved, the last finished. */
async function servePair(page: Page, baseURL: string, live = false) {
  const origin = new URL(baseURL).origin;
  const sent: string[] = [];
  const saved = [...Object.values(flows.both as Pair), ...Object.values(flows.refusals as Pair)];
  const reads = [...(flows.live as { record: { pattern: string } }[]).filter(r => r.record.pattern === "code_mode").map(r => r.record), flows.both.code_mode];
  let poll = 0;
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") sent.push(`${req.method()} ${path}`);
    if (path === root) {
      const response = await route.fetch();
      const done = poll >= reads.length;
      return route.fulfill({ response, json: { ...(await response.json()), runs: flows.summaries, runs_total: flows.summaries.length,
        active: live ? { ...flows.live.at(-1).active, ...(done ? { state: "complete", current: null, done: 2 } : {}) } : null } });
    }
    if (live && path === `${root}/runs/${flows.both.code_mode.id}`) return route.fulfill({ json: reads[Math.min(poll++, reads.length - 1)] });
    const record = saved.find(r => path === `${root}/runs/${r.id}`);
    if (record) return route.fulfill({ json: record });
    if (path === `${root}/mcp/compare`) return route.fulfill({ json: fixture.compare });
    return route.fallback();
  });
  return sent;
}

async function guard(page: Page, baseURL: string, saved = false) {
  const origin = new URL(baseURL).origin;
  const sent: string[] = [];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") sent.push(`${req.method()} ${path}`);
    if (path === `${root}/connect`) return route.fulfill({ status: 502, json: { error: { code: "ollama_connection",
      message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } });
    if (!saved) return route.fallback();
    if (path === root) {
      const response = await route.fetch();
      return route.fulfill({ response, json: { ...(await response.json()), runs: fixture.summaries, runs_total: fixture.summaries.length } });
    }
    if (path === `${root}/mcp/compare`) return route.fulfill({ json: fixture.compare });
    for (const [name, record] of Object.entries(runs)) {
      if (path === `${root}/runs/${record.id}`) return route.fulfill({ json: record });
      const bytes = path.match(new RegExp(`^${root}/runs/${record.id}/mcp/(\\d+)/(request|response)$`));
      if (bytes) return route.fulfill({ contentType: "application/json", body: fixture.mcp[name][bytes[1]!][bytes[2]!] });
    }
    if (path === `${root}/runs/${runs.code_refused!.id}/calls/3/context`) return route.fulfill({ json: fixture.contexts.code_refused_3 });
    if (path === `${root}/runs/${runs.loop_best!.id}/calls/2/context`) return route.fulfill({ json: fixture.contexts.loop_best_2 });
    return route.fallback();
  });
  return sent;
}

async function fits(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    await noPageOverflow(page, width);
  }
}

test("opens with GET requests only, lists the practice tools by keyboard with their exact bytes, and fits a phone", async ({ page, baseURL }) => {
  const sent = await guard(page, baseURL!);
  await page.goto("/agents/mcp");
  await expect(page.getByRole("heading", { name: "2. What MCP and code mode are for" })).toBeVisible();
  await expect(page.getByText("No MCP run chosen")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run this MCP task", exact: true })).toBeDisabled();
  await expect(page.getByText("No MCP runs yet").first()).toBeVisible();
  expect(sent).toEqual([]);
  await page.getByRole("button", { name: "List the tools", exact: true }).press("Enter");
  const reply = page.getByLabel("Reply of tools/list, exact bytes", { exact: true });
  await expect(reply).toContainText('"name":"model-lab-practice"');
  await expect(page.getByLabel("Request of tools/list, exact bytes", { exact: true })).toContainText('"method":"tools/list"');
  const tools = page.getByRole("table", { name: /^The tools as the server listed them/ });
  await expect(tools.getByRole("rowheader")).toHaveText(["list_runs", "get_run", "list_datasets", "get_dataset"]);
  const getRun = page.getByRole("button", { name: "get_run", exact: true });
  await getRun.focus();
  await page.keyboard.press("Enter");
  await expect(getRun).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByLabel("The code-mode signature of get_run", { exact: true })).toContainText("def get_run(run_id: str) -> dict:");
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).press("Enter");
  await expect(page.getByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
  expect(sent).toEqual(["POST /api/agents/mcp/list", "POST /api/agents/connect"]);
  await fits(page);
});

test("a tool-loop run: each tools/call's exact bytes and a call's context", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/mcp?run=${runs.loop_best!.id}`);
  await expect(page.getByRole("heading", { level: 3, name: /^Tool calls · run 1 of 1/ })).toBeFocused();
  await expect(page.getByText("Tool request", { exact: true })).toHaveCount(5);
  const exchange = page.getByText(/^MCP exchange 2:/);
  await exchange.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByLabel("Request of MCP exchange 2, exact bytes", { exact: true })).toContainText('"method":"tools/call"');
  await expect(page.getByLabel("Reply of MCP exchange 2, exact bytes", { exact: true })).toContainText('"structuredContent"');
  await page.getByRole("button", { name: "Inspect the context of call 2", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 2" })).toBeVisible();
  await fits(page);
});

test("a code-mode run and a refused program: the program, the interpreter's words, what it printed", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/mcp?run=${runs.code_best!.id}`);
  await expect(page.getByRole("region", { name: "The program of round 1, 8 lines" })).toBeVisible();
  await expect(page.getByLabel("What program 1 printed", { exact: true })).toHaveText("('run-a', 2.31)");
  await expect(page.getByText("The program calls a tool", { exact: true })).toHaveCount(5);
  await fits(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/agents/mcp?run=${runs.code_refused!.id}`);
  // In the list of steps (the flow above it says the same on the program's box).
  await expect(page.getByRole("list", { name: "Every step, in order" }).getByText("Refused before it ran", { exact: true })).toBeVisible();
  await expect(page.getByLabel("How program 1 ended", { exact: true })).toContainText("line 1: `import` is outside the lab's interpreter.");
  await expect(page.getByText("← line 1: the interpreter stopped here")).toBeVisible();
  await expect(page.getByRole("region", { name: "The program of round 2, 8 lines" })).toBeVisible();
  await fits(page);
});

test("the comparison table: whose count each figure is, best-run by both methods, a row's run opened by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto("/agents/mcp");
  const table = page.getByRole("table", { name: /^Several dependent calls, then a comparison · qwen3:0\.6b/ });
  await expect(table).toBeVisible();
  const code = table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "Code mode", exact: true }) });
  await expect(code).toContainText("2.5 (2 to 3)");
  await expect(code).toContainText("1 stopped");
  await expect(table.getByRole("columnheader", { name: /Prompt tokens\s*reported by Ollama/ })).toBeVisible();
  await expect(table.getByRole("columnheader", { name: /Fewest model calls the task allows\s*worked out/ })).toBeVisible();
  await expect(page.getByRole("note").filter({ hasText: fixture.compare.caveat })).toBeVisible();
  await table.getByRole("button", { name: "Show a run of Code mode on Several dependent calls, then a comparison", exact: true }).press("Enter");
  await expect(page).toHaveURL(/\?run=/);
  await expect(page.getByRole("heading", { level: 3, name: /^Code mode · run/ })).toBeFocused();
  await fits(page);
});

test("the same task by both methods as two lanes: model calls counted, one program's tool calls in one box, by keyboard", async ({ page, baseURL }) => {
  const sent = await servePair(page, baseURL!);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto(`/agents/mcp?run=${flows.both.code_mode.id}`);
  const flow = page.getByRole("group", { name: /^The steps of this run: / });
  const loop = flow.getByRole("group", { name: "Tool calls", exact: true });
  const code = flow.getByRole("group", { name: "Code mode", exact: true });
  await expect(loop.getByRole("button", { name: /^Model call\./ })).toHaveCount(3);
  await expect(code.getByRole("button", { name: /^Model call\./ })).toHaveCount(2);
  // Both lanes start on the same row: the listing is shared.
  const top = (lane: typeof loop) => lane.getByRole("button", { name: /^Tool\. List the server’s tools\./ }).evaluate(el => el.getBoundingClientRect().top);
  expect(await top(loop)).toBe(await top(code));
  const first = loop.getByRole("button", { name: /^Tool\. List the server’s tools\./ });
  await first.focus();
  const tools = code.getByRole("button", { name: /^Tool\. The program’s tool calls\. Done\./ });
  for (let i = 0; i < 20 && !(await tools.evaluate(el => el === document.activeElement)); i++) await page.keyboard.press("ArrowRight");
  await expect(tools).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(tools).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Show this step in the list", exact: true }).click();
  await expect(page.getByRole("list", { name: "Every step, in order" }).getByRole("listitem").filter({ has: page.getByRole("region", { name: "The program of round 1, 8 lines" }) })).toBeFocused();
  await flowFits(page, "the pair on best-run");
  await page.goto(`/agents/mcp?run=${flows.refusals.tool_loop.id}`);
  await expect(page.getByRole("group", { name: "Tool calls", exact: true }).getByRole("button", { name: /^Tool\. get_run\(\{"run":"run-b"\}\)\. Failed\. Refused: wrong arguments; nothing sent to the server\./ })).toBeVisible();
  await expect(page.getByRole("group", { name: "Code mode", exact: true }).getByRole("button", { name: /^Code\. Program, round 1\. Failed\. Refused before it ran\./ })).toBeVisible();
  await flowFits(page, "the pair with refusals");
  expect(sent).toEqual([]);
});

test("a code-mode run going now beside its batch's tool-calls run: each poll adds a box below, the others stay, and so does focus", async ({ page, baseURL }) => {
  await servePair(page, baseURL!, true);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/agents/mcp");
  const going = page.getByRole("group", { name: /^The run going now, step by step: / });
  const code = going.getByRole("group", { name: "Code mode", exact: true });
  const first = code.getByRole("button", { name: /^Model call\. Call 1\./ });
  await expect(first).toBeVisible();
  await expect(going.getByRole("group", { name: "Tool calls", exact: true }).getByRole("button", { name: /^End\. Gave an answer\./ })).toBeVisible();
  const place = () => first.evaluate(el => { const r = el.getBoundingClientRect(); return { x: r.x + scrollX, top: r.y + scrollY }; });
  const at = await place();
  await first.focus();
  await expect(code.getByRole("button", { name: /^Model call\. Call 2\. Running\. Sent; waiting for the reply\./ })).toBeVisible();
  expect(await place()).toEqual(at);
  await expect(first).toBeFocused();
  await flowFits(page, "a code-mode run going now");
});
