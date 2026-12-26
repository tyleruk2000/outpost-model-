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
import { noPageOverflow } from "./helpers/layout";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/mcpFixture.json", import.meta.url), "utf-8"));
const root = "/api/agents";
const runs: Record<string, { id: string }> = fixture.runs;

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
  await expect(page.getByText("Refused before it ran", { exact: true })).toBeVisible();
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
