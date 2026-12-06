import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";

/**
 * The Agents lab's Workflows tab on the real built lab. The overview comes from the real
 * server; saved workflow runs are served from evidence recorded from real runs on the
 * owner's Mac (web/src/features/agents/workflowEvidence.json). Connect is faked as "Ollama
 * not running", and the approval is answered here, so no model is contacted and nothing
 * is written.
 */
const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/workflowEvidence.json", import.meta.url), "utf-8"));
const root = "/api/agents";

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
    if (path === root) return route.fulfill({ json: evidence.overview });
    for (const name of ["chain", "routing", "votes", "evaluator", "sections", "approval"]) {
      const record = evidence[name];
      if (path === `${root}/runs/${record.id}`) return route.fulfill({ json: record });
    }
    if (path.endsWith("/approval")) {
      const a = evidence.approval;
      return route.fulfill({ json: { ...a, state: "complete", ended: "approved", approval: { ...a.approval, state: "approved" },
        check: { passed: false, reasons: [], rule: "Passes when the answer contains the number 42." } } });
    }
    if (path.endsWith("/note")) return route.fulfill({ json: { text: `${evidence.approval.approval.arguments.line}\n` } });
    if (path.endsWith("/context")) return route.fulfill({ json: evidence.context });
    return route.fallback();
  });
  return sent;
}

async function noSideScroll(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
}

test("the Workflows tab opens without contacting Ollama, draws each workflow and fits a phone", async ({ page, baseURL }) => {
  const sent = await guard(page, baseURL!);
  await page.goto("/agents/workflows");
  await expect(page.getByRole("heading", { name: "2. Workflows or agents?" })).toBeVisible();
  await expect(page.getByText("No workflow run chosen")).toBeVisible();
  const votes = page.getByRole("button", { name: "Parallel votes", exact: true });
  await votes.focus();
  await page.keyboard.press("Enter");
  await expect(votes).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("img", { name: "The code counts the votes: Not run yet" })).toBeAttached();
  await expect(page.getByRole("button", { name: "Run this workflow", exact: true })).toBeDisabled();
  expect(sent).toEqual([]);
  await noSideScroll(page);
});

test("a real chain stopped by a gate: open the step and a call's context by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${evidence.chain.id}`);
  const stopped = page.getByRole("button", { name: /: Stopped here\. Show its details\.$/ });
  await stopped.focus();
  await page.keyboard.press("Enter");
  const gate = evidence.chain.workflow.stages.find((s: { state: string }) => s.state === "failed");
  await expect(page.getByText(gate.detail).first()).toBeVisible();
  const first = page.getByRole("button", { name: "Call 1: list the numbers: Done. Show its details.", exact: true });
  await first.focus();
  await page.keyboard.press("Enter");
  const inspect = page.getByRole("button", { name: "Inspect the context of call 1", exact: true });
  await inspect.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
  await noSideScroll(page);
});

test("a real approval waits across a reload and is approved by keyboard", async ({ page, baseURL }) => {
  const sent = await guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${evidence.approval.id}`);
  await expect(page.getByRole("heading", { name: "This run is waiting for your approval" })).toBeFocused();
  await page.reload();
  await expect(page.getByRole("heading", { name: "This run is waiting for your approval" })).toBeVisible();
  const approve = page.getByRole("button", { name: "Approve and write", exact: true });
  await approve.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "You approved it", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "You approved it; the line was written", exact: true })).toBeVisible();
  expect(sent).toEqual([`POST ${root}/runs/${evidence.approval.id}/approval`]);
  await noSideScroll(page);
});

test("real parallel sections: sent together, measured against Ollama's own working time", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${evidence.sections.id}`);
  await expect(page.getByText("Sent together; computed together?")).toBeVisible();
  await expect(page.getByRole("table", { name: "Each section, checked on its own" })).toBeVisible();
  await noSideScroll(page);
});

// Durable steps runs made by the server's own code against the tests' scripted fake Ollama (durableEvidence.json).
const durable = JSON.parse(readFileSync(new URL("../web/src/features/agents/durableEvidence.json", import.meta.url), "utf-8"));

test("a durable run interrupted after its write is resumed by keyboard, and the resumed run shows replayed steps and one write", async ({ page, baseURL }) => {
  const origin = new URL(baseURL!).origin;
  const posted: string[] = [];
  let resumed = false;
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const id = durable.interrupted.id;
    if (path === root) return route.fulfill({ json: { ...evidence.overview, runs: durable.runs, limits: durable.limits,
      workflows: durable.workflows, workflow_tasks: durable.workflow_tasks, active: null } });
    if (path === `${root}/runs/${id}/resume`) { posted.push(req.postData() ?? ""); resumed = true;
      return route.fulfill({ status: 202, json: { group: "g", kind: "workflow", task_id: "water-needed", pattern: "durable", model: "qwen3:0.6b",
        state: "complete", done: 1, total: 1, run_ids: [id], error: null, current: null } }); }
    if (path === `${root}/runs/${id}`) return route.fulfill({ json: resumed ? durable.resumed : durable.interrupted });
    if (path === `${root}/runs/${id}/notes`) return route.fulfill({ json: durable.notes });
    return route.fallback();
  });
  await page.goto(`/agents/workflows?run=${durable.interrupted.id}`);
  await expect(page.getByText(/Interrupted after the write, before the journal records it\./)).toBeVisible();
  await expect(page.getByText("1 line with this run’s key: written exactly once")).toBeVisible();
  const resume = page.getByRole("button", { name: "Resume", exact: true });
  await resume.focus();
  await page.keyboard.press("Enter");
  await expect.poll(() => posted).toEqual([JSON.stringify({ journal: true })]);
  await expect(page.getByRole("button", { name: "Call 1: list the numbers: Replayed from the journal. Show its details." })).toBeAttached();
  await expect(page.getByRole("list", { name: "Steps of attempt 2" })).toContainText("Replayed from the journal");
  await noSideScroll(page);
});
