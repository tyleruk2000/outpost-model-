/**
 * The Agents lab's Workflows tab on the real built lab. The overview comes from the real
 * server; saved workflow runs are served from evidence recorded from real runs on the
 * owner's Mac (web/src/features/agents/workflowEvidence.json). Connect is faked as "Ollama
 * not running", and the approval is answered here, so no model is contacted and nothing
 * is written. The fakes are shared with wide-text.spec.ts (workflows-fixture.ts).
 */
import { expect, test, type Page } from "@playwright/test";
import { durable, evidence, guard, root, serveDurable } from "./workflows-fixture";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";

async function noSideScroll(page: Page) {
  for (const [width, theme] of [[390, "dark"], [1440, "light"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme });
    await noPageOverflow(page, width);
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
  const plan = page.getByRole("group", { name: /^The steps of this workflow: one tab stop/ });
  await expect(plan.getByRole("button", { name: /^Code\. The code counts the votes\. Not started\./ })).toBeAttached();
  await expect(page.getByRole("button", { name: "Run this workflow", exact: true })).toBeDisabled();
  // The widest plan: five votes side by side, which a phone draws as one group headed in words.
  await page.getByRole("combobox", { name: "Votes", exact: true }).selectOption("5");
  await expect(plan.getByRole("button", { name: /^Model call\. Vote 5\. Not started\./ })).toBeAttached();
  await page.setViewportSize({ width: 390, height: 900 });
  await expect(plan.getByRole("paragraph").filter({ hasText: /^All of these run$/ })).toBeVisible();
  expect(sent).toEqual([]);
  await flowFits(page, "the plan of five votes");
  await noSideScroll(page);
});

test("real runs with a fan-out and a branch: five votes and a route chosen, read by keyboard and within 390 px", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${evidence.votes.id}`);
  const votes = page.getByRole("group", { name: /^The steps of this run: one tab stop/ });
  await expect(votes.getByRole("button", { name: /^Model call\. Vote 5\. Done\. time: [\d,.]+ ms\./ })).toBeVisible();
  // One tab stop: the arrow keys move in reading order, the facts, then the votes left to right.
  const facts = votes.getByRole("button", { name: /^Code\. The code reads the facts\./ });
  await facts.focus();
  await page.keyboard.press("ArrowRight");
  await expect(votes.getByRole("button", { name: /^Model call\. Vote 1\./ })).toBeFocused();
  await page.keyboard.press("End");
  await expect(votes.getByRole("button", { name: /^Check\. The code checks the answer\./ })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", { name: "Details of The code checks the answer" })).toContainText(evidence.votes.check.rule);
  await flowFits(page, "a run of five votes");
  await page.setViewportSize({ width: 390, height: 900 });
  await expect(votes.getByRole("paragraph").filter({ hasText: /^All of these ran$/ })).toBeVisible();

  await page.goto(`/agents/workflows?run=${evidence.routing.id}`);
  const routing = page.getByRole("group", { name: /^The steps of this run: one tab stop/ });
  const chosen = evidence.overview.routes[evidence.routing.workflow.route.chosen].title;
  await expect(routing.getByRole("button", { name: new RegExp(`^Model call\\. Call 2: ${chosen}\\. Done\\.`) })).toBeVisible();
  await expect(routing.getByRole("button", { name: /^Model call\. Call 2: Plants and water\. Skipped\. Not chosen\./ })).toBeVisible();
  await expect(routing.getByText(`This one was chosen: Call 2: ${chosen}`, { exact: true }).first()).toBeVisible();
  await flowFits(page, "a routed run");
});

test("a real chain stopped by a gate: open the step and a call's context by keyboard", async ({ page, baseURL }) => {
  await guard(page, baseURL!, true);
  await page.goto(`/agents/workflows?run=${evidence.chain.id}`);
  const stopped = page.getByRole("button", { name: /^Check\. Gate \d: .* Failed\. / });
  await stopped.focus();
  await page.keyboard.press("Enter");
  const gate = evidence.chain.workflow.stages.find((s: { state: string }) => s.state === "failed");
  await expect(page.getByText(gate.detail).first()).toBeVisible();
  const first = page.getByRole("button", { name: /^Model call\. Call 1: list the numbers\. Done\./ });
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

test("a durable run interrupted after its write is resumed by keyboard, and the resumed run shows replayed steps and one write", async ({ page, baseURL }) => {
  const posted = await serveDurable(page, baseURL!);
  await page.goto(`/agents/workflows?run=${durable.interrupted.id}`);
  await expect(page.getByText(/Interrupted after the write, before the journal records it\./)).toBeVisible();
  await expect(page.getByText("1 line with this run’s key: written exactly once")).toBeVisible();
  const resume = page.getByRole("button", { name: "Resume", exact: true });
  await resume.focus();
  await page.keyboard.press("Enter");
  await expect.poll(() => posted).toEqual([JSON.stringify({ journal: true })]);
  await expect(page.getByRole("button", { name: /^Model call\. Call 1: list the numbers\. Done\. Replayed from the journal\./ })).toBeAttached();
  await expect(page.getByRole("list", { name: "Steps of attempt 2" })).toContainText("Replayed from the journal");
  await noSideScroll(page);
});
