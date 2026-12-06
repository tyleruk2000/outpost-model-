/**
 * The Agents lab's Workflows tab on the real built lab. The overview comes from the real
 * server; saved workflow runs are served from evidence recorded from real runs on the
 * owner's Mac (web/src/features/agents/workflowEvidence.json). Connect is faked as "Ollama
 * not running", and the approval is answered here, so no model is contacted and nothing
 * is written. The fakes are shared with wide-text.spec.ts (workflows-fixture.ts).
 */
import { expect, test, type Page } from "@playwright/test";
import { durable, evidence, guard, root, serveDurable } from "./workflows-fixture";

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

test("a durable run interrupted after its write is resumed by keyboard, and the resumed run shows replayed steps and one write", async ({ page, baseURL }) => {
  const posted = await serveDurable(page, baseURL!);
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
