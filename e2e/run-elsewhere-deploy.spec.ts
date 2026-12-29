/**
 * Train → Run elsewhere, part 4 (lab-4gh.10 phase 3) through the real server, with the
 * server's in-process stand-in for Cloudflare (MODELLAB_REMOTE_RUN_FAKE_CLOUDFLARE, which
 * the server accepts only with this run's disposable data folder): an export of the lab's
 * test adapter is written, then, by keyboard at 390 px, the plan is shown, the deploy is
 * asked first and sent, the comparison is run here and there, and the fine-tune is deleted
 * and the record forgotten. What the stand-in received is compared with the plans shown,
 * request by request (method, address and body size, with a bearer token on each), and
 * the browser asks nothing from another origin. The export is deleted at the end, so a
 * later spec sees the lab as it was.
 *
 * The no-other-origin check was made to fail once while writing this spec (by fetching
 * https://api.cloudflare.com/ from the page, which the check recorded) and then restored.
 */
import { execFileSync } from "node:child_process";
import { resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

const server = resolve("../server");
const python = resolve(server, ".venv/bin/python");
const ACCOUNT = "0123456789abcdef0123456789abcdef";
const TOKEN = "e2e-token-not-a-real-one-0123456789";

interface PlanRequest { method: string; path: string; body: { bytes: number } }
interface Plan { sha256: string; finetune_name: string; requests: PlanRequest[] }
interface Received { method: string; host: string; path: string; bytes: number; bearer: boolean }

/** Writes an export of the lab's test adapter straight into the server's data folder; returns its id. */
function seedExport(): string {
  const script = "import sys, json\nfrom pathlib import Path\nfrom modellab.remote_run import export, fixture, rules\n"
    + "print(export.export(Path(sys.argv[1]), fixture.adapter(), rules.load())['id'])";
  return execFileSync(python, ["-B", "-c", script, process.env.MODELLAB_E2E_DATA!],
    { cwd: server, env: { ...process.env, PYTHONPATH: server }, encoding: "utf8" }).trim();
}

const expected = (plan: Plan) => plan.requests.map(request => ({
  method: request.method, host: "api.cloudflare.com", path: "/client/v4" + request.path.replace(ACCOUNT, "<account>"),
  bytes: request.body.bytes, bearer: true,
}));

async function typeToken(page: Page) {
  await page.getByRole("textbox", { name: "API token", exact: true }).pressSequentially(TOKEN);
}

// Each action fails on its own rather than waiting out the test's time.
test.use({ actionTimeout: 15_000 });

test("shows the plan, deploys by keyboard after asking, compares, deletes, and sends only the plan, to the stand-in", async ({ page, baseURL, request }, info) => {
  test.setTimeout(120_000);
  const outward: string[] = [];
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", sent => {
    if (new URL(sent.url()).origin !== new URL(baseURL!).origin) outward.push(sent.url());
  });
  page.on("console", message => {
    if (message.type() === "error" && /content security policy/i.test(message.text())) outward.push(message.text());
  });
  const before = (await (await request.get("/api/remote-run/fake-cloudflare")).json() as { received: Received[] }).received.length;
  const id = seedExport();
  try {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.goto("/train/run-elsewhere");
    const part = page.locator("section", { has: page.getByRole("heading", { name: "Deploy and compare (connects out)", exact: true }) });
    await expect(part.getByText(/^No recorded run yet\./)).toBeVisible();
    await expect(part.getByRole("list", { name: "The example plan's requests" })).toBeVisible();
    await expect(part.getByRole("button", { name: "Deploy", exact: true })).toBeDisabled();

    // The plan: made locally, and Deploy is offered only once it is on screen.
    await part.getByRole("combobox", { name: "Export to deploy", exact: true }).selectOption(id);
    const account = part.getByRole("textbox", { name: "Account ID", exact: true });
    await account.pressSequentially(ACCOUNT);
    await expect(account).toHaveValue(ACCOUNT);
    await typeToken(page);
    const planReply = page.waitForResponse(reply => reply.url().endsWith(`/exports/${id}/plan`));
    await part.getByRole("button", { name: "Show what will be sent", exact: true }).press("Enter");
    const plan = await (await planReply).json() as Plan;
    await expect(part.getByRole("list", { name: "What Deploy will send" })).toContainText("Bearer <your API token>");
    await noPageOverflow(page, 390, "390 px, the plan shown");
    const deploy = part.getByRole("button", { name: "Deploy", exact: true });
    await expect(deploy).toBeEnabled();
    await deploy.press("Enter");
    await expect(part.getByRole("heading", { name: "Send this plan to Cloudflare?" })).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(deploy).toBeFocused();
    await deploy.press("Enter");
    // Once deployed, the page makes the run plan for the comparison (locally).
    const runPlanReply = page.waitForResponse(reply => reply.url().endsWith("/compare/plan"));
    await part.getByRole("button", { name: "Send to Cloudflare", exact: true }).press("Enter");
    const card = part.getByRole("listitem").filter({ has: page.getByRole("heading", { name: `${plan.finetune_name}: Deployed: Cloudflare accepted all three requests` }) });
    await expect(card).toBeVisible();
    await expect(page.getByRole("textbox", { name: "API token", exact: true })).toHaveValue("");

    // Compare: here on the tiny model, then there with the run plan shown first.
    await part.getByRole("button", { name: "Run here", exact: true }).press("Enter");
    const table = part.getByRole("table", { name: "Here and there, side by side" });
    await expect(table.getByRole("row", { name: /Total time, median of 3/ })).toContainText("ms");
    const runPlan = await (await runPlanReply).json() as Plan;
    await part.getByText("What Run on Workers AI sends, three times").press("Enter");
    await expect(part.getByRole("list", { name: "What Run on Workers AI sends" })).toContainText("Bearer <your API token>");
    await typeToken(page);
    await part.getByRole("button", { name: "Run on Workers AI", exact: true }).press("Enter");
    await expect(table.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "Reply", exact: true }) })).toContainText("A reply from the lab's stand-in for Cloudflare");
    // The button is disabled while it runs, so focus moved to what came back and stayed there (lab-rok).
    await expect(part.getByRole("group", { name: "What came back from Run here and Run on Workers AI" })).toBeFocused();

    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      await noPageOverflow(page, 390, `390 px, ${theme}, deployed and compared`);
      await page.screenshot({ path: info.outputPath(`run-elsewhere-deploy-390-${theme}.png`), fullPage: true });
    }

    // Delete it on Workers AI, by its recorded name, then forget the record.
    await card.getByText("Delete it from your account", { exact: true }).press("Enter");
    await typeToken(page);
    await card.getByRole("button", { name: "Delete on Workers AI", exact: true }).press("Enter");
    await card.getByRole("button", { name: "Delete it on Cloudflare", exact: true }).press("Enter");
    await expect(part.getByRole("heading", { name: `${plan.finetune_name}: Deleted on Workers AI` })).toBeVisible();
    const gone = part.getByRole("listitem").filter({ has: page.getByRole("heading", { name: `${plan.finetune_name}: Deleted on Workers AI` }) });
    await gone.getByRole("button", { name: "Forget this record", exact: true }).press("Enter");
    await gone.getByRole("button", { name: "Forget it", exact: true }).press("Enter");
    await expect(part.getByText("No deploys yet", { exact: true })).toBeVisible();

    // What the stand-in received: exactly the plans, in order, each with a bearer token.
    const log = await (await request.get("/api/remote-run/fake-cloudflare")).json() as { received: Received[]; finetunes: string[] };
    const received = log.received.slice(before);
    const runs = [1, 2, 3].flatMap(() => expected(runPlan));
    expect(received).toEqual([
      ...expected(plan),
      ...runs,
      { method: "GET", host: "api.cloudflare.com", path: "/client/v4/accounts/<account>/ai/finetunes", bytes: 0, bearer: true },
      { method: "DELETE", host: "api.cloudflare.com", path: "/client/v4/accounts/<account>/ai/finetunes/<finetune>", bytes: 0, bearer: true },
    ]);
    expect(runs.every(run => run.method === "POST" && run.path.startsWith("/client/v4/accounts/<account>/ai/run/"))).toBe(true);
    expect(log.finetunes).not.toContain(plan.finetune_name);
    expect(JSON.stringify(log)).not.toContain(TOKEN);
    expect(JSON.stringify(await (await request.get("/api/remote-run/deploys")).json())).not.toContain(TOKEN);
    expect(outward).toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    const preview = await request.get(`/api/deletions/remote-run-export/${id}`);
    if (preview.ok()) {
      const { token } = await preview.json() as { token: string };
      expect((await request.post(`/api/deletions/remote-run-export/${id}`, { data: { token } })).ok()).toBe(true);
    }
  }
});
