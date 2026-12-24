import { expect, type APIRequestContext, type Page, test } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { forgetMachinesAt, startMachineLab } from "./fleet-processes.mjs";

// Sending a run to a real second lab (fleet-processes.mjs) and following it: the suite's
// lab is the control lab. A GPT run's page shows every item that would leave before
// anything is sent; the steps of the send are taken while the page is open; the copy's
// page follows the run to finished. A second, longer run is sent, stopped from its copy
// and followed while the machine is stopped and started again; a copy is forgotten; the
// machine is removed and the copies stay. A run past the limits a machine holds a run from
// a control lab to (server/modellab/fleet/run_limits.py) is refused in the preview, before
// anything but hello and have is sent. On the machine, the dataset and tokeniser it was
// sent say where they came from, on their screens and in Storage. Keyboard only for the
// sending and stopping, no page scroll at 390 px, and the page's requests never leave the
// lab that served it.

test.describe.configure({ timeout: 240_000 });
// A control that never appears fails the test in good time, so its finally still runs.
test.use({ actionTimeout: 30_000, navigationTimeout: 60_000 });

const TEXT = Array.from({ length: 40 }, (_, index) => `Line ${index}: the tide turns and the gulls settle.\n`).join("");

async function localRun(request: APIRequestContext, steps: number): Promise<string> {
  const made = await request.post("/api/datasets", { data: { name: `Tides ${steps}`, private: false, sources: [{ type: "text", title: "Tide notes", text: TEXT }] } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset: DatasetInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 12, batch_size: 2, dropout: 0, steps, checkpoint_interval: steps, snapshot_interval: 0,
    eval_interval: Math.min(steps, 10), learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Line", warmup_steps: 0, seed: 7,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  // Only its settings are sent: it need not train here.
  await request.post(`/api/runs/${run.id}/stop`);
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 60_000 })
    .toMatch(/stopped|finished/);
  return run.id;
}

function watchRequests(page: Page): string[] {
  const elsewhere: string[] = [];
  const own = new URL(test.info().project.use.baseURL!).host;
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.protocol.startsWith("http") && url.host !== own) elsewhere.push(request.url());
  });
  return elsewhere;
}

async function fits(page: Page, width: number) {
  expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
}

async function press(page: Page, name: string | RegExp) {
  const button = page.getByRole("button", { name, exact: typeof name === "string" });
  await button.focus();
  await page.keyboard.press("Enter");
}

/** On run `id`'s page, send it to "Second lab" by keyboard; returns at the copy's page. */
async function send(page: Page, id: string, width: number, { data }: { data: boolean }) {
  await page.goto(`/runs/${id}`);
  await press(page, "Run these settings on another machine");
  const machine = page.getByRole("radio", { name: "Send to Second lab" });
  await machine.focus();
  await page.keyboard.press("Space");
  await expect(machine).toBeChecked();
  await press(page, "See what would be sent");
  const title = page.getByRole("heading", { name: "What would leave this computer, and where it would go" });
  await expect(title).toBeFocused({ timeout: 30_000 });
  await expect(page.getByText("Signed, not encrypted.").first()).toBeVisible();
  await expect(page.getByText(/Never the fleet key: it is not sent\./)).toBeVisible();
  if (data) await expect(page.getByText("Tide notes").first()).toBeVisible();
  await expect(page.getByText("\"Line\"").first()).toBeVisible();
  await fits(page, width);
  const confirm = page.getByRole("button", { name: data ? "Send a copy of the data and the run" : "Send the run" });
  // Not ready until the data is ticked: a press says what is missing and sends nothing.
  if (data) {
    await confirm.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("checkbox", { name: /Send the data listed above/ })).toBeFocused();
    await page.keyboard.press("Space");
  } else {
    await expect(page.getByRole("checkbox", { name: /Send the data listed above/ })).toHaveCount(0);
  }
  await confirm.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "Sending to Second lab" })).toBeFocused();
  await expect(page.getByRole("region", { name: "Sending to Second lab" }).locator("strong", { hasText: "Queued on Second lab." })).toBeVisible({ timeout: 60_000 });
  await fits(page, width);
  const follow = page.getByRole("link", { name: "Follow the run on Second lab" });
  await follow.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: /^Copy of run [0-9a-f]{12} from Second lab$/ })).toBeVisible();
  return new URL(page.url()).pathname;
}

test("a run is sent to a real second lab, followed to finished, stopped, forgotten, and its copy outlives the machine", async ({ browser, page, request }) => {
  const short = await localRun(request, 30);
  // The most steps a machine takes from a control lab (run_limits.MAX_STEPS): long enough
  // to be stopped while it trains there.
  const long = await localRun(request, 20_000);
  const tooLong = await localRun(request, 20_001);
  const machine = await startMachineLab();
  try {
    const elsewhere = watchRequests(page);
    const key = machine.keyFile().trim();
    const keyed: string[] = [];
    page.on("request", request => { if (request.url().includes(key) || (request.postData() ?? "").includes(key)) keyed.push(request.url()); });

    // Add the machine.
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/machines");
    await expect(page.getByText(/send a GPT run.s settings from its page/)).toBeVisible();
    await press(page, "Add a machine");
    await page.keyboard.type("Second lab");
    await page.getByRole("textbox", { name: "Address", exact: true }).fill(machine.address);
    await page.getByLabel("Fleet key", { exact: true }).fill(machine.keyFile().trim());
    await page.getByLabel("Fleet key", { exact: true }).press("Enter");
    await expect(page.getByRole("article", { name: "Second lab" }).getByText("Reachable", { exact: true })).toBeVisible({ timeout: 20_000 });
    const keyedAtAdd = keyed.length;

    // A run past a machine's limits is refused in the preview, in plain words, at 390 px.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`/runs/${tooLong}`);
    await press(page, "Run these settings on another machine");
    const desk = page.getByRole("radio", { name: "Send to Second lab" });
    await desk.focus();
    await page.keyboard.press("Space");
    await press(page, "See what would be sent");
    const refused = page.getByRole("alert").filter({ hasText: "Too large for that machine." });
    await expect(refused).toContainText("Nothing was sent. The run takes 20,001 steps; a machine takes runs from a control lab of at most 20,000.");
    await expect(refused).toContainText("Send a run with fewer steps.");
    await expect(page.getByRole("button", { name: /^Send (a copy|the run)/ })).toHaveCount(0);
    await fits(page, 390);

    // The short run, sent with its data, followed to finished at 390 px.
    await page.setViewportSize({ width: 390, height: 844 });
    const first = await send(page, short, 390, { data: true });
    await expect(page.getByText("Finished", { exact: true }).first()).toBeVisible({ timeout: 120_000 });
    await expect(page.getByText("step 30 of 30")).toBeVisible();
    await expect(page.getByRole("heading", { name: "Loss" })).toBeVisible();
    await expect(page.getByText(/Reported by Second lab at/).first()).toBeVisible();
    await fits(page, 390);

    // On the machine's own Datasets screen (its own browser context, so not counted as this
    // lab's requests), the dataset it was sent says where it came from.
    const there = await browser.newPage({ baseURL: machine.address, viewport: { width: 390, height: 844 } });
    try {
      await there.goto("/datasets");
      await expect(there.getByText(/^Received from \S/).first()).toBeVisible({ timeout: 20_000 });
      // So does the tokeniser, in its list, on its page and in Storage.
      await there.goto("/tokenisers");
      const sentTokeniser = there.getByRole("row").filter({ hasText: /Received from \S/ });
      await expect(sentTokeniser).toHaveCount(1, { timeout: 20_000 });
      await fits(there, 390);
      const opened = sentTokeniser.getByRole("link");
      await opened.focus();
      await there.keyboard.press("Enter");
      await expect(there.locator("dt", { hasText: "Received from" })).toBeVisible({ timeout: 20_000 });
      await fits(there, 390);
      await there.goto("/storage");
      await expect(there.getByText(/Received from \S/)).toHaveCount(2, { timeout: 30_000 });
      await fits(there, 390);
    } finally {
      await there.close();
    }

    // The long run: its data is already there, so only the run is sent.
    await page.setViewportSize({ width: 1440, height: 900 });
    const second = await send(page, long, 1440, { data: false });
    await expect(page.getByText(/^step [1-9][0-9,]* of 20,000$/)).toBeVisible({ timeout: 60_000 });

    // Stop asks first; Escape keeps it running; then it is stopped there. (Before the
    // machine is stopped below: a lab shut down mid-run marks it "stopped" if it stops
    // within STOP_RUN_SECONDS and "interrupted" if not, which depends on the computer's load.)
    await press(page, "Stop");
    await expect(page.getByRole("heading", { name: "Stop this run on Second lab?" })).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeFocused();
    await press(page, "Stop");
    await press(page, "Stop the run there");
    await expect(page.getByText(/Asked Second lab to stop at .* It answered: /)).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText("Stopped", { exact: true }).first()).toBeVisible({ timeout: 60_000 });

    // The machine stops: fetching says so and keeps the copy; started again, it answers.
    await machine.stop();
    await press(page, "Fetch the latest now");
    await expect(page.getByText(/^Not answering\.$/).first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("heading", { name: "Loss" })).toBeVisible();
    await machine.start();
    await press(page, "Fetch the latest now");
    await expect(page.getByText(/^Not answering\.$/)).toHaveCount(0, { timeout: 30_000 });
    await expect(page.getByText("Stopped", { exact: true }).first()).toBeVisible();

    // Runs lists both copies from this lab's records.
    await page.goto("/runs");
    const sent = page.getByRole("region", { name: "Sent to other machines" });
    await expect(sent.getByRole("link", { name: /^Copy of run / })).toHaveCount(2);

    // Forget the first copy: the run on the machine is not stopped.
    await page.goto(first);
    await press(page, "Forget this copy");
    const forget = page.getByRole("region", { name: "Forget this copy?" });
    await expect(forget.getByText(/is not stopped/).first()).toBeVisible();
    await press(page, "Forget the copy");
    await expect(page.getByRole("status").filter({ hasText: "was not stopped" })).toBeFocused({ timeout: 20_000 });
    await expect(sent.getByRole("link", { name: /^Copy of run / })).toHaveCount(1);

    // Remove the machine: the copy stays, and says the machine was removed.
    await page.goto("/machines");
    // Remove is offered once the screen's opening check has answered (its answer rewrites the record).
    await expect(page.getByRole("button", { name: "Remove Second lab" })).not.toHaveAttribute("aria-disabled", "true", { timeout: 20_000 });
    await press(page, "Remove Second lab");
    await expect(page.getByRole("region", { name: "Remove this machine?" })).toContainText("copies of runs sent to Second lab stay here");
    await press(page, "Remove the machine");
    // Leave only once the removal has been answered: a navigation at once can cut it short.
    await expect(page.getByText("Removed Second lab. Nothing on the machine changed.")).toBeVisible({ timeout: 30_000 });
    await page.goto(second);
    await expect(page.getByText(/was removed from this lab/).first()).toBeVisible();
    await expect(page.getByRole("button", { name: "Fetch the latest now" })).toHaveCount(0);
    await fits(page, 1440);

    expect(elsewhere).toEqual([]);
    // The key crossed only when it was typed into the add form, to this lab.
    expect(keyed.length).toBe(keyedAtAdd);
  } finally {
    await machine.remove();
    await forgetMachinesAt(test.info().project.use.baseURL!, machine.address);
  }
});
