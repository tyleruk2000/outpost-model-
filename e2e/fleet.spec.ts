import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { expect, type APIRequestContext, type Page, test } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { forgetMachinesAt, groupAlive, machinePort, processAlive, startFakeMachine, startMachineLab, stopAll } from "./fleet-processes.mjs";

// The fleet in a real browser against machines that are real processes
// (fleet-processes.mjs): the fake machine of the server's tests, steered into what route
// interception cannot show (a refused key, a changed identity, a clock beyond the window,
// hostile text and rows, a run that is not this lab's, a copy rewritten there, a full
// queue, data too large), and a real second lab for the private consent path, the data it
// then loses, and the comparison with the same run made here. Every state is checked for
// its words, no page scroll at 390 and 1440 px, no console error, requests only to the
// suite's lab, the fleet keys in no request, and a page that still answers the keyboard.
// fleet-machines.spec.ts and fleet-send.spec.ts cover adding, checking and sending to a
// real second lab; this file does not repeat them.

test.describe.configure({ mode: "serial" });
// A control that never appears fails the test in good time, not at its overall timeout.
test.use({ actionTimeout: 30_000, navigationTimeout: 60_000 });

const PAGE = { "x-modellab-page": "1" };
const WIDTHS = [390, 1440] as const;
const SCRIPT = "<img src=x onerror=alert(1)>";
// Control characters, bidirectional overrides and a zero-width space, as a hostile machine might send.
const HOSTILE = `Desk‮top\u0007\u0000​${SCRIPT}⁦x⁩`;
const TEXT = Array.from({ length: 40 }, (_, index) => `Line ${index}: the tide turns and the gulls settle.\n`).join("");

/** What every test watches on its page. */
interface Watch {
  elsewhere: string[];
  keyed: string[];
  errors: string[];
  dialogs: string[];
}

/** Every request the page makes must go to the suite's lab; no fleet key may appear in
 * any of them (address or body) once `keys` are known; and no console error or dialog. */
function watch(page: Page, keys: () => string[]): Watch {
  const seen: Watch = { elsewhere: [], keyed: [], errors: [], dialogs: [] };
  const own = new URL(test.info().project.use.baseURL!).host;
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.protocol !== "data:" && url.protocol !== "blob:" && url.host !== own) seen.elsewhere.push(request.url());
    const body = request.postData() ?? "";
    for (const key of keys()) {
      if (request.url().includes(key) || body.includes(key)) seen.keyed.push(`${request.method()} ${url.pathname}`);
    }
  });
  page.on("console", message => { if (message.type() === "error") seen.errors.push(message.text()); });
  page.on("pageerror", error => seen.errors.push(String(error)));
  page.on("dialog", dialog => { seen.dialogs.push(dialog.message()); void dialog.dismiss(); });
  return seen;
}

function clean(seen: Watch) {
  expect(seen.elsewhere, "requests that left the suite's lab").toEqual([]);
  expect(seen.keyed, "requests carrying a fleet key").toEqual([]);
  expect(seen.errors, "console errors").toEqual([]);
  expect(seen.dialogs, "dialogs").toEqual([]);
}

async function fits(page: Page) {
  const width = page.viewportSize()!.width;
  const scroll = await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth));
  if (scroll > width) {
    // Name the widest elements with nothing wider inside them, to say what overflowed.
    const wide = await page.evaluate((limit) => [...document.querySelectorAll("body *")]
      .filter(node => node.getBoundingClientRect().right > limit + 1 && ![...node.children].some(child => child.getBoundingClientRect().right > limit + 1))
      .slice(-8).map(node => `${node.tagName.toLowerCase()}.${node.getAttribute("class") ?? ""} in ${node.closest("section")?.getAttribute("aria-label") ?? node.closest("section")?.querySelector("h2,h3")?.textContent ?? "?"} (${Math.round(node.getBoundingClientRect().right)} px): ${(node.textContent ?? "").slice(0, 60)}`), width);
    await page.screenshot({ path: test.info().outputPath(`overflow-${width}.png`), fullPage: true });
    expect(scroll, `the page scrolls sideways at ${width} px:\n${wide.join("\n")}`).toBeLessThanOrEqual(width);
  }
}

/** At each width: the page fits, and `check` holds. */
async function atBothWidths(page: Page, check: () => Promise<void>) {
  for (const width of WIDTHS) {
    await page.setViewportSize({ width, height: 900 });
    await check();
    await fits(page);
  }
}

async function press(page: Page, name: string | RegExp) {
  const button = page.getByRole("button", { name, exact: typeof name === "string" });
  await button.focus();
  await page.keyboard.press("Enter");
}

/** Addresses of the machines this file added to the suite's lab, removed with their copies in afterAll. */
const added: string[] = [];

async function addMachine(request: APIRequestContext, name: string, address: string, key: string): Promise<string> {
  const answer = await request.post("/api/fleet/machines", { data: { name, address, key }, headers: { "X-Modellab-Page": "1" } });
  expect(answer.ok(), await answer.text()).toBeTruthy();
  added.push(address);
  return (await answer.json()).machine;
}

/** A GPT run here on its own small dataset and character tokeniser; `finished` lets it
 * train to the end (for the comparison), else it is stopped (only its settings are sent). */
async function localRun(request: APIRequestContext, { name, priv = false, steps = 40, learningRate = 0.003, finished = false, dataset: given }: {
  name: string; priv?: boolean; steps?: number; learningRate?: number; finished?: boolean; dataset?: { id: string; tokeniser: string };
}): Promise<{ run: string; dataset: string; tokeniser: string }> {
  let data = given;
  if (!data) {
    const made = await request.post("/api/datasets", { data: { name, private: priv, sources: [{ type: "text", title: `${name} notes`, text: TEXT }] } });
    expect(made.ok(), await made.text()).toBeTruthy();
    const dataset: DatasetInfo = await made.json();
    await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
    const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
    expect(fitted.ok(), await fitted.text()).toBeTruthy();
    const tokeniser: TokeniserInfo = await fitted.json();
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
    data = { id: dataset.id, tokeniser: tokeniser.id };
  }
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: data.id, tokeniser_id: data.tokeniser, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 12, batch_size: 2, dropout: 0, steps, checkpoint_interval: steps, snapshot_interval: 0,
    eval_interval: 10, learning_rate: learningRate, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Line", warmup_steps: 0, seed: 7,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  if (!finished) await request.post(`/api/runs/${run.id}/stop`);
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 120_000 })
    .toMatch(finished ? /^finished$/ : /stopped|finished/);
  return { run: run.id, dataset: data.id, tokeniser: data.tokeniser };
}

/** On run `id`'s page, choose `machine` and ask what would be sent, by keyboard. */
async function preview(page: Page, id: string, machine: string) {
  await page.goto(`/runs/${id}`);
  await press(page, "Run these settings on another machine");
  const choice = page.getByRole("radio", { name: `Send to ${machine}` });
  await choice.focus();
  await page.keyboard.press("Space");
  await expect(choice).toBeChecked();
  await press(page, "See what would be sent");
}

const LEAVING = "What would leave this computer, and where it would go";

/** Confirm a preview already shown, ticking the boxes the confirm button asks for, by keyboard. */
async function confirm(page: Page, machine: string, label: string) {
  const button = page.getByRole("button", { name: label });
  for (let box = 0; box < 3; box++) {
    await button.focus();
    await page.keyboard.press("Enter");
    const sending = page.getByRole("heading", { name: `Sending to ${machine}` });
    const focusedBox = page.locator("input[type=checkbox]:focus");
    await expect(sending.or(focusedBox)).toBeVisible({ timeout: 30_000 });
    if (await sending.isVisible()) return;
    await page.keyboard.press("Space");
  }
  throw new Error("The send was not confirmed.");
}

test.afterAll(async () => {
  await stopAll();
  // The suite's lab is shared with the specs after this file: leave it with no machine or
  // copy of this file's, even after a failure or a timeout.
  for (const address of added) await forgetMachinesAt(test.info().project.use.baseURL!, address);
});

test("the helper refuses the owner's ports, and no machine outlives a spec process killed outright or ended early", async () => {
  test.setTimeout(150_000);
  await expect(machinePort(8321)).rejects.toThrow(/owner's own lab/);
  await expect(machinePort("8399")).rejects.toThrow(/owner's own lab/);
  await expect(startMachineLab({ port: 8321 })).rejects.toThrow(/owner's own lab/);

  // A process that starts a fake machine and a machine lab, prints what it started, and
  // then ends: killed with SIGKILL (no afterAll, no exit handler), or exiting without
  // stopping them (as Playwright ends a worker after a test times out, without its
  // `finally`). Either way both machines, their process groups, ports and folders go.
  const helper = fileURLToPath(new URL("./fleet-processes.mjs", import.meta.url));
  for (const ending of ["SIGKILL", "exit"] as const) {
    const script = `
      const { startFakeMachine, startMachineLab } = await import(${JSON.stringify(helper)});
      const fake = await startFakeMachine();
      const lab = await startMachineLab();
      console.log(JSON.stringify({ pids: [...fake.pids(), ...lab.pids()], groups: [fake.pids()[0], lab.pids()[0]],
        folders: [fake.folder, lab.folder], ports: [fake.port, lab.port] }));
      process.stdin.once("data", () => process.exit(1));
      await new Promise(() => {});`;
    const child = spawn(process.execPath, ["--input-type=module", "-e", script], { stdio: ["pipe", "pipe", "inherit"] });
    let printed = "";
    child.stdout.on("data", chunk => { printed += chunk.toString(); });
    await expect.poll(() => printed.includes("\n"), { timeout: 90_000 }).toBe(true);
    const started: { pids: number[]; groups: number[]; folders: string[]; ports: number[] } = JSON.parse(printed);
    expect(started.pids.length).toBeGreaterThanOrEqual(3);
    for (const port of started.ports) expect(await fetch(`http://127.0.0.1:${port}/`).then(() => true, () => false)).toBe(true);
    if (ending === "SIGKILL") child.kill("SIGKILL");
    else child.stdin.write("end\n");
    await expect.poll(() => started.pids.filter(processAlive), { timeout: 40_000 }).toEqual([]);
    expect(started.groups.filter(groupAlive)).toEqual([]);
    await expect.poll(() => started.folders.filter(folder => existsSync(folder)), { timeout: 10_000 }).toEqual([]);
    for (const port of started.ports) expect(await fetch(`http://127.0.0.1:${port}/`).then(() => true, () => false)).toBe(false);
  }
});

test("Machines shows a hostile or broken fake machine's every state in true words, at 390 and 1440 px", async ({ page, request }) => {
  test.setTimeout(120_000);
  const fake = await startFakeMachine();
  try {
    const key = fake.keyFile().trim();
    const seen = watch(page, () => [key]);
    const machine = await addMachine(request, "Fake desk", fake.address, key);
    await page.goto("/machines");
    const card = page.getByRole("article", { name: "Fake desk" });
    await expect(card.getByText("Reachable", { exact: true })).toBeVisible({ timeout: 20_000 });
    const check = card.getByRole("button", { name: "Check Fake desk" });

    /** Press Check by keyboard and wait for the state's title; focus stays on Check. A
     * press during a timed check is ignored (one check at a time), so wait for it to end. */
    async function checkShows(title: string) {
      await check.focus();
      await expect(check).not.toHaveAttribute("aria-disabled", "true");
      await page.keyboard.press("Enter");
      await expect(card.getByText(`Checked Fake desk: ${title.toLowerCase()}.`)).toBeAttached({ timeout: 20_000 });
      await expect(card.getByText(title, { exact: true })).toBeVisible();
      await expect(check).toBeFocused();
    }

    // Hostile text in what it reports: shown cleaned, as text, cut, and the page fits.
    await fake.hello({ name: HOSTILE + "W".repeat(5000), operating_system: `${SCRIPT}${"O".repeat(5000)}`, lab_version: `‮${"V".repeat(5000)}` });
    await checkShows("Reachable");
    const calls = card.locator("dt", { hasText: "It calls itself" }).locator("xpath=following-sibling::dd[1]");
    await atBothWidths(page, async () => {
      const shown = await calls.textContent();
      expect(shown).toContain(SCRIPT);
      expect(shown!.length).toBeLessThanOrEqual(80);
      expect(shown).not.toMatch(/[\u0000-\u001f​‪-‮⁦-⁩]/);
      await expect(page.locator("img[src=x]")).toHaveCount(0);
      expect(await card.textContent()).not.toMatch(/[\u0000-\u0008\u000b-\u001f‪-‮⁦-⁩]/);
    });

    // A refused key: the address said so, unsigned.
    await fake.mode("key_rejected");
    await checkShows("Key refused");
    await atBothWidths(page, async () => {
      await expect(card.getByText("The address answered that it refused the key. The answer was not signed, so this is what it said, not something checked.")).toBeVisible();
      await expect(card.getByText("If its key was replaced, remove this machine and add it again with the new key.")).toBeVisible();
    });

    // A clock 400 s ahead, beyond the 300 s window: the difference in seconds, not a key problem.
    await fake.mode("clock_ahead_400");
    await checkShows("Clocks differ");
    await atBothWidths(page, async () => {
      await expect(card.getByText(/^That machine's clock is (399|400|401) seconds ahead of this one; the labs accept at most 300 seconds\.$/)).toBeVisible();
    });

    // Another protocol, claimed unsigned: the machine's own claim.
    await fake.mode("protocol_2");
    await checkShows("Protocol differs");
    await atBothWidths(page, async () => {
      await expect(card.getByText("The address answered that it speaks fleet protocol 2; this lab speaks 1. The answer was not signed, so this is the machine's own claim.")).toBeVisible();
    });

    // An answer whose signature does not verify: not used.
    await fake.mode("bad_signature");
    await checkShows("Answer not signed");
    await atBothWidths(page, async () => {
      await expect(card.getByText("An answer came back that did not verify with this machine's key, so the lab did not use it.")).toBeVisible();
    });

    // Another identity at the same address with the same key: nothing more is sent to it.
    const other = "c3".repeat(16);
    await fake.mode("good");
    await fake.identity(other);
    await fake.clear();
    await checkShows("Identity changed");
    await atBothWidths(page, async () => {
      await expect(card.getByText(`A different machine now answers at this address: its identity is ${other}, not ${machine}, the one added. Nothing will be sent to it.`)).toBeVisible();
    });
    // Pressing Check again asks nothing: the pinned identity stops all work. Its words are
    // already on the card, so wait for the lab's answer to this press before reading what
    // reached the machine.
    const checked = page.waitForResponse(response => response.url().endsWith(`/api/fleet/machines/${machine}/check`));
    await checkShows("Identity changed");
    expect((await (await checked).json()).state).toBe("fleet_identity_changed");
    expect(await fake.requests()).toEqual(["POST hello"]);

    // Still usable by keyboard: Remove opens its question and Escape closes it.
    await expect(page.getByRole("button", { name: "Remove Fake desk" })).not.toHaveAttribute("aria-disabled", "true", { timeout: 20_000 });
    await press(page, "Remove Fake desk");
    await expect(page.getByRole("region", { name: "Remove this machine?" })).toBeVisible();
    await press(page, "Remove the machine");
    await expect(page.getByText("Removed Fake desk. Nothing on the machine changed.")).toBeFocused();
    clean(seen);
  } finally {
    await fake.stop();
  }
});

/** The remote run copy's page for `run` on `machine`. */
function copyPath(machine: string, run: string) {
  return `/machines/${machine}/runs/${run}`;
}

test("sending to the fake machine: data too large, a full queue, hostile rows, a rewritten copy, another lab's run and a changed identity", async ({ page, request }) => {
  test.setTimeout(240_000);
  const fake = await startFakeMachine();
  let machine = "";
  try {
    const key = fake.keyFile().trim();
    const seen = watch(page, () => [key]);
    const local = await localRun(request, { name: "Fake tides" });
    machine = await addMachine(request, "Fake desk", fake.address, key);
    await page.setViewportSize({ width: 390, height: 844 });

    // Data larger than the machine takes: refused at the preview; only hello and have left.
    await fake.hello({ max_dataset_bytes: 100 });
    await fake.clear();
    await preview(page, local.run, "Fake desk");
    const refused = page.getByRole("heading", { name: "What would leave this computer: nothing, it was refused" });
    await expect(refused).toBeFocused({ timeout: 30_000 });
    await atBothWidths(page, async () => {
      await expect(page.getByRole("alert")).toContainText(/Too large to send\. The dataset is [0-9,]+ bytes; at most 100 can be sent\./);
    });
    expect(await fake.requests()).toEqual(["POST hello", "POST have"]);

    // A full queue, refused with hostile words: quoted as the machine's, cleaned, as text.
    await fake.hello({});
    await fake.refuse("POST", "runs", 409, { code: "queue_full", message: `10 runs are already waiting ${HOSTILE}`, hint: `Wait ${SCRIPT}` });
    await preview(page, local.run, "Fake desk");
    await expect(page.getByRole("heading", { name: LEAVING })).toBeFocused({ timeout: 30_000 });
    await confirm(page, "Fake desk", "Send a copy of the data and the run");
    const progress = page.getByRole("region", { name: "Sending to Fake desk" });
    await expect(progress).toContainText("Refused by the machine. The machine refused the request (its code: queue_full).", { timeout: 60_000 });
    await atBothWidths(page, async () => {
      const said = progress.getByText(/^Fake desk said: “10 runs are already waiting /);
      await expect(said).toBeVisible();
      expect(await said.textContent()).toContain(SCRIPT);
      expect(await said.textContent()).not.toMatch(/[\u0000-\u001f‪-‮⁦-⁩]/);
    });
    expect((await fake.requests()).filter(line => line === "POST runs")).toHaveLength(1);
    expect(await fake.runs()).toEqual({});

    // With room again: sent (the data is there now, so only the run), and followed.
    await fake.refuse("POST", null, 0, {});
    await fake.report({ status: "running", step: 2, total_steps: 40 });
    await fake.rows([1, 2].map(step => ({ type: "run.step", step, loss: 4 - step / 10, lr: 0.003, step_duration_s: 0.01, tokens_per_s: 2400, input_tokens: 24 })));
    await press(page, "Look again");
    await expect(page.getByRole("heading", { name: LEAVING })).toBeFocused({ timeout: 30_000 });
    await confirm(page, "Fake desk", "Send the run");
    await expect(progress.locator("strong", { hasText: "Queued on Fake desk." })).toBeVisible({ timeout: 60_000 });
    const runs = await fake.runs();
    const remote = Object.keys(runs)[0];
    expect(Object.keys(runs)).toHaveLength(1);
    const follow = page.getByRole("link", { name: "Follow the run on Fake desk" });
    await follow.focus();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(new RegExp(`${copyPath(machine, remote)}$`));
    await expect(page.getByText("step 2 of 40")).toBeVisible({ timeout: 30_000 });

    // Hostile rows that are still rows: a loss of 1e300, a step of 2^62, NaN-like strings and
    // hostile nesting in layer_grad_norms, a sample with script and direction characters.
    // The page draws what is a finite number and says the rest in words.
    await fake.report({ status: "running", step: 4, total_steps: 9_007_199_254_740_993 });
    const hostileRows = [
      { type: "run.step", step: 1, loss: 3.9, lr: 0.003, step_duration_s: 0.01, tokens_per_s: 2400, input_tokens: 24 },
      { type: "run.step", step: 2, loss: 1e300, lr: 0.003, step_duration_s: 0.01, tokens_per_s: 2400, input_tokens: 24, note: "NaN",
        layer_grad_norms: { "h.0": "NaN", "h.1": 1e300, "h.2": { deep: [1, 2, { x: "-Infinity" }] }, "h.3": [1e300, -1e300], "h.4": null, "h.5": "Infinity" } },
      { type: "run.eval", step: 2, train_loss: 1e300, val_loss: 1e-300 },
      { type: "run.sample", step: 3, text: HOSTILE, sample: HOSTILE },
      { type: "run.step", step: 4_611_686_018_427_387_904, loss: 3.7, lr: 0.003, step_duration_s: 0.01, tokens_per_s: 2400, input_tokens: 24 },
    ];
    await fake.rows(hostileRows);
    await press(page, "Fetch the latest now");
    await atBothWidths(page, async () => {
      // A total past what a page can count exactly is said, not drawn.
      await expect(page.getByText("step 4 of a total this lab cannot show", { exact: true })).toBeVisible();
      await expect(page.getByRole("heading", { name: "Loss" })).toBeVisible();
      await expect(page.getByRole("progressbar")).toHaveCount(0);
    });
    await expect.poll(async () => (await (await request.get(`/api/fleet/runs/${machine}/${remote}`)).json()).copy.metrics_rows).toBe(5);
    await expect(page.locator("img[src=x]")).toHaveCount(0);

    // Rows that are not rows (a negative step, a loss of "NaN"): the page is refused whole,
    // the copy is kept as it was.
    await fake.rows([...hostileRows, { type: "run.step", step: -5, loss: 3.6 }, { type: "run.step", step: 6, loss: "NaN" }]);
    await press(page, "Fetch the latest now");
    await atBothWidths(page, async () => {
      await expect(page.locator("main")).toContainText("Answer not understood. The machine's answer was not in the form this lab expects", { timeout: 20_000 });
    });
    expect((await (await request.get(`/api/fleet/runs/${machine}/${remote}`)).json()).copy.metrics_rows).toBe(5);

    // The run carried on there from step 1: the rows after it differ, so the copy is fetched
    // again from the start, and the page says so.
    await fake.rows([1, 2, 3].map(step => ({ type: "run.step", step, loss: 3 - step / 10, lr: 0.003, step_duration_s: 0.01, tokens_per_s: 2400, input_tokens: 24 })));
    await fake.report({ status: "running", step: 3, total_steps: 40 });
    const refetched = (await (await request.get(`/api/fleet/runs/${machine}/${remote}`)).json()).copy.refetches as number;
    await press(page, "Fetch the latest now");
    const times = `${refetched + 1} ${refetched + 1 === 1 ? "time" : "times"}`;
    await atBothWidths(page, async () => {
      await expect(page.getByText(`no longer matched the copy (the run may have been carried on there), so the copy was fetched again from the start (${times} so far).`, { exact: false }))
        .toBeVisible({ timeout: 30_000 });
    });
    await expect.poll(async () => (await (await request.get(`/api/fleet/runs/${machine}/${remote}`)).json()).copy.metrics_rows, { timeout: 30_000 }).toBe(3);

    // The machine now says the run is not this lab's (it was set up again): following stops.
    await fake.run(remote, { controller: "d1".repeat(16) });
    await press(page, "Fetch the latest now");
    await atBothWidths(page, async () => {
      await expect(page.locator("main")).toContainText("Not this lab's run. Fake desk answered that this run is not one this lab sent", { timeout: 20_000 });
    });

    // Another identity answers: nothing more is asked of it.
    await fake.identity("e4".repeat(16));
    await press(page, "Fetch the latest now");
    await atBothWidths(page, async () => {
      await expect(page.locator("main")).toContainText("Identity changed. A different machine now answers at this address", { timeout: 20_000 });
    });
    await fake.clear();
    // Wait for the lab's answer to this press, not for words the last press left on the
    // page: only then has all that this press could send reached the machine.
    const answered = page.waitForResponse(response => response.url().endsWith(`/api/fleet/runs/${machine}/${remote}/progress`));
    await press(page, "Fetch the latest now");
    expect((await (await answered).json()).error.code).toBe("fleet_identity_changed");
    await expect(page.locator("main")).toContainText("Identity changed.");
    expect(await fake.requests()).toEqual([]);

    // Still usable: the keyboard reaches Runs, which lists the copy.
    await page.goto("/runs");
    await expect(page.getByRole("region", { name: "Sent to other machines" }).getByRole("link", { name: /^Copy of run / }).first()).toBeVisible();
    await fits(page);
    clean(seen);
  } finally {
    await fake.stop();
  }
});

/** Delete `kind` `id` on the machine lab through its own API (as its person would). */
async function deleteOnMachine(address: string, kind: string, id: string) {
  const preview = await fetch(`${address}/api/deletions/${kind}/${id}`);
  expect(preview.status, await preview.clone().text()).toBe(200);
  const done = await fetch(`${address}/api/deletions/${kind}/${id}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token: (await preview.json()).token }),
  });
  expect(done.status, await done.clone().text()).toBe(200);
}

async function machineDatasets(address: string): Promise<{ id: string; private: boolean }[]> {
  return (await fetch(`${address}/api/datasets`)).json();
}

test("a private run sent by keyboard to a real machine lab, compared with the same run here, and its private data lost there", async ({ page, request }) => {
  test.setTimeout(300_000);
  const machineLab = await startMachineLab();
  let machine = "";
  try {
    const key = machineLab.keyFile().trim();
    const seen = watch(page, () => [key]);
    const local = await localRun(request, { name: "Private tides", priv: true, finished: true });
    const unlike = await localRun(request, { name: "Private tides", priv: true, finished: true, learningRate: 0.01,
      dataset: { id: local.dataset, tokeniser: local.tokeniser } });
    machine = await addMachine(request, "Real machine lab", machineLab.address, key);
    await page.setViewportSize({ width: 390, height: 844 });

    // The private step, by keyboard. Before the confirmation only hello and have leave.
    let before = machineLab.exchanges().length;
    await preview(page, local.run, "Real machine lab");
    await expect(page.getByRole("heading", { name: LEAVING })).toBeFocused({ timeout: 30_000 });
    const privateStep = page.getByRole("group", { name: "Private data" });
    await atBothWidths(page, async () => {
      await expect(privateStep).toBeVisible();
      await expect(privateStep.getByRole("checkbox", { name: /Send this private data to Real machine lab without encryption/ })).not.toBeChecked();
    });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(2_500); // a page that sent anything on its own would have by now
    expect(machineLab.exchanges().slice(before)).toEqual(["POST hello", "POST have"]);
    await confirm(page, "Real machine lab", "Send a copy of the data and the run");
    const progress = page.getByRole("region", { name: "Sending to Real machine lab" });
    await expect(progress.locator("strong", { hasText: "Queued on Real machine lab." })).toBeVisible({ timeout: 90_000 });
    const sent = machineLab.exchanges().slice(before);
    expect(sent.filter(line => line.startsWith("PUT datasets/"))).toHaveLength(1);
    expect(sent.filter(line => line === "POST runs")).toHaveLength(1);
    expect((await machineDatasets(machineLab.address)).map(item => item.private)).toEqual([true]);

    // Followed to finished on the copy's page.
    const follow = page.getByRole("link", { name: "Follow the run on Real machine lab" });
    await follow.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("heading", { level: 1, name: /^Copy of run [0-9a-f]{12} from Real machine lab$/ })).toBeVisible();
    await expect(page.getByText("Finished", { exact: true }).first()).toBeVisible({ timeout: 120_000 });
    await expect(page.getByText("step 40 of 40")).toBeVisible();
    const remote = /\/runs\/([0-9a-f]{12})$/.exec(new URL(page.url()).pathname)![1];
    await expect.poll(async () => (await (await request.get(`/api/fleet/runs/${machine}/${remote}`)).json()).copy.metrics_rows, { timeout: 30_000 })
      .toBeGreaterThanOrEqual(40);
    await page.waitForTimeout(2_500); // the page asks once more after the run settles, then stops

    // The comparison reads this lab's copy and asks the machine nothing.
    before = machineLab.exchanges().length;
    await page.goto(`/runs/compare?ids=${local.run},m:${machine}:${remote}`);
    await atBothWidths(page, async () => {
      await expect(page.getByText("Yes, as far as the runs recorded.")).toBeVisible({ timeout: 30_000 });
      await expect(page.getByText("Identical losses.")).toBeVisible();
      await expect(page.getByText(/At all 40 steps both recorded, .* have the same training-batch loss, and the same validation loss at all 4 evaluations, to the last digit recorded\./)).toBeVisible();
    });
    // Both environments, each as its own lab recorded it.
    const environments = page.getByRole("table").filter({ hasText: "PyTorch" }).first();
    await expect(environments.getByRole("row")).toHaveCount(3);
    await expect(environments).toContainText("Real machine lab");
    // A target loss, typed by keyboard.
    const target = page.getByRole("spinbutton", { name: "Target validation loss" });
    await target.focus();
    const reached = Number(await target.getAttribute("placeholder"));
    expect(reached).toBeGreaterThan(0);
    const typed = Math.ceil(reached * 10 + 1) / 10;
    await page.keyboard.type(String(typed));
    await expect(page.getByRole("columnheader", { name: `Training-step time to reach ${typed.toFixed(3)}` })).toBeVisible({ timeout: 15_000 });
    await fits(page);

    // Not like for like: another learning rate. Refused, with its reason.
    await page.goto(`/runs/compare?ids=${unlike.run},m:${machine}:${remote}`);
    await atBothWidths(page, async () => {
      await expect(page.getByText("Not yet.", { exact: true })).toBeVisible({ timeout: 30_000 });
      await expect(page.getByText(/The runs were trained with different settings \(learning_rate\)/)).toBeVisible();
      await expect(page.getByText("Not compared until the runs are like for like (see above). Each run's own numbers are on its page.")).toBeVisible();
    });
    expect(machineLab.exchanges().slice(before)).toEqual([]);

    // The machine's person deletes the private data. Sending again asks again: the data
    // and the private step are listed, unticked.
    // Its run and tokeniser depend on the dataset there, so they go first.
    for (const run of await (await fetch(`${machineLab.address}/api/runs`)).json()) await deleteOnMachine(machineLab.address, "run", run.id);
    for (const tokeniser of await (await fetch(`${machineLab.address}/api/tokenisers`)).json()) await deleteOnMachine(machineLab.address, "tokeniser", tokeniser.id);
    const [held] = await machineDatasets(machineLab.address);
    await deleteOnMachine(machineLab.address, "dataset", held.id);
    await page.setViewportSize({ width: 390, height: 844 });
    before = machineLab.exchanges().length;
    await preview(page, local.run, "Real machine lab");
    await expect(page.getByRole("heading", { name: LEAVING })).toBeFocused({ timeout: 30_000 });
    await expect(page.getByRole("checkbox", { name: /Send the data listed above/ })).not.toBeChecked();
    await expect(privateStep.getByRole("checkbox")).not.toBeChecked();
    await confirm(page, "Real machine lab", "Send a copy of the data and the run");
    // Leave the page, so nothing follows the send, and take its steps here until the data
    // is on the machine; then the machine loses it again.
    await page.goto("/runs");
    const sends: { request_id: string; run: string; state: string; step: string | null }[] = await (await request.get("/api/fleet/sends")).json();
    const pending = sends.find(item => item.run === local.run && item.state === "confirmed")!;
    expect(pending).toBeTruthy();
    for (let tries = 0; tries < 200; tries++) {
      const shown = await (await request.get(`/api/fleet/sends/${pending.request_id}`)).json();
      if (shown.step === "tokeniser" || shown.step === "run") break;
      await request.post(`/api/fleet/sends/${pending.request_id}/advance`, { headers: PAGE });
      await page.waitForTimeout(200);
    }
    const [again] = await machineDatasets(machineLab.address);
    await deleteOnMachine(machineLab.address, "dataset", again.id);
    const uploads = machineLab.exchanges().slice(before).filter(line => line.startsWith("PUT datasets/")).length;
    expect(uploads).toBe(1);

    // Back on the run's page, Continue: the machine says the data is gone, and the screen
    // asks again instead of sending private data on its own.
    await page.goto(`/runs/${local.run}`);
    await press(page, "Continue");
    await atBothWidths(page, async () => {
      await expect(page.locator("main")).toContainText("Real machine lab no longer holds the private data it was sent. Nothing was sent again: this lab sends private data only when you confirm it.", { timeout: 30_000 });
    });
    await page.waitForTimeout(2_500);
    expect(machineLab.exchanges().slice(before).filter(line => line.startsWith("PUT datasets/"))).toHaveLength(uploads);
    expect(machineLab.exchanges().slice(before).filter(line => line === "POST datasets")).toHaveLength(1);
    expect(await machineDatasets(machineLab.address)).toEqual([]);
    clean(seen);
  } finally {
    await machineLab.remove();
  }
});
