import { expect, type Page, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// Swap one activation (`/intervene`, lab-asr.5 phase 3) on a small GPT trained here the way
// the server's tests train theirs (server/tests/conftest.py INTERVENTION_CONFIG on the
// authored text of test_model_targets.py): 2 layers, 2 heads, 32 wide, a character
// tokeniser, 40 updates. It tells "ab cab a" from "ab cab c" by a margin gap of about 19.
// The pair is checked, a pair of another length is refused in the server's words, the map
// is drawn, followed by keyboard and saved, and each state fits 390 px in both themes,
// with wider text and at twice the text size. A timed-out map is the server's own reply
// (web/src/features/interventions/interventionsFixture.json), since one cannot be made
// to time out on purpose here.

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/interventions/interventionsFixture.json", import.meta.url), "utf8"));
const AUTHORED = ["ab ".repeat(50) + "🌙".repeat(8), "cab ".repeat(50) + "燕".repeat(8)];
const TWICE = "html { font-size: 200% !important; }";

async function fits(page: Page, label: string, shots?: (name: string) => string) {
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await noPageOverflow(page, width, `${label}, ${width} px, ${theme}`);
    if (shots) await page.screenshot({ path: shots(`intervene-${label}-${width}-${theme}.png`), fullPage: true });
  }
  for (const [name, css] of [["wider text", WIDER], ["twice the text size", TWICE], ["wider text at twice the size", `${WIDER}\n${TWICE}`]] as const) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `${label}, ${name}`);
    if (shots && name === "twice the text size") await page.screenshot({ path: shots(`intervene-${label}-390-twice.png`), fullPage: true });
    await tag.evaluate(node => node.remove());
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
}

test("checks a pair, refuses one of another length, patches every place, follows a cell by keyboard and saves the map, within 390 px", async ({ page, request, baseURL }, info) => {
  test.setTimeout(420_000);
  const dataset = await createDataset(request, { name: "Authored stream", private: false,
    sources: AUTHORED.map((text, index) => ({ type: "text", title: `Field note ${index}`, text })) });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 32, block_size: 32,
    batch_size: 8, dropout: 0, steps: 40, learning_rate: 3e-2, warmup_steps: 10, weight_decay: 0.1, grad_clip: 1,
    seed: 91, sampling: "random", sample_prompt: "\n", eval_interval: 40, checkpoint_interval: 40, snapshot_interval: 0, save_initial: true,
  });
  await waitForRun(request, run.id, { timeout: 180_000 });

  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  const sent: string[] = [];
  page.on("request", call => sent.push(`${call.method()} ${new URL(call.url()).pathname}`));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  const shots = info.outputPath.bind(info);

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/intervene?run=${run.id}&step=40`);
  await expect(page).toHaveTitle("Swap one activation · Model lab");
  const main = page.getByRole("main");
  await expect(main.getByText(/^Step 40, revision [0-9a-f]{12}: 2 layers, 2 heads, 32 wide/)).toBeVisible({ timeout: 30_000 });
  await expect(main.getByText("No saved map yet")).toBeVisible();
  await expect(main.getByRole("button", { name: "Patch every place", exact: true })).toBeDisabled();
  await fits(page, "empty", shots);
  // Opening reads the step's identity and nothing else: no check, map or save until a button is pressed.
  expect(sent.filter(call => call.startsWith("POST /api/interventions"))).toEqual([]);

  // A pair of another length is refused, in the server's words; Patch stays disabled.
  await main.getByRole("textbox", { name: "Clean", exact: true }).fill("ab cab a");
  await main.getByRole("textbox", { name: "Corrupted", exact: true }).fill("ab cab ab");
  await main.getByRole("button", { name: "Check the pair", exact: true }).press("Enter");
  await expect(main.getByText(/^The clean prompt is 8 tokens and the corrupted one 9\./)).toBeVisible({ timeout: 30_000 });
  await expect(main.getByRole("alert").filter({ hasText: "This check failed: Same length." })).toBeVisible();
  await expect(main.getByRole("button", { name: "Patch every place", exact: true })).toBeDisabled();
  await fits(page, "refused", shots);

  // The usable pair: every check passes, and the three runs are drawn from the plan.
  await main.getByRole("textbox", { name: "Corrupted", exact: true }).fill("ab cab c");
  await main.getByRole("button", { name: "Check the pair", exact: true }).press("Enter");
  await expect(main.getByText("The pair is usable: every check passed.")).toBeVisible({ timeout: 30_000 });
  await expect(main.getByText(/^Clean run: margin \+\d+\.\d{3}, top token “b”\. Corrupted run: margin −\d+\.\d{3}/)).toBeVisible();

  // Patch every place; once it finishes the hold before Save is said in words.
  await main.getByRole("button", { name: "Patch every place", exact: true }).press("Enter");
  await expect(main.getByText(/^This map is not saved\. The lab holds it in memory for 2 minutes from when it finished/)).toBeVisible({ timeout: 120_000 });
  await expect(main.getByRole("heading", { name: "Residual stream" })).toBeVisible();
  await fits(page, "ready", shots);

  // A cell of the heads map chosen by keyboard: the three runs follow it.
  const heads = main.getByRole("group", { name: /^Heads: the share of the clean answer restored/ });
  await heads.focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(main.getByRole("combobox", { name: "Map", exact: true })).toHaveValue("heads");
  await expect(main.locator(".intervene-summary")).toContainText("Patched at head 0 of block 1, at every position:");

  await main.getByRole("button", { name: "Save this map", exact: true }).press("Enter");
  await expect(main.getByText(/^Saved: 8 positions, /)).toBeVisible({ timeout: 30_000 });
  await expect(main.getByRole("combobox", { name: "Saved map", exact: true })).toBeVisible();
  await fits(page, "saved", shots);

  // The saved map is listed on Storage, with its link back to this page.
  await page.goto("/storage");
  await expect(page.getByRole("heading", { name: "Saved patching maps" })).toBeVisible({ timeout: 30_000 });

  // A map that passed its time limit, in the server's own words (the fixture's reply).
  await page.route("**/api/interventions/status", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(fixture.job_timed_out) }));
  await page.goto(`/intervene?run=${run.id}&step=40`);
  await expect(main.getByText(/^Step 40, revision [0-9a-f]{12}:/)).toBeVisible({ timeout: 30_000 });
  await main.getByRole("textbox", { name: "Clean", exact: true }).fill("ab cab a");
  await main.getByRole("textbox", { name: "Corrupted", exact: true }).fill("ab cab c");
  await main.getByRole("button", { name: "Check the pair", exact: true }).press("Enter");
  await expect(main.getByText("The pair is usable: every check passed.")).toBeVisible({ timeout: 30_000 });
  await main.getByRole("button", { name: "Patch every place", exact: true }).press("Enter");
  await expect(main.getByText(/^The map passed this lesson's time limit of 75 seconds/)).toBeVisible({ timeout: 30_000 });
  await fits(page, "timed-out", shots);

  expect(errors).toEqual([]);
});

// Section 8, the copying task (lab-asr.5 phase 4): the dataset is made by its button, Train
// opens with it filled in, and a run trained here for 20 updates (server/tests/conftest.py
// COPYING_CONFIG) has not learned to copy, so its average is refused for too few usable pairs
// while the probe is still drawn. The averages of a run that learned to copy are the server's
// own reply for a run trained through Train with the lesson's suggestion (copyingTrainedFixture.json),
// since that training takes minutes.
const trained = JSON.parse(readFileSync(new URL("../web/src/features/interventions/copyingTrainedFixture.json", import.meta.url), "utf8"));

test("makes the copying dataset, opens Train with it, writes a pair and averages over 50 pairs, within 390 px", async ({ page, request, baseURL }, info) => {
  test.setTimeout(480_000);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  const shots = info.outputPath.bind(info);
  const main = page.getByRole("main");

  // With no saved GPT, the dataset can still be made from section 8.
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/intervene");
  const copying = main.getByRole("region", { name: /8\. A task the lab writes: copying/ });
  await copying.getByRole("button", { name: "Make the copying dataset", exact: true }).press("Enter");
  const made = copying.getByText(/^Made the dataset “Copying task, fixed length, seed 0, 20,000 lines”, 360 kB, with a character tokeniser of 29 tokens/);
  await expect(made).toBeVisible({ timeout: 60_000 });
  await expect(copying.getByRole("status").filter({ hasText: /^Made the dataset/ })).toBeFocused();
  await fits(page, "copying-made", shots);
  const link = copying.getByRole("link", { name: "Train on it", exact: true });
  const address = new URL(await link.getAttribute("href") ?? "", baseURL);
  expect([address.pathname, address.searchParams.get("steps"), address.searchParams.get("seed")]).toEqual(["/train", "2000", "0"]);
  await link.press("Enter");
  await expect(page.getByLabel("Training steps", { exact: true })).toHaveValue("2000", { timeout: 30_000 });

  // A run on it trained here for 20 updates: the lab knows it by its record and writes a pair for it.
  const run = await startRun(request, "gpt", {
    dataset_id: address.searchParams.get("dataset_id"), tokeniser_id: address.searchParams.get("tokeniser_id"), device: "cpu",
    n_layer: 2, n_head: 2, n_embd: 32, block_size: 32, batch_size: 8, dropout: 0, steps: 20, learning_rate: 3e-2, warmup_steps: 2,
    weight_decay: 0.1, grad_clip: 1, seed: 0, sampling: "random", sample_prompt: "\n", eval_interval: 20, checkpoint_interval: 20,
    snapshot_interval: 0, save_initial: false,
  });
  await waitForRun(request, run.id, { timeout: 180_000 });
  await page.goto(`/intervene?run=${run.id}&step=20`);
  await expect(main.getByText(/^Step 20, revision [0-9a-f]{12}:/)).toBeVisible({ timeout: 30_000 });
  await expect(copying.getByText(/^This run was trained on the fixed form \(8 letters on every line\), seed 0, 20,000 lines/)).toBeVisible({ timeout: 30_000 });
  await copying.getByRole("button", { name: "Check a pair the lab writes", exact: true }).press("Enter");
  await expect(copying.getByText(/^Section 2 now holds/)).toBeFocused();
  await expect(main.getByRole("textbox", { name: "Clean", exact: true })).toHaveValue(/^\n[a-z]{8}\|[a-z]{3}$/);

  // The real average on this run: too few pairs pass for an average, and the probe is drawn.
  await copying.getByRole("button", { name: "Average over 50 pairs", exact: true }).press("Enter");
  await expect(copying.getByText(/written pairs passed every check\. The lesson draws averages only from 10 usable pairs upward/)).toBeVisible({ timeout: 240_000 });
  await expect(copying.getByRole("heading", { name: "How well a probe reads the changed letter" })).toBeVisible();
  await fits(page, "copying-refused", shots);

  // The averages of a run that learned to copy (the server's reply, its fixture).
  // Its source is set to this run, so the page shows it as this run's average.
  const reply = JSON.stringify({ ...trained.average_ready, result: { ...trained.average_ready.result, source: { ...trained.average_ready.result.source, run_id: run.id } } });
  await page.route("**/api/interventions/average", route => route.fulfill({ status: 202, contentType: "application/json", body: reply }));
  await page.route("**/api/interventions/status", route => route.fulfill({ status: 200, contentType: "application/json", body: reply }));
  await page.reload();
  await expect(main.getByText(/^Step 20, revision [0-9a-f]{12}:/)).toBeVisible({ timeout: 30_000 });
  await copying.getByRole("button", { name: "Average over 50 pairs", exact: true }).press("Enter");
  await expect(copying.getByText(/^On average over the \d+ usable pairs, copying the residual stream restores 0\.5 or more/)).toBeVisible({ timeout: 30_000 });
  await expect(copying.getByRole("heading", { name: "Residual stream, averaged" })).toBeVisible();
  await fits(page, "copying-averaged", shots);

  // A map of the written pair on that learnt run, with the probe beside it in section 6 (the
  // server's reply, the same fixture): three maps side by side at 1440 px, stacked at 390 px.
  const mapped = { ...trained.map_ready.result, source: { ...trained.map_ready.result.source, run_id: run.id, step: 20 } };
  await page.unroute("**/api/interventions/status");
  await page.route("**/api/interventions/check", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(mapped) }));
  await page.route("**/api/interventions/start", route => route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ ...trained.map_ready, result: mapped }) }));
  await page.route("**/api/interventions/status", route => route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ...trained.map_ready, result: mapped }) }));
  await copying.getByRole("button", { name: "Check a pair the lab writes", exact: true }).press("Enter");
  await main.getByRole("button", { name: "Check the pair", exact: true }).press("Enter");
  await expect(main.getByText("The pair is usable: every check passed.")).toBeVisible({ timeout: 30_000 });
  await expect(main.getByText(/a linear probe and its control are trained at every site for section 6/)).toBeVisible();
  await main.getByRole("button", { name: "Patch every place", exact: true }).press("Enter");
  const differs = main.getByRole("region", { name: /6\. It differs here, but does it matter here\?/ });
  await expect(differs.getByRole("heading", { name: "How well a probe reads the changed letter" })).toBeVisible({ timeout: 30_000 });
  await expect(differs.getByText(/Outlined on all three maps:/)).toBeVisible();
  await fits(page, "copying-probe-map", shots);

  expect(errors).toEqual([]);
});
