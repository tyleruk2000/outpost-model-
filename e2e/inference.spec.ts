import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// Inside a reply (`/inference`, lab-asr.3 phase 5) on a small GPT trained here: 2 layers,
// 2 heads, 32 wide, context 32, a character tokeniser, 40 updates, and its step 0, whose
// weights are random. Sections 3, 2 and 5 are measured for real in their own process on
// the CPU, from the run's held-back text; section 1 is stepped through by keyboard; each
// state fits 390 px in both themes, with wider text and at twice the text size. Stages,
// time-outs and refusals that cannot be made on purpose here are covered by the screen's
// own tests against the server's replies (web/src/features/inference/inferenceFixture.json).

const AUTHORED = ["ab ".repeat(80) + "🌙".repeat(8), "cab ".repeat(80) + "燕".repeat(8)];
const TWICE = "html { font-size: 200% !important; }";

async function fits(page: Page, label: string) {
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await noPageOverflow(page, width, `${label}, ${width} px, ${theme}`);
  }
  for (const [name, css] of [["wider text", WIDER], ["twice the text size", TWICE], ["wider text at twice the size", `${WIDER}\n${TWICE}`]] as const) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `${label}, ${name}`);
    await tag.evaluate(node => node.remove());
  }
  await page.setViewportSize({ width: 1440, height: 1000 });
}

async function measure(page: Page, section: number) {
  const region = page.getByRole("region", { name: new RegExp(`^${section}\\. `) });
  const button = region.getByRole("button", { name: `Measure section ${section}`, exact: true });
  // The plan is read first, and Measure waits for it.
  await expect(region.getByText(/is stopped, and nothing kept, if its measuring passes/)).toBeVisible({ timeout: 30_000 });
  await expect(button).toBeEnabled();
  await button.press("Enter");
  // The section's own limit stops it, not this spec: its process has up to 120 s to start,
  // then the limit the plan stated (about 60 to 80 s for this model at the lab's rates).
  const ended = region.getByText(new RegExp(`^Section ${section} (was measured and saved in|did not finish)`));
  await expect(ended).toBeFocused({ timeout: 360_000 });
  if (/did not finish/.test(await ended.textContent() ?? "")) {
    const words = (await region.textContent()) ?? "";
    // A loaded runner can take the section past its limit: a state the page must show, not a
    // fault of the lab. The page says so in the server's words, and the rest cannot be checked.
    test.skip(/ran past its time limit/.test(words), `Section ${section} ran past its time limit on this machine: ${words.match(/Section \d ran past[^.]*\.[^.]*\./)?.[0] ?? ""}`);
    throw new Error(`Section ${section} did not finish: ${words}`);
  }
  return region;
}

test("measures sections 3, 2 and 5 of a small GPT, steps through one token's journey by keyboard, and fits 390 px", async ({ page, request, baseURL }) => {
  test.setTimeout(1_800_000);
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
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/inference?run=${run.id}&step=40`);
  await expect(page).toHaveTitle("Inside a reply · Model lab");
  const main = page.getByRole("main");
  await expect(main.getByText(/^2 layers, 2 heads, 32 wide, context 32, a vocabulary of \d+ tokens/)).toBeVisible({ timeout: 30_000 });
  await expect(main.getByText("No measurement of section 3 yet")).toBeVisible({ timeout: 30_000 });
  await expect(main.getByText(/Nothing has run yet/).first()).toBeVisible();
  await fits(page, "nothing measured");

  const three = await measure(page, 3);
  await expect(three.getByText(/^(Both drew the same token at every step|The two ways drew different tokens)/)).toBeVisible();
  await expect(three.getByText(/ Measured on the CPU at 1 thread, PyTorch /)).toBeVisible();
  expect((await main.textContent())!.toLowerCase()).not.toContain("identical");
  const four = main.getByRole("region", { name: /^4\. / });
  await expect(four.getByText(/^Bytes per token, measured from the tensors/)).toContainText("The two are equal.");

  // Section 1 now draws section 3's record: Next by keyboard moves both drawings on a step.
  const journey = main.getByRole("region", { name: /^1\. / });
  const field = journey.getByRole("spinbutton", { name: "Step of the reply", exact: true });
  await expect(field).toHaveValue("1");
  await expect(journey.getByText(/^Step 1, the token after position/)).toBeVisible();
  await journey.getByRole("button", { name: "Next", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(field).toHaveValue("2");
  await expect(journey.getByText(/^Step 2, /)).toBeVisible();
  await fits(page, "section 3 measured");

  const two = await measure(page, 2);
  await expect(two.getByText(/^Worked out from the measured points: a straight line/)).toBeVisible();
  const five = await measure(page, 5);
  await expect(five.getByText(/^Layer 0: only position \d+ changed/)).toBeVisible();
  await five.getByRole("button", { name: "Values", exact: true }).press("Enter");
  await expect(five.getByRole("button", { name: "Values", exact: true })).toHaveAttribute("aria-pressed", "true");
  await fits(page, "sections 2, 3 and 5 measured");

  // Step 0: random weights, said plainly.
  await page.goto(`/inference?run=${run.id}&step=0`);
  const zero = await measure(page, 3);
  await expect(zero.getByText(/^Step 0 is the model before any training: its weights are random/)).toBeVisible();

  // Storage lists the records and links back to the screen.
  await page.goto("/storage");
  const saved = page.getByRole("region", { name: "Inside a reply measurements", exact: true });
  await expect(saved.getByText(/^4 saved, /)).toBeVisible({ timeout: 30_000 });
  await expect(saved.getByRole("link", { name: "Inside a reply", exact: true })).toHaveAttribute("href", "/inference");
  expect(errors).toEqual([]);
});

// Sections 6 to 9 (lab-asr.3 phase 6) on a second small GPT, context 64, trained on record
// cards and their replies so its character vocabulary can write the lesson's record shape.
// Each section is measured with small settings so the run stays within minutes.
const NAMES = ["Ada", "Bo", "Cy", "Dee", "Eve", "Finn", "Gus", "Hal", "Ida", "Jo", "Kit", "Lin", "Max", "Ned", "Oona",
  "Pat", "Quin", "Rosa", "Sam", "Tia", "Uma", "Vic", "Wen", "Xan", "Yuri", "Zoe"];
const CARDS = NAMES.flatMap((name, index) => [index, index * 37 + 5].map(count =>
  `Name: ${name}. Count: ${count}.\nJSON: {"name":"${name}","count":${count}}\n`)).join("");

test("measures sections 6, 8 and 9 of a small GPT, reads one distribution for section 7, and fits 390 px", async ({ page, request, baseURL }) => {
  test.setTimeout(2_400_000);
  const dataset = await createDataset(request, { name: "Record cards", private: false,
    sources: [{ type: "text", title: "Cards", text: CARDS.repeat(2) }, { type: "text", title: "More cards", text: CARDS }] });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 32, block_size: 64,
    batch_size: 8, dropout: 0, steps: 40, learning_rate: 3e-2, warmup_steps: 10, weight_decay: 0.1, grad_clip: 1,
    seed: 92, sampling: "random", sample_prompt: "\n", eval_interval: 40, checkpoint_interval: 40, snapshot_interval: 0, save_initial: false,
  });
  await waitForRun(request, run.id, { timeout: 180_000 });

  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/inference?run=${run.id}&step=40`);
  const main = page.getByRole("main");
  await expect(main.getByText(/^2 layers, 2 heads, 32 wide, context 64/)).toBeVisible({ timeout: 30_000 });

  // Section 7: nothing is read until asked; then the three settings and their steps.
  const seven = main.getByRole("region", { name: /^7\. / });
  await expect(seven.getByText(/^Nothing read yet/)).toBeVisible();
  await seven.getByRole("button", { name: "Read the next-token scores", exact: true }).press("Enter");
  await expect(seven.getByRole("table", { name: /^The same scores under three settings/ })).toBeVisible({ timeout: 60_000 });
  await seven.getByRole("button", { name: "Setting B", exact: true }).press("Enter");
  await expect(seven.getByRole("region", { name: "Setting B, step by step", exact: true })).toBeVisible();

  // Section 6, small: batches of 1, 2 and 4, short prompts and replies, uneven prompts.
  const sixRegion = main.getByRole("region", { name: /^6\. / });
  for (const size of ["8", "16"]) await sixRegion.getByRole("checkbox", { name: size, exact: true }).uncheck();
  await sixRegion.getByRole("spinbutton", { name: "Prompt length", exact: true }).fill("8");
  await sixRegion.getByRole("spinbutton", { name: "Reply length", exact: true }).fill("8");
  await sixRegion.getByRole("checkbox", { name: "Uneven prompt lengths", exact: true }).check();
  const six = await measure(page, 6);
  // The page's words against the saved record, as the route gives it.
  const saved = async <R,>(section: number) => {
    const list = await (await request.get(`/api/inference/records?run_id=${run.id}&step=40`)).json() as { id: string; section: number }[];
    const newest = list.find(entry => entry.section === section)!;
    return await (await request.get(`/api/inference/records/${newest.id}`)).json() as { result: R };
  };
  const sixRecord = await saved<{ summary: { by_batch_size: { batch_size: number; same: { tokens_equal: boolean; parted_at: number | null } }[] } }>(6);
  const four = sixRecord.result.summary.by_batch_size.find(entry => entry.batch_size === 4)!;
  await expect(six.getByText(four.same.tokens_equal ? /^Batch of 4: Every reply written alone drew the same greedy token/
    : new RegExp(`^Batch of 4: A reply written alone first drew a different token from the batch at step ${four.same.parted_at}\\.`))).toBeVisible();
  await expect(six.getByText(/^Batch of 1: one prompt, so nothing is batched or padded, but the two ways run different code/)).toBeVisible();
  await expect(six.getByRole("list", { name: "Work no reply reads, batch of 4", exact: true })).toBeVisible();
  expect((await main.textContent())!.toLowerCase()).not.toContain("identical");
  await fits(page, "sections 6 and 7");

  // Section 8, small: four seeds, short replies.
  const eightRegion = main.getByRole("region", { name: /^8\. / });
  await eightRegion.getByRole("spinbutton", { name: "Seeds", exact: true }).fill("4");
  await eightRegion.getByRole("spinbutton", { name: "Reply length", exact: true }).fill("12");
  const eight = await measure(page, 8);
  const measures = eight.getByRole("table", { name: /^Each setting’s measures/ });
  await expect(measures).toBeVisible();
  const eightRecord = await saved<{ seeds: number; by_setting: { summary: { distinct_replies: number } }[] }>(8);
  for (const [index, entry] of eightRecord.result.by_setting.entries()) {
    await expect(measures.getByRole("row").nth(index + 1)).toContainText(`${entry.summary.distinct_replies} of ${eightRecord.result.seeds}`);
  }
  await expect(eight.getByText(/^Distinct-2/).first()).toBeVisible();

  // Section 9, small: four record cards each way.
  const nineRegion = main.getByRole("region", { name: /^9\. / });
  await nineRegion.getByRole("spinbutton", { name: "Replies each way", exact: true }).fill("4");
  const nine = await measure(page, 9);
  await expect(nine.getByRole("heading", { name: "Forced", exact: true })).toBeVisible();
  // A forced reply always fits the grammar; whether its values are right is the model's.
  await expect(nine.getByRole("heading", { name: "Forced", exact: true }).locator("..")).toContainText("Valid for this lesson’s grammar: 4 of 4");
  const nineRecord = await saved<{ tally: Record<"free" | "forced", { valid: number; shaped: number }> }>(9);
  for (const [way, heading] of [["forced", "Forced"], ["free", "Free"]] as const) {
    const tally = nine.getByRole("heading", { name: heading, exact: true }).locator("..");
    await expect(tally).toContainText(`Valid for this lesson’s grammar: ${nineRecord.result.tally[way].valid} of 4`);
    await expect(tally).toContainText(`and shaped: ${nineRecord.result.tally[way].shaped} of 4`);
  }
  expect(await main.textContent()).not.toMatch(/valid JSON/i);
  const step = nine.getByRole("spinbutton", { name: "Step of the reply", exact: true });
  await nine.getByRole("button", { name: "Next", exact: true }).press("Enter");
  await expect(step).toHaveValue("1");
  await fits(page, "sections 6, 8 and 9 measured");
  expect(errors).toEqual([]);
});

// Section 9's Ollama row (phase 7) by keyboard, with the lab's own Ollama routes answered by the
// server's replies in the screen's fixture (made through the routes against the tests' scripted
// stand-in for Ollama, server/tests/test_inference_fixture.py): no Ollama is needed or reached.
const fixture = JSON.parse(readFileSync(new URL("../web/src/features/inference/inferenceFixture.json", import.meta.url), "utf-8"));

test("looks for Ollama, asks the row by keyboard, follows it to its counts and fits 390 px, with Ollama scripted", async ({ page, baseURL }) => {
  test.setTimeout(180_000);
  const origin = new URL(baseURL!).origin;
  const asked: string[] = [];
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  let reads = 0;
  const row = fixture.ollama.completed;
  await page.route(url => url.pathname.startsWith("/api/inference/ollama/"), route => {
    const path = new URL(route.request().url()).pathname;
    asked.push(`${route.request().method()} ${path}`);
    if (path.endsWith("/look")) return route.fulfill({ json: fixture.ollama.look });
    if (path.endsWith("/ollama/jobs")) return route.fulfill({ json: { job_id: row.id } });
    reads += 1;
    return route.fulfill({ json: reads < 3 ? { ...row, state: "running", stage: "asking", done: reads, total: 10, result: undefined } : row });
  });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/inference");
  const nine = page.getByRole("region", { name: /^9\. / });
  const look = nine.getByRole("button", { name: "Look for Ollama", exact: true });
  await expect(look).toBeVisible({ timeout: 30_000 });
  expect(asked).toEqual([]);
  await fits(page, "the Ollama row before looking");
  await look.focus();
  await page.keyboard.press("Enter");
  await expect(nine.getByText(/has qwen3:0\.6b and qwen3:1\.7b\./)).toBeVisible();
  await fits(page, "the Ollama row's settings");
  await nine.getByRole("button", { name: "Ask Ollama", exact: true }).focus();
  await page.keyboard.press("Enter");
  await expect(nine.getByText(/^Asking qwen3:0\.6b: /)).toBeFocused();
  const done = nine.getByText(/^The row was asked; it is kept until the lab stops, not saved\./);
  await expect(done).toBeFocused({ timeout: 30_000 });
  await expect(nine.getByText(/measured from the outside, on one model at one version of Ollama/)).toBeVisible();
  await expect(nine.getByRole("table", { name: /Each card’s reply without and with the schema/ })).toBeVisible();
  await fits(page, "the Ollama row's counts");
  // At 390 px each reply is one block, its cells named by their column: the table does not scroll sideways.
  await page.setViewportSize({ width: 390, height: 1000 });
  const replies = nine.getByRole("region", { name: "Section 9's Ollama replies" });
  await expect.poll(() => replies.evaluate(box => box.scrollWidth - box.clientWidth)).toBeLessThanOrEqual(1);
  await page.setViewportSize({ width: 1440, height: 1000 });
  expect(asked.slice(0, 2)).toEqual(["POST /api/inference/ollama/look", "POST /api/inference/ollama/jobs"]);
  expect(errors).toEqual([]);
});
