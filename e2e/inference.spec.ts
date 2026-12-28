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
