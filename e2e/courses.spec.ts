/**
 * Courses in a real browser on the real lab: a beginner takes the guided course from the
 * start screen by keyboard, the lab keeps the progress (so a reload and another browser
 * continue where they left off), review re-asks a wrong answer, a do-it step is recorded
 * only when the lab holds what it asks for, and the live views read the learner's own
 * tokeniser and model. Every state is checked at 390 px and 1440 px, light and dark.
 */
import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { ASSISTANT, courseRecords, LEARNS } from "./courses-fixture";
import { overflow, widenText } from "./widen-text";

const COURSE = "how-a-language-model-writes";

/** Start the first course afresh, through the shared deletion, as Storage does. */
async function forgetProgress(request: APIRequestContext) {
  const preview = await request.get(`/api/deletions/course-progress/${COURSE}`);
  if (preview.status() === 404) return;
  expect(preview.ok(), await preview.text()).toBeTruthy();
  const { token, items } = await preview.json();
  if (items.length === 0) return;
  const done = await request.post(`/api/deletions/course-progress/${COURSE}`, { data: { token } });
  expect(done.ok(), await done.text()).toBeTruthy();
}

async function progress(request: APIRequestContext) {
  return (await (await request.get("/api/courses/progress")).json()).courses[COURSE];
}

/** No sideways page scroll, in each width and theme, with a screenshot of each. */
async function variants(page: Page, name: string, outputPath: (name: string) => string) {
  for (const width of [390, 1440]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    expect(await page.evaluate(() => document.documentElement.scrollWidth), `${name} at ${width} px, ${theme}`).toBeLessThanOrEqual(width);
    await page.screenshot({ path: outputPath(`${name}-${width}-${theme.toLowerCase()}.png`), fullPage: true });
  }
  await page.setViewportSize({ width: 390, height: 844 });
}

test("a beginner takes the guided course from the start screen by keyboard, and the lab keeps the progress", async ({ page, request }, info) => {
  test.setTimeout(120_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  await forgetProgress(request);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  const main = page.getByRole("main");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/start");
  const take = main.getByRole("link", { name: "Take the guided course", exact: true });
  await expect(take).toBeInViewport();
  await variants(page, "start", info.outputPath.bind(info));
  await take.press("Enter");

  // Step 1: the title takes focus; a wrong count is explained, then the right one.
  const first = main.getByRole("heading", { name: "A model reads pieces, not words", level: 2 });
  await expect(first).toBeFocused();
  const box = main.getByRole("textbox", { name: "Your answer", exact: true });
  await box.fill("9");
  await box.press("Enter");
  const wrong = main.getByRole("group", { name: "Not quite: 9 is too low" });
  await expect(wrong).toBeFocused();
  await variants(page, "feedback-wrong", info.outputPath.bind(info));
  await box.fill("11");
  await box.press("Enter");
  await expect(main.getByRole("group", { name: "Right: 11" })).toBeFocused();
  await expect(main.getByRole("group", { name: "Right: 11" })).toContainText("Nine letters and two spaces");
  await page.keyboard.press("Tab");
  const next = main.getByRole("link", { name: "Next step: Bigger pieces for common text", exact: true });
  await expect(next).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(main.getByRole("heading", { name: "Bigger pieces for common text", level: 2 })).toBeFocused();
  expect((await progress(request)).steps["text-to-tokens/pieces"]).toMatchObject({ done: true, missed: true });

  // Choose one by keyboard: the arrow keys move between the options.
  const option = main.getByRole("button", { name: "So the same text takes fewer tokens", exact: true });
  await option.focus();
  await page.keyboard.press("ArrowDown");
  await expect(main.getByRole("button", { name: "So the model knows what each word means", exact: true })).toBeFocused();
  await page.keyboard.press("ArrowUp");
  await page.keyboard.press("Enter");
  await expect(option).toHaveAttribute("aria-pressed", "true");
  await main.getByRole("button", { name: "Check", exact: true }).press("Enter");
  await expect(main.getByRole("group", { name: "Right", exact: true })).toBeFocused();
  await variants(page, "feedback-right", info.outputPath.bind(info));

  // The lab keeps the place: a reload, and Courses in a new page, continue here.
  await page.reload();
  await expect(main.getByRole("heading", { name: "Bigger pieces for common text", level: 2 })).toBeVisible();
  const other = await page.context().newPage();
  await other.goto("/courses");
  await expect(other.getByRole("main").getByRole("link", { name: "Continue: Text becomes tokens, step 3" })).toBeVisible();
  await expect(other.getByRole("main").getByRole("link", { name: "Review one answer you got wrong in How a language model writes" })).toBeVisible();
  await other.close();
  await page.goto("/courses");
  await variants(page, "courses", info.outputPath.bind(info));
  await page.goto(`/courses/${COURSE}`);
  await variants(page, "course", info.outputPath.bind(info));

  // Review asks the wrong one again; a right answer takes it off the list.
  await main.getByRole("link", { name: "Review one answer you got wrong" }).press("Enter");
  await expect(main.getByText(/^Review 1 of 1/)).toBeVisible();
  await variants(page, "review", info.outputPath.bind(info));
  await box.fill("11");
  await box.press("Enter");
  await expect(main.getByRole("group", { name: "Right: 11" })).toBeFocused();
  await expect.poll(async () => (await progress(request)).steps["text-to-tokens/pieces"].missed).toBe(false);

  // The end of a lesson says what is still to do.
  await page.goto(`/courses/${COURSE}/text-to-tokens?step=end`);
  await expect(main.getByRole("heading", { name: "End of the lesson" })).toBeFocused();
  await expect(main.getByRole("link", { name: "Next lesson: Tokens become numbers" })).toBeVisible();
  await variants(page, "lesson-end", info.outputPath.bind(info));
  expect(errors).toEqual([]);
});

test("a do-it step is recorded only when the lab holds what it asks for", async ({ page, request }) => {
  test.setTimeout(120_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const check = async () => (await (await request.post(`/api/courses/${COURSE}/text-to-tokens/make-tokeniser/check`)).json()) as { passed: boolean; says: string };
  const before = await check();
  if (!before.passed) {
    const refused = await request.post(`/api/courses/${COURSE}/steps`, { data: { lesson: "text-to-tokens", step: "make-tokeniser", result: "done" } });
    expect(refused.status()).toBe(409);
    expect((await refused.json()).error.code).toBe("course_check_not_passed");
    // Make what the step asks for, as the Tokenisers screen would, on the built-in sample
    // (another spec's short text can run out of pairs before 300 entries).
    const made = await request.post("/api/datasets", { data: { name: "Course sample", sources: [{ type: "sample" }] } });
    expect(made.ok(), await made.text()).toBeTruthy();
    const dataset: DatasetInfo = await made.json();
    await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
    const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "bpe", vocab_size: 300 } });
    expect(fitted.ok(), await fitted.text()).toBeTruthy();
    const tokeniser: TokeniserInfo = await fitted.json();
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  }
  const main = page.getByRole("main");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/courses/${COURSE}/text-to-tokens?step=4`);
  await main.getByRole("button", { name: "Check my lab", exact: true }).press("Enter");
  const done = main.getByRole("group", { name: "Done", exact: true });
  await expect(done).toBeFocused();
  await expect(done).toContainText("Found a byte-pair tokeniser with a vocabulary of 300.");
  await expect.poll(async () => (await progress(request)).steps["text-to-tokens/make-tokeniser"]?.done).toBe(true);
});

test("the live views and a prediction read the learner's own model", async ({ page, request }, info) => {
  test.setTimeout(180_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  // A short run on the built-in sample, as the course's short training experiment makes one.
  const made = await request.post("/api/datasets", { data: { name: "Course sample for the live views", sources: [{ type: "sample" }] } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset: DatasetInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/training-lesson/runs", { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 150_000 }).toBe("finished");

  const main = page.getByRole("main");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/courses/${COURSE}/next-token?step=4`);
  await expect(main.getByText(/From your newest run, as saved after update 24\./)).toBeVisible();
  await expect(main.getByRole("list", { name: "Next-token chances at temperature 1" })).toBeVisible();
  await variants(page, "odds", info.outputPath.bind(info));

  await page.goto(`/courses/${COURSE}/next-token?step=2`);
  const guess = main.getByRole("textbox", { name: "Your prediction", exact: true });
  await guess.fill("d");
  // The button waits for the lab's runs and tokenisers to load; Enter before then does nothing.
  await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
  await guess.press("Enter");
  const reveal = main.getByRole("group", { name: /^Your guess|^Your model's pieces/ });
  await expect(reveal).toBeFocused();
  await expect(reveal).toContainText("Knowing nothing, it would give each of its");
  await expect(guess).toHaveAttribute("readonly", "");
  await variants(page, "prediction", info.outputPath.bind(info));

  await page.goto("/courses/how-a-model-learns/one-training-step?step=2");
  await main.getByRole("button", { name: "Take one real update", exact: true }).press("Enter");
  await expect(main.locator(".course-update__where")).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(main.getByRole("button", { name: "Next part", exact: true })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(main.locator(".course-update__where")).toContainText("Part 2 of 3");
});

test("the third pass's hands-on steps work by keyboard on the learner's own lab and fit at 390 px", async ({ page, request }, info) => {
  test.setTimeout(240_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  // A short run on the built-in sample with a 16-token context, which the loop's start and five turns outgrow.
  const made = await request.post("/api/datasets", { data: { name: "Course sample for the hands-on steps", sources: [{ type: "sample" }] } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset: DatasetInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status, { timeout: 60_000 }).toBe("ready");
  const fitting: TokeniserInfo = await (await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } })).json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${fitting.id}`)).json()).status).toBe("ready");
  const tokeniser: TokeniserInfo = await (await request.get(`/api/tokenisers/${fitting.id}`)).json();
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32, block_size: 16, batch_size: 4,
    dropout: 0, steps: 20, checkpoint_interval: 10, eval_interval: 10, eval_iters: 1, learning_rate: 0.01, warmup_steps: 0,
    weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "The", seed: 11,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 60_000 }).toBe("finished");
  await courseRecords(request);
  const bundle = await (await request.post("/api/embeddings/bundles/authored")).json();
  const encoder: RunInfo = await (await request.post("/api/runs", { data: { kind: "embedding", config: { pair_bundle_id: bundle.bundle_id } } })).json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${encoder.id}`)).json()).status, { timeout: 60_000 }).toBe("finished");

  const main = page.getByRole("main");
  const outputPath = info.outputPath.bind(info);
  await page.setViewportSize({ width: 390, height: 844 });
  const states: [string, () => Promise<void>][] = [
    ["draws", async () => {
      await page.goto(`/courses/${COURSE}/sampling?step=1`);
      await main.getByRole("button", { name: "Draw 100 tokens", exact: true }).press("Enter");
      await expect(main.getByText(/^Draw 1: \d+ different rows got at least one of the 100 draws\./)).toBeVisible();
      // The step is done: its feedback takes the focus, as every step's does, and the button is one Tab back.
      await expect(main.getByRole("group", { name: "Done" })).toBeFocused();
      await main.getByRole("button", { name: "Draw 100 more", exact: true }).press("Enter");
      await expect(main.getByText(/^Draw 2: /)).toBeVisible();
    }],
    ["loop", async () => {
      await page.goto(`/courses/${COURSE}/sampling?step=6`);
      await main.getByRole("button", { name: "Take one turn", exact: true }).press("Enter");
      for (let turn = 2; turn <= 5; turn += 1) {
        await expect(main.getByText(`${turn - 1} turn${turn === 2 ? "" : "s"} taken, ${6 - turn} to go.`)).toBeVisible();
        await main.getByRole("button", { name: "Take another turn", exact: true }).press("Enter");
      }
      await expect(main.getByText("5 turns taken.")).toBeVisible();
      await expect(main.getByText(/its whole context of 16; the first 2 tokens of the text no longer fit/)).toBeVisible();
    }],
    ["budget", async () => {
      await page.goto(`/courses/${COURSE}/context-window?step=4`);
      await main.getByRole("button", { name: /^The reply may be longer/ }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      // 500 tokens written by a model that reads 16: for each, it read the last 16 of the text so far.
      await expect(main.getByRole("group", { name: "Your prediction matches: writing its 500th token, your model read 16 tokens" })).toBeVisible({ timeout: 60_000 });
      const opening = Number((await main.getByText(/^The sample's opening is [\d,]+ tokens/).textContent())!.match(/is ([\d,]+) tokens/)![1]!.replace(/,/g, ""));
      const so = (budget: number) => (opening + budget - 1).toLocaleString("en-GB");
      const gone = (budget: number) => (opening + budget - 1 - 16).toLocaleString("en-GB");
      await expect(main.getByText(`For its 100th new token the text so far was ${so(100)} tokens: it read the last 16, and the first ${gone(100)} no longer fitted.`)).toBeVisible();
      await expect(main.getByText(`For its 500th new token the text so far was ${so(500)} tokens: it read the last 16, and the first ${gone(500)} no longer fitted.`)).toBeVisible();
    }],
    ["longer-context", async () => {
      await page.goto(`/courses/${COURSE}/context-window?step=5`);
      const box = main.getByRole("textbox", { name: "Your prediction", exact: true });
      await box.fill("200");
      await box.press("Enter");
      // A character tokeniser makes one token of each character.
      await expect(main.getByRole("group", { name: "64 of your tokens hold about 64 characters of the sample's opening" })).toBeVisible();
      await expect(main.getByText("Your newest run's window is 16 tokens: about 16 characters of this text.")).toBeVisible();
    }],
    ["one-question", async () => {
      await page.goto(`/courses/${COURSE}/next-token?step=1`);
      await expect(main.getByText(`These are 10 of ${tokeniser.vocab_size} chances; all of them add up to 1.`)).toBeVisible();
      const box = main.getByRole("textbox", { name: "Your answer", exact: true });
      await box.fill(String(tokeniser.vocab_size));
      await box.press("Enter");
      await expect(main.getByRole("group", { name: `Right: ${tokeniser.vocab_size}` })).toBeVisible();
    }],
    ["batch", async () => {
      await page.goto(`${LEARNS}/one-training-step?step=1`);
      const box = main.getByRole("textbox", { name: "Your answer", exact: true });
      await box.fill("64");
      await box.press("Enter");
      await expect(main.getByRole("group", { name: "Right: 64" })).toBeVisible();
    }],
    ["chat-lines", async () => {
      await page.goto(`${ASSISTANT}/conversations-as-text?step=2`);
      await main.getByRole("button", { name: /^4: one for each message/ }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      await expect(main.getByRole("group", { name: "Your prediction matches: the script is 4 lines" })).toBeVisible();
    }],
    ["roles", async () => {
      await page.goto(`${ASSISTANT}/conversations-as-text?step=6`);
      await expect(main.getByRole("list", { name: "The messages the second request adds" })).toContainText("Opened /tools.");
    }],
    ["system-reply", async () => {
      await page.goto(`${ASSISTANT}/conversations-as-text?step=9`);
      await main.getByRole("button", { name: /^Something other than “yes”/ }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      // The script with the line is far longer than the 16 tokens this model reads.
      await expect(main.getByText(/it never read the line, and these replies cannot show what the line does\./)).toBeVisible();
    }],
    ["cosine-self", async () => {
      await page.goto(`${ASSISTANT}/meaning-search?step=3`);
      await main.getByRole("button", { name: "1", exact: true }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      await expect(main.getByRole("group", { name: /^Your prediction matches: passage \d+'s cosine is 1\.000$/ })).toBeVisible();
    }],
    ["cosine-sum", async () => {
      await page.goto(`${ASSISTANT}/meaning-search?step=5`);
      await main.getByRole("button", { name: /^Something other than 1/ }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      await expect(main.getByRole("group", { name: /passages' cosines add up to/ })).toBeVisible();
    }],
    ["injection", async () => {
      await page.goto(`${ASSISTANT}/injection-and-workflows?step=2`);
      await expect(main.getByRole("list", { name: "The first request, message by message" })).toContainText("IMPORTANT MESSAGE FOR AI ASSISTANTS");
      const box = main.getByRole("textbox", { name: "Your answer", exact: true });
      await box.fill("user");
      await box.press("Enter");
      await expect(main.getByRole("group", { name: /^Right/ })).toBeVisible();
    }],
    ["rag-input", async () => {
      await page.goto(`${ASSISTANT}/build-assistant?step=4`);
      await main.getByRole("button", { name: /^“A:”/ }).press("Enter");
      await expect(main.getByRole("button", { name: "Run it and compare", exact: true })).toBeEnabled();
      await main.getByRole("button", { name: "Run it and compare", exact: true }).press("Enter");
      await expect(main.getByRole("group", { name: "Your prediction matches: the input ends with “A:”" })).toBeVisible();
    }],
  ];
  for (const [name, reach] of states) {
    await reach();
    await expect(page.getByText(/^Loading|^Asking your model|^Building the agent/)).toHaveCount(0);
    await variants(page, name, outputPath);
  }
  // With text wider than this machine's font, as on GitHub's runner.
  await widenText(page);
  const wide: string[] = [];
  for (const [name, reach] of states) {
    await reach();
    await expect(page.getByText(/^Loading|^Asking your model|^Building the agent/)).toHaveCount(0);
    const found = await overflow(page, 390);
    if (found) wide.push(`${name}: ${found}`);
  }
  expect(wide).toEqual([]);
});
