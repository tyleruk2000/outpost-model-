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
