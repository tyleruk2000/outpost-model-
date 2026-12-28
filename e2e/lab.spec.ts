/**
 * The main journey through the lab, as a person would take it, in a real browser
 * with every request off this machine blocked.
 */

import { expect, type Locator, type Page, test as base } from "@playwright/test";
import { deleteThroughPreview } from "./shared-deletion";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";
import { createDataset, waitForRun } from "./helpers/records";

/** Explore shows one panel at a time: show another from its panel index, folded into a button on a phone. */
async function showExplorePanel(page: Page, name: string) {
  const index = page.getByRole("navigation", { name: "Panels on this page" });
  const toggle = index.getByRole("button", { expanded: false });
  if (await toggle.isVisible()) await toggle.press("Enter");
  await index.getByRole("link", { name, exact: true }).press("Enter");
}

/** Hosts the lab may talk to: this machine, and nothing else. */
const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost"]);

const test = base.extend<{ watch: void }>({
  // Every test: block and remember any request off this machine, remember every
  // console error and uncaught exception, and fail the test if there were any.
  watch: [
    async ({ context, page }, use) => {
      const outbound: string[] = [];
      const errors: string[] = [];
      await context.route("**/*", (route) => {
        const url = route.request().url();
        if (LOCAL_HOSTS.has(new URL(url).hostname)) return route.fallback();
        outbound.push(url);
        return route.abort("blockedbyclient");
      });
      // WebSockets do not pass through `route`; any to another host is closed unopened.
      await context.routeWebSocket(
        (url) => !LOCAL_HOSTS.has(url.hostname),
        (socket) => {
          outbound.push(socket.url());
          return socket.close();
        },
      );
      page.on("console", (message) => {
        if (message.type() === "error") errors.push(`console: ${message.text()}`);
      });
      page.on("pageerror", (error) => errors.push(`uncaught: ${error.message}`));
      await use();
      expect(outbound, "requests off this machine").toEqual([]);
      expect(errors, "console errors").toEqual([]);
    },
    { auto: true },
  ],
});

/** Chooses the option of `select` whose label starts with `start`. */
async function choose(select: Locator, start: string): Promise<void> {
  const value = await select.getByRole("option", { name: new RegExp(`^${start}`) }).getAttribute("value");
  await select.selectOption(value ?? "");
}

function nav(page: Page) {
  return page.getByRole("navigation", { name: "Main" });
}

function header(page: Page) {
  return page.getByRole("banner");
}

/** Makes a dataset from the built-in sample, and a tokeniser of `type` for it. */
async function makeDatasetAndTokeniser(page: Page, name: string, type: "Character" | "Byte-pair" = "Character"): Promise<void> {
  await page.goto("/datasets"); // "/" opens the start screen while the lab is empty
  await page.getByRole("button", { name: "New dataset" }).first().click();
  await page.getByLabel("Name", { exact: true }).fill(name);
  await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("sample");
  await page.getByRole("button", { name: "Add source", exact: true }).click();
  await page.getByRole("button", { name: "Make dataset", exact: true }).click();
  await expect(page.getByRole("table", { name: "Datasets" }).getByRole("link", { name, exact: true })).toBeVisible();

  await nav(page).getByRole("link", { name: "Tokenisers" }).click();
  await page.getByRole("button", { name: "New tokeniser" }).first().click();
  await choose(page.getByRole("combobox", { name: "Dataset" }), `${name} \\(`);
  await page.getByRole("radio", { name: new RegExp(`^${type}`) }).check();
  await page.getByRole("button", { name: "Make tokeniser", exact: true }).click();
  const row = page.getByRole("table", { name: "Tokenisers" }).getByRole("row").filter({ has: page.getByRole("link", { name: new RegExp(` · ${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`) }) });
  // A byte-pair tokeniser trains in the background first.
  await expect(row.getByRole("cell", { name: "Ready" })).toBeVisible({ timeout: 60_000 });
}

/** Fills in Train for `dataset` with the Tiny preset and `steps`, starts it, and returns the run's id. */
async function startTinyRun(page: Page, dataset: string, steps: number, tokeniser = "Character"): Promise<string> {
  await nav(page).getByRole("link", { name: "Train" }).click();
  // The menu opens Train on its short experiment; a run of your own is the next tab.
  await page.getByRole("navigation", { name: "Train", exact: true }).getByRole("link", { name: "A run of your own", exact: true }).click();
  await choose(page.getByRole("combobox", { name: "Dataset" }), `${dataset} \\(`);
  await expect(page.getByRole("combobox", { name: "Tokeniser" })).toContainText(tokeniser);
  await page.getByRole("button", { name: "Tiny" }).click();
  // Every setting past the dataset, tokeniser and preset is one action away (changed on purpose).
  await page.locator("summary", { hasText: "Every setting, one line each" }).click();
  await page.getByRole("textbox", { name: "Training steps" }).fill(String(steps));
  await page.getByRole("button", { name: "Start training", exact: true }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f]+$/);
  return new URL(page.url()).pathname.split("/").pop() as string;
}

/** The step the run page shows, from "step N of M". */
async function shownStep(page: Page): Promise<number> {
  const text = await page.getByRole("region", { name: "Run status" }).getByText(/^step [\d,]+ of/).textContent();
  return Number((text ?? "").match(/step ([\d,]+)/)?.[1]?.replace(/,/g, "") ?? Number.NaN);
}

test("a first model, from the sample text to a chat", async ({ page }, testInfo) => {
  let runId = "";

  await test.step("make a dataset from the built-in sample and a character tokeniser", async () => {
    await makeDatasetAndTokeniser(page, "Sample");
  });

  await test.step("train the Tiny preset for 40 steps", async () => {
    runId = await startTinyRun(page, "Sample", 40);
    // So short a run may be over before the header is read; the next test watches a long one.
    const running = header(page).getByRole("link", { name: new RegExp(`^Running Run ${runId.slice(0, 6)} step`) });
    const finished = page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true });
    // Both can show at once, as the run ends; either will do.
    await expect(running.or(finished).first()).toBeVisible();
  });

  await test.step("wait for it to finish", async () => {
    const status = page.getByRole("region", { name: "Run status" });
    await expect(status.getByText("Finished", { exact: true })).toBeVisible({ timeout: 45_000 });
    await expect(status.getByText("step 40 of 40")).toBeVisible();
    await expect(header(page).getByText("No run training")).toBeVisible();
  });

  await test.step("the loss chart has points and a sample is shown", async () => {
    await expectLossChartFromStep0To40(page);
    const samples = page.getByRole("region", { name: "Samples" });
    // Samples is one tile of the run page, closed until it is opened.
    await samples.getByRole("button", { name: /^Samples/ }).press("Enter");
    await expect(samples.getByText(/Step 40 · validation loss/)).toBeVisible();
    await expect(samples.getByRole("slider", { name: "Sample at evaluation" })).toBeVisible();
  });

  await test.step("after a reload the run still shows its loss chart, read from disk", async () => {
    await page.reload();
    await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
    await expectLossChartFromStep0To40(page);
  });

  await test.step("open it in Explore, run a prompt, and see a 2 by 2 grid of heads", async () => {
    await page.getByRole("link", { name: "Open step 40 in Explore" }).click();
    // Explore opens on a prompt of its own; wait for it, then write another.
    const promptTokens = page.getByRole("listbox", { name: "Tokens of the prompt" });
    await expect(promptTokens.getByRole("option").first()).toBeVisible();
    await page.getByRole("textbox", { name: "Prompt" }).fill("th");
    await page.getByRole("button", { name: "Run the prompt", exact: true }).click();
    await expect(promptTokens.getByRole("option")).toHaveCount(2);
    await expect(promptTokens.getByRole("option").first()).toHaveAccessibleName(/^t \d+$/);
    await expect(promptTokens.getByRole("option").last()).toHaveAccessibleName(/^h \d+$/);
    await showExplorePanel(page, "Attention");
    const attention = page.getByRole("region", { name: "Attention" });
    // Tiny has 2 layers of 2 heads: one cell of the grid for each.
    const heads = attention.getByRole("button", { name: /^Layer \d, head \d: looks most at/ });
    await expect(heads).toHaveCount(4);
    for (const name of ["Layer 0, head 0", "Layer 0, head 1", "Layer 1, head 0", "Layer 1, head 1"]) {
      await expect(attention.getByRole("button", { name: new RegExp(`^${name}:`) })).toBeVisible();
    }
    // Opened, the head's whole pattern: one row and column per token of "th".
    await attention.getByRole("button", { name: /^Layer 0, head 0:/ }).click();
    await expect(attention.getByRole("group", { name: /^Layer 0, head 0: every token's attention: 2 by 2;/ })).toBeVisible();
    // With the pointer resting on another head, the page stays put: the open pattern
    // stays open, and a button below can still be clicked (it would not be, were the
    // layout to keep shifting under the pointer).
    await attention.getByRole("button", { name: /^Layer 1, head 1:/ }).hover();
    await expect(attention.getByText("Hover over a token to see what it looks at in this head.")).toBeVisible();
    await attention.getByRole("button", { name: "Close" }).click({ timeout: 5_000 });
    await attention.getByRole("button", { name: /^Layer 0, head 0:/ }).click();
    await expect(attention.getByRole("group", { name: /^Layer 0, head 0: every token's attention: 2 by 2;/ })).toBeVisible();
  });

  await test.step("step through three tokens", async () => {
    await showExplorePanel(page, "Step through");
    const stepThrough = page.getByRole("region", { name: "Step through" });
    const text = stepThrough.getByRole("listbox", { name: "The text so far" });
    for (let made = 1; made <= 3; made++) {
      await stepThrough.getByRole("button", { name: "Next token", exact: true }).click();
      await expect(text.getByRole("option", { name: /\(generated\)$/ })).toHaveCount(made);
    }
    await expect(text.getByRole("option")).toHaveCount(2 + 3);
    await expect(stepThrough.getByText("3 tokens generated after the prompt's 2.", { exact: false })).toBeVisible();
  });

  await test.step('chat: send "hello" and a reply appears', async () => {
    const sent: string[] = [];
    page.on("request", request => {
      if (request.method() === "POST" && ["/api/chat", "/api/generate"].includes(new URL(request.url()).pathname)) sent.push(request.url());
    });
    await page.setViewportSize({ width: 1440, height: 1000 });
    await header(page).getByRole("button", { name: "Dark", exact: true }).click();
    await nav(page).getByRole("link", { name: "Chat" }).click();
    await expect(page.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
    await page.getByRole("combobox", { name: "Run", exact: true }).selectOption(runId);
    await page.getByText("Reply settings (optional)").press("Enter");
    await page.getByRole("checkbox", { name: "Measure native inference for new replies" }).check();
    await page.getByRole("textbox", { name: "Your message" }).fill("  hello  ");
    await page.getByRole("button", { name: "Send", exact: true }).click();
    const messages = page.getByRole("list", { name: "Messages" });
    await expect(messages.getByRole("listitem").filter({ hasText: "You" }).getByText("hello")).toBeVisible();
    await expect(page.getByRole("region", { name: "Conversation" }).getByRole("status")).toHaveText(/^Model: \S/);
    // The first reply to finish opens its first token's odds without a setting.
    await expect(page.getByRole("checkbox", { name: "Inspect reply tokens" })).toBeChecked();
    await expect(page.getByRole("complementary", { name: "Candidates" }).getByRole("heading", { name: /^Token 1 of reply 1/ })).toBeVisible();
    const reply = messages.getByRole("listbox", { name: "Reply 1, token by token" });
    await expect(reply.getByRole("option").first()).toBeVisible();
    await messages.getByText("Native inference measurements").press("Enter");
    const measurements = messages.getByRole("table", { name: "Native CPU reply" });
    await expect(measurements).toContainText("Highest sampled RSS");
    await messages.locator(".chat-measurements").screenshot({ path: testInfo.outputPath("chat-measurements-1440-dark.png") });
    await page.getByRole("button", { name: "Explain this reply" }).press("Enter");
    const path = page.getByRole("region", { name: "Inside this reply" });
    // Opening the explanation moves focus to its heading. Wait for that, as a keyboard
    // user would, before the next key press.
    await expect(path.getByRole("heading", { name: "Inside this reply" })).toBeFocused();
    await path.getByRole("button", { name: "Calculate this token’s path", exact: true }).press("Enter");
    await expect(path.getByText("Reconstructed from the saved weights", { exact: true })).toBeVisible();
    await path.getByText("Follow each calculation", { exact: true }).press("Enter");
    await expect(path.getByRole("combobox", { name: "Calculation", exact: true })).toBeVisible();
    await path.getByRole("button", { name: "Next calculation" }).press("Enter");
    await expect(path.getByRole("combobox", { name: "Calculation", exact: true })).toHaveValue("1");
    await path.getByRole("button", { name: "Open this token in Explore", exact: true }).press("Enter");
    await expect(page.getByLabel("Exact original message")).toHaveJSProperty("textContent", "  hello  ");
    await expect(page.getByLabel("Exact formatted prompt")).toContainText("hello");
    const originalReply = await page.getByLabel("Exact reply text").textContent();
    await page.getByRole("button", { name: "Calculate this token’s path", exact: true }).press("Enter");
    await expect(page.getByText("Reconstructed from the saved weights", { exact: true })).toBeVisible();
    const recorded = page.getByRole("region", { name: "Recorded reply", exact: true });
    await recorded.getByRole("heading", { name: "Recorded reply", exact: true }).focus();
    await recorded.screenshot({ path: testInfo.outputPath("chat-recorded-explore-1440-dark.png") });
    await header(page).getByRole("button", { name: "Light", exact: true }).click();
    await noPageOverflow(page, 1440);
    await recorded.screenshot({ path: testInfo.outputPath("chat-recorded-explore-1440-light.png") });
    expect(new URL(page.url()).searchParams.has("text")).toBe(false);
    expect(new URL(page.url()).searchParams.has("ids")).toBe(false);
    await page.goBack();
    await expect(page.getByRole("link", { name: "Open this token in Explore" })).toBeFocused();
    await page.getByText("Save reply as JSON", { exact: true }).press("Enter");
    await page.getByRole("checkbox", { name: "I understand this file contains the conversation" }).check();
    const downloading = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download reply JSON", exact: true }).press("Enter");
    const savedFile = await (await downloading).path();
    expect(savedFile).toBeTruthy();
    await page.reload();
    await expect(page.getByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
    await page.getByText("Open a saved reply file", { exact: true }).press("Enter");
    await page.getByLabel("Reply JSON file", { exact: true }).setInputFiles(savedFile!);
    await page.getByRole("checkbox", { name: "I have permission to open and read this file" }).check();
    await page.getByRole("button", { name: "Open reply JSON", exact: true }).press("Enter");
    await expect(page.getByRole("heading", { name: "Imported reply record" })).toBeVisible();
    await expect(page.getByLabel("Exact reply text")).toHaveJSProperty("textContent", originalReply);
    expect(sent).toHaveLength(1);
    await page.setViewportSize({ width: 390, height: 844 });
    await header(page).getByRole("button", { name: "Light", exact: true }).click();
    const imported = page.getByRole("region", { name: "Imported reply record" });
    await noPageOverflow(page, 390);
    await imported.screenshot({ path: testInfo.outputPath("chat-imported-390-light.png") });
    await header(page).getByRole("button", { name: "Dark", exact: true }).click();
    await noPageOverflow(page, 390);
    await imported.screenshot({ path: testInfo.outputPath("chat-imported-390-dark.png") });
  });
});

/** The loss chart reads, with the keyboard, from starting step 0 to step 40. */
async function expectLossChartFromStep0To40(page: Page): Promise<void> {
  const loss = page.getByRole("region", { name: "Loss" });
  const chart = loss.getByRole("group", { name: "Loss against step: use the arrow keys to read the values" });
  await expect(chart).toBeVisible();
  await expect(loss.getByRole("list", { name: "Latest values" })).toContainText("Validation loss");
  await chart.press("Home");
  await expect(loss.getByText("Step 0: Selected step. No measurement at this step.", { exact: true })).toBeVisible();
  await chart.press("ArrowRight");
  await expect(loss.getByText(/^Step 1: (?:Selected step\. )?Update batch loss \d/)).toBeVisible();
  await chart.press("End");
  await expect(loss.getByText(/^Step 40: (?:Selected step\. )?Update batch loss \d/)).toBeVisible();
}

test("a reload in the middle of a run carries on with the live view", async ({ page }) => {
  await makeDatasetAndTokeniser(page, "Reload sample");
  // Long enough to still be training after the reload; stopped at the end.
  await startTinyRun(page, "Reload sample", 5000);
  const status = page.getByRole("region", { name: "Run status" });
  await expect(status.getByText("Running", { exact: true })).toBeVisible();
  await expect.poll(() => shownStep(page)).toBeGreaterThan(0);
  // The loop's flow follows the run live (lab-e5i phase 7): the same box keeps focus while its count grows.
  const making = page.getByRole("group", { name: /^One training step, and what the loop did: one tab stop/ }).getByRole("button", { name: /Making predictions/ });
  await expect(making).toContainText("Running");
  await making.focus();
  const ran = async () => Number((await making.textContent())?.match(/Ran ([\d,]+) times/)?.[1]?.replaceAll(",", "") ?? 0);
  const before = await ran();
  await expect.poll(ran).toBeGreaterThan(before);
  await expect(making).toBeFocused();

  await page.reload();
  await expect(status.getByText("Running", { exact: true })).toBeVisible();
  const afterReload = await shownStep(page);
  // The step keeps moving without another reload: the live stream is back.
  await expect.poll(() => shownStep(page)).toBeGreaterThan(afterReload);
  await expect(header(page).getByRole("link", { name: /^Running Run/ })).toBeVisible();

  await status.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(status.getByText(/^Stopped at step/)).toBeVisible();
  await expect(header(page).getByText("No run training")).toBeVisible();
});

test("hovering the heads never moves the attention grid (byte-pair tokens, a narrow window)", async ({ page }) => {
  // Long token pieces and a narrow window make the text above the grid as long as it
  // gets. Were its height to follow the hovered head, the grid would move under the
  // pointer, the pointer would leave the head, and the hover would come and go without end.
  await makeDatasetAndTokeniser(page, "Byte-pair sample", "Byte-pair");
  await startTinyRun(page, "Byte-pair sample", 20, "Byte-pair");
  await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible({ timeout: 45_000 });
  await page.getByRole("link", { name: "Open step 20 in Explore" }).click();
  await page.setViewportSize({ width: 390, height: 844 });
  const promptTokens = page.getByRole("listbox", { name: "Tokens of the prompt" });
  await expect(promptTokens.getByRole("option").first()).toBeVisible();
  await page
    .getByRole("textbox", { name: "Prompt" })
    .fill("A household that keeps water in the cupboard and a torch by the door is not expecting the worst");
  await page.getByRole("button", { name: "Run the prompt", exact: true }).click();
  await expect(promptTokens.getByRole("option").first()).toHaveAccessibleName(/^A /);

  await showExplorePanel(page, "Attention");
  const attention = page.getByRole("region", { name: "Attention" });
  const names = ["Layer 0, head 0", "Layer 0, head 1", "Layer 1, head 0", "Layer 1, head 1"];
  const head = (name: string) => attention.getByRole("button", { name: new RegExp(`^${name}:`) });
  // Where the grid starts on the page (not in the window, which scrolls to the head).
  const gridTop = () => head(names[0]).evaluate((cell) => Math.round(cell.getBoundingClientRect().top + window.scrollY));

  // The embedding requests above this grid finish independently of prompt tokens.
  // Wait for their real results before measuring hover-only layout changes.
  await expect(head(names[0])).toBeVisible();
  const embeddings = page.getByRole("region", { name: "Embeddings" });
  await expect(embeddings.getByRole("status")).toHaveCount(0);

  for (const opened of [false, true]) {
    if (opened) {
      await head(names[0]).click();
      await expect(attention.getByRole("group", { name: /^Layer 0, head 0: every token's attention:/ })).toBeVisible();
    }
    const tops = [await gridTop()];
    for (const name of [...names.slice(1), names[0], ...names.slice(1)]) {
      await head(name).hover({ timeout: 5_000 });
      await expect(attention.getByText(new RegExp(`^${name}$`))).toBeVisible();
      await page.waitForTimeout(100);
      tops.push(await gridTop());
    }
    expect(new Set(tops).size, `grid top moved while hovering: ${tops.join(", ")}`).toBe(1);
  }
});

/** Walk the browser's tab order, failing if focus completes a cycle without the control. */
async function reachByTab(page: Page, target: Locator, reverse = false) {
  await expect(target).toBeVisible();
  const alreadyFocused = () => target.evaluate(el => el === document.activeElement);
  if (await alreadyFocused()) return;
  const first = await page.evaluateHandle(() => document.activeElement);
  try {
    for (let step = 0; step < 250; step++) {
      await page.keyboard.press(reverse ? "Shift+Tab" : "Tab");
      if (await alreadyFocused()) return;
      if (await page.evaluate(start => start === document.activeElement, first)) break;
    }
    throw new Error("The control could not be reached in the browser's tab order.");
  } finally {
    await first.dispose();
  }
}

/**
 * How far right anything shown in the loop's figure reaches, in px: as widen-text's `overflow` counts,
 * leaving out what sits in a box that scrolls or clips and itself fits.
 */
function loopReach(loop: Locator): Promise<number> {
  return loop.locator("xpath=ancestor::figure[1]").evaluate(figure => {
    const limit = window.innerWidth;
    const clipped = (element: Element) => {
      for (let at = element.parentElement; at && at !== figure.parentElement; at = at.parentElement) {
        if (getComputedStyle(at).overflowX !== "visible" && at.getBoundingClientRect().right <= limit + 0.5) return true;
      }
      return false;
    };
    return Math.max(0, ...[figure, ...figure.querySelectorAll("*")]
      .filter(node => node.getBoundingClientRect().width > 0 && !clipped(node))
      .map(node => node.getBoundingClientRect().right));
  });
}

/**
 * The flow design's size checks (helpers/flowFits), for the training loop: the page at 390 px in both
 * themes, with wider text and at 1440 px; at twice the text size the loop itself keeps within 390 px. The
 * rest of the run page (its header's progress, the loss chart's legend) reached past 390 px at twice the
 * size before the loop was added, so the whole page is not checked there.
 */
async function loopFits(page: Page, loop: Locator) {
  for (const theme of ["light", "dark"] as const) {
    await page.setViewportSize({ width: 390, height: 900 });
    await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
    await noPageOverflow(page, 390, `the training loop, ${theme}`);
  }
  const wider = await page.addStyleTag({ content: WIDER });
  await noPageOverflow(page, 390, "the training loop, wider text");
  await wider.evaluate(node => node.remove());
  for (const css of ["html { font-size: 200% !important; }", `${WIDER}\nhtml { font-size: 200% !important; }`]) {
    const tag = await page.addStyleTag({ content: css });
    await expect.poll(() => loopReach(loop), { message: `the training loop within 390 px: ${css.slice(-40)}` }).toBeLessThanOrEqual(390);
    await tag.evaluate(node => node.remove());
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await noPageOverflow(page, 1440, "the training loop at 1440 px");
}

async function checkPhoneWidth(page: Page) {
  await noPageOverflow(page, 390);
}

for (const theme of ["light", "dark"] as const) {
  test(`explores the measured text and cleaning steps by keyboard at phone width in ${theme} theme`, async ({ page, request }) => {
    const name = `Field notes — ${theme}`;
    const passage = "A wren was singing beside the river.\n\n";
    const dataset = await createDataset(request, {
      name,
      private: true,
      sources: [
        { type: "text", title: "River notes", text: passage.repeat(12) },
        { type: "text", title: "Hill notes", text: "Fern fronds covered the ground.\n".repeat(6) },
      ],
      cleaning: [{ name: "exact_duplicates" }],
    });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript((choice) => localStorage.setItem("modellab.theme", choice), theme);
    await page.goto(`/datasets/${dataset.id}`);
    const main = page.getByRole("main");
    await expect(main.getByRole("heading", { name, exact: true })).toBeVisible();
    await main.focus();
    await checkPhoneWidth(page);
    const views = main.getByRole("navigation", { name: "Dataset views" });
    await reachByTab(page, views.getByRole("link", { name: "Statistics" }));
    await page.keyboard.press("Enter");
    await expect(main.getByRole("img", { name: "Line lengths in characters" })).toBeVisible();
    await reachByTab(page, main.getByRole("textbox", { name: "Word or phrase" }));
    await page.keyboard.type("wren");
    await reachByTab(page, main.getByRole("button", { name: "Search text", exact: true }));
    await page.keyboard.press("Enter");
    await expect(main.locator("mark").filter({ hasText: "wren" }).first()).toBeVisible();
    await checkPhoneWidth(page);

    await reachByTab(page, views.getByRole("link", { name: "Pipeline" }), true);
    await page.keyboard.press("Enter");
    await expect(main.getByRole("list", { name: "Passages before and after each cleaning step" })).toContainText("Exact duplicate");
    await checkPhoneWidth(page);
    await reachByTab(page, views.getByRole("link", { name: "Export" }));
    await page.keyboard.press("Enter");
    const download = main.getByRole("button", { name: "Download ZIP", exact: true });
    await expect(download).toBeDisabled();
    await reachByTab(page, main.getByRole("checkbox"));
    await page.keyboard.press("Space");
    await reachByTab(page, download);
    await expect(download).toBeEnabled();
    await checkPhoneWidth(page);

    await page.goto("/datasets");
    await main.focus();
    await reachByTab(page, main.getByRole("button", { name: "New dataset" }));
    await page.keyboard.press("Enter");
    await reachByTab(page, main.getByRole("tab", { name: "Files, text and websites" }));
    await page.keyboard.press("ArrowRight");
    await expect(main.getByRole("tab", { name: "From Hugging Face" })).toBeFocused();
    await reachByTab(page, main.getByRole("searchbox", { name: /^Search Hugging Face datasets/ }));
    await checkPhoneWidth(page);
  });
}

// This test uses only the suite's disposable MODELLAB_DATA directory.
test("previews and confirms a local data reset without accidental keyboard submission", async ({ page, request }) => {
  const made = await request.post("/api/datasets", { data: { name: "Reset check", sources: [{ type: "sample" }] } });
  expect(made.ok()).toBeTruthy();
  const id = (await made.json()).id;
  await expect.poll(async () => (await (await request.get(`/api/datasets/${id}`)).json()).status).toBe("ready");
  await expect.poll(async () => (await (await request.get("/api/tasks")).json()).tasks).toEqual([]);
  await expect.poll(async () => {
    const runs = await (await request.get("/api/runs")).json();
    return runs.some((run: { status: string }) => ["running", "queued", "paused"].includes(run.status));
  }).toBe(false);
  await page.goto("/settings");
  const section = page.getByRole("region", { name: "Delete lab data" });
  await section.getByRole("button", { name: "Preview deletion", exact: true }).click();
  const confirmation = section.getByRole("textbox", { name: "Type DELETE MODEL LAB DATA to confirm", exact: true });
  await expect(confirmation).toBeFocused();
  const remove = section.getByRole("button", { name: "Permanently delete lab data", exact: true });
  await expect(remove).toBeDisabled();
  await confirmation.fill("DELETE MODEL LAB DATA");
  await page.keyboard.press("Enter");
  expect((await request.get(`/api/datasets/${id}`)).ok()).toBeTruthy();
  const resetResponse = page.waitForResponse(response => new URL(response.url()).pathname === "/api/settings/reset" && response.request().method() === "POST");
  await remove.click();
  const resetResult = await resetResponse;
  expect(resetResult.ok(), resetResult.ok() ? undefined : await resetResult.text()).toBeTruthy();
  await expect.poll(async () => (await (await request.get("/api/datasets")).json()).length).toBe(0);
  await expect(page.getByRole("heading", { name: "Settings", level: 1 })).toBeVisible();
  await expect(section.getByRole("button", { name: "Preview deletion", exact: true })).toBeVisible();
});

/** Wait for the measurement started by this keypress, even if a previous one is still charted. */
async function measureFolder(page: Page, main: Locator, name: string) {
  const card = main.getByRole("listitem").filter({ has: page.getByRole("heading", { name, exact: true }) });
  const timestamp = () => card.locator("time").evaluateAll(times => times[0]?.getAttribute("datetime") ?? null);
  const previous = await timestamp();
  const button = card.getByRole("button", { name: `Test speed of ${name}`, exact: true });
  await reachByTab(page, button);
  await expect(button).toBeEnabled();
  await page.keyboard.press("Enter");
  await expect.poll(async () => {
    const current = await timestamp();
    return current !== null && current !== previous;
  }, { message: `A fresh speed measurement for ${name}` }).toBe(true);
}

for (const theme of ["light", "dark"] as const) {
  test(`measures two temporary storage folders by keyboard at phone width in ${theme} theme`, async ({ page }) => {
    const { mkdtemp, rmdir, readdir } = await import("node:fs/promises");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const external = await mkdtemp(join(tmpdir(), "modellab-speed-e2e-"));
    const label = "Second test folder " + theme;
    try {
      await page.setViewportSize({width:390, height:844});
      await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
      await page.goto("/storage");
      const main = page.locator('main[tabindex="-1"]');
      await main.focus();
      const name = main.getByLabel("Location name", {exact:true});
      await reachByTab(page, name);
      await name.fill(label);
      await page.keyboard.press("Tab");
      await expect(main.getByRole("button", { name: "Help with Location name", exact: true })).toBeFocused();
      await page.keyboard.press("Tab");
      await expect(main.getByLabel("Folder on the server", { exact: true })).toBeFocused();
      await page.keyboard.type(external);
      await page.keyboard.press("Tab");
      await expect(main.getByRole("button", { name: "Help with Folder on the server", exact: true })).toBeFocused();
      await page.keyboard.press("Tab");
      await expect(main.getByRole("button", { name: "Add location", exact: true })).toBeFocused();
      await page.keyboard.press("Enter");
      await expect(main.getByRole("heading", {name: label, exact: true})).toBeVisible();
      await measureFolder(page, main, "Lab data folder");
      const chart = main.getByRole("list", {name:"Sequential transfer speeds"});
      await expect(chart.getByText("Lab data folder", {exact:true})).toBeVisible();
      await measureFolder(page, main, label);
      await expect(chart.getByText(label, {exact:true})).toBeVisible();
      await expect(main.getByRole("list", {name:"Average small read time"}).getByText(label, {exact:true})).toBeVisible();
      await checkPhoneWidth(page);
      await reachByTab(page, main.getByRole("button", {name:"Forget " + label, exact: true}));
      await page.keyboard.press("Enter");
      await expect(name).toBeFocused();
      expect(await readdir(external)).toEqual([]);
    } finally {
      await rmdir(external);
    }
  });
}

test("reads measured training phases on two storage locations at desktop and phone widths", async ({ page, request }, testInfo) => {
  const { mkdtemp, rm } = await import("node:fs/promises");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const second = await mkdtemp(join(tmpdir(), "modellab-phase-e2e-"));
  try {
    const location = await request.post("/api/storage/locations", { data: { name: "Second token folder", path: second } });
    expect(location.ok()).toBeTruthy();
    const made = await request.post("/api/datasets", { data: { name: "Timing sample", sources: [{ type: "sample" }] } });
    expect(made.ok()).toBeTruthy();
    const datasetId = (await made.json()).id;
    await expect.poll(async () => (await (await request.get(`/api/datasets/${datasetId}`)).json()).status).toBe("ready");
    const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: datasetId, type: "char" } });
    expect(tokeniser.ok()).toBeTruthy();
    const pair = await request.post("/api/experiments", { data: {
      catalogue_id: "local_against_nas", dataset_id: datasetId, tokeniser_id: (await tokeniser.json()).id,
      variant_location_id: (await location.json()).id, overrides: { steps: 14, batch_size: 2, block_size: 8, device: "cpu" },
    } });
    expect(pair.ok()).toBeTruthy();
    const experiment = await pair.json();
    const runId = experiment.runs[1].id;
    await waitForRun(request, runId);
    for (const theme of ["light", "dark"] as const) {
      const phone = theme === "dark";
      await page.setViewportSize(phone ? { width: 390, height: 844 } : { width: 1280, height: 800 });
      await page.goto("/train/experiments");
      await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
      await page.reload();
      await expect(page.getByRole("combobox", { name: "Second token location", exact: true })).toContainText("Second token folder");
      await page.goto(`/experiments/${experiment.id}`);
      const look = page.getByRole("region", { name: "What to look for" }).getByRole("link", { name: /Time per training step/i });
      await look.focus();
      await page.keyboard.press("Enter");
      const compareHeading = page.getByRole("heading", { name: "Time per training step", exact: true });
      await expect(compareHeading).toBeFocused();
      const runLink = page.getByRole("region", { name: `Phase timings for ${runId}` }).getByRole("link", { name: `Run ${runId}` });
      await runLink.focus();
      await page.keyboard.press("Enter");
      await expect(page.getByRole("heading", { name: "Where the time goes", exact: true })).toBeFocused();
      const section = page.getByRole("region", { name: "Where the time goes", exact: true });
      const slider = section.getByRole("slider", { name: "Inspect a group of steps", exact: true });
      await expect(section).toContainText("14 measured steps");
      await expect(section).toContainText("Second token folder");
      await expect(section).toContainText("fitted in memory");
      await slider.focus();
      await page.keyboard.press("Home");
      await expect(section.getByRole("table", { name: /steps 1–10/i })).toBeVisible();
      await page.keyboard.press("End");
      await expect(section.getByRole("table", { name: /steps 11–14/i })).toBeVisible();
      if (phone) await checkPhoneWidth(page);
      // The same run's loop as a flow (lab-e5i phase 7): folded, its counts and shares from the records.
      const loop = page.getByRole("group", { name: /^One training step, and what the loop did: one tab stop/ });
      await expect(loop.getByRole("button", { name: /^Model call\. Making predictions\. Done\. Ran 14 times\. loss at step 14: \d+\.\d{3}; share of measured time: / })).toBeVisible();
      await expect(loop.locator("xpath=ancestor::figure[1]")).toContainText("Went back 13 times to Preparing the batch: the next step");
      await loop.getByRole("button").first().focus();
      await page.keyboard.press("End");
      await page.keyboard.press("Enter");
      await expect(loop.getByRole("button", { name: /^End\. Finished\. Done\. After step 14, the last\./ })).toHaveAttribute("aria-pressed", "true");
      if (!phone) await loopFits(page, loop);
      const screenshot = testInfo.outputPath(`measured-phases-${theme}.png`);
      await section.screenshot({ path: screenshot });
      await testInfo.attach(`measured-phases-${theme}`, { path: screenshot, contentType: "image/png" });
      await page.goto(`/runs/compare?ids=${experiment.run_ids.join(",")}`);
      const comparison = page.getByRole("region", { name: "Time per training step", exact: true });
      await expect(comparison.getByRole("table", { name: "All measured steps" })).toHaveCount(2);
      await expect(comparison).toContainText("Lab data folder");
      await expect(comparison).toContainText("Second token folder");
      if (phone) await checkPhoneWidth(page);
    }
  } finally {
    await rm(second, { recursive: true, force: true });
  }
});
test("reads a folder in place and chooses a download drive at phone width", async ({ page, request }, testInfo) => {
  const fs = await import("node:fs/promises");
  const { join } = await import("node:path");
  const { tmpdir } = await import("node:os");
  const disk = await fs.mkdtemp(join(tmpdir(), "modellab-location-"));
  const books = join(disk, "books");
  await fs.mkdir(books);
  await fs.writeFile(join(books, "lesson.txt"), "Each training step adjusts the model. ".repeat(50));
  const label = "Reading room " + testInfo.testId;
  let datasetId = "";
  let locationId = "";
  let previous = "local";
  try {
    const response = await request.post("/api/storage/locations", { data: { name: label, path: disk } });
    expect(response.status()).toBe(201);
    locationId = (await response.json()).id;
    previous = (await (await request.get("/api/downloads/settings")).json()).download_location_id ?? "local";
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/datasets");
    await page.getByRole("button", { name: "New dataset" }).first().click();
    await page.getByRole("combobox", { name: "Source location", exact: true }).selectOption(locationId);
    await page.getByLabel("Folder within the location", { exact: true }).fill("books");
    await page.getByRole("button", { name: "Add source", exact: true }).click();
    await page.getByLabel("Name", { exact: true }).fill(label);
    const created = page.waitForResponse(response => response.url().endsWith("/api/datasets") && response.request().method() === "POST");
    await page.getByRole("button", { name: "Make dataset", exact: true }).click();
    datasetId = (await (await created).json()).id;
    await page.getByRole("link", { name: label, exact: true }).click();
    await expect(page.getByText(/originals stay on their registered drive/)).toBeVisible();
    await checkPhoneWidth(page);
    await page.goto("/downloads");
    await page.getByRole("combobox", { name: "Location for new downloads", exact: true }).selectOption(locationId);
    await page.getByRole("button", { name: "Save settings", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText("Download settings saved.")).toBeVisible();
    await checkPhoneWidth(page);
    expect(await fs.readdir(books)).toEqual(["lesson.txt"]);
  } finally {
    await request.put("/api/downloads/settings", { data: { download_location_id: previous } });
    if (datasetId) await deleteThroughPreview(request, "dataset", datasetId);
    if (locationId) await request.delete("/api/storage/locations/" + locationId);
    await fs.rm(disk, { recursive: true, force: true });
  }
});
