/**
 * The main journey through the lab, as a person would take it, in a real browser
 * with every request off this machine blocked.
 */

import { expect, type Locator, type Page, test as base } from "@playwright/test";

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

for (const theme of ["light", "dark"] as const) {
  test(`follows a beginner lesson and calculates a neuron at phone width in ${theme} theme`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.goto("/learn?lesson=neurons-and-neural-networks");
    const main = page.getByRole("main");
    await main.focus();
    const weight = main.getByRole("spinbutton", { name: "Weight", exact: true });
    await reachByTab(page, weight);
    await weight.fill("-1");
    await expect(main.getByRole("status", { name: "Toy neuron result" })).toContainText("Output: 0.00");
    const next = main.getByRole("link", { name: /^Next lesson:/ });
    await reachByTab(page, next);
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "Attention and the transformer", level: 2 })).toBeFocused();
    await checkPhoneWidth(page);
  });
}

function nav(page: Page) {
  return page.getByRole("navigation", { name: "Main" });
}

function header(page: Page) {
  return page.getByRole("banner");
}

/** Makes a dataset from the built-in sample, and a tokeniser of `type` for it. */
async function makeDatasetAndTokeniser(page: Page, name: string, type: "Character" | "Byte-pair" = "Character"): Promise<void> {
  await page.goto("/");
  await page.getByRole("button", { name: "New dataset" }).first().click();
  await page.getByLabel("Name").fill(name);
  await page.getByLabel("Source type").selectOption("sample");
  await page.getByRole("button", { name: "Add source", exact: true }).click();
  await page.getByRole("button", { name: "Make dataset" }).click();
  await expect(page.getByRole("table", { name: "Datasets" }).getByRole("link", { name, exact: true })).toBeVisible();

  await nav(page).getByRole("link", { name: "Tokenisers" }).click();
  await page.getByRole("button", { name: "New tokeniser" }).first().click();
  await choose(page.getByRole("combobox", { name: "Dataset" }), `${name} \\(`);
  await page.getByRole("radio", { name: new RegExp(`^${type}`) }).check();
  await page.getByRole("button", { name: "Make tokeniser" }).click();
  const row = page.getByRole("table", { name: "Tokenisers" }).getByRole("row").filter({ has: page.getByRole("cell", { name, exact: true }) });
  // A byte-pair tokeniser trains in the background first.
  await expect(row.getByRole("cell", { name: "Ready" })).toBeVisible({ timeout: 60_000 });
}

/** Fills in Train for `dataset` with the Tiny preset and `steps`, starts it, and returns the run's id. */
async function startTinyRun(page: Page, dataset: string, steps: number, tokeniser = "Character"): Promise<string> {
  await nav(page).getByRole("link", { name: "Train" }).click();
  await choose(page.getByRole("combobox", { name: "Dataset" }), `${dataset} \\(`);
  await expect(page.getByRole("combobox", { name: "Tokeniser" })).toContainText(tokeniser);
  await page.getByRole("button", { name: "Tiny" }).click();
  await page.getByRole("textbox", { name: "Training steps" }).fill(String(steps));
  await page.getByRole("button", { name: "Start training" }).click();
  await expect(page).toHaveURL(/\/runs\/[0-9a-f]+$/);
  return new URL(page.url()).pathname.split("/").pop() as string;
}

/** The step the run page shows, from "step N of M". */
async function shownStep(page: Page): Promise<number> {
  const text = await page.getByRole("region", { name: "Run status" }).getByText(/^step [\d,]+ of/).textContent();
  return Number((text ?? "").match(/step ([\d,]+)/)?.[1]?.replace(/,/g, "") ?? Number.NaN);
}

test("a first model, from the sample text to a chat", async ({ page }) => {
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
    await expectLossChartFromStep1To40(page);
    const samples = page.getByRole("region", { name: "Samples" });
    await expect(samples.getByText(/Step 40 · validation loss/)).toBeVisible();
    await expect(samples.getByRole("slider", { name: "Sample at evaluation" })).toBeVisible();
  });

  await test.step("after a reload the run still shows its loss chart, read from disk", async () => {
    await page.reload();
    await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
    await expectLossChartFromStep1To40(page);
  });

  await test.step("open it in Explore, run a prompt, and see a 2 by 2 grid of heads", async () => {
    await page.getByRole("link", { name: "Open step 40 in Explore" }).click();
    // Explore opens on a prompt of its own; wait for it, then write another.
    const promptTokens = page.getByRole("listbox", { name: "Tokens of the prompt" });
    await expect(promptTokens.getByRole("option").first()).toBeVisible();
    await page.getByRole("textbox", { name: "Prompt" }).fill("th");
    await page.getByRole("button", { name: "Run the prompt" }).click();
    await expect(promptTokens.getByRole("option")).toHaveCount(2);
    await expect(promptTokens.getByRole("option").first()).toHaveAccessibleName(/^t \d+$/);
    await expect(promptTokens.getByRole("option").last()).toHaveAccessibleName(/^h \d+$/);
    const attention = page.getByRole("region", { name: "Attention" });
    // Tiny has 2 layers of 2 heads: one cell of the grid for each.
    const heads = attention.getByRole("button", { name: /^Layer \d, head \d: looks most at/ });
    await expect(heads).toHaveCount(4);
    for (const name of ["Layer 1, head 1", "Layer 1, head 2", "Layer 2, head 1", "Layer 2, head 2"]) {
      await expect(attention.getByRole("button", { name: new RegExp(`^${name}:`) })).toBeVisible();
    }
    // Opened, the head's whole pattern: one row and column per token of "th".
    await attention.getByRole("button", { name: /^Layer 1, head 1:/ }).click();
    await expect(attention.getByRole("group", { name: /^Layer 1, head 1: every token's attention: 2 by 2;/ })).toBeVisible();
    // With the pointer resting on another head, the page stays put: the open pattern
    // stays open, and a button below can still be clicked (it would not be, were the
    // layout to keep shifting under the pointer).
    await attention.getByRole("button", { name: /^Layer 2, head 2:/ }).hover();
    await expect(attention.getByText("Hover over a token to see what it looks at in this head.")).toBeVisible();
    await attention.getByRole("button", { name: "Close" }).click({ timeout: 5_000 });
    await attention.getByRole("button", { name: /^Layer 1, head 1:/ }).click();
    await expect(attention.getByRole("group", { name: /^Layer 1, head 1: every token's attention: 2 by 2;/ })).toBeVisible();
  });

  await test.step("step through three tokens", async () => {
    const stepThrough = page.getByRole("region", { name: "Step through" });
    const text = stepThrough.getByRole("listbox", { name: "The text so far" });
    for (let made = 1; made <= 3; made++) {
      await stepThrough.getByRole("button", { name: "Next token" }).click();
      await expect(text.getByRole("option", { name: /\(generated\)$/ })).toHaveCount(made);
    }
    await expect(text.getByRole("option")).toHaveCount(2 + 3);
    await expect(stepThrough.getByText("3 tokens generated after the prompt's 2.", { exact: false })).toBeVisible();
  });

  await test.step('chat: send "hello" and a reply appears', async () => {
    await nav(page).getByRole("link", { name: "Chat" }).click();
    await expect(page.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
    await page.getByRole("combobox", { name: "Run", exact: true }).selectOption(runId);
    await page.getByRole("textbox", { name: "Your message" }).fill("hello");
    await page.getByRole("button", { name: "Send" }).click();
    const messages = page.getByRole("list", { name: "Messages" });
    await expect(messages.getByRole("listitem").filter({ hasText: "You" }).getByText("hello")).toBeVisible();
    await expect(page.getByRole("checkbox", { name: "Inspect reply tokens" })).not.toBeChecked();
    await page.getByRole("checkbox", { name: "Inspect reply tokens" }).check();
    const reply = messages.getByRole("listbox", { name: "Reply 1, token by token" });
    await expect(reply.getByRole("option").first()).toBeVisible();
    await expect(page.getByRole("region", { name: "Conversation" }).getByRole("status")).toHaveText(/^Model: \S/);
  });
});

/** The loss chart reads, with the keyboard, from step 1 to step 40. */
async function expectLossChartFromStep1To40(page: Page): Promise<void> {
  const loss = page.getByRole("region", { name: "Loss" });
  const chart = loss.getByRole("group", { name: "Loss against step: use the arrow keys to read the values" });
  await expect(chart).toBeVisible();
  await expect(loss.getByRole("list", { name: "Latest values" })).toContainText("Validation loss");
  await chart.press("Home");
  await expect(loss.getByText(/^Step 1: Training loss \(each step\) \d/)).toBeVisible();
  await chart.press("End");
  await expect(loss.getByText(/^Step 40: Training loss \(each step\) \d/)).toBeVisible();
}

test("a reload in the middle of a run carries on with the live view", async ({ page }) => {
  await makeDatasetAndTokeniser(page, "Reload sample");
  // Long enough to still be training after the reload; stopped at the end.
  await startTinyRun(page, "Reload sample", 5000);
  const status = page.getByRole("region", { name: "Run status" });
  await expect(status.getByText("Running", { exact: true })).toBeVisible();
  await expect.poll(() => shownStep(page)).toBeGreaterThan(0);

  await page.reload();
  await expect(status.getByText("Running", { exact: true })).toBeVisible();
  const afterReload = await shownStep(page);
  // The step keeps moving without another reload: the live stream is back.
  await expect.poll(() => shownStep(page)).toBeGreaterThan(afterReload);
  await expect(header(page).getByRole("link", { name: /^Running Run/ })).toBeVisible();

  await status.getByRole("button", { name: "Stop" }).click();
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
  await page.getByRole("button", { name: "Run the prompt" }).click();
  await expect(promptTokens.getByRole("option").first()).toHaveAccessibleName(/^A /);

  const attention = page.getByRole("region", { name: "Attention" });
  const names = ["Layer 1, head 1", "Layer 1, head 2", "Layer 2, head 1", "Layer 2, head 2"];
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
      await expect(attention.getByRole("group", { name: /^Layer 1, head 1: every token's attention:/ })).toBeVisible();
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

async function checkPhoneWidth(page: Page) {
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
}

for (const theme of ["light", "dark"] as const) {
  test(`explores the measured text and cleaning steps by keyboard at phone width in ${theme} theme`, async ({ page, request }) => {
    const name = `Field notes — ${theme}`;
    const passage = "A wren was singing beside the river.\n\n";
    const made = await request.post("/api/datasets", { data: {
      name,
      private: true,
      sources: [
        { type: "text", title: "River notes", text: passage.repeat(12) },
        { type: "text", title: "Hill notes", text: "Fern fronds covered the ground.\n".repeat(6) },
      ],
      cleaning: [{ name: "exact_duplicates" }],
    } });
    expect(made.ok()).toBeTruthy();
    const dataset = await made.json();
    await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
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
    await reachByTab(page, main.getByRole("button", { name: "Search text" }));
    await page.keyboard.press("Enter");
    await expect(main.locator("mark").filter({ hasText: "wren" }).first()).toBeVisible();
    await checkPhoneWidth(page);

    await reachByTab(page, views.getByRole("link", { name: "Pipeline" }), true);
    await page.keyboard.press("Enter");
    await expect(main.getByRole("list", { name: "Passages before and after each cleaning step" })).toContainText("Exact duplicate");
    await checkPhoneWidth(page);
    await reachByTab(page, views.getByRole("link", { name: "Export" }));
    await page.keyboard.press("Enter");
    const download = main.getByRole("button", { name: "Download ZIP" });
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
  await expect.poll(async () => {
    const runs = await (await request.get("/api/runs")).json();
    return runs.some((run: { status: string }) => ["running", "queued", "paused"].includes(run.status));
  }).toBe(false);
  await page.goto("/settings");
  const section = page.getByRole("region", { name: "Delete lab data" });
  await section.getByRole("button", { name: "Preview deletion" }).click();
  const confirmation = section.getByRole("textbox", { name: "Type DELETE MODEL LAB DATA to confirm" });
  await expect(confirmation).toBeFocused();
  const remove = section.getByRole("button", { name: "Permanently delete lab data" });
  await expect(remove).toBeDisabled();
  await confirmation.fill("DELETE MODEL LAB DATA");
  await page.keyboard.press("Enter");
  expect((await request.get(`/api/datasets/${id}`)).ok()).toBeTruthy();
  await remove.click();
  await expect.poll(async () => (await (await request.get("/api/datasets")).json()).length).toBe(0);
  await expect(page.getByRole("heading", { name: "Settings", level: 1 })).toBeVisible();
  await expect(section.getByRole("button", { name: "Preview deletion" })).toBeVisible();
});
