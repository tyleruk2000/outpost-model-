import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { expect, type Locator, type Page, test } from "@playwright/test";

test.use({ actionTimeout: 12_000 });

async function press(button: Locator) {
  await expect(button).toBeEnabled();
  await button.press("Enter");
}

async function fitsScreen(page: Page) {
  expect(await page.evaluate(() => Math.max(
    document.documentElement.scrollWidth, document.body.scrollWidth,
  ))).toBeLessThanOrEqual(390);
}

test("fit, inspect and compare a count model on the same held-back IDs", async ({ page, context, baseURL }, info) => {
  test.setTimeout(120_000);
  const origin = new URL(baseURL!).origin;
  const problems: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    problems.push("Non-local request: " + route.request().url());
    return route.abort("blockedbyclient");
  });
  await context.routeWebSocket(url => url.host !== new URL(origin).host, socket => {
    problems.push("Non-local socket: " + socket.url());
    return socket.close();
  });
  page.on("pageerror", e => problems.push(e.message));
  page.on("console", message => { if (message.type() === "error") problems.push(message.text()); });

  const name = "Counting fixture";
  let dataset = "";
  let tokeniser = "";
  let model = "";
  let run = "";
  const main = page.getByRole("main");
  const button = (label: string) => main.getByRole("button", { name: label, exact: true });
  const nav = page.getByRole("navigation", { name: "Main" });

  await test.step("make a private dataset and character vocabulary", async () => {
    await page.goto("/datasets"); // "/" opens the start screen while the lab is empty
    await page.getByRole("button", { name: "New dataset" }).first().click();
    await page.getByLabel("Name", { exact: true }).fill(name);
    await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("text");
    await page.getByLabel("Title", { exact: true }).fill("Alternating letters");
    await page.getByLabel("Text", { exact: true }).fill("ab".repeat(900));
    await button("Add source").click();
    await page.getByLabel("Mark this dataset private", { exact: true }).check();
    await button("Make dataset").click();
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page).toHaveURL(/\/datasets\/[a-f\d]{12}$/);
    dataset = new URL(page.url()).pathname.split("/").at(-1)!;

    await nav.getByRole("link", { name: "Tokenisers" }).click();
    await button("New tokeniser").first().click();
    await page.getByRole("combobox", { name: "Dataset", exact: true }).selectOption(dataset);
    await page.getByRole("radio", { name: /^Character/ }).check();
    await button("Make tokeniser").click();
    const row = main.getByRole("row").filter({ has: page.getByRole("link", { name: new RegExp(` · ${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`) }) });
    await expect(row.getByRole("cell", { name: "Ready" })).toBeVisible();
    await row.getByRole("link").click();
    await expect(page).toHaveURL(/\/tokenisers\/[a-f\d]{12}$/);
    tokeniser = new URL(page.url()).pathname.split("/").at(-1)!;
  });

  await test.step("fit through Train and reopen the saved table", async () => {
    await nav.getByRole("link", { name: "Train" }).click();
    // The menu opens Train on its short experiment; a run of your own is the next tab.
    await main.getByRole("navigation", { name: "Train", exact: true }).getByRole("link", { name: "A run of your own", exact: true }).click();
    await main.getByRole("link", { name: /Open the N-gram lab/ }).press("Enter");
    await expect(page).toHaveTitle("N-gram lab · Model lab");
    await expect(main.getByRole("heading", { name: "N-gram lab", exact: true })).toBeVisible();
    await main.getByRole("combobox", { name: "Dataset", exact: true }).selectOption(dataset);
    await main.getByRole("combobox", { name: "Tokeniser", exact: true }).selectOption(tokeniser);
    await main.getByRole("combobox", { name: "Model order", exact: true }).selectOption("3");
    await main.getByRole("link", { name: "Check storage connections" }).focus();
    await page.keyboard.press("Tab");
    await expect(button("Fit counts")).toBeFocused();
    expect(await button("Fit counts").evaluate(el =>
      el.matches(":focus-visible") && getComputedStyle(el).outlineStyle !== "none")).toBe(true);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/ngram\/[a-f\d]{32}$/);
    model = new URL(page.url()).pathname.split("/").at(-1)!;
    await expect(main.getByRole("heading", { name: name + " · trigram" })).toBeVisible();
    await page.reload();
    await press(button("Reload saved models"));
    await expect(main.getByRole("combobox", { name: "Saved model", exact: true })).toHaveValue(model);
  });

  await test.step("inspect observed, unobserved candidate and absent history", async () => {
    const prompt = main.getByRole("textbox", { name: "Prompt", exact: true });
    const candidate = main.getByRole("spinbutton", { name: "Candidate token ID", exact: true });
    await prompt.fill("ab");
    await candidate.fill("1");
    await press(button("Inspect counts"));
    await expect(main.getByText(/followed the history 809 times out of 809/)).toBeVisible();
    const bars = main.getByRole("list", { name: "Fitted next-token probabilities" });
    await expect(bars.getByRole("listitem").first()).toContainText(/a · ID 1 · count 809.*99\.8%/);
    let afterLookup = 0;
    page.on("request", request => {
      if (request.method() === "POST" && new URL(request.url()).pathname.endsWith("/inspect")) afterLookup++;
    });
    const unseen = bars.getByRole("button", { name: /b · ID 2 · count 0/ });
    await unseen.press("Enter");
    await expect(unseen).toBeFocused();
    await expect(unseen).toHaveAttribute("aria-pressed", "true");
    await expect(unseen).toContainText("(0 + 1) ÷ 812");
    const formula = main.getByRole("figure", { name: "Chance of b (ID 2)" });
    await expect(formula).toContainText("1 / 812");
    await expect(main.getByRole("table", { name: "Selected count and chance" })).toContainText("1 / 812");
    expect(afterLookup).toBe(0);
    await main.getByRole("heading", { name: "What the model looked up" }).locator("..").screenshot({
      path: info.outputPath("ngram-count-teaching.png"), animations: "disabled",
    });
    await candidate.fill("2");
    await press(button("Inspect counts"));
    await expect(main.getByText(/followed the history 0 times out of 809/)).toBeVisible();
    await prompt.fill("aa");
    await press(button("Inspect counts"));
    await expect(main.getByText(/this history never occurred/i)).toContainText("1 / 3");
    await expect(main.getByRole("figure", { name: "Chance of b (ID 2)" })).toContainText("1 / 3 ≈ 33.3%");
  });

  await test.step("continue the saved model with explicit private consent", async () => {
    await main.getByRole("textbox", { name: "Prompt", exact: true }).fill("ab");
    await main.getByRole("spinbutton", { name: "New tokens", exact: true }).fill("4");
    await main.getByRole("spinbutton", { name: "Seed", exact: true }).fill("13");
    await main.getByRole("spinbutton", { name: "Temperature", exact: true }).fill("0");
    await expect(button("Continue text")).toBeDisabled();
    await main.getByLabel("Use this private model", { exact: true }).press("Space");
    await press(button("Continue text"));
    await expect(main.locator('pre[aria-label="Decoded text"]')).toHaveText("ababab");
    await main.getByText("Exact token IDs (6)", { exact: true }).press("Enter");
    await expect(main.getByText("1, 2, 1, 2, 1, 2", { exact: true })).toBeVisible();
  });

  // The 180 validation letters begin with a; targets 1..128 begin with b.
  const targets = Buffer.alloc(128 * 4);
  for (let i = 0; i < 128; i++) targets.writeUInt32LE(i % 2 === 0 ? 2 : 1, 4 * i);
  const digest = createHash("sha256").update(targets).digest("hex");
  const scores = main.getByRole("region", { name: "Held-back scores" });
  const solo = scores.getByRole("article").filter({ has: page.getByRole("heading", { name: "N-gram · short history" }) });
  let baselineScore = "";
  await test.step("score alone and train a real reference on these inputs", async () => {
    await press(button("Score N-gram"));
    await expect(scores.getByRole("heading", { name: "Measured on 128 held-back targets" })).toBeVisible();
    await expect(scores.getByText(digest, { exact: true })).toBeVisible();
    await expect(scores.getByRole("article")).toHaveCount(1);
    baselineScore = await solo.locator("strong").innerText();
    expect(Number(baselineScore)).toBeGreaterThan(0);
    await scores.getByRole("link", { name: /Set up a reference GPT/ }).press("Enter");
    await expect(main.getByRole("combobox", { name: "Dataset", exact: true })).toHaveValue(dataset);
    await expect(main.getByRole("combobox", { name: "Tokeniser", exact: true })).toHaveValue(tokeniser);
    await button("Tiny").click();
    // Every setting past the dataset, tokeniser and preset is one action away (changed on purpose).
    // The reference link sets fields, which opens them already; open them only if not.
    if (await main.locator("details.train__more:not([open])").count()) await main.locator("summary", { hasText: "Every setting, one line each" }).click();
    await main.getByRole("combobox", { name: "Device" }).selectOption("cpu");
    await main.getByRole("textbox", { name: "Training steps", exact: true }).fill("4");
    await press(button("Start training"));
    await expect(page).toHaveURL(/\/runs\/[a-f\d]{12}$/);
    run = new URL(page.url()).pathname.split("/").at(-1)!;
    await expect(main.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
  });

  await test.step("compare one named step in both themes at phone width", async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    for (const theme of ["light", "dark"] as const) {
      await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
      await page.goto("/ngram/" + model);
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      await scores.getByRole("combobox", { name: "GPT run", exact: true }).selectOption(run);
      await scores.getByRole("combobox", { name: "Saved step", exact: true }).selectOption("4");
      await press(button("Compare on the same targets"));
      await expect(scores.getByText(digest, { exact: true })).toBeVisible();
      await expect(scores.getByText(/Token indices 1 to 128 inclusive/)).toBeVisible();
      await expect(scores.getByText(/Reference GPT run/)).toContainText(run + ", saved step 4");
      await expect(scores.getByRole("article")).toHaveCount(3);
      await expect(solo.locator("strong")).toHaveText(baselineScore);
      for (const [policy, length] of [["GPT · same short history", 2], ["GPT · saved context window", 64]] as const) {
        const card = scores.getByRole("article").filter({ has: page.getByRole("heading", { name: policy }) });
        await expect(card).toContainText("Up to " + length + " preceding tokens");
        expect(Number(await card.locator("strong").innerText())).toBeGreaterThan(0);
      }
      await scores.getByText("Per-target examples", { exact: true }).press("Enter");
      await expect(scores.getByText(/Index 8 · target ID 1/)).toContainText("8 preceding tokens");
      await fitsScreen(page);
      await expect(page.locator("vite-error-overlay")).toHaveCount(0);
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await scores.getByRole("heading", { name: "N-gram · short history" }).scrollIntoViewIfNeeded();
        await page.screenshot({ path: info.outputPath("ngram-scores-" + theme + ".png") });
      }
    }
  });

  await test.step("download the portable table and delete the catalogue entry", async () => {
    const started = page.waitForEvent("download");
    await press(button("Export model"));
    const download = await started;
    expect(download.suggestedFilename()).toBe("ngram-" + model + ".json");
    const portable = JSON.parse(await readFile((await download.path())!, "utf8"));
    expect(portable.header).toMatchObject({ id: model, order: 3, training_tokens: 1620, dataset_private: true });
    expect(portable.rows).toContainEqual([[1, 2], 809, [1, 809]]);
    await press(button("Delete model"));
    // The shared deletion question: focus moves to it, and it lists the one file that goes.
    await expect(main.getByRole("region", { name: "Delete this saved model?", exact: true })).toBeFocused();
    await expect(main.getByText(`ngram/${model}.json`, { exact: true })).toBeVisible();
    await press(button("Confirm deletion"));
    await expect(page).toHaveURL(/\/ngram$/);
    await expect(main.getByText("Saved model deleted.")).toBeVisible();
    await expect(main.getByRole("combobox", { name: "Saved model", exact: true })).toBeFocused();
    await expect(main.getByRole("option", { name: new RegExp(model.slice(0, 6)) })).toHaveCount(0);
  });
  await test.step("read the worked diagrams and follow the guide back to the lesson", async () => {
    await page.goto("/guides/concepts-ngram-baseline");
    await expect(main.getByRole("heading", { name: "Predict the next token by counting" })).toBeVisible();
    for (const name of ["Counting and prediction", "Seen and absent histories", "Drawing from a saved row", "Three scores for one target"]) {
      const diagram = main.getByRole("img", { name, exact: true });
      await expect(diagram).toBeVisible();
      await expect.poll(() => diagram.evaluate(img => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    }
    await fitsScreen(page);
    await main.getByRole("link", { name: "Open N-gram lab", exact: true }).press("Enter");
    await expect(page).toHaveURL(/\/ngram$/);
  });
  expect(problems).toEqual([]);
});
