import { expect, test, type Locator, type TestInfo } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

async function capture(panel: Locator, info: TestInfo, name: string) {
  if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
  await panel.evaluate(element => element.scrollIntoView({ block: "center", behavior: "instant" }));
  await panel.screenshot({
    path: info.outputPath(`${name}.png`), animations: "disabled",
    style: ".shell__header { position: static !important; }",
  });
}

test("fits, follows, compares and decodes real tokenisers with a keyboard at phone width", async ({ page, request, baseURL }, info) => {
  const errors: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  await page.setViewportSize({ width: 390, height: 844 });
  const before = await (await request.get("/api/tokenisers")).json();
  await page.goto("/tokenisers");
  await page.getByRole("link", { name: "Follow the guided tokeniser lesson" }).press("Enter");
  await expect(page).toHaveURL(/\/learn\?lesson=text-and-tokenisation$/);
  await expect(page).toHaveTitle("Learning path · Model lab");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  const stageNav = lab.getByRole("navigation", { name: "Tokeniser lesson stages" });
  await expect(stageNav.getByRole("button", { name: "Vocabulary" })).toBeDisabled();
  const fit = page.waitForResponse(response => response.url().endsWith("/api/tokenisers/lesson"));
  await lab.getByRole("button", { name: "Run lesson", exact: true }).press("Enter");
  expect((await fit).ok()).toBeTruthy();
  await expect(lab.getByRole("heading", { name: "Count neighbouring pairs" })).toBeFocused();
  const steps = lab.getByRole("slider", { name: "Fitting step" });
  await stageNav.getByRole("button", { name: "Count pairs" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Count neighbouring pairs" })).toBeFocused();
  await steps.press("ArrowRight");
  await expect(steps).toHaveValue("1");
  await expect(steps).toBeFocused();
  await steps.press("Home");
  await expect(lab.getByText(/1 match × 3 copies = 3 towards the count/)).toBeVisible();
  await expect(lab.getByText("Why?", { exact: true }).last()).toBeVisible();
  const pairs = lab.getByRole("list", { name: "Most frequent neighbouring pairs" });
  await expect(pairs.getByRole("button").first()).toHaveAccessibleName(/"e" \+ "l".*count 5.*learned here/);
  await pairs.getByRole("button", { name: /IDs 108 and 108/ }).press("Enter");
  await expect(lab.getByText("This pair was counted but not made into a rule at this step.")).toBeVisible();
  await expect(lab.getByRole("figure", { name: "Recorded practice text" }).locator("mark")).toHaveText(["ll", "ll", "ll"]);
  await expect(lab.getByRole("list", { name: "Exact pair byte ranges" })).toHaveText("[2, 4)");
  await pairs.getByRole("button").first().press("Enter");
  await noPageOverflow(page, 390);
  await capture(lab, info, "tokeniser-count-phone");

  await page.setViewportSize({ width: 1440, height: 1080 });
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await page.getByRole("button", { name: "Light", exact: true }).click();
    await capture(lab, info, "tokeniser-count-desktop-light");
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await pairs.getByRole("button", { name: /IDs 108 and 108/ }).press("Enter");
  await lab.getByRole("button", { name: "See the winning pair join" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Join the pair" })).toBeFocused();
  await expect(pairs.getByRole("button").first()).toHaveAttribute("aria-pressed", "true");
  await expect(lab.getByRole("figure", { name: "Recorded practice text" }).locator("mark")).toHaveText(["el", "el", "el", "el", "el"]);
  await expect(lab.getByRole("region", { name: "Before and after the winning join" })).toContainText("ID 256");
  await steps.press("End");
  await expect(steps).toHaveValue("5");
  await expect(steps).toBeFocused();
  await expect(lab.getByText(/No pair occurs twice/)).toBeVisible();
  await lab.getByRole("button", { name: "Step 0, 27 tokens in the practice text" }).click();
  await expect(steps).toHaveValue("0");
  await steps.press("End");
  await stageNav.getByRole("button", { name: "Vocabulary" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Read the vocabulary" })).toBeFocused();
  const finalPieces = lab.getByRole("listbox", { name: "Final tokens in the selected practice group" });
  await finalPieces.getByRole("option", { name: /hello 259/ }).press("Enter");
  const ancestry = lab.getByRole("region", { name: "Selected token ancestry" });
  await expect(ancestry).toContainText("Bytes [0, 5)");
  await expect(ancestry).toContainText("256 + 3 = 259");
  await ancestry.getByRole("button", { name: /Rule 4 · ID 259/ }).press("ArrowRight");
  await expect(ancestry.getByRole("button", { name: /Rule 2 · ID 257/ })).toBeFocused();
  await expect(ancestry.getByRole("figure", { name: "Selected bytes in the practice text" }).locator("mark")).toHaveText("hel");
  await noPageOverflow(page, 390);
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await page.setViewportSize({ width: 1440, height: 1080 });
    await ancestry.getByRole("button", { name: /Rule 4 · ID 259/ }).click();
    await capture(lab, info, "tokeniser-source-ancestry-desktop-light");
    await page.setViewportSize({ width: 390, height: 844 });
  }
  await stageNav.getByRole("button", { name: "Encode" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Turn new text into IDs" })).toBeFocused();
  await expect(lab.getByRole("textbox", { name: "New text" })).toHaveValue("hello heloo");
  await lab.getByRole("button", { name: "Encode both ways", exact: true }).press("Enter");
  const char = lab.getByRole("listbox", { name: "Character tokens" });
  const bpe = lab.getByRole("listbox", { name: "Byte-pair tokens" });
  await expect(char.getByRole("option")).toHaveCount(11);
  await expect(bpe.getByRole("option")).toHaveCount(5);
  await bpe.getByRole("option").first().press("Enter");
  await ancestry.getByText("Read the rules and exact byte ranges").press("Enter");
  await expect(lab.getByRole("list", { name: "Rules used for this token" }).getByRole("listitem")).toHaveCount(4);
  await bpe.getByRole("option").first().press("ArrowRight");
  await bpe.getByRole("option").nth(1).press("Enter");
  await expect(ancestry.getByText(/starts as one byte/)).toBeVisible();
  await bpe.getByRole("option").nth(1).press("ArrowRight");
  await bpe.getByRole("option").nth(2).press("Enter");
  await expect(ancestry).toContainText("Bytes [6, 9)");
  await ancestry.getByText("Read the rules and exact byte ranges").press("Enter");
  await expect(lab.getByRole("list", { name: "Rules used for this token" }).getByRole("listitem")).toHaveCount(2);
  await lab.getByText("See which rules applied in this new-text group").press("Enter");
  const audit = lab.getByRole("list", { name: "Rule checks in the selected new-text group" });
  await expect(audit.getByRole("listitem").nth(2)).toContainText("Pair absent");
  await expect(audit.getByRole("listitem").nth(3)).toContainText("257 + 258");
  await expect(audit.getByRole("listitem").nth(3)).toContainText("32 · 257 · 111 · 111");
  await noPageOverflow(page, 390);
  await capture(lab, info, "tokeniser-lesson-phone");

  await page.setViewportSize({ width: 1440, height: 1080 });
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await page.getByRole("button", { name: "Dark", exact: true }).click();
    await capture(lab, info, "tokeniser-lesson-desktop-dark");
  }
  await stageNav.getByRole("button", { name: "Decode" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Turn IDs back into text" })).toBeFocused();
  await expect(lab.getByText('"hello heloo"', { exact: true })).toHaveCount(2);
  expect(await (await request.get("/api/tokenisers")).json()).toEqual(before);
  expect(errors).toEqual([]);
});

test("long learned tokens stay within the lesson at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/learn?lesson=text-and-tokenisation");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  const piece = "a".repeat(64);
  await lab.getByRole("textbox", { name: "Practice text" }).fill("a".repeat(120));
  await lab.getByRole("button", { name: "Run lesson", exact: true }).click();
  await lab.getByText("Follow each group’s contribution").click();
  await expect(lab.getByRole("button", { name: /119 × 1 = 119/ })).toBeVisible();
  await noPageOverflow(page, 390, "long source group in count details");
  await lab.getByText("Follow each group’s contribution").click();
  for (let rule = 1; rule <= 6; rule++) {
    await lab.getByRole("button", { name: "See the winning pair join" }).click();
    if (rule < 6) await lab.getByRole("button", { name: "Count again" }).click();
  }
  await expect(lab.getByRole("list", { name: "Token after the merge" })).toContainText(piece);
  await noPageOverflow(page, 390, "long token during the merge");
  const steps = lab.getByRole("slider", { name: "Fitting step" });
  await steps.press("End");
  await expect(steps).toHaveValue("6");
  const counts = lab.getByRole("region", { name: "Count the neighbours" });
  await expect(counts.getByText(/before recording another round of counts/)).toBeVisible();
  await expect(counts.getByText(/No neighbouring tokens to count/)).toHaveCount(0);
  await expect(lab.getByRole("list", { name: "Tokens at the final fitting step" })).toContainText(piece);
  await lab.getByRole("button", { name: "See the vocabulary" }).click();
  await lab.getByText("See the new byte-pair vocabulary entries").click();
  await expect(lab.getByRole("list", { name: "New byte-pair tokens" })).toContainText(piece);
  await noPageOverflow(page, 390, "long token in the vocabulary");
  await lab.getByRole("button", { name: "Try new text" }).click();
  await lab.getByRole("textbox", { name: "New text" }).fill(piece);
  await lab.getByRole("button", { name: "Encode both ways", exact: true }).click();
  const encoded = lab.getByRole("listbox", { name: "Byte-pair tokens" }).getByRole("option");
  await expect(encoded).toContainText(piece);
  await noPageOverflow(page, 390, "long encoded token");
  await encoded.press("Enter");
  const repeatedRule = lab.getByRole("button", { name: /Rule 1 · ID 256/ });
  await expect(repeatedRule).toHaveCount(32);
  await expect(repeatedRule.first()).toHaveAccessibleName(/\[0, 2\)/);
  await expect(repeatedRule.last()).toHaveAccessibleName(/\[62, 64\)/);
  await lab.getByText("Read the rules and exact byte ranges").click();
  await expect(lab.getByRole("list", { name: "Rules used for this token" })).toBeVisible();
  await noPageOverflow(page, 390, "rules that formed the long token");
});

test("announces incomplete bytes separately from a literal replacement character", async ({ page }) => {
  await page.goto("/learn?lesson=text-and-tokenisation");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  await lab.getByRole("textbox", { name: "Practice text" }).fill("��");
  await lab.getByRole("button", { name: "Run lesson", exact: true }).click();
  await lab.getByRole("slider", { name: "Fitting step" }).press("End");
  await lab.getByRole("button", { name: "See the vocabulary" }).click();
  await lab.getByRole("button", { name: "Try new text" }).click();
  const text = lab.getByRole("textbox", { name: "New text" });
  const encode = lab.getByRole("button", { name: "Encode both ways", exact: true });
  const char = lab.getByRole("listbox", { name: "Character tokens" }).getByRole("option");
  const bpe = lab.getByRole("listbox", { name: "Byte-pair tokens" }).getByRole("option");
  await text.fill("�");
  await encode.click();
  await expect(char).toHaveAccessibleName("� 1");
  await expect(bpe).toHaveAccessibleName("� 257");

  await text.fill("é");
  await encode.click();
  await expect(char).toHaveAccessibleName(/unknown token/);
  await expect(bpe.nth(0)).toHaveAccessibleName(/195 .*starts or ends inside a Unicode code point/);
  await expect(bpe.nth(1)).toHaveAccessibleName(/169 .*starts or ends inside a Unicode code point/);
  await bpe.nth(1).press("Enter");
  const ancestry = lab.getByRole("region", { name: "Selected token ancestry" });
  await expect(ancestry).toContainText("Bytes [1, 2)");
  await expect(ancestry.getByRole("figure", { name: "Selected bytes in your new text" }).locator("mark")).toHaveText("é");
});

test("links accent and emoji from practice text to code points, bytes and Character IDs", async ({ page }, info) => {
  await page.goto("/learn?lesson=text-and-tokenisation");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  await lab.getByRole("button", { name: "Use an accent and emoji example", exact: true }).click();
  const input = lab.getByRole("textbox", { name: "Practice text" });
  const unicodeExample = "café 🙂\ncafé 🙂\ncafé 🙂";
  await expect(input).toHaveValue(unicodeExample);
  await lab.getByRole("button", { name: "Run lesson", exact: true }).click();
  const steps = lab.getByRole("slider", { name: "Fitting step" });
  await expect(steps).toHaveValue("0");
  await input.fill(unicodeExample + "\n");
  const refit = page.waitForResponse(response => response.url().endsWith("/api/tokenisers/lesson"));
  await lab.getByRole("button", { name: "Fit edited practice text", exact: true }).press("Enter");
  expect((await refit).ok()).toBeTruthy();
  await expect(lab.getByRole("heading", { name: "Count neighbouring pairs" })).toBeFocused();
  await steps.press("ArrowRight");
  await expect(steps).toHaveValue("1");
  await expect(steps).toBeFocused();
  await steps.press("End");
  await lab.getByRole("button", { name: "See the vocabulary" }).click();
  const characters = lab.getByRole("region", { name: "Character vocabulary and source" });
  await characters.getByRole("option", { name: /é / }).press("Enter");
  await characters.getByText("See the character as numbers").press("Enter");
  await expect(characters.getByText("U+00E9")).toBeVisible();
  await expect(characters.getByText("11000011")).toBeVisible();
  await expect(characters.getByRole("figure").locator("mark")).toHaveText(["é", "é"]);
  // The byte table keeps fixed columns: on a phone its headings wrap inside them, not past them.
  await page.setViewportSize({ width: 390, height: 900 });
  const headings = characters.getByRole("table", { name: "One row per byte in this character" }).locator("thead th");
  await expect(headings).toHaveCount(3);
  expect(await headings.evaluateAll(cells => cells.filter(cell => cell.scrollWidth > cell.clientWidth).map(cell => cell.textContent))).toEqual([]);
  await page.setViewportSize({ width: 1280, height: 720 });
  await characters.getByRole("option", { name: /🙂 / }).press("Enter");
  await expect(characters.getByText("U+1F642")).toBeVisible();
  await expect(characters.getByText("11110000")).toBeVisible();
  await expect(characters.getByRole("figure").locator("mark")).toHaveText(["🙂", "🙂", "🙂"]);
  await capture(lab, info, "tokeniser-vocabulary-unicode");
});
