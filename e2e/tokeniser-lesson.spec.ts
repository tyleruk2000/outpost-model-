import { expect, test, type Locator, type TestInfo } from "@playwright/test";

async function capture(panel: Locator, info: TestInfo, name: string) {
  if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
  await panel.evaluate(element => element.scrollIntoView({ block: "center", behavior: "instant" }));
  await panel.screenshot({ path: info.outputPath(`${name}.png`), animations: "disabled" });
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
  const fit = page.waitForResponse(response => response.url().endsWith("/api/tokenisers/lesson"));
  await lab.getByRole("button", { name: "Run lesson" }).press("Enter");
  expect((await fit).ok()).toBeTruthy();
  await expect(lab.getByRole("heading", { name: "Count neighbouring pairs" })).toBeFocused();
  await expect(lab.getByText(/1 match × 3 = 3 towards the count/)).toBeVisible();
  await expect(lab.getByText("Why?", { exact: true }).last()).toBeVisible();
  const pairs = lab.getByRole("table", { name: "Most frequent neighbouring pairs" });
  await expect(pairs.getByRole("row").nth(1)).toContainText('"e"');
  await expect(pairs.getByRole("row").nth(1)).toContainText('"l"');
  await expect(pairs.getByRole("row").nth(1).getByRole("cell").last()).toHaveText("5");
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await capture(lab, info, "tokeniser-count-phone");

  for (let rule = 1; rule <= 5; rule++) {
    await lab.getByRole("button", { name: "Apply this merge" }).press("Enter");
    await expect(lab.getByRole("heading", { name: "Join the pair" })).toBeFocused();
    await lab.getByRole("button", { name: "Count again" }).press("Enter");
  }
  await expect(lab.getByText(/No pair occurs twice/)).toBeVisible();
  await lab.getByRole("button", { name: "See the vocabulary" }).press("Enter");
  await expect(lab.getByRole("list", { name: "New byte-pair pieces" })).toContainText("hello");
  await lab.getByRole("button", { name: "Try new text" }).press("Enter");
  await expect(lab.getByRole("textbox", { name: "New text" })).toHaveValue("hello heloo");
  await lab.getByRole("button", { name: "Encode both ways" }).press("Enter");
  const char = lab.getByRole("listbox", { name: "Character tokens" });
  const bpe = lab.getByRole("listbox", { name: "Byte-pair tokens" });
  await expect(char.getByRole("option")).toHaveCount(11);
  await expect(bpe.getByRole("option")).toHaveCount(5);
  await bpe.getByRole("option").first().press("Enter");
  await expect(lab.getByRole("list", { name: "Rules used for this piece" }).getByRole("listitem")).toHaveCount(4);
  await bpe.getByRole("option").first().press("ArrowRight");
  await bpe.getByRole("option").nth(1).press("Enter");
  await expect(lab.getByText(/starts as one byte/)).toBeVisible();
  await bpe.getByRole("option").nth(1).press("ArrowRight");
  await bpe.getByRole("option").nth(2).press("Enter");
  await expect(lab.getByRole("list", { name: "Rules used for this piece" }).getByRole("listitem")).toHaveCount(2);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await capture(lab, info, "tokeniser-lesson-phone");

  await page.setViewportSize({ width: 1440, height: 1080 });
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await page.getByRole("button", { name: "Dark", exact: true }).click();
    await capture(lab, info, "tokeniser-lesson-desktop-dark");
  }
  await lab.getByRole("button", { name: "Decode the IDs" }).press("Enter");
  await expect(lab.getByRole("heading", { name: "Turn IDs back into text" })).toBeFocused();
  await expect(lab.getByText('"hello heloo"', { exact: true })).toHaveCount(2);
  expect(await (await request.get("/api/tokenisers")).json()).toEqual(before);
  expect(errors).toEqual([]);
});

test("long learned pieces stay within the lesson at phone width", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/learn?lesson=text-and-tokenisation");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  const piece = "a".repeat(64);
  const width = () => page.evaluate(() => document.documentElement.scrollWidth);
  await lab.getByRole("textbox", { name: "Practice text" }).fill("a".repeat(120));
  await lab.getByRole("button", { name: "Run lesson" }).click();
  for (let rule = 1; rule <= 6; rule++) {
    await lab.getByRole("button", { name: "Apply this merge" }).click();
    if (rule < 6) await lab.getByRole("button", { name: "Count again" }).click();
  }
  await expect(lab.getByRole("list", { name: "Piece after the merge" })).toContainText(piece);
  expect(await width(), "long piece during the merge").toBeLessThanOrEqual(390);
  await lab.getByRole("button", { name: "See the vocabulary" }).click();
  await expect(lab.getByRole("list", { name: "New byte-pair pieces" })).toContainText(piece);
  expect(await width(), "long piece in the vocabulary").toBeLessThanOrEqual(390);
  await lab.getByRole("button", { name: "Try new text" }).click();
  await lab.getByRole("textbox", { name: "New text" }).fill(piece);
  await lab.getByRole("button", { name: "Encode both ways" }).click();
  const encoded = lab.getByRole("listbox", { name: "Byte-pair tokens" }).getByRole("option");
  await expect(encoded).toContainText(piece);
  expect(await width(), "long encoded piece").toBeLessThanOrEqual(390);
  await encoded.press("Enter");
  await expect(lab.getByRole("list", { name: "Rules used for this piece" })).toBeVisible();
  expect(await width(), "rules that formed the long piece").toBeLessThanOrEqual(390);
});

test("announces incomplete bytes separately from a literal replacement character", async ({ page }) => {
  await page.goto("/learn?lesson=text-and-tokenisation");
  const lab = page.getByRole("region", { name: "Build two tokenisers" });
  await lab.getByRole("textbox", { name: "Practice text" }).fill("��");
  await lab.getByRole("button", { name: "Run lesson" }).click();
  for (let rule = 1; rule <= 2; rule++) {
    await lab.getByRole("button", { name: "Apply this merge" }).click();
    await lab.getByRole("button", { name: "Count again" }).click();
  }
  await lab.getByRole("button", { name: "See the vocabulary" }).click();
  await lab.getByRole("button", { name: "Try new text" }).click();
  const text = lab.getByRole("textbox", { name: "New text" });
  const encode = lab.getByRole("button", { name: "Encode both ways" });
  const char = lab.getByRole("listbox", { name: "Character tokens" }).getByRole("option");
  const bpe = lab.getByRole("listbox", { name: "Byte-pair tokens" }).getByRole("option");
  await text.fill("�");
  await encode.click();
  await expect(char).toHaveAccessibleName("� 1");
  await expect(bpe).toHaveAccessibleName("� 257");

  await text.fill("é");
  await encode.click();
  await expect(char).toHaveAccessibleName(/unknown token/);
  await expect(bpe.nth(0)).toHaveAccessibleName(/195 .*part of a character/);
  await expect(bpe.nth(1)).toHaveAccessibleName(/169 .*part of a character/);
});
