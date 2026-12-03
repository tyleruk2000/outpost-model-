import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { exampleNewText, examplePracticeText } from "../web/src/features/tokenisers/methodExample";

test("chooses a tokeniser beside real, separate examples of the three cuts", async ({ page, request, baseURL }, info) => {
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  assertDisposableDataDir((await system.json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const posts: string[] = [];
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.continue();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort();
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  page.on("request", outgoing => { if (outgoing.method() === "POST") posts.push(new URL(outgoing.url()).pathname); });

  const dataset = await request.post("/api/datasets", { data: {
    name: "Tokeniser example practice text",
    sources: [{ type: "text", title: "Practice and held-back text", text: examplePracticeText + "\nxx" }],
  } });
  expect(dataset.ok(), await dataset.text()).toBe(true);
  const saved = await dataset.json();
  expect(saved).toMatchObject({ status: "ready", train_chars: examplePracticeText.length, val_chars: 3 });
  const lesson = await request.post("/api/tokenisers/lesson", { data: { corpus: examplePracticeText, text: exampleNewText } });
  expect(lesson.ok(), await lesson.text()).toBe(true);
  const { encoding } = await lesson.json();

  await page.goto("/tokenisers");
  await expect(page).toHaveTitle("Tokenisers · Model lab");
  const opener = page.getByRole("button", { name: "New tokeniser", exact: true }).first();
  const form = page.getByRole("region", { name: "New tokeniser", exact: true });
  const heading = form.getByRole("heading", { name: "New tokeniser", exact: true });
  const bytePair = form.getByRole("radio", { name: "Byte-pair", exact: true });
  const wholeWord = form.getByRole("radio", { name: "Whole-word", exact: true });
  const character = form.getByRole("radio", { name: "Character", exact: true });
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await opener.press("Enter");
    await expect(heading).toBeFocused();
    await expect(heading).toBeInViewport();
    await expect(form.getByRole("combobox", { name: "Dataset", exact: true })).toHaveValue(saved.id);
    await expect(bytePair).toBeChecked();
    await expect(form.getByText(/Your tokeniser learns its own vocabulary/)).toBeVisible();
    await expect(form.getByText(/tokeniser supplied with it/)).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await form.screenshot({ path: info.outputPath(`tokeniser-choices-${width}-${theme.toLowerCase()}.png`) });
    }
    await bytePair.press("ArrowLeft");
    await expect(wholeWord).toBeChecked();
    await expect(wholeWord).toBeFocused();
    await wholeWord.press("ArrowLeft");
    await expect(character).toBeChecked();
    await expect(character).toBeFocused();
    await expect(form.getByRole("spinbutton")).toHaveCount(0);
    await form.getByRole("button", { name: "Cancel", exact: true }).press("Enter");
    await expect(opener).toBeFocused();
  }
  expect(posts).toEqual([]);

  for (const [type, label, size] of [["char", "Character", null], ["word", "Whole-word", 1024], ["bpe", "Byte-pair", 262]] as const) {
    await opener.press("Enter");
    await form.getByRole("radio", { name: label, exact: true }).press("Space");
    if (size !== null) await form.getByRole("spinbutton").fill(String(size));
    const items = form.getByRole("list", { name: `${label} example pieces` }).getByRole("listitem");
    // Keep a copy of what the browser shows before the selected fit closes its form.
    const displayed = await items.locator(".token__tip > span").allTextContents();
    const posted = page.waitForResponse(response => response.url().endsWith("/api/tokenisers") && response.request().method() === "POST");
    await form.getByRole("button", { name: "Make tokeniser", exact: true }).press("Enter");
    const response = await posted;
    expect(response.ok(), await response.text()).toBe(true);
    expect(response.request().postDataJSON()).toEqual({ dataset_id: saved.id, type, vocab_size: size });
    const { id } = await response.json();
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${id}`)).json()).status).toBe("ready");
    const encoded = await request.post(`/api/tokenisers/${id}/encode`, { data: { text: exampleNewText } });
    expect(encoded.ok(), await encoded.text()).toBe(true);
    const { tokens, unknown } = await encoded.json();
    expect(displayed).toEqual(tokens.map((token: { id: number; text: string }) => `id ${token.id}: ${JSON.stringify(token.text)}`));
    if (type === "word") expect(unknown).toEqual([2]);
    else expect(tokens).toEqual(encoding[type].tokens);
  }
  expect(posts).toEqual(Array(3).fill("/api/tokenisers"));
  expect(errors).toEqual([]);
});
