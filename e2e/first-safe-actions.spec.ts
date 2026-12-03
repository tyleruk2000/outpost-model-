import { expect, test, type Locator } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test("reaches actual starting weights, editable Python and the bundled corpus from the first view", async ({ page, request, baseURL }, info) => {
  test.setTimeout(90_000);
  page.setDefaultTimeout(7000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const writes: string[] = [];
  const outside: string[] = [];
  const errors: string[] = [];
  const downloads: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("download", download => downloads.push(download.suggestedFilename()));
  page.on("request", event => {
    const url = new URL(event.url());
    if (url.origin !== origin) outside.push(url.origin);
    if (url.pathname.startsWith("/api/") && !["GET", "HEAD"].includes(event.method())) writes.push(url.pathname);
  });
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.emulateMedia({ reducedMotion: "reduce" });

  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const link = (name: string) => page.getByRole("link", { name, exact: true });
  const heading = (name: string) => page.getByRole("heading", { name, exact: true });
  const locate = async (path: string, theme: string, action: Locator) => {
    await page.goto(path);
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    await page.evaluate(() => window.scrollTo(0, 0));
    await expect(action).toBeInViewport({ ratio: 0.99 });
  };
  const variants = [];
  const variantCapture = async (entry: string, width: number, theme: string, element: Locator) => {
    expect(await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth))).toBeLessThanOrEqual(width);
    await element.screenshot({ path: info.outputPath(`${entry}-${width}-${theme.toLowerCase()}.png`), animations: "disabled",
      style: ".shell__header { position: static !important; visibility: hidden !important; }" });
  };

  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 844 });
    const after = writes.length;
    const setup = link("Set up starting weights");
    await locate("/tiny-laboratory", theme, setup);
    await variantCapture("tiny-first-action", width, theme, setup.locator("../.."));
    await setup.press("Enter");
    await expect(heading("Start before the first update")).toBeFocused();
    await expect(heading("Start before the first update")).toBeInViewport();
    expect(writes.slice(after)).toEqual([]);
    await page.getByLabel("Planned updates", { exact: true }).fill("2");
    const start = button("Initialise");
    await expect(start).toBeInViewport({ ratio: 0.99 });
    const created = page.waitForResponse(response => new URL(response.url()).pathname === "/api/tiny-laboratory/runs" &&
      response.request().method() === "POST");
    await start.press("Enter");
    const createReply = await created;
    expect(createReply.ok()).toBeTruthy();
    const { id } = await createReply.json();
    const saved = page.getByRole("region", { name: "Saved tiny model" });
    await expect(saved.getByRole("status")).toContainText("0 of 2 planned updates");
    await expect(saved.getByRole("heading", { level: 2 })).toBeFocused();
    const inspect = button("Begin with starting weights");
    await expect(inspect).toBeInViewport();
    const initialRead = `/api/tiny-laboratory/runs/${id}/steps/0`;
    const read = page.waitForResponse(response => new URL(response.url()).pathname === initialRead && response.request().method() === "POST");
    await inspect.press("Enter");
    const receipt = await (await read).json();
    expect(receipt.run_id).toBe(id);
    expect(receipt.step).toBe(0);
    expect(receipt.weight_bytes).toBeGreaterThan(0);
    expect(receipt.activation_bytes).toBe(0);
    const tokenWeights = receipt.parameters["tok_emb.weight"];
    expect(tokenWeights.shape[1]).toBe(8);
    expect(tokenWeights.after).toHaveLength(tokenWeights.shape[0] * tokenWeights.shape[1]);
    expect(receipt.inputs).toBeUndefined();
    const opened = page.getByRole("region", { name: "Opened saved lesson" });
    await expect(opened).toBeFocused();
    const startWeights = opened.getByRole("region", { name: "Saved weight evidence" });
    await expect(startWeights).toContainText(String(tokenWeights.after[0]));
    const network = opened.getByRole("region", { name: "Feed-forward network connections" });
    await expect(network).toHaveCount(0);
    await variantCapture("tiny-starting-weights", width, theme, startWeights);
    await opened.getByRole("combobox", { name: "Lesson", exact: true }).selectOption("9");
    await expect(network).toContainText("8 → 32 → 8");
    expect(writes.slice(after)).toEqual(["/api/tiny-laboratory/runs", initialRead]);

    const editorLink = link("Open the Python editor");
    await locate("/coding-laboratory", theme, editorLink);
    await variantCapture("coding-first-action", width, theme, editorLink.locator(".."));
    await editorLink.press("Enter");
    const code = heading("Experiment code");
    await expect(code).toBeFocused();
    await expect(code).toBeInViewport();
    const editor = page.getByRole("textbox", { name: "Experiment Python source" });
    await expect(editor).toContainText("import torch");
    await editor.press("Home");
    await page.keyboard.insertText("# beginner's note");
    await expect(editor).toContainText("# beginner's note");
    await page.evaluate(() => window.scrollTo(0, 0));
    await editorLink.press("Enter");
    await expect(code).toBeFocused();
    await expect(editor).toContainText("# beginner's note");
    expect(writes.slice(after)).toHaveLength(2);
    expect(downloads).toEqual([]);

    const corpus = button("Open the field-station example");
    await locate("/embeddings", theme, corpus);
    await variantCapture("embedding-first-action", width, theme, page.getByRole("region", { name: "Prepare a corpus" }).locator(".corpus-actions"));
    const prepared = page.waitForResponse(response => new URL(response.url()).pathname === "/api/embeddings/bundles/authored" &&
      response.request().method() === "POST");
    await corpus.press("Enter");
    const preparation = await prepared;
    expect(preparation.ok()).toBeTruthy();
    const bundle = await preparation.json();
    await expect(page).toHaveURL(new RegExp("/embeddings/" + bundle.bundle_id + "$"));
    const savedCorpus = heading("Field-station example");
    await expect(savedCorpus).toBeFocused();
    await expect(savedCorpus).toBeInViewport();
    await expect(page.getByRole("button", { name: "BRINE-410", exact: true })).toBeVisible();
    expect(bundle.counts.passages).toBeGreaterThan(0);
    expect(bundle.counts.queries).toBeGreaterThan(0);
    expect(writes.slice(after)).toEqual([
      "/api/tiny-laboratory/runs", initialRead, "/api/embeddings/bundles/authored",
    ]);
    variants.push({ width, theme, tiny: { id, step: receipt.step }, corpus: { id: bundle.bundle_id, counts: bundle.counts } });
  }
  expect(downloads).toEqual([]);
  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
  await info.attach("first safe action receipts", { body: JSON.stringify({ variants, writes }), contentType: "application/json" });
});
