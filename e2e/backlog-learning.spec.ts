import { expect, test } from "@playwright/test";
import { deleteThroughPreview } from "./shared-deletion";

test("starts with the sample, replaces a missing upload and opens local learning references", async ({ context, page, request, baseURL }, info) => {
  test.setTimeout(90_000);
  page.setDefaultTimeout(12_000);
  const origin = new URL(baseURL!).origin;
  const external: string[] = [];
  const errors: string[] = [];
  const datasetPosts: unknown[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", event => {
    if (event.method() === "POST" && new URL(event.url()).pathname === "/api/datasets")
      datasetPosts.push(event.postDataJSON());
  });
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.continue();
    external.push(route.request().url());
    return route.abort();
  });

  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const press = async (name: string) => {
    await expect(button(name)).toBeEnabled();
    await button(name).press("Enter");
  };
  const source = page.getByRole("combobox", { name: "Source type", exact: true });
  const name = page.getByRole("textbox", { name: "Name", exact: true });
  const sources = page.getByRole("list", { name: "Sources in reading order" });
  const uploadInput = page.getByLabel("Choose files", { exact: true });
  const responseFor = (path: string, method = "POST") => page.waitForResponse(response =>
    new URL(response.url()).pathname === path && response.request().method() === method);
  const dataset = async (id: string) => (await request.get(`/api/datasets/${id}`)).json();
  const variants = async (label: string, check: () => Promise<void>) => {
    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 900 });
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
      await page.evaluate(() => window.scrollTo(0, 0));
      await check();
      await expect(page.locator("vite-error-overlay")).toHaveCount(0);
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
      await page.screenshot({ path: info.outputPath(`${label}-${width}-${theme.toLowerCase()}.png`), fullPage: true });
    }
  };

  await page.setViewportSize({ width: 390, height: 900 });
  // The front door: one start action, in the first screen at 390 px, opens the guided
  // course; its do-it step opens Datasets with the built-in sample chosen (changed on
  // purpose from pressing Try the built-in sample, then from a Start here link straight to Datasets).
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/start");
  await expect(page.getByRole("heading", { name: "Start here", level: 1 })).toBeVisible();
  const start = page.getByRole("main").getByRole("link", { name: "Take the guided course", exact: true });
  await expect(start).toBeInViewport();
  await start.press("Enter");
  await expect(page.getByRole("heading", { name: "A model reads pieces, not words", level: 2 })).toBeFocused();
  await page.goto("/courses/how-a-language-model-writes/text-to-tokens?step=3");
  await page.getByRole("main").getByRole("link", { name: "Open Datasets with the sample chosen", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "Datasets", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "New dataset", exact: true })).toBeFocused();
  await expect(page.getByRole("link", { name: "Start with a tiny model", exact: true })).toHaveAttribute("href", "/tiny-laboratory");
  await variants("sample", async () => {
    await expect(source).toHaveValue("sample");
    await expect(name).toHaveValue("My first dataset");
    await expect(sources.getByText("Built-in sample", { exact: true })).toBeVisible();
    await expect(button("Make dataset")).toBeEnabled();
  });
  expect(datasetPosts).toEqual([]);
  await press("Cancel");
  await page.evaluate(() => window.scrollTo(0, 0));
  await expect(button("Try the built-in sample")).toBeInViewport();
  await press("New dataset");
  await expect(source).toHaveValue("folder");
  await expect(name).toHaveValue("");
  await expect(sources).toHaveCount(0);
  expect(datasetPosts).toEqual([]);
  await press("Cancel");
  await press("Try the built-in sample");
  const sampleReply = responseFor("/api/datasets");
  await press("Make dataset");
  const sample = await (await sampleReply).json();
  await expect.poll(async () => (await dataset(sample.id)).status).toBe("ready");
  expect(datasetPosts).toEqual([expect.objectContaining({ name: "My first dataset", sources: [{ type: "sample" }] })]);
  await page.getByRole("link", { name: "My first dataset", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "Training and validation", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Read the saved text", exact: true })).toHaveAttribute("href", `/datasets/${sample.id}?view=data`);
  await expect(page.getByRole("link", { name: "Make a tokeniser from it", exact: true })).toHaveAttribute("href", `/tokenisers?dataset=${sample.id}`);

  await page.goto("/datasets?new=upload");
  const lifetime = page.getByText("Uploads are temporary.", { exact: true });
  const checkLifetime = async () => {
    await expect(lifetime.first()).toBeVisible();
    await expect(page.getByText(/more than 24 hours since their last use/).first()).toBeVisible();
    await expect(page.getByText(/opening its ZIP preview refreshes that time/).first()).toBeVisible();
    await expect(page.getByText(/Viewing Storage or saved dataset records does not/).first()).toBeVisible();
    await expect(page.getByText(/A finished dataset keeps its own saved copies/).first()).toBeVisible();
  };
  await variants("upload-lifetime", async () => {
    await checkLifetime();
    await expect(page.getByText("From your file to a saved dataset", { exact: true })).toBeVisible();
    await expect(source).toHaveValue("upload");
  });
  const upload = async (filename: string, text: string) => {
    const reply = responseFor("/api/uploads");
    await uploadInput.setInputFiles({ name: filename, mimeType: "text/plain", buffer: Buffer.from(text) });
    const response = await reply;
    expect(response.ok()).toBeTruthy();
    return (await response.json()).id as string;
  };
  const retainedText = "The orchard has an apple tree. ".repeat(20);
  const missing = await upload("Old orchard note.txt", "An orchard note was here. ".repeat(20));
  const retained = await upload("Kept orchard note.txt", retainedText);
  await press("Add source");
  await name.fill("Orchard upload recovery");
  expect((await deleteThroughPreview(request, "upload", missing)).ok()).toBeTruthy();
  const failure = responseFor("/api/datasets");
  await press("Make dataset");
  const failed = await (await failure).json();
  expect(failed.error.code).toBe("upload_not_found");
  await variants("draft-recovery", async () => {
    await expect(page.getByRole("alert")).toContainText(missing);
    await expect(sources.getByText(missing, { exact: true })).toBeVisible();
    await expect(sources.getByText(retained, { exact: true })).toBeVisible();
    const steps = page.getByRole("list", { name: "Replace the missing upload" });
    const items = steps.getByRole("listitem");
    await expect(items).toHaveCount(4);
    await expect(items.nth(0)).toContainText("Match the temporary upload ID");
    await expect(items.nth(1)).toContainText("Remove only that source row");
    await expect(items.nth(2)).toContainText("Choose replacement files");
    await expect(items.nth(2)).toContainText("Add source");
    await expect(items.nth(3)).toContainText("Make dataset");
    await expect(button("Choose replacement files")).toBeEnabled();
  });
  await source.selectOption("text");
  await press("Remove Old orchard note.txt");
  expect(datasetPosts).toHaveLength(2);
  await press("Choose replacement files");
  await expect(uploadInput).toBeFocused();
  await expect(name).toHaveValue("Orchard upload recovery");
  await expect(sources.getByText("Kept orchard note.txt", { exact: true })).toBeVisible();
  expect(datasetPosts).toHaveLength(2);
  const replacement = await upload("Re-imported orchard note.txt", "The orchard has a pear tree too. ".repeat(20));
  await press("Add source");
  const recoveredReply = responseFor("/api/datasets");
  await press("Make dataset");
  const recovered = await (await recoveredReply).json();
  await expect.poll(async () => (await dataset(recovered.id)).status).toBe("ready");
  expect(datasetPosts.at(-1)).toMatchObject({ sources: [{ type: "upload", id: retained }, { type: "upload", id: replacement }] });

  expect((await deleteThroughPreview(request, "upload", retained)).ok()).toBeTruthy();
  await page.goto(`/datasets/${recovered.id}?view=data`);
  await expect(page.getByLabel("Saved text on this page")).toContainText("The orchard has an apple tree.");

  const reply = await request.post("/api/uploads", { multipart: {
    // PDF extraction always runs as a background build. These authored bytes fail decoding.
    file: { name: "Unreadable training note.pdf", mimeType: "application/pdf", buffer: Buffer.from("%PDF-1.4\nNo document records\n") },
  } });
  expect(reply.ok()).toBeTruthy();
  const unreadableUpload = (await reply.json()).id;
  const failedBuild = await request.post("/api/datasets", { data: {
    name: "Unreadable training note", sources: [{ type: "upload", id: unreadableUpload }], private: false,
  } });
  expect(failedBuild.ok()).toBeTruthy();
  const failedId = (await failedBuild.json()).id;
  await expect.poll(async () => (await dataset(failedId)).status).toBe("failed");
  expect((await deleteThroughPreview(request, "upload", unreadableUpload)).ok()).toBeTruthy();
  await page.goto(`/datasets/${failedId}`);
  await press("Retry build");
  const reimport = page.getByRole("link", { name: "Re-import source files", exact: true });
  await variants("build-recovery", async () => {
    await expect(reimport).toHaveAttribute("href", "/datasets?new=upload");
  });
  await reimport.press("Enter");
  await expect(source).toHaveValue("upload");
  await expect(uploadInput).toBeFocused();
  await press("Cancel");
  await press("Try the built-in sample");
  await expect(source).toHaveValue("sample");
  await expect(sources.getByText("Built-in sample", { exact: true })).toBeVisible();
  await press("Cancel");
  await press("New dataset");
  await expect(source).toHaveValue("folder");
  await expect(name).toHaveValue("");
  await expect(sources).toHaveCount(0);
  expect(datasetPosts).toHaveLength(3);

  await page.goto("/storage");
  await variants("storage-lifetime", checkLifetime);
  await page.goto("/resources");
  const references = [
    { title: "Transformer Explainer", url: "https://poloclub.github.io/transformer-explainer/", action: "Follow one example", path: "/learn/follow" },
    { title: "Dentro AI visualisations", url: "https://dentro.de/ai/visualizations/", action: "Follow one example", path: "/learn/follow" },
    { title: "Dentro next-token prediction", url: "https://dentro.de/ai/visualizations/next-word-prediction/graphic.html", action: "Chat and explain a reply", path: "/chat" },
    { title: "Brendan Bycroft’s LLM visualisation", url: "https://bbycroft.net/llm", action: "Tiny laboratory", path: "/tiny-laboratory" },
  ];
  const disclosure = (title: string) => page.getByRole("listitem").filter({
    has: page.getByRole("link", { name: title, exact: true }),
  });
  for (const reference of references) await disclosure(reference.title).locator("summary").press("Enter");
  await variants("references", async () => {
    for (const { title, url, action, path } of references) {
      const card = disclosure(title);
      const externalLink = card.getByRole("link", { name: title, exact: true });
      await expect(externalLink).toHaveAttribute("href", url);
      await expect(externalLink).toHaveAttribute("target", "_blank");
      await expect(card.getByText("Evidence:", { exact: true })).toBeVisible();
      await expect(card.getByRole("link", { name: `Try in Model lab: ${action}`, exact: true })).toHaveAttribute("href", path);
    }
  });
  expect(external).toEqual([]);
  for (const { title, url, action, path } of references) {
    const card = disclosure(title);
    const local = card.getByRole("link", { name: `Try in Model lab: ${action}`, exact: true });
    if (!await local.isVisible()) await card.locator("summary").press("Enter");
    const popup = page.waitForEvent("popup");
    await card.getByRole("link", { name: title, exact: true }).press("Enter");
    await expect.poll(() => external.at(-1)).toBe(url);
    await (await popup).close();
    await local.press("Enter");
    await expect(page).toHaveURL(new URL(path, origin).href);
    await page.goto("/resources");
  }
  expect(external).toEqual(references.map(reference => reference.url));
  expect(errors).toEqual([]);
});
