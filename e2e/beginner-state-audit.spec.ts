import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";
import { deleteThroughPreview } from "./shared-deletion";

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("separates a downloads outage from the task board and recovers by keyboard", async ({ context, page, baseURL }, info) => {
  const origin = new URL(baseURL!).origin;
  const writes: string[] = [];
  const outside: string[] = [];
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    outside.push(url.origin);
    return route.abort("blockedbyclient");
  });
  page.on("request", request => {
    if (!["GET", "HEAD"].includes(request.method())) writes.push(request.method() + " " + new URL(request.url()).pathname);
  });
  let release!: () => void;
  const held = new Promise<void>(done => { release = done; });
  let unavailable = true;
  await page.route("**/api/downloads", async route => {
    if (!unavailable) return route.fallback();
    await held;
    await route.fulfill({ status: 503, json: { error: {
      code: "download_service_unavailable", message: "The download list is temporarily unavailable.",
      hint: "Try reading the list again.",
    } } });
  });

  await page.setViewportSize({ width: 390, height: 844 });
  const requested = page.waitForRequest(request => new URL(request.url()).pathname === "/api/downloads");
  await page.goto("/downloads");
  await requested;
  await expect(page.getByText("Loading downloads…", { exact: true })).toBeVisible();
  expect((await page.getByText("Loading downloads…", { exact: true }).boundingBox())!.y).toBeLessThan(844);
  await expect(page.getByRole("heading", { name: "No tasks under way" })).toBeVisible();
  release();
  const failure = page.getByRole("alert");
  await expect(failure).toContainText("The download list is temporarily unavailable.");
  await expect(failure).toContainText("Try reading the list again.");
  expect((await failure.boundingBox())!.y).toBeLessThan(844);
  await noPageOverflow(page, 390);
  await page.screenshot({ path: info.outputPath("downloads-separate-outage-390.png"), animations: "disabled" });
  unavailable = false;
  await failure.getByRole("button", { name: "Try again", exact: true }).press("Enter");
  await expect(page.getByText("No dataset file is downloading or waiting to download.")).toBeVisible();
  await expect(page.getByRole("heading", { name: "No tasks under way" })).toBeVisible();
  expect(writes).toEqual([]);
  expect(outside).toEqual([]);
});

test("keeps the coding exercise editable when the runner is unavailable or cleaning up", async ({ page }, info) => {
  const execution: string[] = [];
  page.on("request", request => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith("/api/coding-runner/") && request.method() !== "GET") execution.push(path);
  });
  let cleanup = false;
  await page.route("**/api/coding-runner/status", route => route.fulfill({ json: {
    enabled: true, reachable: cleanup, cleanup_pending: cleanup,
  } }));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/coding-laboratory");
  await expect(page.getByText("The runner is unavailable. Your edits are still here.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run Python", exact: true })).toHaveCount(0);
  await page.getByLabel("Open Python file", { exact: true }).setInputFiles({
    name: "audited_signal.py", mimeType: "text/plain", buffer: Buffer.from("print('authored signal')\n"),
  });
  const editor = page.getByRole("textbox", { name: "Experiment Python source", exact: true });
  await expect(editor).toContainText("authored signal");
  cleanup = true;
  await page.getByRole("button", { name: "Check runner" }).press("Enter");
  await expect(page.getByText(/The runner cannot yet confirm that its previous Python workspace/)).toBeVisible();
  await expect(editor).toContainText("authored signal");
  await expect(page.getByRole("button", { name: "Debug Python", exact: true })).toHaveCount(0);
  await noPageOverflow(page, 390);
  await page.screenshot({ path: info.outputPath("coding-editor-cleanup-390.png"), animations: "disabled" });
  expect(execution).toEqual([]);
});

test("returns from missing downloads, local source links and unknown application addresses", async ({ page }, info) => {
  await page.goto("/downloads/000000000000");
  await expect(page.getByRole("heading", { name: "Download not found" })).toBeVisible();
  await page.getByRole("link", { name: "All downloads and tasks" }).press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: "Downloads and tasks" })).toBeVisible();

  await page.goto("/guides/source/server/modellab/model/gpt.py#L999999");
  await expect(page.getByText("That source line or section is unavailable in this version.")).toBeVisible();
  await expect(page.getByRole("heading", { level: 1, name: "gpt.py" })).toBeVisible();
  await page.goto("/guides/source/audited-missing.py");
  await expect(page.getByRole("heading", { name: "Source unavailable" })).toBeVisible();

  await page.goto("/knowledge/audit/missing");
  await expect(page.getByRole("heading", { name: "Unknown knowledge-base page" })).toBeVisible();
  await page.getByRole("link", { name: "Open knowledge-base lab" }).press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: "Knowledge-base lab" })).toBeVisible();
  await page.goto("/audit/missing");
  await expect(page.getByRole("heading", { name: "There is no page here" })).toBeVisible();
  await page.getByRole("link", { name: "Go to datasets" }).press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: "Datasets" })).toBeVisible();

  const unknownTails = [];
  for (const feature of ["datasets", "tokenisers", "runs", "train", "explore", "chat"]) {
    const address = `/${feature}/audit/missing`;
    await page.goto(address);
    await expect(page.getByRole("navigation", { name: "Main", exact: true })).toBeVisible();
    const main = page.getByRole("main");
    await expect(main.getByText(/^Loading /)).toHaveCount(0);
    unknownTails.push({ address, headings: await main.getByRole("heading", { level: 1 }).allTextContents() });
    if (["datasets", "tokenisers", "runs"].includes(feature)) {
      await expect(main.getByRole("heading", { level: 1, name: "Not found" })).toBeVisible();
      await main.getByRole("link", { name: `Back to ${feature}` }).press("Enter");
      await expect(page).toHaveURL(new RegExp(`/${feature}$`));
      await expect(main.getByRole("heading", { level: 1 })).toBeVisible();
    }
  }
  const diagnostic = info.outputPath("unknown-nested-addresses.json");
  writeFileSync(diagnostic, JSON.stringify(unknownTails, null, 2) + "\n");
  await info.attach("unknown nested addresses", { path: diagnostic, contentType: "application/json" });
});

test("offers real chooser links for missing Run, Experiment and invalid Knowledge work", async ({ page }, info) => {
  const writes: string[] = [];
  const reads: string[] = [];
  page.on("request", request => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "GET") reads.push(path);
    else if (path.startsWith("/api/")) writes.push(path);
  });
  const id = "000000000000";
  const main = page.getByRole("main");
  for (const { path, label, next, title } of [
    { path: "/runs/" + id, label: "Back to every run", next: "/runs", title: "Runs" },
    { path: "/experiments/" + id, label: "Browse guided experiments", next: "/train/experiments", title: "Train" },
  ]) {
    const unavailable = page.waitForResponse(response => new URL(response.url()).pathname === "/api" + path);
    await page.goto(path);
    expect((await unavailable).status()).toBe(404);
    await expect(main.getByRole("alert")).toContainText(id);
    await expect(main.getByRole("button", { name: "Try again", exact: true })).toHaveCount(0);
    await main.getByRole("link", { name: label, exact: true }).press("Enter");
    await expect(page).toHaveURL(new RegExp(next + "$"));
    await expect(main.getByRole("heading", { name: title, exact: true, level: 1 })).toBeVisible();
    expect(reads.filter(read => read === "/api" + path)).toHaveLength(1);
  }

  await page.goto("/knowledge/work/invalid-work");
  await expect(main.getByRole("heading", { name: "Unknown work", exact: true })).toBeVisible();
  await main.getByRole("link", { name: "Open Downloads and tasks", exact: true }).press("Enter");
  await expect(page).toHaveURL(/\/downloads$/);
  await expect(main.getByRole("heading", { name: "Downloads and tasks", exact: true, level: 1 })).toBeVisible();
  expect(reads.filter(read => read.startsWith("/api/knowledge/work/"))).toEqual([]);
  expect(writes).toEqual([]);
  await info.attach("missing detail request paths", { body: JSON.stringify({ reads, writes }), contentType: "application/json" });
});

test("names what a dataset build's progress counts at each stage", async ({ page, request, baseURL }, info) => {
  // A real dataset on the lab's own server, shown as building; the progress events are a
  // stand-in for the lab's live event stream, so no download is made and nothing connects out.
  const made = await request.post("/api/datasets", { data: { name: "Progress label audit", sources: [{ type: "text", title: "Notes", text: "Record the reading before opening the valve." }] } });
  expect(made.ok(), await made.text()).toBe(true);
  const { id } = await made.json() as { id: string };
  const origin = new URL(baseURL!).origin;
  const outside: string[] = [];
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    outside.push(route.request().url());
    return route.abort("blockedbyclient");
  });
  await page.route(`**/api/datasets/${id}`, async route => {
    const real = await route.fetch();
    await route.fulfill({ response: real, json: { ...await real.json(), status: "building" } });
  });
  let event = {};
  let release = () => {};
  let shown = Promise.resolve();
  // The event is sent once the page is waiting for progress (an earlier one would reach no listener), and a
  // long retry keeps the stand-in stream from reopening (and clearing the shown progress) during the checks.
  await page.route("**/api/events", async route => {
    await shown;
    await route.fulfill({ status: 200, contentType: "text/event-stream",
      body: `retry: 3600000\n\ndata: ${JSON.stringify({ type: "dataset.progress", dataset_id: id, ...event })}\n\n` });
  });
  await page.setViewportSize({ width: 390, height: 844 });
  // What the server sends for each stage (server/modellab/datasets/builds.py and hub.py): bytes received, rows decoded, files read.
  for (const [stage, label, done, total, bar, text] of [
    ["download", "corpus.parquet", 512, 2048, "Bytes downloaded", "corpus.parquet · 512 of 2,048 bytes downloaded"],
    ["decode", "corpus.parquet", 3, 9, "Rows decoded", "corpus.parquet · 3 of 9 rows decoded"],
    ["read", "notes.txt", 1, 2, "Files read", "notes.txt · 1 of 2 files read"],
  ] as const) {
    event = { stage, label, done, total };
    shown = new Promise(done => { release = done; });
    await page.goto(`/datasets/${id}`);
    const progress = page.getByRole("region", { name: "Building the dataset" });
    await expect(progress).toContainText("Waiting for the next progress update.");
    release();
    await expect(progress.getByRole("progressbar", { name: bar, exact: true })).toHaveAttribute("aria-valuenow", String(done));
    await expect(progress).toContainText(text);
    await expect(progress).not.toContainText("Bytes read");
    await expect(progress).toContainText("when it is ready and its source can still be reached, this page offers Make a tokeniser from it.");
    await expect(page.getByRole("link", { name: "Make a tokeniser from it" })).toHaveCount(0);
    await noPageOverflow(page, 390, stage);
    await page.screenshot({ path: info.outputPath(`build-progress-${stage}-390.png`), animations: "disabled" });
  }
  await progressLinkByKeyboard(page);
  expect(outside).toEqual([]);
  expect((await deleteThroughPreview(request, "dataset", id)).ok()).toBe(true);
});

async function progressLinkByKeyboard(page: import("@playwright/test").Page) {
  const link = page.getByRole("region", { name: "Building the dataset" }).getByRole("link", { name: "Downloads and tasks" });
  for (let i = 0; i < 80 && !await link.evaluate(node => node === document.activeElement); i++) await page.keyboard.press("Tab");
  await expect(link).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1, name: "Downloads and tasks" })).toBeVisible();
}

test("says what a dataset whose linked folder is gone allows, on its page and in the tokeniser form", async ({ page, request }, info) => {
  // A real linked (read in place) dataset on a storage location; its folder is moved away, as an unplugged drive would be.
  const drive = info.outputPath("drive");
  mkdirSync(`${drive}/books`, { recursive: true });
  writeFileSync(`${drive}/books/tale.txt`, "A story worth learning, read where it is.\n".repeat(60));
  const place = await request.post("/api/storage/locations", { data: { name: "Audit shelf", path: drive } });
  expect(place.ok(), await place.text()).toBe(true);
  const made = await request.post("/api/datasets", { data: { name: "Shelf stories", sources: [
    { type: "folder", location_id: (await place.json()).id, path: "books", storage_mode: "in_place" }] } });
  expect(made.ok(), await made.text()).toBe(true);
  const { id } = await made.json() as { id: string };
  const locationId = (await place.json()).id as string;
  renameSync(`${drive}/books`, `${drive}/away`);
  try {
    const writes: string[] = [];
    page.on("request", outgoing => { if (!["GET", "HEAD"].includes(outgoing.method())) writes.push(outgoing.url()); });
    await page.setViewportSize({ width: 390, height: 844 });
    const main = page.getByRole("main");

    await page.goto(`/datasets/${id}`);
    await expect(main.getByText("Source unavailable", { exact: true })).toBeVisible();
    // Its dot is drawn in the warning colour, not the ready one.
    const dot = await main.getByText("Source unavailable", { exact: true }).evaluate(node => getComputedStyle(node, "::before").backgroundColor);
    const warn = await page.evaluate(() => { const probe = document.createElement("i"); probe.style.color = "var(--status-warn)"; document.body.append(probe); const colour = getComputedStyle(probe).color; probe.remove(); return colour; });
    expect(dot).toBe(warn);
    await expect(main.getByRole("status").filter({ hasText: "Source unavailable." })).toBeVisible();
    await expect(page.getByRole("link", { name: "Make a tokeniser from it" })).toHaveCount(0);
    await noPageOverflow(page, 390, "dataset page");
    await page.screenshot({ path: info.outputPath("dataset-source-unavailable-390.png"), animations: "disabled", fullPage: true });

    await page.goto(`/tokenisers?dataset=${id}`);
    const form = main.getByRole("region", { name: "New tokeniser" });
    await expect(form.getByRole("status").filter({ hasText: "Shelf stories cannot be used to make a tokeniser now: its source cannot be reached." })).toBeVisible();
    await expect(form).not.toContainText("ready to tokenise yet");
    // One note: not a second one saying again that no dataset can be used.
    await expect(form).not.toContainText("No dataset can be used to make a tokeniser now.");
    await expect(form).toContainText("Reconnect the original source drive or folder to use its dataset again.");
    await noPageOverflow(page, 390, "tokeniser form");
    await page.screenshot({ path: info.outputPath("tokeniser-form-source-unavailable-390.png"), animations: "disabled", fullPage: true });
    // By keyboard: from the form's heading to the dataset's own page.
    const back = form.getByRole("link", { name: "Shelf stories (Source unavailable)" });
    for (let i = 0; i < 40 && !await back.evaluate(node => node === document.activeElement); i++) await page.keyboard.press("Tab");
    await expect(back).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(new RegExp(`/datasets/${id}$`));

    // The folder is back: the dataset offers a tokeniser again.
    renameSync(`${drive}/away`, `${drive}/books`);
    await page.reload();
    await expect(page.getByRole("link", { name: "Make a tokeniser from it" })).toBeVisible();
    expect(writes).toEqual([]);
  } finally {
    expect((await deleteThroughPreview(request, "dataset", id)).ok()).toBe(true);
    expect((await request.delete(`/api/storage/locations/${locationId}`)).ok()).toBe(true);
    rmSync(drive, { recursive: true, force: true });
  }
});
