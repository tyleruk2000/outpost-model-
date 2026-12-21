import { writeFileSync } from "node:fs";
import { expect, test } from "@playwright/test";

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
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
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
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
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
