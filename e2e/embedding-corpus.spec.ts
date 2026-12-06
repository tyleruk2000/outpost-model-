import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test, type APIRequestContext, type Locator, type Page, type TestInfo } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const api = "/api/embeddings/bundles";
const primingQuestion = "How do I fill and prime the brine pump before powering it?";
const jamQuestion = "What colour lamp warns about a jam in CHART-116?";

async function disposableLab(request: APIRequestContext) {
  const system = await request.get("/api/system");
  expect(system.ok()).toBeTruthy();
  return assertDisposableDataDir((await system.json()).data_dir);
}

async function fitsPhone(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
}

async function capture(panel: Locator, info: TestInfo, name: string, style = "") {
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await panel.screenshot({ path: info.outputPath(`${name}.png`), animations: "disabled",
      style: `.shell__header { position: static !important; } ${style}` });
  }
}

async function beginFolder(page: Page, folder: string) {
  await page.goto("/embeddings");
  await page.getByRole("button", { name: "Use my own documents" }).press("Enter");
  await expect(page.getByRole("button", { name: "Prepare a local folder", exact: true })).toBeFocused();
  await page.keyboard.press("Enter");
  await page.getByRole("textbox", { name: "Folder on the lab machine", exact: true }).fill(folder);
}

async function publishFrom(page: Page, button: Locator, action: string) {
  const response = page.waitForResponse(result => result.url().endsWith(`${api}/${action}`));
  await button.press("Enter");
  const result = await response;
  expect(result.ok(), `${action} returned ${result.status()}: ${await result.text()}`).toBeTruthy();
  const summary = await result.json() as { bundle_id: string; corpus_id: string; private: boolean };
  await expect(page).toHaveURL(`/embeddings/${summary.bundle_id}`);
  return summary;
}

async function showGrades(page: Page, question: string) {
  await page.getByRole("button", { name: "Questions and grades" }).click();
  await page.getByRole("combobox", { name: "Saved question", exact: true }).selectOption({ label: question });
  const selected = page.getByRole("region", { name: question });
  await expect(selected).toBeVisible();
  return selected;
}

test("reaches own documents and both training routes from the first Embeddings view by keyboard", async ({ page, request, baseURL }, info) => {
  await disposableLab(request);
  const origin = new URL(baseURL!).origin;
  const writes: string[] = [];
  const outside: string[] = [];
  const errors: string[] = [];
  page.on("request", outgoing => {
    const url = new URL(outgoing.url());
    if (url.origin !== origin) outside.push(url.origin);
    if (url.pathname.startsWith("/api/") && !["GET", "HEAD"].includes(outgoing.method())) writes.push(url.pathname);
  });
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    const variant = `${width}-${theme.toLowerCase()}`;
    await page.setViewportSize({ width, height: 844 });
    await page.goto("/embeddings");
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    await page.evaluate(() => window.scrollTo(0, 0));
    const start = page.getByRole("region", { name: "Prepare a corpus" });
    const own = start.getByRole("button", { name: "Use my own documents" });
    const train = start.getByRole("link", { name: "Train an embedding model from scratch" });
    const adapt = start.getByRole("link", { name: "Adapt a pretrained embedding model" });
    for (const action of [start.getByRole("button", { name: "Open the field-station example", exact: true }), own, train, adapt]) {
      await expect(action).toBeInViewport({ ratio: 0.99 });
    }
    if (width === 390) await fitsPhone(page);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await page.screenshot({ path: info.outputPath(`embedding-entry-${variant}.png`), animations: "disabled" });
    }
    await capture(start, info, `embedding-actions-${variant}`);
    await own.press("Enter");
    await expect(own).toHaveAttribute("aria-expanded", "true");
    const local = page.getByRole("button", { name: "Prepare a local folder", exact: true });
    await expect(local).toBeFocused();
    await expect(local).toBeInViewport({ ratio: 0.99 });
    await expect(page.getByRole("button", { name: "Import JSONL", exact: true })).toBeVisible();
    await capture(page.getByRole("group", { name: "Preparation source" }).locator(".."), info, `embedding-sources-${variant}`);
    await page.keyboard.press("Enter");
    const folder = page.getByRole("textbox", { name: "Folder on the lab machine", exact: true });
    await folder.fill("/documents-draft");
    await page.getByText("Prepare or import your own corpus", { exact: true }).press("Enter");
    await expect(own).toHaveAttribute("aria-expanded", "false");
    await own.press("Space");
    await expect(local).toBeFocused();
    await expect(folder).toHaveValue("/documents-draft");
    if (width === 390) await fitsPhone(page);

    await train.press("Enter");
    await expect(page).toHaveURL("/train?kind=embedding");
    await expect(page.getByRole("combobox", { name: "Model kind", exact: true })).toHaveValue("embedding");
    await page.goBack();
    await adapt.press("Enter");
    await expect(page).toHaveURL("/train?kind=minilm");
    await expect(page.getByRole("combobox", { name: "Model kind", exact: true })).toHaveValue("minilm");
  }
  expect(writes).toEqual([]);
  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

test("follows the real field-station lookup, alternative answers and explicit no-answer", async ({ page, request, baseURL }, info) => {
  await disposableLab(request);
  const errors: string[] = [];
  const origin = new URL(baseURL!).origin;
  const writes: string[] = [];
  await page.route("**/*", route => {
    const requestUrl = new URL(route.request().url());
    if (requestUrl.origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${requestUrl.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("request", outgoing => {
    if (outgoing.method() === "POST" && outgoing.url().includes(api)) writes.push(outgoing.url());
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });

  await page.setViewportSize({ width: 1440, height: 1060 });
  await page.goto("/learn?lesson=build-a-real-document-assistant");
  await page.getByRole("link", { name: "Prepare a corpus for document search" }).press("Enter");
  await expect(page).toHaveTitle("Embeddings · Model lab");
  await expect(page.getByRole("heading", { name: "Prepare a corpus" })).toBeFocused();
  await expect(page.getByRole("link", { name: "Embeddings", exact: true })).toHaveAttribute("aria-current", "page");
  expect(writes).toEqual([]);
  await capture(page.getByRole("region", { name: "Prepare a corpus" }), info, "embedding-prepare-desktop");
  await page.getByRole("link", { name: "Read the preparation guide" }).press("Enter");
  await expect(page.getByRole("heading", { name: "Build a library you can test search against", level: 1 })).toBeVisible();
  await page.goBack();
  const example = await publishFrom(page, page.getByRole("button", { name: "Open the field-station example", exact: true }), "authored");
  await expect(page.getByRole("heading", { name: "Field-station example" })).toBeFocused();
  const lookup = page.getByRole("region", { name: "Exact code lookup" });
  const field = lookup.getByRole("textbox", { name: "Exact ID or passage ID", exact: true });
  const matches = lookup.getByRole("list", { name: "Exact lookup matches" });

  await lookup.getByRole("button", { name: "BRINE-410" }).press("Enter");
  await expect(field).toBeFocused();
  expect(writes).toHaveLength(1);
  await page.keyboard.press("Enter");
  await expect(matches.getByRole("listitem")).toHaveCount(2);
  await expect(matches).toContainText("Close the drain, pour 200 ml");
  await expect(matches).toContainText("Give the handle two turns by hand");
  await expect(matches).not.toContainText("BRINE-401");
  await matches.getByRole("button", { name: "Prime the brine pump" }).press("Enter");
  const inspector = lookup.getByRole("region", { name: "Passage inspector" });
  await expect(inspector.getByRole("heading")).toBeFocused();
  await expect(inspector.locator("mark")).toContainText("BRINE-410");
  await expect(inspector.getByText(/Retained UTF-8 byte ranges \[\d+, \d+\)/)).toBeVisible();
  await capture(lookup, info, "embedding-exact-desktop");
  await inspector.getByText("Byte ranges and source details").press("Enter");
  await expect(inspector.getByText(/pas_[a-f0-9]{64}/)).toBeVisible();
  await inspector.getByText("Byte ranges and source details").press("Enter");

  await lookup.getByRole("button", { name: "BRINE-401" }).press("Enter");
  await field.press("Enter");
  await expect(matches.getByRole("listitem")).toHaveCount(1);
  await expect(matches).toContainText("Leave its drain open");
  const selected = await showGrades(page, primingQuestion);
  const grades = selected.getByRole("list", { name: "Passage grades" });
  await expect(grades.getByText("3 · Direct answer", { exact: true })).toHaveCount(2);
  await expect(grades.getByText("1 · Related", { exact: true }).locator("..")).toBeVisible();
  await expect(grades.getByText(/Usable unrelated passage/).first()).toBeVisible();
  await expect(grades.getByRole("listitem").filter({ hasText: "BRINE-401" })).toContainText("1 · Related");
  await capture(selected, info, "embedding-grades-desktop",
    ".corpus-grade-rows > li:nth-child(n+5), .corpus-question > .button:last-child { display: none !important; }");
  await grades.getByRole("button", { name: "Before switching on" }).press("Enter");
  await expect(selected.getByRole("region", { name: "Passage inspector" }).locator("mark")).toContainText("BRINE-410");
  await selected.getByRole("button", { name: "Put this question in exact lookup" }).press("Enter");
  await expect(field).toHaveValue(primingQuestion);
  await expect(field).toBeFocused();
  await field.press("Enter");
  await expect(lookup.getByText("No exact matches", { exact: true })).toBeVisible();
  await expect(selected.getByText("Known answer", { exact: true })).toBeVisible();

  const jam = await showGrades(page, jamQuestion);
  await expect(jam.getByText("Declared no answer", { exact: true })).toBeVisible();
  await expect(jam.getByText(/Declaration source.*Authored teaching/)).toBeVisible();
  await jam.getByRole("button", { name: "Put CHART-116 in exact lookup" }).press("Enter");
  await field.press("Enter");
  await expect(matches.getByRole("listitem")).toHaveCount(2);
  await expect(matches.getByText(/Place damp CHART-116 slips/)).toBeVisible();
  await expect(jam.getByText("Declared no answer", { exact: true })).toBeVisible();

  for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
    await fitsPhone(page);
    await page.getByRole("button", { name: "Sources and passages" }).press("Enter");
    const sources = page.getByRole("region", { name: "Sources and passages" });
    await expect(sources.getByRole("figure", { name: "Passage counts by split" })).toContainText("Train7 passages");
    await sources.getByRole("combobox", { name: "Source family", exact: true }).selectOption("brine-pump");
    await sources.getByRole("combobox", { name: "Source file", exact: true }).selectOption({ label: "train/brine-pump/primer.md" });
    await sources.getByRole("button", { name: "Prime the brine pump" }).press("Enter");
    const selectedPassage = sources.getByRole("region", { name: "Passage inspector" });
    await selectedPassage.getByText("Byte ranges and source details").press("Enter");
    await fitsPhone(page);
    await capture(selectedPassage, info, `embedding-inspector-mobile-${theme.toLowerCase()}`);
  }

  await page.setViewportSize({ width: 1440, height: 1060 });
  const downloading = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export JSONL", exact: true }).press("Enter");
  const download = await downloading;
  expect(download.suggestedFilename()).toBe(`${example.bundle_id}.jsonl`);
  const exported = await request.post(`${api}/${example.bundle_id}/export`, { data: { confirm_private: false } });
  expect(exported.ok()).toBeTruthy();
  expect(await readFile((await download.path())!)).toEqual(await exported.body());
  await page.getByRole("link", { name: "All saved corpora" }).click();
  await page.getByText("Prepare or import your own corpus", { exact: true }).press("Enter");
  await page.getByRole("button", { name: "Import JSONL", exact: true }).press("Enter");
  await page.getByLabel("JSONL file", { exact: true }).setInputFiles({
    name: download.suggestedFilename(), mimeType: "application/x-ndjson", buffer: await exported.body(),
  });
  const imported = await publishFrom(page, page.getByRole("button", { name: "Import selected file", exact: true }), "import-jsonl");
  expect(imported).toMatchObject(example);
  expect(errors).toEqual([]);
});

test("previews a local source, imports sparse labels, refuses a stale save and resets only lab data", async ({ page, request, context, baseURL }, info) => {
  await disposableLab(request);
  const folder = await mkdtemp(join(tmpdir(), "modellab-embedding-input-"));
  const source = join(folder, "compass.md");
  const first = "Café 🧭 is the marker for POINT-605.";
  const second = 'Follow the trail around the stone. Inline text <img src="https://example.invalid/image.png"> stays literal.';
  let original = `# Café compass\n\n${first}\n\n> This line was skipped.\n\n${second}\n\n## Meadow log\n\n${"café meadow ".repeat(110)}`;
  const seen: string[] = [];
  const pageErrors: string[] = [];
  try {
    await writeFile(source, original);
    page.on("request", req => seen.push(req.url()));
    page.on("pageerror", error => pageErrors.push(error.message));
    await beginFolder(page, folder);
    await page.getByRole("button", { name: "Preview chunks", exact: true }).press("Enter");
    const proposed = page.getByRole("region", { name: "Prepared passage preview" });
    await expect(proposed.getByRole("heading", { name: "Proposed corpus" })).toBeVisible();
    const local = await publishFrom(page, page.getByRole("button", { name: "Save corpus", exact: true }), "prepare");
    expect(local.private).toBe(true);
    await expect(page.getByText(/No saved questions or grades/)).toBeVisible();
    const readiness = page.getByRole("region", { name: "What these saved passages can do" });
    await expect(readiness).toContainText("1 Train family");
    await expect(readiness.getByRole("link", { name: "Set up separate Train families" })).toBeVisible();
    const sources = page.getByRole("region", { name: "Sources and passages" });
    await sources.getByRole("button", { name: "Café compass", exact: true }).press("Enter");
    // A local corpus is private: the server sends a passage in full only after the agreement.
    const agree = sources.getByRole("checkbox", { name: "Show this private corpus's passages in full on this screen.", exact: true });
    await expect(agree).toBeFocused();
    await page.keyboard.press("Space");
    const inspector = sources.getByRole("region", { name: "Passage inspector" });
    await expect(inspector.locator("mark")).toHaveText([first, second]);
    await expect(inspector.getByLabel("Original excerpt with retained byte ranges")).toContainText("> This line was skipped.");
    await expect(inspector.locator("img")).toHaveCount(0);
    const firstStart = Buffer.byteLength("# Café compass\n\n");
    const secondStart = Buffer.byteLength(original.slice(0, original.indexOf(second)));
    await expect(inspector.getByText(`Retained UTF-8 byte ranges [${firstStart}, ${firstStart + Buffer.byteLength(first)}), [${secondStart}, ${secondStart + Buffer.byteLength(second)})`)).toBeVisible();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: "Dark", exact: true }).press("Enter");
    await fitsPhone(page);
    await capture(inspector, info, "embedding-unicode-mobile-dark");
    await page.setViewportSize({ width: 1440, height: 1060 });

    const recorded = await (await request.get(`${api}/${local.bundle_id}/passages`)).json() as { items: { id: string; heading_path: string[] }[] };
    const passageIds = recorded.items.map(item => item.id).sort();
    const candidates = await Promise.all(recorded.items.filter(item => item.heading_path.includes("Meadow log")).map(async item =>
      (await request.get(`${api}/${local.bundle_id}/passages/${item.id}?confirm_private=true`)).json() as Promise<{ id: string; text: string }>));
    const changing = candidates.find(passage => Buffer.byteLength(passage.text) > 512);
    expect(changing).toBeDefined();
    const inventory = createHash("sha256").update(JSON.stringify({ passage_ids: passageIds, type: "inventory", version: 1 })).digest("hex");
    const question = "What time is the fog check?";
    const labels = [
      { type: "labels", version: 1, base_bundle_id: local.bundle_id, corpus_id: local.corpus_id },
      { type: "query", version: 1, id: "fog-check", corpus_id: local.corpus_id, family_id: "local", split: "train",
        text: question, inventory: "all", inventory_sha256: inventory, coverage: "partial", answer_status: "undetermined", answer_source: null, use: "evaluation" },
      { type: "judgement", query_id: "fog-check", query_version: 1, passage_id: changing!.id, grade: 0,
        source: { kind: "independent_human", label: "Browser fixture supplied this grade", note: null } },
    ];
    await page.getByRole("link", { name: "All saved corpora" }).click();
    await page.getByText("Prepare or import your own corpus", { exact: true }).click();
    await page.getByRole("button", { name: "Import JSONL", exact: true }).click();
    await page.getByLabel("JSONL file", { exact: true }).setInputFiles({
      name: "field-labels.jsonl", mimeType: "application/x-ndjson",
      buffer: Buffer.from(labels.map(line => JSON.stringify(line)).join("\n") + "\n"),
    });
    const labelled = await publishFrom(page, page.getByRole("button", { name: "Import selected file", exact: true }), "import-jsonl");
    expect(labelled.private).toBe(true);
    expect(labelled.bundle_id).not.toBe(local.bundle_id);
    expect(labelled.corpus_id).toBe(local.corpus_id);
    const selected = await showGrades(page, question);
    await expect(selected.getByText("Answer not determined", { exact: true })).toBeVisible();
    await expect(selected.getByText("Partial coverage", { exact: true })).toBeVisible();
    await expect(selected.getByRole("list", { name: "Passage grades" }).getByText("Ungraded")).toHaveCount(passageIds.length - 1);
    await expect(selected.getByText(/Author-supplied independent human label · Browser fixture/)).toBeVisible();

    await page.getByRole("button", { name: "Export JSONL", exact: true }).press("Enter");
    const consent = page.getByRole("checkbox", { name: /includes source text, questions and judgements/ });
    await expect(consent).toBeFocused();
    const confirm = page.getByRole("button", { name: "Download private JSONL", exact: true });
    await expect(confirm).toBeDisabled();
    await consent.press("Space");
    const downloading = page.waitForEvent("download");
    const acknowledgement = page.waitForRequest(req => req.method() === "POST" && req.url().endsWith("/export"));
    await confirm.press("Enter");
    expect((await acknowledgement).postDataJSON()).toEqual({ confirm_private: true });
    expect((await downloading).suggestedFilename()).toBe(`${labelled.bundle_id}.jsonl`);
    await expect(page.getByRole("button", { name: "Export JSONL", exact: true })).toBeFocused();

    await page.getByRole("link", { name: "Compare with a new preparation" }).press("Enter");
    await expect(page.getByRole("combobox", { name: "Compare with a saved version", exact: true })).toHaveValue(labelled.bundle_id);
    await page.getByRole("textbox", { name: "Folder on the lab machine", exact: true }).fill(folder);
    const previewButton = page.getByRole("button", { name: "Preview chunks", exact: true });
    await previewButton.press("Enter");
    const save = page.getByRole("button", { name: "Save corpus", exact: true });
    await expect(save).toBeEnabled();
    const limit = page.getByRole("combobox", { name: "Maximum passage size", exact: true });
    await limit.selectOption("512");
    await expect(save).toHaveCount(0);
    await previewButton.press("Enter");
    await expect(proposed.getByText("Invalidated judgements").locator("..")).toContainText("1");
    await expect(proposed.getByText(/A changed corpus needs its own certified labels/)).toBeVisible();
    await capture(proposed, info, "embedding-boundary-preview");
    original += "\n\nA later observer recorded a new part of the route.\n";
    await writeFile(source, original);
    await save.press("Enter");
    await expect(page.getByRole("alert").filter({ hasText: "Source changed. Preview it again" })).toBeVisible();
    await expect(save).toBeDisabled();
    await previewButton.press("Enter");
    await expect(save).toBeEnabled();
    const updated = await publishFrom(page, save, "prepare");
    expect(updated.bundle_id).not.toBe(labelled.bundle_id);
    await expect(page.getByText(/No saved questions or grades/)).toBeVisible();
    expect((await request.get(`${api}/${labelled.bundle_id}`)).ok()).toBeTruthy();
    expect(seen.every(url => new URL(url).origin === new URL(baseURL!).origin)).toBeTruthy();
    expect(seen.every(url => !url.includes(folder) && !url.includes(encodeURIComponent(folder)) && !url.includes(encodeURIComponent(question)))).toBeTruthy();
    await expect.poll(() => page.evaluate(() => JSON.stringify(localStorage))).not.toContain(folder);

    await expect.poll(async () => (await (await request.get("/api/tasks")).json()).tasks).toEqual([]);
    const resetter = await context.newPage();
    await resetter.goto("/settings");
    const reset = resetter.getByRole("region", { name: "Delete lab data" });
    await reset.getByRole("button", { name: "Preview deletion", exact: true }).press("Enter");
    await expect(reset.getByText("Embedding corpora, copied source text, questions and grades")).toBeVisible();
    await reset.getByRole("textbox", { name: "Type DELETE MODEL LAB DATA to confirm", exact: true }).fill("DELETE MODEL LAB DATA");
    await disposableLab(request);
    const resetResponse = resetter.waitForResponse(response => new URL(response.url()).pathname === "/api/settings/reset" && response.request().method() === "POST");
    await reset.getByRole("button", { name: "Permanently delete lab data", exact: true }).press("Enter");
    const resetResult = await resetResponse;
    expect(resetResult.ok(), resetResult.ok() ? undefined : await resetResult.text()).toBeTruthy();
    await expect(page).toHaveURL("/settings");
    await page.goto(`/embeddings/${updated.bundle_id}`);
    await expect(page.getByRole("heading", { name: "Could not open this corpus" })).toBeFocused();
    await expect(page.getByRole("alert")).toContainText(/embedding_bundle_missing/);
    await page.getByRole("link", { name: "Return to saved corpora" }).press("Enter");
    await expect(page.getByText("No saved corpora yet")).toBeVisible();
    expect(await readFile(source, "utf8")).toBe(original);
    expect(pageErrors).toEqual([]);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});

test("explains the fixed pin and missing staging, then reads a verified stage if supplied", async ({ page, request, baseURL }, info) => {
  await disposableLab(request);
  const requests: string[] = [];
  page.on("request", request => requests.push(request.url()));
  await page.goto("/embeddings");
  await page.getByText("Prepare or import your own corpus", { exact: true }).press("Enter");
  await page.getByRole("button", { name: "Prepare from Outpost documentation", exact: true }).press("Enter");
  await expect(page.getByText("2ff2e7f16f9c621bedce2c154d15fdc171b2ce92")).toBeVisible();
  await expect(page.getByText("10 of 91 Markdown files · 34 heading sections")).toBeVisible();
  await expect(page.getByRole("textbox", { name: /folder on the lab machine/i })).toHaveCount(0);
  const preview = page.getByRole("button", { name: "Preview chunks", exact: true });
  await preview.press("Enter");
  await expect(page.getByRole("alert")).toContainText("embedding_outpost_not_staged");
  await expect(page.getByLabel("Terminal preparation command")).toHaveText(
    "uv run --project server --offline --no-sync python examples/embeddings/prepare.py --data-dir <lab-data-dir> stage-outpost --repo <trusted-local-checkout>");
  await expect(page.getByRole("button", { name: "Save corpus", exact: true })).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await fitsPhone(page);
  await capture(page.locator(".corpus-prepare"), info, "embedding-missing-stage");
  await page.setViewportSize({ width: 1440, height: 1060 });

  const approved = process.env.MODELLAB_E2E_EMBEDDING_STAGE;
  if (!approved) {
    info.annotations.push({ type: "stage", description: "Set MODELLAB_E2E_EMBEDDING_STAGE to a verified lab-owned stage to exercise the pinned counts." });
    return;
  }

  // Copy only the compiled lab stage into the suite's temporary data root.
  let staged = await disposableLab(request);
  for (const component of ["embedding_corpora", "staged"]) {
    staged = join(staged, component);
    await mkdir(staged, { recursive: true, mode: 0o700 });
    expect(await realpath(staged)).toBe(staged);
  }
  await cp(approved, join(staged, "outpost-docs"), { recursive: true, force: false, errorOnExist: true });
  await preview.press("Enter");
  const proposed = page.getByRole("region", { name: "Prepared passage preview" });
  await expect(proposed.getByText("48 passages from 10 sources · 34 proposed questions · 54 judgements")).toBeVisible();
  await expect(proposed.getByText(/uses a heading as a question about its section/)).toBeVisible();
  await proposed.getByText("Previewed families and exclusions").press("Enter");
  await expect(proposed.getByText("Candidate files excluded after review · 4")).toBeVisible();
  await proposed.getByText("Previewed families and exclusions").press("Enter");
  await capture(proposed, info, "embedding-pinned-preview");
  const chart = proposed.getByRole("figure", { name: "Passage counts by split" });
  await expect(chart.getByText("13 passages", { exact: true })).toBeVisible();
  await expect(chart.getByText("32 passages", { exact: true })).toBeVisible();
  await expect(chart.getByText("3 passages", { exact: true })).toBeVisible();
  const saved = await publishFrom(page, page.getByRole("button", { name: "Save corpus", exact: true }), "prepare");
  expect(saved.private).toBe(false);
  await expect(page.getByText("Weak labels from headings · 45 judgements")).toBeVisible();
  await expect(page.getByText("Reviewed labels · 9 judgements")).toBeVisible();
  await page.getByRole("combobox", { name: "Saved question", exact: true }).selectOption({ index: 1 });
  await expect(page.getByRole("list", { name: "Passage grades" }).getByText(/Weak labels from headings/).first()).toBeVisible();
  expect(requests.every(url => new URL(url).origin === new URL(baseURL!).origin)).toBeTruthy();
});
