import { createHash } from "node:crypto";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { expect, test, type Locator, type Page, type TestInfo } from "@playwright/test";
import type { PassageRow, Summary } from "../web/src/features/embeddings/api";
import type { InspectReceipt, RankReceipt, ReplayReceipt } from "../web/src/features/embeddings/scratchApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const api = "/api/embeddings/bundles";
const trainingQuestion = "When should we put the seedlings outdoors?";
const finalQuestion = "What colour key opens the reserve cabinet?";
const note = {
  seedlings: "Set seed trays outside only once the overnight frost has ended.",
  bicycles: "Pump the bicycle tyres before cycling on gravel.",
  cabinet: "Use the blue key to open the reserve cabinet.",
  river: "Record river depth beside the footbridge on Mondays.",
};

async function posted<T>(page: Page, button: Locator, path: string): Promise<T> {
  await expect(button).toBeEnabled();
  const response = page.waitForResponse(item => new URL(item.url()).pathname === path && item.request().method() === "POST");
  await button.press("Enter");
  const received = await response;
  expect(received.ok(), `${path}: ${received.status()} ${received.ok() ? "" : await received.text()}`).toBeTruthy();
  return received.json() as Promise<T>;
}

async function capture(page: Page, shown: Locator, info: TestInfo, variant: string) {
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 844 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      if (variant === "grades") {
        await expect.poll(() => shown.evaluate(table => table.scrollWidth - table.parentElement!.clientWidth)).toBeLessThanOrEqual(1);
      }
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await (variant === "grades" ? shown.locator("..") : shown).screenshot({ path: info.outputPath(`own-documents-${variant}-${width}-${theme.toLowerCase()}.png`), animations: "disabled",
          style: ".shell__header { position: static !important; }" });
      }
    }
  }
  await page.setViewportSize({ width: 1440, height: 844 });
}

test("follows a private Markdown passage into training and a held-back rank back to its exact score", async ({ page, request, baseURL }, info) => {
  test.setTimeout(80_000);
  page.setDefaultTimeout(12_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  const mutations: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  page.on("request", item => {
    const href = new URL(item.url());
    if (href.origin !== origin) errors.push(href.origin);
    if (href.pathname.startsWith("/api/") && item.method() === "POST") mutations.push(href.pathname);
  });
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());

  const sourceFolder = await mkdtemp(join(tmpdir(), "modellab-embedding-notes-"));
  try {
    for (const [relative, heading, text] of [
      ["train/garden/seedlings.md", "Moving seedlings", note.seedlings],
      ["train/transport/bicycles.md", "Bicycle tyres", note.bicycles],
      ["final/supplies/cabinet.md", "Reserve cabinet", note.cabinet],
      ["final/measurements/river.md", "River log", note.river],
    ] as const) {
      const path = join(sourceFolder, relative);
      await mkdir(dirname(path), { recursive: true });
      await writeFile(path, `# ${heading}\n\n${text}\n`);
    }
    await page.setViewportSize({ width: 1440, height: 844 });
    await page.goto("/embeddings");
    await page.getByRole("button", { name: "Use my own documents" }).press("Enter");
    await expect(page.getByRole("button", { name: "Prepare a local folder", exact: true })).toBeFocused();
    await page.keyboard.press("Enter");
    await page.getByRole("textbox", { name: "Folder on the lab machine", exact: true }).fill(sourceFolder);
    await page.getByRole("button", { name: "Preview chunks", exact: true }).press("Enter");
    const preview = page.getByRole("region", { name: "Prepared passage preview" });
    await expect(preview).toContainText("4 passages from 4 sources · 0 proposed questions · 0 judgements");
    const prepared = await posted<Summary>(page, page.getByRole("button", { name: "Save corpus", exact: true }), api + "/prepare");
    expect(prepared.counts.eligible_training_queries).toBe(0);
    await expect(page).toHaveURL(`/embeddings/${prepared.bundle_id}`);
    await expect(page.getByText(/No saved questions or grades/)).toBeVisible();
    await page.getByRole("button", { name: "Moving seedlings" }).press("Enter");
    // A local corpus is private: the server sends a passage in full only after the agreement (lab-ynf).
    const agree = page.getByRole("checkbox", { name: "Show this private corpus's passages in full on this screen.", exact: true });
    await expect(agree).toBeFocused();
    await page.keyboard.press("Space");
    await expect(page.getByRole("region", { name: "Passage inspector" }).locator("mark")).toHaveText(note.seedlings);
    const readiness = page.getByRole("region", { name: "What these saved passages can do" });
    await readiness.getByText("Search with an existing model or train a GPT", { exact: true }).press("Enter");
    await expect(readiness.getByText(/verified local MiniLM/)).toBeVisible();
    await expect(readiness.getByText(/predict the next/)).toBeVisible();
    await capture(page, readiness, info, "prepared");
    const { items } = await (await request.get(`${api}/${prepared.bundle_id}/passages`)).json() as { items: PassageRow[] };
    const grades = [
      ["seedlings-outdoors", trainingQuestion, "train", "garden", "train_example", "Moving seedlings", "Bicycle tyres"],
      ["reserve-key", finalQuestion, "final", "supplies", "evaluation", "Reserve cabinet", "River log"],
    ] as const;
    const evidence = { kind: "independent_human", label: "Hand-graded browser fixture", note: null };
    const labels = [{ type: "labels", version: 1, base_bundle_id: prepared.bundle_id, corpus_id: prepared.corpus_id },
      ...grades.flatMap(([id, text, split, family_id, use, answer, unrelated]) => {
        const passages = items.filter(item => item.split === split);
        const inventory = createHash("sha256").update(JSON.stringify({
          passage_ids: passages.map(item => item.id).sort(), type: "inventory", version: 1,
        })).digest("hex");
        return [{ type: "query", version: 1, id, text, family_id, split, use, corpus_id: prepared.corpus_id,
          inventory: "split", inventory_sha256: inventory, coverage: "complete", answer_status: "known_answer", answer_source: null },
        { type: "judgement", query_id: id, query_version: 1, passage_id: passages.find(item => item.heading_path[0] === answer)!.id, grade: 3, source: evidence },
        { type: "judgement", query_id: id, query_version: 1, passage_id: passages.find(item => item.heading_path[0] === unrelated)!.id, grade: 0, source: evidence }];
      }),
    ];
    const mutationsBeforeImport = mutations.length;
    await page.getByRole("link", { name: "Import questions and grades" }).press("Enter");
    await expect(page.getByLabel("JSONL file", { exact: true })).toBeFocused();
    await expect(page.getByRole("link", { name: "Back to this saved corpus" })).toHaveAttribute("href", `/embeddings/${prepared.bundle_id}`);
    expect(mutations).toHaveLength(mutationsBeforeImport);
    await page.getByLabel("JSONL file", { exact: true }).setInputFiles({ name: "my-grades.jsonl", mimeType: "application/x-ndjson",
      buffer: Buffer.from(labels.map(line => JSON.stringify(line)).join("\n") + "\n") });
    const labelled = await posted<Summary>(page, page.getByRole("button", { name: "Import selected file", exact: true }), api + "/import-jsonl");
    expect(labelled.private).toBe(true);
    expect(labelled.bundle_id).not.toBe(prepared.bundle_id);
    expect(labelled.corpus_id).toBe(prepared.corpus_id);
    expect(labelled.counts.eligible_training_queries).toBe(1);
    await page.getByRole("link", { name: "Train an embedding model from scratch" }).press("Enter");
    await expect(page.getByRole("combobox", { name: "Saved corpus" })).toHaveValue(labelled.bundle_id);
    const train = page.getByRole("region", { name: "Train an embedding model from scratch" });
    const table = train.getByRole("table", { name: "Passages and grades for this training question" });
    await expect(table.getByRole("row", { name: /Moving seedlings/ })).toContainText(note.seedlings);
    await expect(table.getByRole("row", { name: /Moving seedlings/ })).toContainText("3 · Direct answer");
    await expect(table.getByRole("row", { name: /Bicycle tyres/ })).toContainText("0 · Irrelevant");
    await expect(train.getByRole("figure", { name: "How the technician finds a passage" })).toHaveCount(0);
    await expect(table.getByRole("row", { name: /Bicycle tyres/ })).toContainText("Reviewed unrelated passage");
    await capture(page, table, info, "grades");
    await train.getByText("Training settings", { exact: true }).press("Enter");
    await train.getByLabel("Updates", { exact: true }).fill("2");
    await train.getByLabel("Checkpoint interval", { exact: true }).fill("1");
    const run = await posted<{ id: string; config: { pair_bundle_id: string } }>(page,
      train.getByRole("button", { name: "Start encoder training", exact: true }), "/api/runs");
    expect(run.config.pair_bundle_id).toBe(labelled.bundle_id);
    await expect(page).toHaveURL(`/runs/${run.id}`);
    await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json() as { status: string }).status).toBe("finished");
    const runApi = `/api/runs/${run.id}/embedding`;
    await page.getByRole("link", { name: "Inspect encoder at update 0" }).press("Enter");
    const consent = page.getByRole("checkbox", { name: "Use this private model" });
    await expect(page.getByRole("button", { name: "Inspect saved weights", exact: true })).toHaveCount(0);
    await consent.press("Space");
    await page.getByRole("combobox", { name: "Question to inspect", exact: true }).selectOption({ label: trainingQuestion });
    await page.getByRole("combobox", { name: "Comparison input kind", exact: true }).selectOption("passage");
    await page.getByRole("combobox", { name: "Comparison passage", exact: true }).selectOption({ label: "Moving seedlings · Train" });
    const initial = await posted<InspectReceipt>(page, page.getByRole("button", { name: "Inspect saved weights", exact: true }), runApi + "/inspect");
    expect([initial.input.text, initial.against?.text, initial.step]).toEqual([trainingQuestion, note.seedlings, 0]);
    expect(initial.input.trace.vectors[0]).toHaveLength(32);
    await page.getByText("Replay the next update", { exact: true }).press("Enter");
    const replay = await posted<ReplayReceipt>(page, page.getByRole("button", { name: "Replay saved update", exact: true }), runApi + "/next-update");
    expect(replay.standard.trace.batch.query_ids).toEqual(["seedlings-outdoors"]);
    expect(replay.standard.trace.batch.positive_mask.flat().filter(Boolean)).toHaveLength(1);
    expect(replay.standard.trace.batch.allowed_mask.flat().filter(Boolean)).toHaveLength(2);
    expect(replay.standard.trace.coordinate.before).not.toBe(replay.standard.trace.coordinate.after);
    await expect(page.getByRole("region", { name: "Measured next update" })).toContainText("Replay complete");

    await page.getByRole("navigation", { name: "Embeddings stages" }).getByRole("link", { name: "Evaluate" }).press("Enter");
    const evaluateConsent = page.getByRole("region", { name: "Saved embedding model evaluation" })
      .getByRole("checkbox", { name: "Use this private model" });
    await expect(evaluateConsent).toBeVisible();
    if (!await evaluateConsent.isChecked()) await evaluateConsent.press("Space");
    await expect(evaluateConsent).toBeChecked();
    await page.getByRole("combobox", { name: "Later saved update", exact: true }).selectOption("2");
    await page.getByRole("combobox", { name: "Question split", exact: true }).selectOption("final");
    await page.getByRole("combobox", { name: "Saved evaluation question", exact: true }).selectOption({ label: finalQuestion });
    const ranks = await posted<RankReceipt>(page, page.getByRole("button", { name: "Compare saved ranks", exact: true }), runApi + "/evaluate");
    expect(ranks.held_back).toBe(true);
    expect([ranks.inventory_count, ranks.judged_count, ranks.known_answer_count]).toEqual([2, 2, 1]);
    expect(ranks.later.rows.every(row => !row.seen_in_update)).toBeTruthy();
    const answer = ranks.later.rows.find(row => row.grade === 3)!;
    expect(answer.cosine).not.toBeNull();
    const comparison = page.getByRole("region", { name: "Measured rank comparison" });
    await expect(comparison.getByRole("heading", { name: finalQuestion })).toBeFocused();
    await comparison.getByRole("button", { name: "Read passage: Reserve cabinet" }).press("Enter");
    // The passage is read in full only with the corpus's own agreement, asked here too; once it
    // is given the passage replaces the question.
    await comparison.getByRole("checkbox", { name: "Show this private corpus's passages in full on this screen.", exact: true }).press("Space");
    await expect(comparison.getByRole("region", { name: "Passage inspector" }).locator("mark")).toHaveText(note.cabinet);
    const link = comparison.getByRole("link", { name: "Inspect this score at update 2" });
    await capture(page, comparison.getByRole("region", { name: "Same passages at two saved updates" }), info, "ranks");
    await capture(page, link.locator(".."), info, "rank-to-vector");
    const startCount = mutations.length;
    await link.press("Enter");
    await expect(page).toHaveURL(`/embeddings/inspect?run=${run.id}&step=2`);
    await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("2");
    await expect(consent).toBeVisible();
    if (!await consent.isChecked()) await consent.press("Space");
    await expect(consent).toBeChecked();
    await expect(page.getByRole("combobox", { name: "Question to inspect", exact: true })).toHaveValue(ranks.query.id);
    await expect(page.getByRole("combobox", { name: "Comparison passage", exact: true })).toHaveValue(answer.passage_id);
    expect(mutations).toHaveLength(startCount);
    const examined = await posted<InspectReceipt>(page, page.getByRole("button", { name: "Inspect saved weights", exact: true }), runApi + "/inspect");
    expect([examined.step, examined.revision, examined.input.id, examined.against?.id]).toEqual([2, ranks.later.revision, ranks.query.id, answer.passage_id]);
    const measured = page.getByRole("region", { name: "Measured encoder calculation" });
    await expect(measured.getByRole("heading", { name: "Measured calculation from update 2" })).toBeFocused();
    expect(examined.similarity?.cosine).toBeCloseTo(answer.cosine!, 6);
    const passageVector = examined.against?.trace.vectors[0] ?? [];
    expect(passageVector).toHaveLength(32);
    const dotProduct = examined.input.trace.vectors[0]!.reduce((sum, value, index) => sum + value * passageVector[index]!, 0);
    expect(dotProduct).toBeCloseTo(answer.cosine!, 6);
    await capture(page, measured.getByRole("region", { name: "Full 32-coordinate vectors" }), info, "vectors");
    expect(mutations.filter(path => path === "/api/runs")).toHaveLength(1);
    expect(errors).toEqual([]);
    info.annotations.push({ type: "measured", description: JSON.stringify({ rank: answer.rank, cosine: answer.cosine, dotProduct,
      replayBefore: replay.standard.trace.coordinate.before, replayAfter: replay.standard.trace.coordinate.after }) });
  } finally {
    await rm(sourceFolder, { recursive: true, force: true });
  }
});
