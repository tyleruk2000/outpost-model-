import { cp, lstat, mkdir, realpath, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type APIRequestContext, type APIResponse, type Locator, type Page, type Response, type TestInfo } from "@playwright/test";
import type { PassageDetail } from "../web/src/features/embeddings/api";
import type { RankReceipt } from "../web/src/features/embeddings/scratchApi";
import type { JobStatus, PinnedEncoder, PromptPreview, SearchReceipt, Snapshot } from "../web/src/features/knowledge/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";
import { waitForRun } from "./helpers/records";

const corpusApi = "/api/embeddings/bundles";
const reading = (value: number) => Number(value.toPrecision(6)).toString();
const priming = "How do I fill and prime the brine pump before powering it?";
const jam = "What colour lamp warns about a jam in CHART-116?";

async function labRoot(request: APIRequestContext) {
  const response = await request.get("/api/system");
  expect(response.ok()).toBeTruthy();
  return assertDisposableDataDir((await response.json()).data_dir);
}

async function posted<T>(page: Page, button: Locator, path: string): Promise<T> {
  await expect(button).toBeEnabled();
  const response = page.waitForResponse(result => new URL(result.url()).pathname === path && result.request().method() === "POST", { timeout: 15_000 });
  await button.press("Enter");
  return checkedJson(await response);
}

async function checkedJson<T>(response: APIResponse | Response): Promise<T> {
  expect(response.ok(), `${response.url()}: ${response.status()} ${response.ok() ? "" : await response.text()}`).toBeTruthy();
  return (await response.json()) as T;
}

async function settledWork(request: APIRequestContext, path: "snapshots" | "searches", job: JobStatus) {
  let status = job;
  await expect.poll(async () => {
    status = await checkedJson<JobStatus>(await request.get(`/api/knowledge/work/${job.id}`));
    return status.state;
  }).toBe("complete");
  expect(status.result_id).toMatch(/^[a-f0-9]{32}$/);
  return request.get(`/api/knowledge/${path}/${status.result_id}`);
}

async function screenshot(panel: Locator, info: TestInfo, file: string) {
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await panel.screenshot({ path: info.outputPath(file + ".png"), animations: "disabled",
      style: ".shell__header { position: static !important; }" });
  }
}
async function fitsPhone(page: Page) {
  await noPageOverflow(page, 390);
}

interface RunReceipt { id: string; kind: string; status: string; checkpoints: number[]; config: {
  pair_bundle_id: string; embedding_input_evidence: { used_training_passages: number; vocab_size: number; eligible_training_queries: number };
}; total_steps: number }
const waitForTrainedRun = (request: APIRequestContext, id: string) => waitForRun<RunReceipt>(request, id, { timeout: 40_000 });

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("trains the real field-station encoder and follows one real vector, update and held-back ranking", async ({ page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  page.setDefaultTimeout(15_000);
  await labRoot(request);
  const errors: string[] = [];
  const apiReads: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("request", request => apiReads.push(new URL(request.url()).pathname));
  page.on("pageerror", error => errors.push(error.message));

  await page.setViewportSize({ width: 1440, height: 1060 });
  await page.goto("/embeddings");
  const bundle = await posted<{ bundle_id: string }>(page, page.getByRole("button", { name: "Open the field-station example", exact: true }), corpusApi + "/authored");
  await page.getByRole("link", { name: "Train an embedding model from scratch", exact: true }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Model kind", exact: true })).toHaveValue("embedding");
  await expect(page.getByRole("combobox", { name: "Saved corpus", exact: true })).toHaveValue(bundle.bundle_id);
  await expect(page.getByRole("heading", { name: "Train an embedding model from scratch" })).toBeVisible();
  const lesson = page.getByText("See the field-station example and how training works", { exact: true });
  await lesson.press("Enter");
  const searchFlow = page.getByRole("figure", { name: "How the technician finds a passage" });
  await expect(searchFlow).toContainText("The encoder supplies numbers for search. A separate model writes a reply.");
  await screenshot(searchFlow, info, "encoder-document-search-flow");
  await expect(page.getByText("3 eligible training questions")).toBeVisible();
  await expect(page.getByText(/Fitted on all 7 Train passages and 3 eligible Train questions/)).toBeVisible();
  expect(apiReads).not.toContain("/api/datasets");
  expect(apiReads).not.toContain("/api/tokenisers");
  const trainEvidence = page.getByRole("table", { name: "Passages and grades for this training question" });
  const primeEvidence = trainEvidence.getByRole("row", { name: /Prime the brine pump/ });
  await expect(primeEvidence.getByRole("link", { name: "Prime the brine pump" })).toBeVisible();
  await expect(primeEvidence).toContainText("pour 200 ml of clean brine into the priming cup");
  await expect(primeEvidence).toContainText("3 · Direct answer");
  await expect(primeEvidence).toContainText("Model lab field-station lesson v1");
  await page.getByText("Training settings", { exact: true }).press("Enter");
  // Use all three eligible authored questions in this verified first update.
  await page.getByLabel("Questions per update", { exact: true }).fill("3");
  await screenshot(page.getByRole("figure", { name: "What training does" }), info, "encoder-train-flow");
  const actual = await posted<RunReceipt>(page, page.getByRole("button", { name: /^(Start encoder training|Add encoder to the queue)$/ }), "/api/runs");
  expect(actual.kind).toBe("embedding");
  expect(actual.config.pair_bundle_id).toBe(bundle.bundle_id);
  expect(actual.config.embedding_input_evidence.eligible_training_queries).toBe(3);
  await expect(page).toHaveURL(`/runs/${actual.id}`);
  const run = await waitForTrainedRun(request, actual.id);
  expect(run.checkpoints).toEqual([0, 12, 24]);
  await expect(page.getByRole("heading", { name: "Contrastive batch loss", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Samples" })).toHaveCount(0);
  await expect(page.getByRole("link", { name: /Chat with step/ })).toHaveCount(0);

  await page.getByRole("link", { name: "Inspect encoder at update 0" }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("0");
  await page.getByRole("combobox", { name: "Question to inspect", exact: true }).selectOption({ label: priming });
  await page.getByRole("combobox", { name: "Comparison input kind", exact: true }).selectOption("passage");
  const passages = page.getByRole("combobox", { name: "Comparison passage", exact: true });
  await expect(passages).toBeEnabled();
  if (!(await passages.getByRole("option", { name: /Prime the brine pump/ }).count())) {
    await page.getByRole("button", { name: "Load more passages" }).press("Enter");
  }
  await passages.selectOption({ label: "Prime the brine pump · Train" });
  const passageId = await passages.inputValue();
  await page.getByRole("checkbox", { name: "Compare with padding up to 64 tokens", exact: true }).check();
  const api = `/api/runs/${actual.id}/embedding`;
  const observed = await posted<{
    step: number; revision: string; input: { mask: boolean[]; pieces: unknown[]; coordinate: { value: number };
      trace: { vectors: number[][]; attention: number[][][][]; query_positions: number[]; count: number[]; hidden: number[][][] } };
    against: { id: string; trace: { vectors: number[][] } };
    similarity: { contribution: number; cosine: number }; padding: { unpadded_count: number; padded_count: number; max_abs_difference: number; tolerance: number; within_tolerance: boolean };
    observation: { splits: { train: { success_at_3: { numerator: number; denominator: number } } } };
  }>(page, page.getByRole("button", { name: "Inspect saved weights", exact: true }), api + "/inspect");
  expect(observed.step).toBe(0);
  expect(observed.against.id).toBe(passageId);
  expect(observed.input.pieces).toHaveLength(64);
  expect(observed.input.mask.filter(Boolean)).toHaveLength(observed.padding.padded_count);
  expect(observed.padding.max_abs_difference).toBeLessThanOrEqual(observed.padding.tolerance);
  expect(observed.padding.within_tolerance).toBe(true);
  expect(observed.input.trace.vectors[0]).toHaveLength(32);
  const realDot = observed.input.trace.vectors[0]!.reduce((sum, value, i) => sum + value * observed.against.trace.vectors[0]![i]!, 0);
  expect(realDot).toBeCloseTo(observed.similarity.cosine, 6);
  expect(observed.input.trace.attention[0]![0]![0]!.slice(1).some(weight => weight > 0)).toBe(true);
  const measured = page.getByRole("region", { name: "Measured encoder calculation" });
  await expect(measured.getByRole("heading", { name: "Measured calculation from update 0" })).toBeFocused();
  await expect(measured.getByText(/Padding check.*within tolerance/)).toBeVisible();
  const contributors = measured.getByRole("list", { name: "Contributing hidden row values" });
  await expect(contributors.getByRole("listitem").first()).toContainText(reading(observed.input.trace.hidden[0]![0]![0]!));
  await expect(measured.getByText(/6 PAD rows are excluded from the sum and count/)).toBeVisible();
  await expect(measured.getByText(reading(observed.similarity.cosine), { exact: true })).toBeVisible();
  await measured.getByText("Read the vector coordinates as numbers", { exact: true }).press("Enter");
  await expect(measured.getByRole("region", { name: "Full vector values" }).getByRole("row")).toHaveCount(33);
  await measured.getByText("Read the vector coordinates as numbers", { exact: true }).press("Enter");
  const pieces = measured.getByRole("listbox", { name: "Encoder input tokens" });
  await pieces.getByRole("option").first().press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(measured.getByRole("heading", { name: "Attention for token 1" })).toBeVisible();
  await measured.getByText("Measured retrieval at update 0", { exact: true }).press("Enter");
  const success = observed.observation.splits.train.success_at_3;
  await expect(measured.getByText(new RegExp(`Success@3 ${success.numerator} of ${success.denominator}`))).toBeVisible();
  await screenshot(measured, info, "encoder-inspect-desktop");
  await measured.getByText("Measured retrieval at update 0", { exact: true }).press("Enter");
  for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
    await fitsPhone(page);
    await measured.getByText("Read the weights as numbers", { exact: true }).press("Enter");
    await fitsPhone(page);
    await measured.getByText("Read the weights as numbers", { exact: true }).press("Enter");
    await screenshot(measured.getByRole("region", { name: "Masked mean calculation" }), info, `encoder-pooling-phone-${theme.toLowerCase()}`);
  }
  await page.setViewportSize({ width: 1440, height: 1060 });

  await page.getByText("Replay the next update", { exact: true }).press("Enter");
  await page.getByRole("checkbox", { name: "Replay a second copy at another temperature", exact: true }).check();
  const replay = await posted<{
    revision: string; step: number; standard: { step: number; trace: {
      batch: { query_ids: string[]; positive_mask: boolean[][]; allowed_mask: boolean[][] };
      coordinate: { gradient: number; after: number };
    } };
    alternate: { trace: { batch: { query_ids: string[]; positive_mask: boolean[][]; allowed_mask: boolean[][] } } };
  }>(page, page.getByRole("button", { name: "Replay saved update", exact: true }), api + "/next-update");
  expect(replay.revision).toBe(observed.revision);
  expect(replay.standard.step).toBe(1);
  expect(replay.standard.trace.batch).toEqual(replay.alternate.trace.batch);
  expect(replay.standard.trace.batch.positive_mask.some(row => row.filter(Boolean).length === 2)).toBeTruthy();
  const replayView = page.getByRole("region", { name: "Measured next update" });
  await expect(replayView.getByText(/2 known useful passages share/)).toBeVisible();
  await expect(replayView.getByRole("region", { name: "Measured gradient and AdamW weight update" })).toContainText(reading(replay.standard.trace.coordinate.gradient));
  expect((await (await request.get(`/api/runs/${actual.id}`)).json()).checkpoints).toEqual([0, 12, 24]);
  await screenshot(replayView, info, "encoder-replay-desktop");

  const stages = page.getByRole("navigation", { name: "Embeddings stages" });
  await stages.getByRole("link", { name: "Evaluate" }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Earlier saved update", exact: true })).toHaveValue("0");
  await expect(page.getByRole("combobox", { name: "Later saved update", exact: true })).toHaveValue("24");
  await page.getByRole("combobox", { name: "Question split", exact: true }).selectOption("final");
  await page.getByRole("combobox", { name: "Saved evaluation question", exact: true }).selectOption("mark-wet-arrivals");
  await page.getByRole("combobox", { name: "Show first results", exact: true }).selectOption("4");
  const comparison = await posted<RankReceipt>(page, page.getByRole("button", { name: "Compare saved ranks", exact: true }), api + "/evaluate");
  expect(comparison.held_back).toBe(true);
  expect([comparison.inventory_count, comparison.judged_count, comparison.known_answer_count]).toEqual([4, 4, 2]);
  expect([comparison.earlier.step, comparison.later.step]).toEqual([0, 24]);
  expect(comparison.earlier.revision).not.toEqual(comparison.later.revision);
  expect(comparison.later.rows.every(row => !row.seen_in_update)).toBeTruthy();
  const ranking = page.getByRole("region", { name: "Measured rank comparison" });
  await expect(ranking.getByText("Final · held-back question")).toBeVisible();
  const [a, b] = [comparison.earlier.first_known_answer_rank, comparison.later.first_known_answer_rank];
  if (a === null || b === null) throw new Error("Expected a known-answer rank at both fixture steps");
  await expect(ranking).toContainText(a === b ? `Unchanged at rank ${a}.` : `Moved ${a > b ? "up" : "down"} from rank ${a} to ${b}.`);
  const label = "Same passages at two saved updates";
  const rankTable = ranking.getByRole("table", { name: label });
  const direct = comparison.later.rows.find(row => row.grade === 3)!;
  const directEarlier = comparison.earlier.rows.find(row => row.passage_id === direct.passage_id)!;
  const title = direct.heading_path.join(" › ");
  const directRow = rankTable.getByRole("row", { name: new RegExp(title) });
  await expect(directRow.getByRole("cell").nth(0)).toHaveText("3 · Direct answer");
  for (const [column, row] of [directEarlier, direct].entries()) {
    const cell = directRow.getByRole("cell").nth(column + 1);
    await expect(cell).toContainText(`Rank ${row.rank}`);
    await expect(cell).toContainText(reading(row.cosine!));
  }
  await screenshot(ranking, info, "encoder-ranking-desktop");
  const path = `${corpusApi}/${bundle.bundle_id}/passages/`;
  expect(apiReads).not.toContain(path + direct.passage_id);
  await directRow.getByRole("button").press("Enter");
  const passage = ranking.getByRole("region", { name: "Passage inspector" });
  await expect(passage.getByText(/Mark the line with a circle if the deck was wet/).last()).toBeVisible();
  await expect(passage.getByRole("heading")).toBeFocused();
  for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
    const rankScroll = ranking.getByRole("region", { name: label, exact: true });
    // At phone width each passage is a card with both updates in view, so nothing scrolls sideways.
    await expect.poll(() => rankScroll.evaluate(node => node.scrollWidth <= node.clientWidth + 1)).toBe(true);
    await expect(rankScroll).not.toHaveAttribute("tabindex", "0");
    expect(await directRow.locator("td").last().evaluate(cell => cell.getBoundingClientRect().right <= window.innerWidth)).toBe(true);
    await fitsPhone(page);
    await screenshot(rankScroll, info, `encoder-ranking-phone-${theme.toLowerCase()}`);
  }
  await page.setViewportSize({ width: 1440, height: 1060 });
  const handoff = await followIntoKnowledge(page, request, comparison, path, info);
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await writeFile(info.outputPath("encoder-authored-evidence.json"), JSON.stringify({ bundle, run, observed, replay, comparison, ...handoff }, null, 2));
  }
  await page.goto(`/embeddings/evaluate?run=${actual.id}&step=24`);
  await page.getByRole("combobox", { name: "Question split", exact: true }).selectOption("validation");
  await page.getByRole("combobox", { name: "Saved evaluation question", exact: true }).selectOption({ label: jam });
  await posted(page, page.getByRole("button", { name: "Compare saved ranks", exact: true }), api + "/evaluate");
  await expect(ranking.getByText(/Declared no answer. The rows show similarity scores/)).toBeVisible();
  await page.goto(`/chat?run=${actual.id}&step=0`);
  await expect(page.getByText("This run is an encoder")).toBeVisible();
  await page.goto(`/explore?run=${actual.id}&step=12`);
  await expect(page).toHaveURL(`/embeddings/inspect?run=${actual.id}&step=12`);
  await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("12");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("combobox", { name: "Primary input kind", exact: true }).selectOption("text");
  await page.getByLabel("Text to inspect", { exact: true }).fill("café 🚲 " + "field station ".repeat(8));
  await page.getByRole("combobox", { name: "Attention head", exact: true }).selectOption("1");
  const later = await posted<{ step: number; input: { kept_count: number; omitted_count: number; unknown_count: number;
    trace: { head_indices: number[] } } }>(page, page.getByRole("button", { name: "Inspect saved weights", exact: true }), api + "/inspect");
  expect(later.step).toBe(12);
  expect(later.input.kept_count).toBe(64);
  expect(later.input.unknown_count).toBeGreaterThan(0);
  expect(later.input.trace.head_indices).toEqual([1]);
  await expect(measured.getByRole("heading", { name: "Measured calculation from update 12" })).toBeFocused();
  await measured.getByText(`Read the ${later.input.omitted_count} tokens left out at the end`).press("Enter");
  await expect(measured.getByLabel("Omitted suffix")).toBeVisible();
  await fitsPhone(page);
  await page.goto(`/embeddings/inspect?run=${actual.id}&step=13`);
  await expect(page.getByRole("heading", { name: "Inspect an embedding model", level: 1 })).toBeVisible();
  await expect(page.getByText(/Update 13 is unavailable/)).toBeVisible();
  await page.getByRole("link", { name: "Embedding training guide" }).press("Enter");
  await expect(page.getByRole("img", { name: "How the technician finds an instruction", exact: true })).toBeVisible();
  await expect(page.getByRole("img", { name: "How this lab teaches its scratch encoder", exact: true })).toBeVisible();
  await page.getByText(/^sh code · \d+ lines$/).press("Enter");
  await expect(page.getByLabel("sh code", { exact: true })).toContainText("mark-wet-arrivals --top-k 4");
  await fitsPhone(page);
  expect(errors).toEqual([]);
});

async function followIntoKnowledge(page: Page, request: APIRequestContext, comparison: RankReceipt, passagePath: string, info: TestInfo) {
  const examples = await Promise.all(comparison.later.rows.map(async row => ({
    row, passage: await checkedJson<PassageDetail>(await request.get(passagePath + row.passage_id)),
  })));
  const readyDataset = async (name: string, sources: { title: string; text: string }[]) => {
    const created = await checkedJson<{ id: string }>(await request.post("/api/datasets", { data: {
      name, private: false, sources: sources.map(source => ({ type: "text", ...source })),
    } }));
    await expect.poll(async () => (await checkedJson<{ status: string }>(await request.get(`/api/datasets/${created.id}`))).status).toBe("ready");
    return created.id;
  };
  // Datasets holds back the last tenth of each paste. Keep the whole authored
  // passage above that split and leave the extra validation records visible.
  const notes = await readyDataset("Field-station held-back notes", examples.map(({ passage }) => ({
    title: passage.heading_path.join(" › "), text: `${passage.text.trim()}\n\nField-station reference copy.`,
  })));
  const alphabet = Array.from({ length: 95 }, (_, index) => String.fromCharCode(32 + index)).join("");
  const practice = await readyDataset("Field-station answer model practice", [{ title: "Practice alphabet", text: (alphabet + "\n").repeat(80) }]);
  const tokeniser = await checkedJson<{ id: string }>(await request.post("/api/tokenisers", { data: { dataset_id: practice, type: "char" } }));
  await expect.poll(async () => (await checkedJson<{ status: string }>(await request.get(`/api/tokenisers/${tokeniser.id}`))).status).toBe("ready");
  const answer = await checkedJson<{ id: string }>(await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: practice, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16,
    block_size: 512, batch_size: 2, steps: 1, dropout: 0, sample_prompt: "A", sampling: "random",
    learning_rate: 0.003, warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, seed: 91,
    eval_interval: 1, eval_iters: 1, checkpoint_interval: 1, save_initial: true,
  } } }));
  await waitForTrainedRun(request, answer.id);

  const action = (name: string) => page.getByRole("button", { name, exact: true });
  const choice = (name: string) => page.getByRole("combobox", { name, exact: true });
  await page.getByRole("link", { name: "Open Knowledge with this encoder chosen", exact: true }).press("Enter");
  await expect(page).toHaveURL(`/knowledge?encoder=${comparison.run_id}&encoder_step=${comparison.later.step}`);
  await choice("Ready dataset").selectOption(notes);
  await page.getByLabel("Chunk size (characters)", { exact: true }).fill("256");
  await page.getByLabel("Overlap (characters)", { exact: true }).fill("0");
  await posted(page, action("Preview document snapshot"), "/api/knowledge/preview");
  const preparation = await posted<JobStatus>(page, action("Save document snapshot"), "/api/knowledge/prepare");
  const snapshot = await checkedJson<Snapshot>(await settledWork(request, "snapshots", preparation));
  expect(snapshot.chunks.filter(chunk => chunk.split === "train")).toHaveLength(4);
  expect(snapshot.chunks.filter(chunk => chunk.split === "val")).toHaveLength(4);
  const sourceExamples = new Map(examples.map(example => {
    const chunk = snapshot.chunks.find(chunk => chunk.text.startsWith(example.passage.text.trim()));
    if (!chunk) throw new Error(`The prepared notes lost passage ${example.passage.id}`);
    return [chunk.id, example] as const;
  }));
  await expect(action("Continue to search")).toBeVisible();
  await action("Continue to search").press("Enter");
  await choice("Search method").selectOption("scratch_encoder");
  await choice("Search encoder run").selectOption(comparison.run_id);
  await choice("Search encoder saved step").selectOption(String(comparison.later.step));
  const pin = await posted<PinnedEncoder>(page, action("Pin search encoder"), "/api/knowledge/models/pin");
  expect(pin.revision).toBe(comparison.later.revision);
  await page.getByLabel("Question", { exact: true }).fill(comparison.query.text);
  await page.getByLabel("Top passages", { exact: true }).fill(String(snapshot.chunks.length));
  const job = await posted<JobStatus>(page, action("Find passages"), "/api/knowledge/search");
  const search = await checkedJson<SearchReceipt>(await settledWork(request, "searches", job));
  expect(search).toMatchObject({ snapshot_id: snapshot.id, question: comparison.query.text, candidate_count: 8,
    retrieval: { kind: "scratch_encoder", revision: comparison.later.revision } });
  expect(search.encoded_query?.encoded_prefix).toBe(comparison.query.text);
  expect(search.encoded_query?.coordinates).toHaveLength(32);
  const ranked = page.getByRole("table", { name: "Ranked passage scores" });
  await expect(ranked).toBeVisible();
  // The steps this real encoder search ran (lab-e5i phase 6): the question encoded, then the passages.
  await expect(page.getByRole("group", { name: /^The steps this search ran: one tab stop/ }).getByRole("button")).toHaveText([
    /Open verified snapshot/, /Load encoder/, /Encode question/, /Encode passages.*8 passages, after the question/, /Score and rank/, /Fit passage map/]);
  await expect(page.getByText(/The question is encoded first, then the passages, one after the other in the lab’s own process/)).toBeVisible();
  const source = examples.find(({ row }) => row.grade === 3)!;
  let chosen = "";
  let matched = 0;
  for (const item of search.candidates) {
    const match = sourceExamples.get(item.chunk_id);
    if (match) {
      matched++;
      expect(item.dense?.encoding.encoded_prefix).toBe(match.passage.text.slice(0, 64));
      expect(item.score).toBeCloseTo(match.row.cosine!, 5);
      expect(item.dense?.coordinate_products?.reduce((sum, coordinate) => sum + coordinate, 0)).toBeCloseTo(item.score!, 5);
    }
    if (match === source) chosen = item.chunk_id;
    else if (item.rank !== null) await ranked.getByRole("row").filter({ has: page.getByRole("rowheader", { name: String(item.rank), exact: true }) })
      .getByRole("checkbox", { name: /^Include in model input / }).uncheck();
  }
  expect(matched).toBe(4);
  expect(chosen).not.toBe("");
  await action("Build model input").press("Enter");
  await choice("Answer model run").selectOption(answer.id);
  await choice("Answer model saved step").selectOption("1");
  await posted(page, action("Pin answer model"), "/api/knowledge/models/pin");
  await page.getByLabel("New token budget", { exact: true }).fill("4");
  const prompt = await posted<PromptPreview>(page, action("Preview model input"), "/api/knowledge/prompt-preview");
  expect(prompt).toMatchObject({ search_id: search.id, selected_chunk_ids: [chosen], question: comparison.query.text,
    model: { kind: "native", run_id: answer.id, step: 1 }, weights_change: false });
  expect(prompt.arms[0]!.text).toContain(comparison.query.text);
  expect(prompt.arms[0]!.text).not.toContain(source.passage.text.trim());
  expect(prompt.arms[1]!.first_window_decoded_input).toContain(comparison.query.text);
  expect(prompt.arms[1]!.first_window_decoded_input).toContain(source.passage.text.trim());
  expect(prompt.arms[1]!.passage_windows).toEqual([expect.objectContaining({ chunk_id: chosen, first_window: "full" })]);
  const provenance = page.getByRole("table", { name: "Where this model input comes from" });
  await expect(provenance).toBeVisible();
  await screenshot(provenance, info, "encoder-knowledge-input");
  return { search, prompt };
}

test("trains the staged Outpost encoder and opens a real partial final ranking when a verified stage is supplied", async ({ page, request }, info) => {
  const source = process.env.MODELLAB_E2E_EMBEDDING_STAGE;
  test.skip(!source, "Needs a verified lab-owned documentation stage");
  const root = await labRoot(request);
  let parent = root;
  for (const name of ["embedding_corpora", "staged"]) {
    parent = join(parent, name);
    await mkdir(parent, { recursive: true, mode: 0o700 });
    expect(await realpath(parent)).toBe(parent);
  }
  const stage = join(parent, "outpost-docs");
  const exists = await lstat(stage).then(() => true, (error: NodeJS.ErrnoException) => {
    if (error.code !== "ENOENT") throw error;
    return false;
  });
  if (!exists) await cp(source!, stage, { recursive: true, force: false, errorOnExist: true });
  else expect(await realpath(stage)).toBe(stage);

  await page.goto("/embeddings");
  await page.getByText("Prepare or import your own corpus", { exact: true }).press("Enter");
  await page.getByRole("button", { name: "Prepare from Outpost documentation", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Preview chunks", exact: true }).press("Enter");
  const bundle = await posted<{ bundle_id: string }>(page, page.getByRole("button", { name: "Save corpus", exact: true }), corpusApi + "/prepare");
  await expect(page.getByText("Weak labels from headings · 45 judgements")).toBeVisible();
  await page.getByRole("link", { name: "Train an embedding model from scratch", exact: true }).press("Enter");
  await expect(page.getByText(/Fitted on all 13 Train passages and 9 eligible Train questions/)).toBeVisible();
  const actual = await posted<RunReceipt>(page, page.getByRole("button", { name: /^(Start encoder training|Add encoder to the queue)$/ }), "/api/runs");
  expect(actual.config.pair_bundle_id).toBe(bundle.bundle_id);
  await waitForTrainedRun(request, actual.id);
  await page.getByRole("link", { name: "Evaluate this encoder at update 24" }).press("Enter");
  await page.getByRole("combobox", { name: "Question split", exact: true }).selectOption("final");
  await page.getByRole("combobox", { name: "Saved evaluation question", exact: true }).selectOption("weak-messages-1");
  const comparison = await posted<{ held_back: boolean; inventory_count: number; judged_count: number; earlier: { first_known_answer_rank: number };
    later: { first_known_answer_rank: number; rows: { grade: number | null }[] } }>(
    page, page.getByRole("button", { name: "Compare saved ranks", exact: true }), `/api/runs/${actual.id}/embedding/evaluate`);
  expect(comparison.held_back).toBe(true);
  expect([comparison.judged_count, comparison.inventory_count]).toEqual([1, 3]);
  expect(comparison.later.rows.some(row => row.grade === null)).toBeTruthy();
  const result = page.getByRole("region", { name: "Measured rank comparison" });
  await expect(result.getByText(/3 candidate passages · 1 judged/)).toBeVisible();
  await expect(result.getByText("Ungraded").first()).toBeVisible();
  await screenshot(result, info, "encoder-pinned-ranking-desktop");
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await writeFile(info.outputPath("encoder-pinned-evidence.json"), JSON.stringify({ bundle, run: actual, comparison }, null, 2));
  }
});

test("recovers one real encoder admission after its receipt is held across selections and then lost", async ({ page, request, baseURL }) => {
  await labRoot(request);
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort("blockedbyclient"));
  const authored = await request.post(corpusApi + "/authored");
  expect(authored.ok()).toBeTruthy();
  const bundle = (await authored.json()).bundle_id as string;
  const previous = await request.post("/api/runs", { data: { kind: "embedding", config: { pair_bundle_id: bundle } } });
  expect(previous.ok()).toBeTruthy();
  const previousId = (await previous.json()).id as string;
  await waitForTrainedRun(request, previousId);

  await page.goto(`/runs/${previousId}`);
  const teaching = page.getByRole("region", { name: "What you are looking at" });
  await expect(teaching.getByRole("heading", { name: "How to read contrastive batch loss" })).toBeVisible();
  await teaching.getByText("Read the loss and update explanation").press("Enter");
  await expect(teaching).toContainText("The chart has one series");
  await expect(teaching).not.toContainText(/Three lines:|warm-up|writes a sample/);
  await expect(page.getByRole("heading", { name: "Hardware" })).toBeVisible();

  await page.goto(`/explore?run=${previousId}&step=-1`);
  await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("-1");
  await expect(page.getByText("Update -1 is unavailable. Choose a full saved checkpoint.")).toBeVisible();
  await page.goto(`/chat?run=${previousId}&step=-1`);
  await page.getByRole("link", { name: "Inspect encoder", exact: true }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("-1");
  await page.goto(`/runs/${previousId}/one-step`);
  await page.getByRole("link", { name: "Inspect encoder", exact: true }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Saved update", exact: true })).toHaveValue("0");

  await page.goto(`/train?kind=embedding&bundle=${bundle}`);
  const accepted: string[] = [];
  let loseReceipt!: () => void;
  const held = new Promise<void>(resolve => { loseReceipt = resolve; });
  await page.route("**/api/runs", async route => {
    if (route.request().method() !== "POST") return route.fallback();
    const response = await route.fetch();
    expect(response.ok()).toBeTruthy();
    accepted.push((await response.json()).id);
    await held;
    await route.abort();
  });

  try {
    await page.getByRole("button", { name: "Start encoder training", exact: true }).press("Enter");
    await expect.poll(() => accepted.length).toBe(1);
    const notice = page.getByRole("region", { name: "Encoder admission" });
    const corpus = page.getByRole("combobox", { name: "Saved corpus", exact: true });
    const kind = page.getByRole("combobox", { name: "Model kind", exact: true });
    const switchSelections = async () => {
      await corpus.selectOption("");
      await corpus.selectOption(bundle);
      await kind.selectOption("gpt");
      await expect(notice).toBeVisible();
      await kind.selectOption("embedding");
      await corpus.selectOption(bundle);
    };
    await switchSelections();
    await expect(page.getByRole("button", { name: "Asking the queue…", exact: true })).toBeDisabled();
    expect(accepted).toHaveLength(1);

    loseReceipt();
    await expect(notice.getByText("The lab could not confirm the start. A run may already be queued.")).toBeVisible();
    await switchSelections();
    await expect(page.getByRole("button", { name: /^(Start encoder training|Add encoder to the queue)$/ })).toBeDisabled();
    await expect(notice.getByRole("button", { name: "I’ve checked Runs", exact: true })).toHaveCount(0);
    await notice.getByRole("button", { name: "Check for the encoder run", exact: true }).press("Enter");
    const recovered = notice.getByRole("link", { name: /Open matching run/ });
    await expect(recovered).toHaveCount(1);
    await expect(recovered).toHaveAttribute("href", `/runs/${accepted[0]}`);
    await expect(recovered).toBeFocused();
    expect(accepted[0]).not.toBe(previousId);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(`/runs/${accepted[0]}`);
    expect(accepted).toHaveLength(1);
  } finally {
    loseReceipt();
  }
});
