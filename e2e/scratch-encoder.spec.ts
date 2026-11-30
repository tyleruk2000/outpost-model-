import { cp, lstat, mkdir, realpath, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { expect, test, type APIRequestContext, type Locator, type Page, type TestInfo } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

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
  const response = page.waitForResponse(result => new URL(result.url()).pathname === path && result.request().method() === "POST");
  await button.press("Enter");
  const actual = await response;
  expect(actual.ok(), `${path}: ${actual.status()} ${actual.ok() ? "" : await actual.text()}`).toBeTruthy();
  return (await actual.json()) as T;
}

async function screenshot(panel: Locator, info: TestInfo, file: string) {
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await panel.screenshot({ path: info.outputPath(file + ".png"), animations: "disabled",
      style: ".shell__header { position: static !important; }" });
  }
}
async function fitsPhone(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
}

interface RunReceipt { id: string; kind: string; status: string; checkpoints: number[]; config: {
  pair_bundle_id: string; embedding_input_evidence: { used_training_passages: number; vocab_size: number; eligible_training_queries: number };
}; total_steps: number }
async function waitForRun(request: APIRequestContext, id: string): Promise<RunReceipt> {
  let current!: RunReceipt;
  await expect.poll(async () => {
    current = await (await request.get(`/api/runs/${id}`)).json();
    return current.status;
  }, { timeout: 40_000 }).toBe("finished");
  return current;
}

test("trains the real field-station encoder and follows one real vector, update and held-back ranking", async ({ page, request, baseURL }, info) => {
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
  const bundle = await posted<{ bundle_id: string }>(page, page.getByRole("button", { name: "Open the field-station example" }), corpusApi + "/authored");
  await page.getByRole("link", { name: "Train a scratch encoder", exact: true }).press("Enter");
  await expect(page.getByLabel("Model kind")).toHaveValue("embedding");
  await expect(page.getByLabel("Saved corpus")).toHaveValue(bundle.bundle_id);
  await expect(page.getByRole("heading", { name: "Train a scratch encoder" })).toBeVisible();
  await expect(page.getByText("3 eligible training questions")).toBeVisible();
  await expect(page.getByText(/Fitted on all 7 Train passages and 3 eligible Train questions/)).toBeVisible();
  expect(apiReads).not.toContain("/api/datasets");
  expect(apiReads).not.toContain("/api/tokenisers");
  await expect(page.getByRole("region", { name: "Make a prediction" }).getByRole("link", { name: "Prime the brine pump" })).toBeVisible();
  await page.getByText("Training settings", { exact: true }).press("Enter");
  // Use all three eligible authored questions in this verified first update.
  await page.getByLabel("Questions per update").fill("3");
  await screenshot(page.getByRole("figure", { name: "What training does" }), info, "encoder-train-flow");
  const actual = await posted<RunReceipt>(page, page.getByRole("button", { name: /Start encoder training|Add encoder to the queue/ }), "/api/runs");
  expect(actual.kind).toBe("embedding");
  expect(actual.config.pair_bundle_id).toBe(bundle.bundle_id);
  expect(actual.config.embedding_input_evidence.eligible_training_queries).toBe(3);
  await expect(page).toHaveURL(`/runs/${actual.id}`);
  const run = await waitForRun(request, actual.id);
  expect(run.checkpoints).toEqual([0, 12, 24]);
  await expect(page.getByRole("heading", { name: "Contrastive batch loss", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Samples" })).toHaveCount(0);
  await expect(page.getByRole("link", { name: /Chat with step/ })).toHaveCount(0);

  await page.getByRole("link", { name: "Inspect encoder at update 0" }).press("Enter");
  await expect(page.getByLabel("Saved update")).toHaveValue("0");
  await page.getByLabel("Question to inspect").selectOption({ label: priming });
  await page.getByLabel("Comparison input kind").selectOption("passage");
  const passages = page.getByLabel("Comparison passage");
  await expect(passages).toBeEnabled();
  if (!(await passages.getByRole("option", { name: /Prime the brine pump/ }).count())) {
    await page.getByRole("button", { name: "Load more passages" }).press("Enter");
  }
  await passages.selectOption({ label: "Prime the brine pump · Train" });
  const passageId = await passages.inputValue();
  await page.getByRole("checkbox", { name: "Compare with padding up to 64 pieces" }).check();
  const api = `/api/runs/${actual.id}/embedding`;
  const observed = await posted<{
    step: number; revision: string; input: { mask: boolean[]; pieces: unknown[]; coordinate: { value: number };
      trace: { vectors: number[][]; attention: number[][][][]; query_positions: number[]; count: number[]; hidden: number[][][] } };
    against: { id: string; trace: { vectors: number[][] } };
    similarity: { contribution: number; cosine: number }; padding: { unpadded_count: number; padded_count: number; max_abs_difference: number; tolerance: number; within_tolerance: boolean };
    observation: { splits: { train: { success_at_3: { numerator: number; denominator: number } } } };
  }>(page, page.getByRole("button", { name: "Inspect saved weights" }), api + "/inspect");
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
  const pieces = measured.getByRole("listbox", { name: "Encoder input pieces" });
  await pieces.getByRole("option").first().press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(measured.getByRole("heading", { name: "Attention for piece 1" })).toBeVisible();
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
  await page.getByRole("checkbox", { name: "Replay a second copy at another temperature" }).check();
  const replay = await posted<{
    revision: string; step: number; standard: { step: number; trace: {
      batch: { query_ids: string[]; positive_mask: boolean[][]; allowed_mask: boolean[][] };
      coordinate: { gradient: number; after: number };
    } };
    alternate: { trace: { batch: { query_ids: string[]; positive_mask: boolean[][]; allowed_mask: boolean[][] } } };
  }>(page, page.getByRole("button", { name: "Replay saved update" }), api + "/next-update");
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
  await expect(page.getByLabel("Earlier saved update")).toHaveValue("0");
  await expect(page.getByLabel("Later saved update")).toHaveValue("24");
  await page.getByLabel("Question split").selectOption("final");
  await page.getByLabel("Saved evaluation question").selectOption("mark-wet-arrivals");
  const comparison = await posted<{ held_back: boolean; earlier: { step: number; first_known_answer_rank: number };
    later: { step: number; first_known_answer_rank: number; rows: { cosine: number; seen_in_update: boolean }[] } }>(
    page, page.getByRole("button", { name: "Compare saved ranks" }), api + "/evaluate");
  expect(comparison.held_back).toBe(true);
  expect([comparison.earlier.step, comparison.later.step]).toEqual([0, 24]);
  expect(comparison.later.rows.every(row => !row.seen_in_update)).toBeTruthy();
  const ranking = page.getByRole("region", { name: "Measured rank comparison" });
  await expect(ranking.getByText("Final · held-back question")).toBeVisible();
  await expect(ranking.getByRole("region", { name: "Ranks at update 24" })).toContainText(reading(comparison.later.rows[0]!.cosine));
  const [a, b] = [comparison.earlier.first_known_answer_rank, comparison.later.first_known_answer_rank];
  await expect(ranking).toContainText(a === b ? `Unchanged at rank ${a}.` : `Moved ${a > b ? "up" : "down"} from rank ${a} to ${b}.`);
  await screenshot(ranking, info, "encoder-ranking-desktop");
  if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
    await writeFile(info.outputPath("encoder-authored-evidence.json"), JSON.stringify({ bundle, run, observed, replay, comparison }, null, 2));
  }
  await ranking.getByRole("region", { name: "Ranks at update 24" }).getByRole("link").first().press("Enter");
  await expect(page.getByRole("region", { name: "Passage inspector" })).toBeVisible();
  await page.goBack();

  await page.getByLabel("Question split").selectOption("validation");
  await page.getByLabel("Saved evaluation question").selectOption({ label: jam });
  await posted(page, page.getByRole("button", { name: "Compare saved ranks" }), api + "/evaluate");
  await expect(ranking.getByText(/Declared no answer. The rows show similarity scores/)).toBeVisible();
  await page.goto(`/chat?run=${actual.id}&step=0`);
  await expect(page.getByText("This run is an encoder")).toBeVisible();
  await page.goto(`/explore?run=${actual.id}&step=12`);
  await expect(page).toHaveURL(`/embeddings/inspect?run=${actual.id}&step=12`);
  await expect(page.getByLabel("Saved update")).toHaveValue("12");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByLabel("Primary input kind").selectOption("text");
  await page.getByLabel("Text to inspect").fill("café 🚲 " + "field station ".repeat(8));
  await page.getByLabel("Attention head").selectOption("1");
  const later = await posted<{ step: number; input: { kept_count: number; omitted_count: number; unknown_count: number;
    trace: { head_indices: number[] } } }>(page, page.getByRole("button", { name: "Inspect saved weights" }), api + "/inspect");
  expect(later.step).toBe(12);
  expect(later.input.kept_count).toBe(64);
  expect(later.input.unknown_count).toBeGreaterThan(0);
  expect(later.input.trace.head_indices).toEqual([1]);
  await expect(measured.getByRole("heading", { name: "Measured calculation from update 12" })).toBeFocused();
  await measured.getByText(`Read the ${later.input.omitted_count} pieces left out at the end`).press("Enter");
  await expect(measured.getByLabel("Omitted suffix")).toBeVisible();
  await fitsPhone(page);
  await page.goto(`/embeddings/inspect?run=${actual.id}&step=13`);
  await expect(page.getByText(/Update 13 is unavailable/)).toBeVisible();
  expect(errors).toEqual([]);
});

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
  await page.getByRole("button", { name: "Prepare from Outpost documentation" }).press("Enter");
  await page.getByRole("button", { name: "Preview chunks" }).press("Enter");
  const bundle = await posted<{ bundle_id: string }>(page, page.getByRole("button", { name: "Save corpus", exact: true }), corpusApi + "/prepare");
  await expect(page.getByText("Weak labels from headings · 45 judgements")).toBeVisible();
  await page.getByRole("link", { name: "Train a scratch encoder", exact: true }).press("Enter");
  await expect(page.getByText(/Fitted on all 13 Train passages and 9 eligible Train questions/)).toBeVisible();
  const actual = await posted<RunReceipt>(page, page.getByRole("button", { name: /Start encoder training|Add encoder to the queue/ }), "/api/runs");
  expect(actual.config.pair_bundle_id).toBe(bundle.bundle_id);
  await waitForRun(request, actual.id);
  await page.getByRole("link", { name: "Evaluate this encoder at update 24" }).press("Enter");
  await page.getByLabel("Question split").selectOption("final");
  await page.getByLabel("Saved evaluation question").selectOption("weak-messages-1");
  const comparison = await posted<{ held_back: boolean; inventory_count: number; judged_count: number; earlier: { first_known_answer_rank: number };
    later: { first_known_answer_rank: number; rows: { grade: number | null }[] } }>(
    page, page.getByRole("button", { name: "Compare saved ranks" }), `/api/runs/${actual.id}/embedding/evaluate`);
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
  await waitForRun(request, previousId);

  await page.goto(`/runs/${previousId}`);
  const teaching = page.getByRole("region", { name: "What you are looking at" });
  await expect(teaching.getByRole("heading", { name: "How to read contrastive batch loss" })).toBeVisible();
  await teaching.getByText("Read the loss and update explanation").press("Enter");
  await expect(teaching).toContainText("The chart has one series");
  await expect(teaching).not.toContainText(/Three lines:|warm-up|writes a sample/);
  await expect(page.getByRole("heading", { name: "Hardware" })).toBeVisible();

  await page.goto(`/explore?run=${previousId}&step=-1`);
  await expect(page.getByLabel("Saved update")).toHaveValue("-1");
  await expect(page.getByText("Update -1 is unavailable. Choose a full saved checkpoint.")).toBeVisible();
  await page.goto(`/chat?run=${previousId}&step=-1`);
  await page.getByRole("link", { name: "Inspect encoder", exact: true }).press("Enter");
  await expect(page.getByLabel("Saved update")).toHaveValue("-1");
  await page.goto(`/runs/${previousId}/one-step`);
  await page.getByRole("link", { name: "Inspect encoder", exact: true }).press("Enter");
  await expect(page.getByLabel("Saved update")).toHaveValue("0");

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
    await page.getByRole("button", { name: "Start encoder training" }).press("Enter");
    await expect.poll(() => accepted.length).toBe(1);
    const notice = page.getByRole("region", { name: "Encoder admission" });
    const corpus = page.getByLabel("Saved corpus");
    const kind = page.getByLabel("Model kind");
    const switchSelections = async () => {
      await corpus.selectOption("");
      await corpus.selectOption(bundle);
      await kind.selectOption("gpt");
      await expect(notice).toBeVisible();
      await kind.selectOption("embedding");
      await corpus.selectOption(bundle);
    };
    await switchSelections();
    await expect(page.getByRole("button", { name: "Asking the queue…" })).toBeDisabled();
    expect(accepted).toHaveLength(1);

    loseReceipt();
    await expect(notice.getByText("The lab could not confirm the start. A run may already be queued.")).toBeVisible();
    await switchSelections();
    await expect(page.getByRole("button", { name: /Start encoder training|Add encoder to the queue/ })).toBeDisabled();
    await expect(notice.getByRole("button", { name: "I’ve checked Runs" })).toHaveCount(0);
    await notice.getByRole("button", { name: "Check for the encoder run" }).press("Enter");
    const recovered = notice.getByRole("link", { name: /Open recovered run/ });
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
