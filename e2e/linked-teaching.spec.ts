import { expect, test, type APIRequestContext, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, RunMetrics, TokeniserInfo } from "../web/src/api/types";
import { formatValue } from "../web/src/components/chart";
import type { Comparison } from "../web/src/features/tokenisers/compare/compareApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const phrase = "Café   🙂  Café  unlistedvalves";
const passage = Array.from({ length: 42 }, (_, index) =>
  `Canal note ${index}. The café window faces the water. Café opens early. The red gate closes slowly.\n`).join("");
const imageOptions = { animations: "disabled", style: ".shell__header { position: static !important; visibility: hidden !important; } .token__tip { visibility: hidden !important; }" } as const;

async function prepare(request: APIRequestContext) {
  const saved = await request.post("/api/datasets", { data: { name: "Authored canal notes", private: true,
    sources: [{ type: "text", title: "Canal notes", text: passage }] } });
  expect(saved.ok(), await saved.text()).toBeTruthy();
  const dataset: DatasetInfo = await saved.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  async function fit(type: "char" | "bpe" | "word") {
    const response = await request.post("/api/tokenisers", { data: {
      type, dataset_id: dataset.id, ...(type === "bpe" ? { vocab_size: 268 } : {}),
    } });
    expect(response.ok(), await response.text()).toBeTruthy();
    const { id } = await response.json() as TokeniserInfo;
    const current = async (): Promise<TokeniserInfo> => (await request.get(`/api/tokenisers/${id}`)).json();
    await expect.poll(async () => (await current()).status).toBe("ready");
    return current();
  }
  const [character, bytePair, word] = await Promise.all([fit("char"), fit("bpe"), fit("word")]);
  return { dataset, character, bytePair, word };
}

async function compare(page: Page, a: TokeniserInfo, b: TokeniserInfo) {
  await page.getByRole("combobox", { name: "Tokeniser A" }).selectOption(a.id);
  await page.getByRole("combobox", { name: "Tokeniser B" }).selectOption(b.id);
  await page.getByRole("textbox", { name: "Text to compare" }).fill(phrase);
  const response = page.waitForResponse(result => result.url().endsWith("/api/tokenisers/compare") && result.request().method() === "POST");
  await page.getByRole("button", { name: "Compare", exact: true }).press("Enter");
  const receipt = await response;
  expect(receipt.ok(), await receipt.text()).toBeTruthy();
  return await receipt.json() as Comparison;
}

async function noPageOverflow(page: Page) {
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  if (width > 390) {
    const overflowing = await page.evaluate(() => Array.from(document.querySelectorAll("main *")).flatMap(element => {
      const box = element.getBoundingClientRect();
      return box.right > 391 && !element.closest("[aria-hidden=true]")
        ? [`${element.tagName}.${String(element.className)}: ${Math.round(box.left)}–${Math.round(box.right)} (${element.clientWidth}/${element.scrollWidth})`] : [];
    }).slice(0, 15));
    expect(width, overflowing.join("\n")).toBeLessThanOrEqual(390);
  }
}

test("reads the same authored text from token cuts through an exact run evaluation", async ({ page, request, baseURL }, info) => {
  test.setTimeout(70_000);
  assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const { dataset, character, bytePair, word } = await prepare(request);
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  const posts: string[] = [];
  const faults: string[] = [];
  page.on("request", sent => { if (sent.method() === "POST") posts.push(new URL(sent.url()).pathname); });
  page.on("pageerror", error => faults.push(error.message));
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.setViewportSize({ width: 1440, height: 1024 });

  await page.goto("/tokenisers/compare");
  const bpeReceipt = await compare(page, character, bytePair);
  const charArm = page.getByRole("region", { name: "A · Character" });
  const charOptions = charArm.getByRole("option");
  const unknown = bpeReceipt.a.unknown_positions[0]!;
  expect(bpeReceipt.a.pieces[unknown]).toMatchObject({ kind: "unknown", byte_start: 8, byte_end: 12 });
  await charOptions.nth(unknown - 1).focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  const overlaps = bpeReceipt.b.pieces.filter(piece => piece.byte_start < 12 && 8 < piece.byte_end);
  expect(overlaps.some(piece => piece.kind === "partial_utf8")).toBe(true);
  const bpeArm = page.getByRole("region", { name: "B · Byte-pair" });
  await expect(bpeArm.getByRole("option", { name: /overlaps the selected source bytes/ })).toHaveCount(overlaps.length);
  const paired = page.getByRole("table", { name: "Tokens at the selected source bytes" });
  for (const piece of overlaps) {
    await expect(paired.getByRole("row", { name: new RegExp(`Byte-pair .*${bytePair.id.slice(0, 6)} ${piece.id} ${piece.byte_start} to ${piece.byte_end}`) })).toBeVisible();
  }
  await expect(page.getByRole("region", { name: "Shared source selection" })).toContainText("🙂");
  expect(posts).toEqual(["/api/tokenisers/compare"]);
  await page.locator(".tokeniser-compare__results").screenshot({ path: info.outputPath("same-source-bytes.png"), ...imageOptions });

  const wordReceipt = await compare(page, character, word);
  const ending = wordReceipt.b.pieces.at(-1)!;
  expect(ending.kind).toBe("unknown");
  const wordArm = page.getByRole("region", { name: "B · Whole-word" });
  await wordArm.getByRole("option").last().press("Enter");
  await expect(page.getByRole("region", { name: "Shared source selection" })).toContainText("unlistedvalves");
  await expect(charArm.getByRole("option", { name: /overlaps the selected source bytes/ })).toHaveCount("unlistedvalves".length);
  expect(posts).toEqual(["/api/tokenisers/compare", "/api/tokenisers/compare"]);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["Dark", "Light"]) {
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
    await noPageOverflow(page);
    await expect(paired).toBeVisible();
  }

  const config = { dataset_id: dataset.id, tokeniser_id: character.id, device: "cpu", n_layer: "1", n_head: "2",
    n_embd: "32", block_size: "12", batch_size: "2", steps: "4", eval_interval: "2", checkpoint_interval: "4",
    snapshot_interval: "2", save_initial: "true", warmup_steps: "0", seed: "14", sample_prompt: "Canal" };
  await page.setViewportSize({ width: 1440, height: 1024 });
  await page.goto(`/train?${new URLSearchParams(config)}`);
  const action = page.getByRole("region", { name: "Before you start training" });
  const diagram = action.getByRole("figure", { name: "What one practice batch will use" });
  await expect(diagram).toContainText("2 windows × 12 positions");
  await expect(diagram).toContainText("2 × 12 vectors of 32 numbers");
  await expect(diagram).toContainText(`2 × 12 × ${character.vocab_size} scores`);
  await expect(action).toContainText("Authored canal notes");
  await page.getByRole("textbox", { name: "Context length" }).fill("16");
  await expect(diagram).toContainText("2 windows × 16 positions");
  expect(posts).not.toContain("/api/runs");
  await action.screenshot({ path: info.outputPath("train-practice-batch.png"), ...imageOptions });
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["Dark", "Light"]) {
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
    await noPageOverflow(page);
    await expect(action.getByRole("button", { name: "Start training", exact: true })).toBeEnabled();
  }
  await page.setViewportSize({ width: 1440, height: 1024 });
  const training = page.waitForResponse(result => result.url().endsWith("/api/runs") && result.request().method() === "POST");
  await action.getByRole("button", { name: "Start training", exact: true }).press("Enter");
  const started = await training;
  expect(started.ok(), await started.text()).toBeTruthy();
  const run = await started.json() as RunInfo;
  expect(run.config).toMatchObject({ dataset_id: dataset.id, tokeniser_id: character.id, block_size: 16, n_embd: 32, batch_size: 2 });
  await expect(page).toHaveURL(new RegExp(`/runs/${run.id}$`));
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  const metrics = await (await request.get(`/api/runs/${run.id}/metrics`)).json() as RunMetrics;
  const measured = metrics.evals.find(row => row.step === 2)!;
  const qkv = measured.layers.find(layer => layer.name === "blocks.0.attn.qkv.weight")!;
  expect(metrics.steps.some(row => row.step === 1)).toBe(true);
  expect(metrics.evals.some(row => row.step === 1)).toBe(false);

  const layer = page.getByRole("region", { name: "Weights and gradients" });
  const loss = page.getByRole("table", { name: "Recorded evaluations in nats per token" });
  // The table sits in the chart's reading, one action under the loss chart.
  await page.locator("summary", { hasText: /^Read this chart/ }).press("Enter");
  await loss.getByRole("button", { name: "Step 2" }).press("Enter");
  await page.getByRole("link", { name: "See the weights and gradients for that step" }).press("Enter");
  const stat = layer.getByRole("table", { name: /evaluation step 2/ }).getByRole("row", { name: /blocks\.0\.attn\.qkv\.weight/ });
  await expect(stat).toContainText(formatValue(qkv.weight_norm));
  await expect(layer.getByRole("img", { name: "Weights of blocks.0.attn.qkv.weight at step 2" })).toBeVisible();
  const norms = layer.getByRole("figure", { name: "Weight norm against step" });
  const normChart = norms.getByRole("group", { name: /Weight norm against step: use/ });
  await normChart.focus();
  await expect(norms.getByTestId("chart-readout")).toContainText("Step 2: Selected step.");
  await page.keyboard.press("ArrowRight");
  await expect(norms.getByTestId("chart-readout")).toContainText("Step 4: Weight norm");
  await expect(loss.getByRole("button", { name: "Step 2" })).toHaveAttribute("aria-pressed", "true");
  await expect(layer.getByRole("table", { name: /evaluation step 2/ })).toBeVisible();
  await normChart.blur();
  await expect(norms.getByTestId("chart-readout")).toContainText("Step 2: Selected step.");
  await page.getByRole("region", { name: "Loss", exact: true }).screenshot({ path: info.outputPath("matching-loss-step.png"), ...imageOptions });
  await layer.screenshot({ path: info.outputPath("matching-layer-step.png"), ...imageOptions });

  const chart = page.getByRole("group", { name: /Loss against step: use/ });
  await chart.focus();
  await page.keyboard.press("ArrowLeft");
  await expect(layer.getByText("No layer statistics were recorded at step 1.")).toBeVisible();
  await expect(layer.getByRole("table")).toHaveCount(0);
  await layer.getByRole("button", { name: "Read the latest recorded evaluation" }).press("Enter");
  await expect(loss.getByRole("button", { name: "Step 4" })).toHaveAttribute("aria-pressed", "true");
  await expect(layer.getByRole("slider")).toBeFocused();
  for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
    await expect(layer.getByRole("table", { name: /evaluation step 4/ })).toBeVisible();
    await noPageOverflow(page);
  }
  expect(posts.filter(path => path === "/api/runs")).toHaveLength(1);
  expect(posts.some(path => /snippets|model-state|model-prompt/.test(path))).toBe(false);
  expect(faults).toEqual([]);
});
