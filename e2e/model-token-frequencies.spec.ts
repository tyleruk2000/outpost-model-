import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type APIRequestContext, type BrowserContext, type Page } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import type { FrequencyResult } from "../web/src/features/microscope/tokenFrequencies/tokenFrequencyApi";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const endpoint = "/api/model-token-frequencies/";
const title = "Token frequencies";
const stageLink = "Explore saved token frequencies";

async function authoredRun(request: APIRequestContext, privateData = false) {
  const text = [
    "ab ab ab ".repeat(330) + "A brass gauge marks seven narrow bends. ".repeat(12),
    "ab ab ".repeat(190) + "🌙é ".repeat(7),
  ];
  const uploaded = await request.post("/api/datasets", { data: {
    name: privateData ? "Private authored tide log" : "Authored tide log",
    private: privateData, sources: text.map((sample, index) => ({ type: "text", title: `Tide note ${index}`, text: sample })),
  } });
  expect(uploaded.ok(), await uploaded.text()).toBeTruthy();
  const dataset: DatasetInfo = await uploaded.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "bpe", vocab_size: 270 } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16, block_size: 32,
    batch_size: 6, dropout: 0, steps: 3, checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "ab",
    warmup_steps: 0, seed: 71, save_initial: true,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return { run, dataset, tokeniser };
}

function nativeCounts(dataset: string, tokeniser: string, split: "train" | "val") {
  const data = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  const folder = join(data, "datasets", dataset, "encoded", tokeniser);
  const record = JSON.parse(readFileSync(join(folder, "manifest.json"), "utf8")) as {
    tokeniser: { vocab_size: number; dtype: string };
    splits: Record<string, { shards: { file: string; tokens: number }[] }>;
  };
  expect(record.tokeniser.dtype).toBe("uint16");
  const counts = Array<number>(record.tokeniser.vocab_size).fill(0);
  let total = 0;
  const digest = createHash("sha256");
  for (const shard of record.splits[split === "train" ? "train" : "validation"]!.shards) {
    const raw = readFileSync(join(folder, shard.file));
    expect(raw.length).toBe(shard.tokens * 2);
    const canonical = Buffer.alloc(shard.tokens * 4);
    for (let index = 0; index < shard.tokens; index++) {
      const id = raw.readUInt16LE(index * 2);
      counts[id] = counts[id]! + 1;
      canonical.writeUInt32LE(id, index * 4);
      total++;
    }
    digest.update(canonical);
  }
  return { total, counts, sha256: digest.digest("hex") };
}

async function guard(context: BrowserContext, page: Page, baseURL: string) {
  const local = new URL(baseURL).origin;
  const problems: string[] = [];
  const actions: string[] = [];
  await context.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.origin === local) return route.fallback();
    problems.push(`Outside the lab: ${url.origin}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => {
    if (["error", "warning"].includes(message.type())) problems.push(message.text());
  });
  page.on("request", request => {
    const url = new URL(request.url());
    if (!url.pathname.startsWith(endpoint)) return;
    expect(url.search).toBe("");
    actions.push(url.pathname.slice(endpoint.length));
  });
  const count = () => page.waitForResponse(response => new URL(response.url()).pathname === `${endpoint}result`);
  return { actions, problems, count };
}

test("shows complete native training and validation counts in the two browser themes", async ({
  context, page, request, baseURL,
}, info) => {
  const { run, dataset, tokeniser } = await authoredRun(request);
  const { actions, problems, count } = await guard(context, page, baseURL!);
  await page.goto(`/microscope?run=${run.id}&step=0&compare=3&panel=tokeniser`);
  await expect(page).toHaveTitle("Model microscope · Model lab");
  const stage = page.getByRole("tabpanel", { name: "Tokeniser" });
  const link = stage.getByRole("link", { name: stageLink });
  const exact = `/microscope?run=${run.id}&step=0&compare=3&panel=tokeniser&view=token-frequencies`;
  await expect(link).toHaveAttribute("href", exact);
  await link.press("Enter");
  await expect(page).toHaveURL(new URL(exact, baseURL!).href);
  const panel = page.getByRole("region", { name: title, exact: true });
  await expect(panel.getByRole("heading", { name: "Choose a split to count" })).toBeVisible();
  await panel.getByText("Why count tokens?", { exact: true }).press("Enter");
  expect(actions).toEqual([]);
  const button = panel.getByRole("button", { name: "Count tokens", exact: true });

  for (const split of ["train", "val"] as const) {
    if (split === "val") {
      await page.getByRole("combobox", { name: "Saved step" }).selectOption("2");
      await expect(panel.getByRole("heading", { name: "Verified token occurrences" })).toHaveCount(0);
      await panel.getByRole("combobox", { name: "Dataset split" }).selectOption("val");
    }
    const pending = count();
    await button.press("Enter");
    const response = await pending;
    expect(response.ok(), await response.text()).toBeTruthy();
    const actual: FrequencyResult = await response.json();
    const native = nativeCounts(dataset.id, tokeniser.id, split);
    expect(actual.source.format).toBe(split === "train" ? "checkpoint" : "snapshot");
    expect(actual.counts).toEqual(native.counts);
    expect(actual.observed_ids).toBe(native.total);
    expect(actual.input.ids_sha256).toBe(native.sha256);
    expect(actual.vocabulary.type).toBe("bpe");
    const expectedTop = native.counts.map((value, id) => ({ value, id })).filter(row => row.value > 0)
      .sort((a, b) => b.value - a.value || a.id - b.id)[0]!;
    const first = panel.getByRole("region", { name: "Most common pieces" }).getByRole("button").first();
    await expect(first).toHaveAccessibleName(new RegExp(`ID ${expectedTop.id},.*${expectedTop.value.toLocaleString("en-GB")} occurrence`));
    await first.press("Enter");
    await expect(panel.getByRole("button", { name: `Inspect vocabulary ID ${expectedTop.id}`, exact: true })).toHaveAttribute("aria-pressed", "true");
    const evidence = info.outputPath(`native-${split}-counts.json`);
    writeFileSync(evidence, JSON.stringify({ native, observed: actual }, null, 2) + "\n");
    await info.attach(`Native ${split} counts and result`, { contentType: "application/json", path: evidence });
    if (split !== "train") continue;

    const zero = native.counts.findIndex(value => value === 0);
    expect(zero).toBeGreaterThanOrEqual(0);
    const search = panel.getByRole("searchbox", { name: "Find by text or ID" });
    const distribution = panel.getByText("Vocabulary entries by number of occurrences", { exact: true });
    await search.fill("ab");
    await distribution.press("Enter");
    await expect(panel.getByRole("list", { name: "Occurrence ranges" })).toContainText("0 occurrences");
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
      for (const theme of ["Light", "Dark"]) {
        await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).press("Enter");
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
        await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
        const screenshot = info.outputPath(`token-frequencies-${width}-${theme.toLowerCase()}.png`);
        await panel.locator(".token-frequency-results").screenshot({
          path: screenshot, animations: "disabled", style: ".shell__header { visibility: hidden; }",
        });
        await info.attach(`Token frequencies ${width} ${theme}`, { path: screenshot, contentType: "image/png" });
      }
    }
    await search.fill("");
    await search.focus();
    await search.pressSequentially(String(zero));
    const zeroButton = panel.getByRole("button", { name: `Inspect vocabulary ID ${zero}`, exact: true });
    await zeroButton.press("Enter");
    await expect(panel.getByText(`0 out of ${native.total.toLocaleString("en-GB")} stored IDs`)).toBeVisible();
  }
  expect(actions.filter(action => action === "start")).toHaveLength(2);
  expect(actions.filter(action => action === "result")).toHaveLength(2);
  await panel.getByText("Why count tokens?", { exact: true }).press("Enter");
  await panel.getByRole("link", { name: "Count saved tokens from a terminal" }).press("Enter");
  await expect(page.getByRole("heading", { name: "Count the pieces in the actual training input", exact: true })).toBeVisible();
  expect(problems).toEqual([]);
});

test("private consent gates counts and an unavailable comparison suppresses the panel", async ({ context, page, request, baseURL }) => {
  const { run } = await authoredRun(request, true);
  const { actions, problems, count } = await guard(context, page, baseURL!);
  await page.goto(`/microscope?run=${run.id}&step=0&compare=999&panel=tokeniser`);
  await expect(page.getByRole("heading", { name: "Requested comparison unavailable" })).toBeVisible();
  await page.getByRole("checkbox", { name: "Use this private model" }).press("Space");
  await expect(page.getByRole("region", { name: "Saved model state" })).toBeVisible();
  await expect(page.getByRole("link", { name: stageLink })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Count tokens", exact: true })).toHaveCount(0);
  expect(actions).toEqual([]);

  await page.goto(`/microscope?run=${run.id}&step=0&panel=tokeniser`);
  const consent = page.getByRole("checkbox", { name: "Use this private model" });
  await expect(consent).not.toBeChecked();
  await expect(page.getByRole("link", { name: stageLink })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Count tokens", exact: true })).toHaveCount(0);
  await consent.press("Space");
  await page.getByRole("tabpanel", { name: "Tokeniser" }).getByRole("link", { name: stageLink }).press("Enter");
  const button = page.getByRole("button", { name: "Count tokens", exact: true });
  await expect(button).toBeVisible();
  expect(actions).toEqual([]);
  const pending = count();
  await button.press("Enter");
  const response = await pending;
  expect(response.ok(), await response.text()).toBeTruthy();
  await expect(page.getByRole("table", { name: "Frozen vocabulary counts" })).toBeVisible();
  await consent.press("Space");
  await expect(page.getByRole("table", { name: "Frozen vocabulary counts" })).toHaveCount(0);
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage, ...sessionStorage }))).not.toContain("A brass gauge");
  expect(problems).toEqual([]);
});
