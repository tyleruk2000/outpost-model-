import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test.skip(process.env.MODELLAB_E2E_RETENTION !== "1", "Requires the disposable managed browser lab");

async function savedRun(request: APIRequestContext) {
  const text = Array.from({ length: 28 }, (_, index) =>
    `Notebook entry ${index}. Three red boats turn slowly. A gull drops a shell by the pier.\n`).join("");
  const dataset = await request.post("/api/datasets", { data: {
    name: "Disposable retention notes", private: false, sources: [{ type: "text", title: "Notes", text }],
  } });
  expect(dataset.ok(), await dataset.text()).toBeTruthy();
  const prepared: DatasetInfo = await dataset.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${prepared.id}`)).json()).status).toBe("ready");
  const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: prepared.id, type: "char" } });
  expect(tokeniser.ok(), await tokeniser.text()).toBeTruthy();
  const tokens: TokeniserInfo = await tokeniser.json();
  const trained = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: prepared.id, tokeniser_id: tokens.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 12, batch_size: 2, dropout: 0, steps: 3, checkpoint_interval: 3, snapshot_interval: 1,
    eval_interval: 3, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Notebook", warmup_steps: 0, seed: 91, save_initial: true,
  } } });
  expect(trained.ok(), await trained.text()).toBeTruthy();
  const run: RunInfo = await trained.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return run.id;
}

test("protects verified saves from two tabs and previews their actual sizes without changing the files", async ({
  page, context, request, baseURL,
}, info) => {
  const root = assertDisposableDataDir(process.env.MODELLAB_E2E_DATA);
  expect((await (await request.get("/api/system")).json()).saved_source_protection).toBe(true);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push("A request left the disposable lab");
    return route.abort("blockedbyclient");
  });
  const run = await savedRun(request);
  const runPath = `/api/runs/${run}`;
  const tabTokens: string[] = [];
  const receipts: { step: number; format: string; expected_revision: string }[] = [];
  const watch = (tab: typeof page) => {
    tab.on("pageerror", error => errors.push(error.message));
    tab.on("request", outgoing => {
      const path = new URL(outgoing.url()).pathname;
      if (path.endsWith("/acquire")) tabTokens.push(outgoing.postDataJSON().tab);
      if (path.endsWith("/protection-receipt")) receipts.push(outgoing.postDataJSON());
    });
  };

  watch(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/microscope?run=${run}&step=0&compare=3&view=embeddings`);
  const panel = page.getByRole("region", { name: "Embedding maps" });
  await expect(panel.getByRole("button", { name: "Analyse saved embeddings", exact: true })).toBeVisible();
  expect(receipts).toHaveLength(0);
  await panel.getByRole("combobox", { name: "Another saved frame" }).selectOption("2");
  await panel.getByRole("button", { name: "Add frame" }).press("Enter");
  await panel.getByRole("button", { name: "Analyse saved embeddings", exact: true }).press("Enter");
  await expect(panel.getByText("Active frame: Before training — saved step 0")).toBeVisible();
  await page.getByRole("button", { name: "Protect these saved steps", exact: true }).press("Enter");
  await expect(page.getByText("3 saved steps protected while this tab is active.")).toBeVisible();
  expect(receipts.map(({ step, format }) => [step, format])).toEqual([[0, "checkpoint"], [3, "checkpoint"], [2, "snapshot"]]);
  expect(receipts.every(source => /^[a-f0-9]{64}$/.test(source.expected_revision))).toBe(true);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await page.getByRole("region", { name: "Saved step protection" }).screenshot({ path: info.outputPath("saved-step-protection.png") });

  const second = await context.newPage();
  watch(second);
  await second.goto(`/microscope?run=${run}&step=1`);
  await second.bringToFront();
  await second.getByRole("button", { name: "Protect these saved steps", exact: true }).press("Enter");
  await expect(second.getByText("1 saved step protected while this tab is active.")).toBeVisible();
  expect(new Set(tabTokens).size).toBe(2);
  expect(receipts.at(-1)).toMatchObject({ step: 1, format: "snapshot" });
  const limit = { version: 1, mode: "limit_bytes", limit_bytes: 1, keep_initial: true, keep_final: true };
  const proposed = async () => {
    const response = await request.post(runPath + "/retention/preview", { data: { policy: limit } });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  expect((await proposed()).entries.filter((row: { protected: string[] }) =>
    row.protected.includes("browser"))).toHaveLength(4);
  await second.getByRole("button", { name: "Release protection", exact: true }).press("Enter");
  expect((await proposed()).entries.find((row: { step: number }) => row.step === 1).would_remove).toBe(true);

  await second.setViewportSize({ width: 390, height: 844 });
  await second.goto("/storage");
  const row = second.getByRole("group", { name: "GPT run", exact: true }).filter({ hasText: run });
  await row.getByRole("button", { name: "Preview saved files" }).press("Enter");
  const preview = row.getByRole("region", { name: "Saved-file preview" });
  const directory = join(root, "runs", run);
  const size = (format: string, step: number) => statSync(join(directory, `${format}s`, `step_${step}.pt`)).size;
  const total = size("checkpoint", 0) + size("checkpoint", 3) + size("snapshot", 1) + size("snapshot", 2);
  await expect(preview.getByText(`${total.toLocaleString("en-GB")} bytes measured.`)).toBeVisible();
  await preview.getByText("Saved files (4)", { exact: true }).press("Enter");
  await expect(preview.getByText("Protected by a browser tab", { exact: true })).toBeVisible();
  await preview.getByRole("textbox", { name: "Proposed limit in bytes", exact: true }).fill("1");
  await preview.getByRole("button", { name: "Preview this limit", exact: true }).press("Enter");
  await expect(preview.getByText("Proposed for removal", { exact: true })).toBeVisible();
  await expect.poll(() => second.evaluate(() => document.documentElement.scrollWidth)).toBe(390);
  await preview.screenshot({ path: info.outputPath("saved-file-preview.png") });
  await preview.getByRole("button", { name: "Close saved-file preview" }).press("Enter");
  await expect(row.getByRole("button", { name: "Preview saved files" })).toBeFocused();
  expect(existsSync(join(directory, "checkpoint-retention.json"))).toBe(false);
  expect(size("snapshot", 1) + size("snapshot", 2) + size("checkpoint", 0) + size("checkpoint", 3)).toBe(total);
  expect(errors).toEqual([]);
});
