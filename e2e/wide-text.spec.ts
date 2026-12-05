/**
 * The lab uses the system's own typeface, so the same screen is measured with a
 * different font on every machine. This widens all text, whatever the font, and checks
 * that the main screens still have no page scroll at 390 px.
 */

import { expect, test, type APIRequestContext } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";

// About as much wider as DejaVu Sans is than Inter, on top of whatever font is here.
const WIDER = "*, *::before, *::after { letter-spacing: 0.08em !important; }";

async function train(request: APIRequestContext) {
  const text = Array.from({ length: 20 }, (_, index) => `Harbour note ${index}. Grey gulls circle the quay.`).join("\n");
  const created = await request.post("/api/datasets", { data: {
    name: "Authored harbour notes for checking wide text", private: true, sources: [{ type: "text", title: "Harbour notes", text }],
  } });
  expect(created.ok(), await created.text()).toBeTruthy();
  const dataset: DatasetInfo = await created.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 64, block_size: 64,
    seed: 5, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "Grey", warmup_steps: 0, sampling: "random",
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return run;
}

test("keeps the main screens within 390 px when text is wider than this machine's font", async ({ page, request }) => {
  test.setTimeout(90_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const run = await train(request);
  await page.setViewportSize({ width: 390, height: 844 });
  const screens = ["/", "/datasets", "/tokenisers", `/runs/${run.id}`, `/chat?run=${run.id}&step=2`,
    `/explore?run=${run.id}&step=2`, `/microscope?run=${run.id}&step=2&view=architecture`, "/learn", "/guides"];
  const wide: string[] = [];
  for (const path of screens) {
    await page.goto(path);
    await page.addStyleTag({ content: WIDER });
    await expect(page.getByRole("main")).toBeVisible();
    await expect(page.getByText(/^Loading/)).toHaveCount(0);
    const width = await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth));
    if (width > 390) wide.push(`${path}: ${width} px`);
  }
  expect(wide).toEqual([]);
});
