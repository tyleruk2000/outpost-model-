import { expect, test } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// The runs list on a phone with larger text (twice the size, alone and with the suite's wider
// text, e2e/widen-text.ts; the wider text at 1.25 and 1.5 times the size), in both themes:
// each run's figures (its steps, last validation loss, model, disk and start) stay within
// 390 px. With wider text at twice the size the terms'
// column took its longest term's full width ("Last validation loss"), leaving the values none,
// and the step count and "none yet" reached 678 px; at twice the size alone the step count
// reached 458 px (lab-8cd).

const sizes = {
  // Two columns too cramped for the step count: at a 16rem threshold the item kept them here
  // and "12,345 / 100,000" reached 424 px.
  "wider text at 1.25 times the size": `${WIDER}\nhtml { font-size: 125% !important; }`,
  "wider text at 1.5 times the size": `${WIDER}\nhtml { font-size: 150% !important; }`,
  "twice the text size": "html { font-size: 200% !important; }",
  "wider text at twice the size": `${WIDER}\nhtml { font-size: 200% !important; }`,
};

// The list polls: a request this spec's route is still answering when the test ends, passed or
// failed, would otherwise fail the whole run with "route.fetch: Test ended". The route's handler
// asserts nothing, so the only errors let go here are those of a fetch cut short.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("the runs list's figures keep within 390 px with larger text, in both themes", async ({ page, request }) => {
  test.setTimeout(90_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const text = Array.from({ length: 20 }, (_, index) => `Harbour note ${index}. Grey gulls circle the quay.`).join("\n");
  const dataset = await createDataset(request, {
    name: "Harbour notes for the runs list at twice the text size", private: true, sources: [{ type: "text", title: "Harbour notes", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 32, block_size: 32,
    seed: 5, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "Grey", warmup_steps: 0, sampling: "random",
  });
  await waitForRun(request, run.id);
  // This run as the list shows one with no validation yet and a long run's step count.
  await page.route(/\/api\/runs(\?.*)?$/, async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    const body = await answer.json() as RunInfo[];
    const mark = (item: RunInfo) => item.id === run.id ? { ...item, last_val_loss: null, step: 12_345, total_steps: 100_000 } : item;
    await route.fulfill({ response: answer, json: body.map(mark) });
  });
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto("/");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    for (const [size, css] of Object.entries(sizes)) {
      await page.goto("/runs");
      await page.addStyleTag({ content: css });
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      const item = page.locator(".run-item").filter({ has: page.getByRole("link", { name: run.id, exact: true }) });
      await expect(item.getByText("none yet", { exact: true })).toBeVisible();
      await expect(item.getByText("12,345 / 100,000", { exact: true })).toBeVisible();
      const label = `${theme}, ${size}`;
      await expect.poll(() => item.locator(".run-item__facts").evaluate(facts => [...facts.querySelectorAll("*")]
        .filter(element => element.getClientRects().length > 0)
        .map(element => ({ element, box: element.getBoundingClientRect() }))
        .filter(({ box }) => box.width > 0 && box.right > 390.5)
        .map(({ element, box }) => `${element.tagName.toLowerCase()} "${(element.textContent ?? "").trim().slice(0, 30)}" [..${Math.round(box.right)}]`)),
      { message: `${label}: the run's figures reaching past the window` }).toEqual([]);
      await noPageOverflow(page, 390, label);
    }
  }
});
