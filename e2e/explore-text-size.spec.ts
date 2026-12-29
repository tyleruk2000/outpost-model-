import { expect, type Locator, type Page, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

// Explore and Chat at 390 px with the reader's text at twice its size, alone and in the suite's
// wider text (e2e/widen-text.ts). Before lab-251 the Run and Checkpoint fields kept a 12rem
// minimum, 384 px at this size in a 276 px column, and Explore's next-token odds kept four
// columns (a token, its bar and two chances) side by side, so the page scrolled sideways and
// the two chances were drawn past the edge. In the wider text the stage strip's longest name, the
// chosen token's line and the softmax-by-hand table also reached past it.
//
// Also the Walkthrough's matrices (TraceValue, the one use of the shared heatmap not seen in
// lab-fr5's review; "Next step" is the Walkthrough panel's, not Step through's): their row labels
// stay apart and within the window at the usual size and at twice it.

const sizes = {
  "twice the text size": "html { font-size: 200% !important; }",
  "wider text at twice the size": `${WIDER}\nhtml { font-size: 200% !important; }`,
};

async function train(page: Page) {
  assertDisposableDataDir((await (await page.request.get("/api/system")).json()).data_dir);
  const text = Array.from({ length: 20 }, (_, index) => `Harbour log ${index}. The tide came in at dawn.`).join("\n");
  const dataset = await createDataset(page.request, {
    name: "Harbour log kept for Explore at twice the text size", private: true,
    sources: [{ type: "text", title: "Harbour log", text }],
  });
  const tokeniser = await fitTokeniser(page.request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(page.request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 32, block_size: 32,
    seed: 3, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "The", warmup_steps: 0, sampling: "random",
  });
  await waitForRun(page.request, run.id);
  return run.id;
}

/** Labels of `list` that overlap one another or reach past the window, as text. */
function labelFaults(list: Locator, width: number): Promise<string[]> {
  return list.evaluate((element, edge) => {
    const boxes = [...element.children].map(child => ({ text: child.textContent ?? "", box: child.getBoundingClientRect() }));
    const found: string[] = [];
    for (const [index, { text, box }] of boxes.entries()) {
      if (box.right > edge + 0.5 || box.left < -0.5) found.push(`${text} past the window [${Math.round(box.left)}..${Math.round(box.right)}]`);
      const next = boxes[index + 1];
      if (next && box.bottom > next.box.top + 0.5 && box.top < next.box.bottom - 0.5 && box.right > next.box.left + 0.5 && box.left < next.box.right - 0.5) {
        found.push(`${text} over ${next.text}`);
      }
    }
    return found;
  }, width);
}

test("Explore's and Chat's pickers and Explore's odds fit 390 px at twice the text size", async ({ page }) => {
  const run = await train(page);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [size, css] of Object.entries(sizes)) {
    await page.goto(`/explore?run=${run}&step=2`);
    const odds = page.locator(".bar-list--comparing").first();
    await expect(odds).toBeVisible();
    await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `explore, ${size}`);
    // Every chance is drawn inside the window, not cut off past it.
    const values = await odds.locator(".bar-list__value").evaluateAll(cells => cells.map(cell => cell.getBoundingClientRect().right));
    expect(values.length, `explore, ${size}: the odds' chances`).toBeGreaterThan(0);
    expect(Math.max(...values), `explore, ${size}: the chances within the window`).toBeLessThanOrEqual(390);

    await page.goto(`/chat?run=${run}&step=2`);
    await expect(page.getByRole("combobox", { name: "Checkpoint" })).toBeVisible();
    await page.addStyleTag({ content: css });
    const reach = await page.locator(".chat-controls__pickers").evaluate(pickers => Math.max(...[...pickers.querySelectorAll("*")].map(one => one.getBoundingClientRect().right)));
    expect(reach, `chat, ${size}: the Run and Checkpoint fields within the window`).toBeLessThanOrEqual(390);
  }

  // After a reply: the candidates' bars and the context's table of parts (review of lab-251). The
  // table scrolls in its own frame; a bar's name takes its own line, so both stay in the window.
  await page.goto(`/chat?run=${run}&step=2`);
  await expect(page.getByRole("combobox", { name: "Checkpoint" })).toBeVisible();
  // The run's dataset is private: the screen sends nothing to its model until this is ticked.
  await page.getByRole("checkbox", { name: "Use this private model" }).check();
  await page.getByRole("textbox", { name: "Your message" }).fill("The tide");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(page.getByRole("complementary", { name: "Candidates" }).getByRole("heading", { name: /^Token 1 of reply 1/ })).toBeVisible();
  await page.getByText("Explore context", { exact: true }).click();
  await page.getByText("Every part, with its tokens", { exact: true }).click();
  await expect(page.getByRole("table", { name: "The parts of the context of reply 1, in order" })).toBeVisible();
  for (const [size, css] of Object.entries(sizes)) {
    const tag = await page.addStyleTag({ content: css });
    await noPageOverflow(page, 390, `chat after a reply, ${size}`);
    await tag.evaluate(node => node.remove());
  }
});

test("the Walkthrough's matrices keep their row labels apart at 390 px", async ({ page }) => {
  const run = await train(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/explore?run=${run}&step=2`);
  await page.getByRole("textbox", { name: "Prompt" }).fill("Harbour log 12. The tide came in at");
  await page.getByRole("button", { name: "Run the prompt", exact: true }).click();
  const index = page.getByRole("navigation", { name: "Panels on this page" });
  await index.getByRole("button", { expanded: false }).press("Enter");
  await index.getByRole("link", { name: "Walkthrough", exact: true }).press("Enter");
  const walk = page.getByRole("region", { name: "Walkthrough", exact: true });
  const next = walk.getByRole("button", { name: "Next step", exact: true });
  // Query, key and value (rows named query, key, value), then the scores (rows named by token).
  const seen: string[] = [];
  for (let step = 0; step < 40 && seen.length < 2; step++) {
    const labels = walk.locator("figure.heatmap .heatmap__row-labels");
    if (await labels.count()) {
      const first = await labels.first().locator("li").first().textContent();
      if (!seen.includes(first ?? "")) {
        seen.push(first ?? "");
        for (const css of ["", ...Object.values(sizes)]) {
          const tag = css ? await page.addStyleTag({ content: css }) : null;
          await expect.poll(() => labelFaults(labels.first(), 390), { message: `row labels from "${first}" at ${css || "the usual size"}` }).toEqual([]);
          await tag?.evaluate(node => node.remove());
        }
      }
    }
    await next.click();
  }
  expect(seen.length, "two kinds of matrix reached").toBe(2);
});
