import { expect, type Page, test } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// A failed run's training loop on its own page (lab-e5i phase 7: no end-to-end spec covered a
// failed run). The run is a real finished one, its records as the server wrote them, shown as the
// server shows a run that failed after its last recorded step: the loop keeps what it ran, the end
// box says "Failed" with the record's message, it is reached by keyboard, and the whole page keeps
// within 390 px in both themes, at the usual size, with wider text and at twice the text size (the
// header's step count included).

const ERROR = { code: "training_failed", message: "Training failed: the token file went away",
  hint: "Look at the settings and start the run again; if it fails again, the lab's log has the details." };

async function failedRun(page: Page): Promise<string> {
  const request = page.request;
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const text = Array.from({ length: 20 }, (_, index) => `Harbour log ${index}. The tide came in at dawn.`).join("\n");
  const dataset = await createDataset(request, {
    name: "Harbour log for a failed run's loop", private: true, sources: [{ type: "text", title: "Harbour log", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 32, block_size: 32,
    seed: 5, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "The", warmup_steps: 0, sampling: "random",
  });
  await waitForRun(request, run.id);
  const failed = (item: RunInfo) => item.id === run.id ? { ...item, status: "failed", step: 2, total_steps: 4, error: ERROR } : item;
  await page.route(/\/api\/runs(\?.*)?$/, async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: (await answer.json() as RunInfo[]).map(failed) });
  });
  await page.route(new RegExp(`/api/runs/${run.id}$`), async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: failed(await answer.json() as RunInfo) });
  });
  return run.id;
}

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("a failed run's loop says where it ended, by keyboard, and its page keeps within 390 px", async ({ page }, testInfo) => {
  test.setTimeout(180_000);
  const runId = await failedRun(page);
  for (const theme of ["light", "dark"] as const) {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    await page.goto(`/runs/${runId}`);
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    const loop = page.getByRole("group", { name: /^One training step, and what the loop did: one tab stop/ });
    // The loop keeps what the run's records hold: two steps made and the evaluation at step 2.
    await expect(loop.getByRole("button", { name: /^Model call\. Making predictions\. Done\. Ran 2 times\./ })).toBeVisible();
    await loop.getByRole("button").first().focus();
    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    const end = loop.getByRole("button", { name: `End. Failed. Failed. After step 2 was recorded: ${ERROR.message}.` });
    await expect(end).toHaveAttribute("aria-pressed", "true");
    await expect(end).toBeFocused();
    const figure = loop.locator("xpath=ancestor::figure[1]");
    await expect(figure).toContainText(ERROR.hint);
    await expect(page.locator(".run-header__status .progress__text")).toHaveText("step 2 of 4");
    const wide = testInfo.outputPath(`failed-loop-${theme}-1440.png`);
    await figure.screenshot({ path: wide });
    await testInfo.attach(`failed-loop-${theme}-1440`, { path: wide, contentType: "image/png" });
    await page.setViewportSize({ width: 390, height: 844 });
    await noPageOverflow(page, 390, `failed run, ${theme}`);
    for (const [size, css] of [["wider text", WIDER], ["twice the text size", "html { font-size: 200% !important; }"],
      ["wider text at twice the size", `${WIDER}\nhtml { font-size: 200% !important; }`]] as const) {
      const tag = await page.addStyleTag({ content: css });
      await noPageOverflow(page, 390, `failed run, ${theme}, ${size}`);
      const shot = testInfo.outputPath(`failed-loop-${theme}-390-${size.replaceAll(" ", "-")}.png`);
      await figure.screenshot({ path: shot });
      await testInfo.attach(`failed-loop-${theme}-390-${size}`, { path: shot, contentType: "image/png" });
      await tag.evaluate(node => node.remove());
    }
  }
});
