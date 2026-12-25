import { expect, test, type TestInfo } from "@playwright/test";
import type { KindEstimate } from "../web/src/api/types";
import { formatBytes } from "../web/src/components/format";
import { assertDisposableDataDir } from "./disposable-data.mjs";

// The run of the fleet guide that peaked near 10 GB while the subtotal read 0.47 GB.
const LARGE = { n_layer: "12", n_embd: "448", n_head: "8", block_size: "512", batch_size: "32" };

test("Train shows the estimated peak while training beside the subtotal, by keyboard, at 390 and 1280 px", async ({ page, request }, info: TestInfo) => {
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  assertDisposableDataDir((await system.json()).data_dir);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  const dataset = await (await request.post("/api/datasets", { data: { name: "Peak example", sources: [{ type: "sample" }] } })).json();
  const tokeniser = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char", vocab_size: null } });
  expect(tokeniser.ok(), await tokeniser.text()).toBe(true);
  const query = new URLSearchParams({ dataset_id: dataset.id, tokeniser_id: (await tokeniser.json()).id, ...LARGE });

  for (const width of [390, 1280]) {
    await page.setViewportSize({ width, height: 900 });
    const answered = page.waitForResponse(response => response.url().endsWith("/api/kinds/gpt/estimate")
      && response.request().postDataJSON()?.config?.n_layer === 12);
    await page.goto(`/train?${query}`);
    const estimate = await (await answered).json() as KindEstimate;
    const peak = estimate.training_peak!;
    expect(peak.device).toBe(estimate.device);
    expect(peak.total).toBeGreaterThan(estimate.memory!.training.core_tensor_bytes);

    const region = page.getByRole("region", { name: "What this will train" });
    const disclosure = region.locator("summary", { hasText: "Memory and saved files" });
    await disclosure.focus();
    await page.keyboard.press("Enter");
    const figure = region.getByTestId("estimate-training-peak");
    await figure.scrollIntoViewIfNeeded();
    await expect(figure).toBeVisible();
    await expect(figure).toContainText(`Estimated peak while training ${formatBytes(peak.total)}`);
    await expect(figure).toContainText(/Not measured on Linux, on NVIDIA cards or with other PyTorch versions/);
    await expect(figure).toContainText(peak.device === "mps" ? /1 GiB that PyTorch's MPS allocator/ : /working space\./);
    if (peak.total > peak.machine_memory_bytes) {
      await expect(figure).toContainText(`more than the ${formatBytes(peak.machine_memory_bytes)} of memory this computer has`);
    }
    // Beside the figure the screen showed alone before, which is unchanged.
    const stage = region.getByRole("region", { name: /^Training on / });
    await expect(stage.getByText(/^Accounted subtotal/)).toContainText(formatBytes(estimate.memory!.training.core_tensor_bytes));
    // Information only: training can still be started.
    await expect(page.getByRole("button", { name: "Start training", exact: true })).toBeEnabled();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await stage.screenshot({ path: info.outputPath(`train-training-peak-${width}.png`), animations: "disabled" });
    }
  }
  expect(errors).toEqual([]);
});
