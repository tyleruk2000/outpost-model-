import { expect, test } from "@playwright/test";

// The run page on a phone (390 x 844): the summary strip is compact, so the top of the
// loss chart is in the first screen without scrolling; the rest of the facts are one
// disclosure away; nothing scrolls sideways. Light and dark.
test("the run page's loss chart starts in the first screen on a phone", async ({ page, request }) => {
  const json = async (response: Promise<import("@playwright/test").APIResponse>) => {
    const answer = await response;
    expect(answer.ok(), await answer.text()).toBeTruthy();
    return answer.json();
  };
  const text = Array.from({ length: 30 }, (_, index) => `Line ${index}: the hen planted the wheat and the cat slept.`).join("\n");
  const dataset = await json(request.post("/api/datasets", { data: { name: "Phone hen story", sources: [{ type: "text", title: "Hen", text }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokeniser = await json(request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } }));
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const run = await json(request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16, block_size: 16,
    batch_size: 2, dropout: 0, steps: 6, checkpoint_interval: 3, eval_interval: 3, eval_iters: 1, learning_rate: 0.003,
    warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "The", seed: 91,
  } } }));
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");

  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto(`/runs/${run.id}`);
    await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.reload();
    const strip = page.getByRole("region", { name: "This run at a glance", exact: true });
    await expect(strip.getByText("6 of 6 updates", { exact: true })).toBeVisible();
    const loss = page.getByRole("heading", { name: "Loss", exact: true });
    await expect(loss).toBeVisible();
    const chart = page.locator("div.run-chart").filter({ has: loss }).locator("svg.chart__svg").first();
    // At least the top 40 px of the drawing is in the first screen, before any scroll.
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    const top = (await chart.boundingBox())!.y;
    expect(top + 40).toBeLessThanOrEqual(844);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    // Every fact and its line is one action away, by keyboard.
    const more = strip.getByRole("button", { name: "All six facts and what they mean", exact: true });
    await more.focus();
    await page.keyboard.press("Enter");
    await expect(strip.getByRole("button", { name: "Show only the key facts", exact: true })).toHaveAttribute("aria-expanded", "true");
    await expect(strip.getByText("Trained", { exact: true })).toBeVisible();
    await expect(strip).toContainText("A uniform guess over");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
});
