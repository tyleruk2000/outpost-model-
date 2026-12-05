import { expect, test } from "@playwright/test";
import type { DatasetInfo, InspectResult, RunInfo, RunMetrics, TokeniserInfo } from "../web/src/api/types";

test("keeps a real starting checkpoint for an ordinary private GPT run", async ({ context, page, request, baseURL }, info) => {
  const lab = new URL(baseURL!);
  const errors: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === lab.origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });

  const text = Array.from({ length: 24 }, (_, index) =>
    `River note ${index}. The stones beside the water are warm. The reeds bend when the water rises.`).join("\n");
  const saved = await request.post("/api/datasets", { data: {
    name: "Private river notebook", private: true, sources: [{ type: "text", title: "River notes", text }],
  } });
  expect(saved.ok(), await saved.text()).toBeTruthy();
  const dataset: DatasetInfo = await saved.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");

  const config = new URLSearchParams({ dataset_id: dataset.id, tokeniser_id: tokeniser.id,
    device: "cpu", n_layer: "1", n_head: "2", n_embd: "32", block_size: "16", batch_size: "2", dropout: "0.35",
    steps: "3", checkpoint_interval: "2", eval_interval: "3", warmup_steps: "0", seed: "71" });
  await page.setViewportSize({ width: 1440, height: 1080 });
  await page.goto(`/train?${config}`);
  const startingWeights = page.getByRole("checkbox", { name: "Save starting weights" });
  await expect(startingWeights).toBeChecked();
  await startingWeights.press("Space");
  await expect(startingWeights).not.toBeChecked();
  await startingWeights.press("Space");
  await expect(startingWeights).toBeChecked();
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  const admitted = page.waitForResponse(response => new URL(response.url()).pathname === "/api/runs" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Start training", exact: true }).press("Enter");
  const response = await admitted;
  expect(response.ok(), await response.text()).toBeTruthy();
  const run: RunInfo = await response.json();
  expect(run.config).toMatchObject({ save_initial: true, device: "cpu", trained_on: { dataset_private: true } });
  await expect(page).toHaveURL(new RegExp(`/runs/${run.id}$`));
  await expect(page.getByRole("region", { name: "Run status" }).getByText("Finished", { exact: true })).toBeVisible();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect((await (await request.get(`/api/runs/${run.id}`)).json()).checkpoints).toEqual([0, 2, 3]);
  const metrics: RunMetrics = await (await request.get(`/api/runs/${run.id}/metrics`)).json();
  expect(metrics.steps.map(row => row.step)).toEqual([1, 2, 3]);
  expect(metrics.evals.map(row => row.step)).toEqual([3]);

  const initial = page.getByRole("row", { name: /starting weights/ });
  await expect(initial.getByRole("cell").nth(0)).toHaveText("–");
  await expect(initial.getByRole("cell").nth(1)).toHaveText("–");
  await expect(page.getByRole("link", { name: "Open step 2 in Explore" })).toBeVisible();
  await expect(page.getByRole("link", { name: "Open step 3 in Explore" })).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 1080 });
  const checkpoints = page.getByRole("region", { name: "Checkpoints", exact: true }).filter({
    has: page.getByRole("heading", { name: "Checkpoints", exact: true }),
  });
  await info.attach("ordinary-gpt-checkpoints", {
    body: await checkpoints.screenshot(), contentType: "image/png",
  });
  await initial.getByRole("link", { name: "Open step 0 in Explore" }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Checkpoint", exact: true })).toHaveValue("0");
  await expect(page.getByRole("listbox", { name: "Tokens of the prompt" }).getByRole("option").first()).toBeVisible();

  const frames = [];
  for (const step of [0, 2, 3]) {
    const probe = await request.post("/api/inspect", { data: {
      run_id: run.id, step, text: "The stones", parts: ["embeddings", "odds"],
    } });
    expect(probe.ok(), await probe.text()).toBeTruthy();
    const observed: InspectResult = await probe.json();
    frames.push({ step, ids: observed.tokens.map(token => token.id),
      weight: observed.embeddings!.token[observed.position]![0], top: observed.odds!.raw[0] });
  }
  const [zero, intermediate, final] = frames;
  expect(zero!.ids).toEqual(intermediate!.ids);
  expect(zero!.ids).toEqual(final!.ids);
  expect(zero!.weight).not.toEqual(final!.weight);
  expect(zero!.top).not.toEqual(final!.top);
  await info.attach("actual-checkpoint-observations", {
    body: JSON.stringify({ frames, losses: metrics.steps.map(row => ({ step: row.step, loss: row.loss })) }, null, 2),
    contentType: "application/json",
  });
  await info.attach("saved-starting-weights-in-explore", { body: await page.screenshot(), contentType: "image/png" });
  expect(errors).toEqual([]);
});
