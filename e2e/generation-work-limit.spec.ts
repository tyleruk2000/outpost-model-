import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

// Generation's limit of 1.2 trillion estimated multiply-adds is sized so the lab's own presets
// fit with a vocabulary of up to 8,192 tokens: a Medium-shaped run writes in Explore's step-through with its whole context full.
// A model larger than the presets is refused, in place in Explore's race, saying how many tokens
// fit. Chat keeps to no such limit, so a conversation past the context still replies.
test("a Medium-shaped run writes with a full context, a larger model is refused, and Chat is not limited", async ({ page, request, context, baseURL }, info) => {
  test.setTimeout(240_000);
  page.setDefaultTimeout(20_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const lab = new URL(baseURL!);
  const issues: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === lab.origin) return route.fallback();
    issues.push("Request outside the disposable lab");
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => issues.push(error.message));
  const posted = async (path: string, data: object) => {
    const response = await request.post(path, { data });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const waitFor = (path: string, status: string) => expect.poll(async () => (await (await request.get(path)).json()).status, { timeout: 60_000 }).toBe(status);
  const text = "The kettle is full. The torch is by the door. The water is in the cupboard.\n".repeat(60);
  const dataset = await posted("/api/datasets", { name: "Work limit notes", sources: [{ type: "text", title: "Notes", text }] });
  await waitFor(`/api/datasets/${dataset.id}`, "ready");
  const tokeniser = await posted("/api/tokenisers", { dataset_id: dataset.id, type: "char" });
  await waitFor(`/api/tokenisers/${tokeniser.id}`, "ready");
  const train = async (shape: object) => {
    const run = await posted("/api/runs", { kind: "gpt", config: {
      dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", block_size: 256, batch_size: 1, dropout: 0,
      steps: 1, checkpoint_interval: 1, snapshot_interval: 0, eval_interval: 1, learning_rate: 0.003, weight_decay: 0.1,
      grad_clip: 1, sampling: "random", sample_prompt: "The", warmup_steps: 0, seed: 5, save_initial: false, ...shape,
    } });
    await waitFor(`/api/runs/${run.id}`, "finished");
    return run;
  };
  // The Medium preset's shape, and one larger than any preset (8 layers of width 384).
  const run = await train({ n_layer: 6, n_head: 6, n_embd: 288 });
  const larger = await train({ n_layer: 8, n_head: 2, n_embd: 384 });
  const long = "The torch is by the door. ".repeat(12);

  // Generation asks for an exact number of tokens, so too many is refused before it starts.
  const refused = await request.post("/api/generate", { data: { run_id: larger.id, text: long, max_new_tokens: 500 } });
  expect(refused.status()).toBe(413);
  const error = (await refused.json()).error;
  expect(error.code).toBe("generation_work_limit");
  expect(error.message).toContain("more than the lab's limit of 1.2 trillion");
  expect(error.hint).toMatch(/^Ask for at most \d+ new tokens?,/);

  // Chat keeps to no multiply-add limit (owner's decision of 19 December 2026): a message
  // longer than the 256-token context still gets a reply.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/chat?run=${run.id}`);
  const message = page.getByRole("textbox", { name: "Your message" });
  await message.fill(long);
  await page.getByRole("button", { name: "Send", exact: true }).press("Enter");
  await expect(page.getByText(/Ended at the new line in the last token|Stopped at the limit of 100 tokens before writing a new line/).first()).toBeVisible({ timeout: 90_000 });
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: info.outputPath("chat-past-context-390.png") });
  // Explore's step-through writes through generation. A Medium-shaped run with its whole
  // 256-token context full writes a token, then 20 more.
  const panels = page.getByRole("navigation", { name: "Panels on this page" });
  const openStepThrough = async (runId: string) => {
    await page.goto(`/explore?run=${runId}&step=1`);
    const promptTokens = page.getByRole("listbox", { name: "Tokens of the prompt" });
    await expect(promptTokens.getByRole("option").first()).toBeVisible({ timeout: 60_000 });
    await page.getByRole("textbox", { name: "Prompt" }).fill(long);
    await page.getByRole("button", { name: "Run the prompt", exact: true }).press("Enter");
    // Explore keeps the last 256 tokens, the context.
    await expect(promptTokens.getByRole("option")).toHaveCount(256, { timeout: 60_000 });
    const toggle = panels.getByRole("button", { expanded: false });
    if (await toggle.isVisible()) await toggle.press("Enter");
    await panels.getByRole("link", { name: "Step through", exact: true }).press("Enter");
    return page.getByRole("region", { name: "Step through" });
  };
  let stepThrough = await openStepThrough(run.id);
  const written = stepThrough.getByRole("listbox", { name: "The text so far" }).getByRole("option", { name: /\(generated\)$/ });
  await stepThrough.getByRole("button", { name: "Next token", exact: true }).press("Enter");
  await expect(written).toHaveCount(1, { timeout: 60_000 });
  await stepThrough.getByRole("button", { name: "Run 20", exact: true }).press("Enter");
  await expect(written).toHaveCount(21, { timeout: 90_000 });
  await expect(stepThrough.getByRole("alert")).toHaveCount(0);

  // The larger model's race of 500 tokens past the context is refused in place, by keyboard.
  stepThrough = await openStepThrough(larger.id);
  await stepThrough.getByRole("spinbutton", { name: "Tokens to write" }).fill("500");
  await stepThrough.getByRole("button", { name: "Race: cache on against cache off", exact: true }).press("Enter");
  const refusal = stepThrough.getByRole("alert");
  await expect(refusal).toContainText("Writing 500 new tokens after this");
  await expect(refusal).toContainText("more than the lab's limit of 1.2 trillion");
  await expect(refusal).toContainText(/Ask for at most \d+ new tokens?, or use a shorter input or a smaller model\./);
  await expect(refusal).toContainText("generation_work_limit");
  const again = refusal.getByRole("button", { name: "Try again", exact: true });
  await again.focus();
  await expect(again).toBeFocused();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await refusal.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("race-refused-390.png") });
  expect(issues).toEqual([]);
});
