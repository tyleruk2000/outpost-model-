import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

// The lab's 600 million multiply-add limit on generation, on a real model whose shape (the
// Medium preset's) passes it: generation refuses with how many tokens fit, and Explore shows
// that in place; Chat keeps to no such limit, so a conversation past the context still replies.
test("generation refuses past the multiply-add limit and Chat past the context still replies", async ({ page, request, context, baseURL }, info) => {
  test.setTimeout(120_000);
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
  const run = await posted("/api/runs", { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 6, n_head: 6, n_embd: 288,
    block_size: 256, batch_size: 1, dropout: 0, steps: 1, checkpoint_interval: 1, snapshot_interval: 0,
    eval_interval: 1, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "The", warmup_steps: 0, seed: 5, save_initial: false,
  } });
  await waitFor(`/api/runs/${run.id}`, "finished");

  // Generation asks for an exact number of tokens, so too many is refused before it starts.
  const refused = await request.post("/api/generate", { data: { run_id: run.id, text: "The kettle", max_new_tokens: 100 } });
  expect(refused.status()).toBe(413);
  const error = (await refused.json()).error;
  expect(error.code).toBe("generation_work_limit");
  expect(error.message).toContain("more than the lab's limit of 600 million");
  expect(error.hint).toMatch(/^Ask for at most \d+ new tokens?,/);

  // Chat keeps to no multiply-add limit (owner's decision of 19 December 2026): a message
  // longer than the 256-token context, which would need more than 600 million for even
  // one token, still gets a reply.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/chat?run=${run.id}`);
  const message = page.getByRole("textbox", { name: "Your message" });
  await message.fill("The torch is by the door. ".repeat(12));
  await page.getByRole("button", { name: "Send", exact: true }).press("Enter");
  await expect(page.getByText(/Ended at the new line in the last token|Stopped at the limit of 100 tokens before writing a new line/).first()).toBeVisible({ timeout: 90_000 });
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: info.outputPath("chat-past-context-390.png") });
  // Explore's step-through writes through generation: with the whole context full even one token
  // passes the limit, and the refusal is shown in place with what to change.
  await page.goto(`/explore?run=${run.id}&step=1`);
  const promptTokens = page.getByRole("listbox", { name: "Tokens of the prompt" });
  await expect(promptTokens.getByRole("option").first()).toBeVisible({ timeout: 60_000 });
  await page.getByRole("textbox", { name: "Prompt" }).fill("The torch is by the door. ".repeat(12));
  await page.getByRole("button", { name: "Run the prompt", exact: true }).press("Enter");
  await expect(promptTokens.getByRole("option")).toHaveCount(256, { timeout: 60_000 }) // Explore keeps the last 256, the context;
  const panels = page.getByRole("navigation", { name: "Panels on this page" });
  const toggle = panels.getByRole("button", { expanded: false });
  if (await toggle.isVisible()) await toggle.press("Enter");
  await panels.getByRole("link", { name: "Step through", exact: true }).press("Enter");
  const stepThrough = page.getByRole("region", { name: "Step through" });
  await stepThrough.getByRole("button", { name: "Next token", exact: true }).press("Enter");
  const refusal = stepThrough.getByRole("alert");
  await expect(refusal).toContainText("more than the lab's limit of 600 million");
  await expect(refusal).toContainText("Not even one new token fits after this input: use a shorter input or a smaller model.");
  await expect(refusal).toContainText("generation_work_limit");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await refusal.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("step-through-refused-390.png") });
  expect(issues).toEqual([]);
});
