import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

// The lab's 600 million multiply-add limit on Chat and generation, on a real model whose
// shape (the Medium preset's) passes it: Chat lowers its reply limit and says so, refuses
// in place when not one token fits, and generation refuses with how many tokens fit.
test("Chat lowers a reply limit past the multiply-add limit and refuses in place when nothing fits", async ({ page, request, context, baseURL }, info) => {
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
  expect(error.hint).toMatch(/^Ask for at most \d+ new tokens/);

  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(`/chat?run=${run.id}`);
  const message = page.getByRole("textbox", { name: "Your message" });
  await message.fill("Where is the torch?");
  await page.getByRole("button", { name: "Send", exact: true }).press("Enter");
  const lowered = page.getByText(/The lab lowered this reply's limit from 100 to \d+ new tokens, the most that fit the lab's limit of 600 million estimated multiply-adds\./);
  await expect(lowered).toBeVisible({ timeout: 60_000 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({ path: info.outputPath("lowered-390.png") });

  // A conversation longer than the context makes even one token pass the limit.
  await page.getByRole("button", { name: "New conversation", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Clear the conversation", exact: true }).press("Enter");
  await message.fill("The torch is by the door. ".repeat(12));
  await page.getByRole("button", { name: "Send", exact: true }).press("Enter");
  const alert = page.getByRole("alert");
  await expect(alert).toContainText("Even one new token after this");
  await expect(alert).toContainText("Start a new conversation or send a shorter message, or choose a smaller model.");
  const retry = page.getByRole("button", { name: "Retry", exact: true });
  await retry.focus();
  await expect(retry).toBeFocused();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 844 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`refused-${width}.png`) });
  }
  expect(issues).toEqual([]);
});
