import { expect, test } from "@playwright/test";

test("follows real notes through search, exact native input and saved RAG answers", async ({ page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  const errors: string[] = [];
  const external: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === new URL(baseURL!).origin) return route.continue();
    external.push(route.request().url()); return route.abort();
  });
  const activate = async (name: string) => {
    const button = page.getByRole("button", { name, exact: true });
    // Keyboard press does not wait for a disabled background-work control.
    await expect(button).toBeEnabled();
    await button.press("Enter");
  };
  const captureStage = async (stage: string) => {
    for (const width of [1440, 390]) for (const theme of ["Dark", "Light"]) {
      await page.setViewportSize({ width, height: 1000 });
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).click();
      await page.emulateMedia({ reducedMotion: "reduce" });
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      await page.screenshot({ path: info.outputPath(`knowledge-${stage}-${width}-${theme.toLowerCase()}.png`), fullPage: true });
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
  };
  const post = async (url: string, data: unknown) => {
    const response = await request.post(url, { data });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const notes = await post("/api/datasets", { name: "Falcon knowledge notes", private: false,
    sources: [{ type: "text", title: "Falcon note", text: "Falcon uses three servers. Its coordinator is Mira. The handbook is stored in the local archive.\n".repeat(4) }] });
  await expect.poll(async () => (await (await request.get(`/api/datasets/${notes.id}`)).json()).status).toBe("ready");
  const practice = await post("/api/datasets", { name: "Native RAG practice", private: false, sources: [{ type: "text", title: "Practice",
    text: "Falcon uses three servers. How many servers does Falcon use? Use references if present. Say when unknown. Cite [1]. Q: A: abcdefghijklmnopqrstuvwxyz\n".repeat(50) }] });
  await expect.poll(async () => (await (await request.get(`/api/datasets/${practice.id}`)).json()).status).toBe("ready");
  const tokeniser = await post("/api/tokenisers", { dataset_id: practice.id, type: "char" });
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const run = await post("/api/runs", { kind: "gpt", config: { dataset_id: practice.id, tokeniser_id: tokeniser.id, device: "cpu",
    n_layer: 1, n_head: 2, n_embd: 16, block_size: 256, batch_size: 2, steps: 3, dropout: 0, sample_prompt: "Falcon", sampling: "random",
    learning_rate: 0.003, warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, seed: 91,
    eval_interval: 3, eval_iters: 1, checkpoint_interval: 3, snapshot_interval: 2, save_initial: true } });
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/knowledge");
  await page.getByRole("combobox", { name: "Ready dataset", exact: true }).selectOption(notes.id);
  await page.getByLabel("Chunk size (characters)", { exact: true }).fill("80");
  await page.getByLabel("Overlap (characters)", { exact: true }).fill("8");
  await activate("Preview document snapshot");
  await activate("Save document snapshot");
  // Wait for the saved snapshot, rather than entering search while preparation is running.
  await expect(page.getByRole("button", { name: "Continue to search", exact: true })).toBeVisible();
  await captureStage("documents");
  await activate("Continue to search");
  await page.getByLabel("Question", { exact: true }).fill("How many servers does Falcon use?");
  await activate("Find passages");
  await expect(page.getByRole("region", { name: "Search only", exact: true }).getByText("Falcon uses three servers.", { exact: false }).first()).toBeVisible();
  await captureStage("search");
  await page.getByRole("button", { name: "Build model input stage", exact: true }).press("Enter");
  await page.getByRole("combobox", { name: "Answer model run", exact: true }).selectOption(run.id);
  await page.getByRole("combobox", { name: "Answer model saved step", exact: true }).selectOption("3");
  await activate("Pin answer model");
  // A short allowance keeps this real CPU acceptance quick; the app default is larger.
  await page.getByLabel("New token budget", { exact: true }).fill("4");
  await activate("Preview model input");
  await expect(page.getByRole("region", { name: "Reviewed model input" })).toBeVisible();
  await captureStage("input");
  // Inspect actual overflow, then restore strict fit before generating.
  await page.getByRole("combobox", { name: "Context policy", exact: true }).selectOption("take_suffix");
  const suffixResponse = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/prompt-preview" && response.request().method() === "POST");
  await activate("Preview model input");
  const suffix = (await (await suffixResponse).json()).arms[1];
  expect(suffix.context.omitted_input_tokens).toBeGreaterThan(0);
  await expect(page.getByLabel("Decoded first input window", { exact: true })).toHaveText(suffix.first_window_decoded_input);
  expect(suffix.passage_windows.some((item: { first_window: string }) => item.first_window === "full")).toBe(true);
  await captureStage("input-window");
  await page.getByRole("combobox", { name: "Context policy", exact: true }).selectOption("require_fit");
  await activate("Preview model input");
  const compare = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/compare" && response.request().method() === "POST");
  await activate("Compare answers");
  const job = await (await compare).json();
  await expect.poll(async () => (await (await request.get(`/api/knowledge/work/${job.id}`)).json()).state).toBe("complete");
  const status = await (await request.get(`/api/knowledge/work/${job.id}`)).json();
  const original = await (await request.get(`/api/knowledge/comparisons/${status.result_id}`)).json();
  expect(original.arms).toHaveLength(2);
  expect(original.preview.arms[1].text).toContain("Falcon uses three servers.");
  expect(original.arms.every((arm: { output_ids: number[] }) => arm.output_ids.length === 4)).toBeTruthy();
  await page.getByRole("button", { name: "Answer and check stage", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Answer comparison" })).toBeVisible();
  await page.getByRole("link", { name: "Link to this saved attempt", exact: true }).click();
  await page.reload();
  await expect(page.getByRole("region", { name: "Answer comparison" })).toBeVisible();
  expect(await (await request.get(`/api/knowledge/comparisons/${status.result_id}`)).json()).toEqual(original);
  await captureStage("answers");
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});
