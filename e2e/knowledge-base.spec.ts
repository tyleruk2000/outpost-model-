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
  const post = async (url: string, data: unknown) => {
    const response = await request.post(url, { data });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const notes = await post("/api/datasets", { name: "Falcon knowledge notes", private: false,
    sources: [{ type: "text", title: "Falcon note", text: "Falcon uses three servers. Its coordinator is Mira. The handbook is stored in the local archive." }] });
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
  await page.getByRole("button", { name: "Preview document snapshot", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Save document snapshot", exact: true }).press("Enter");
  await page.getByRole("button", { name: "Find passages stage", exact: true }).press("Enter");
  await page.getByLabel("Question", { exact: true }).fill("How many servers does Falcon use?");
  await page.getByRole("button", { name: "Find passages", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Search only", exact: true }).getByText("Falcon uses three servers.", { exact: false }).first()).toBeVisible();
  await page.getByRole("button", { name: "Build model input stage", exact: true }).press("Enter");
  await page.getByRole("combobox", { name: "Answer model run", exact: true }).selectOption(run.id);
  await page.getByRole("combobox", { name: "Answer model saved step", exact: true }).selectOption("3");
  await page.getByRole("button", { name: "Pin answer model", exact: true }).press("Enter");
  // A short allowance keeps this real CPU acceptance quick; the app default is larger.
  await page.getByLabel("New token budget", { exact: true }).fill("4");
  await expect(page.getByRole("button", { name: "Preview model input", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Preview model input", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Reviewed model input" })).toBeVisible();
  const compare = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/compare" && response.request().method() === "POST");
  await page.getByRole("button", { name: "Compare answers", exact: true }).press("Enter");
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
  for (const width of [1440, 390]) for (const theme of ["Dark", "Light"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).click();
    await page.emulateMedia({ reducedMotion: "reduce" });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`knowledge-${width}-${theme.toLowerCase()}.png`), fullPage: true });
  }
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});
