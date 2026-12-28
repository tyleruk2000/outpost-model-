import { expect, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";
import { flowFits } from "./helpers/flowFits";
import { waitForRun } from "./helpers/records";

test("follows real notes through search, exact native input and saved RAG answers", async ({ page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  page.setDefaultTimeout(15_000);
  const errors: string[] = [];
  const external: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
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
      await page.evaluate(() => {
        window.scrollTo(0, 0);
        document.querySelector("main")?.scrollTo(0, 0);
      });
      await noPageOverflow(page, width);
      await expect(page.locator("vite-error-overlay")).toHaveCount(0);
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
  await waitForRun(request, run.id);

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/knowledge");
  await page.getByRole("combobox", { name: "Ready dataset", exact: true }).selectOption(notes.id);
  await page.getByLabel("Chunk size (characters)", { exact: true }).fill("80");
  await page.getByLabel("Overlap (characters)", { exact: true }).fill("8");
  await activate("Preview document snapshot");
  const preparationResponse = page.waitForResponse(response =>
    new URL(response.url()).pathname === "/api/knowledge/prepare" && response.request().method() === "POST");
  await activate("Save document snapshot");
  // Wait for the saved snapshot, rather than entering search while preparation is running.
  await expect(page.getByRole("button", { name: "Continue to search", exact: true })).toBeVisible();
  const preparationId = (await (await preparationResponse).json()).id;
  const preparationStatus = await (await request.get(`/api/knowledge/work/${preparationId}`)).json();
  expect(preparationStatus.state).toBe("complete");
  const elapsed = Date.parse(preparationStatus.finished_at) - Date.parse(preparationStatus.started_at);
  const duration = (ms: number) => ms >= 1000
    ? `${(ms / 1000).toLocaleString("en-GB", { maximumFractionDigits: 3 })} s`
    : `${ms.toLocaleString("en-GB", { maximumFractionDigits: 3 })} ms`;
  expect(elapsed).toBeGreaterThanOrEqual(0);
  const preparationTime = page.getByRole("region", { name: "Document snapshot evidence" }).locator("dl").locator("dd");
  await expect(preparationTime).toHaveText(duration(elapsed));
  await captureStage("documents");
  await activate("Continue to search");
  await page.getByLabel("Question", { exact: true }).fill("How many servers does Falcon use?");
  const searchResponse = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/search" && response.request().method() === "POST");
  await activate("Find passages");
  const searchJob = await (await searchResponse).json();
  const searchOnly = page.getByRole("region", { name: "Search only", exact: true });
  await expect(searchOnly.getByText("Falcon uses three servers.", { exact: false }).first()).toBeVisible();
  const searchStatus = await (await request.get(`/api/knowledge/work/${searchJob.id}`)).json();
  const searchReceipt = await (await request.get(`/api/knowledge/searches/${searchStatus.result_id}`)).json();
  expect(searchReceipt.selected_chunk_ids[0]).toBe(searchReceipt.candidates[0].chunk_id);
  await expect(searchOnly.getByText(/The search matched .* in this passage/)).toBeVisible();
  // The steps this search ran, from its receipt (lab-e5i phase 6): a word search opens the
  // snapshot and scores; each box carries its time, opened by keyboard; it fits at 390 px.
  const steps = searchOnly.getByRole("group", { name: /^The steps this search ran: one tab stop/ });
  await expect(steps.getByRole("button")).toHaveText([/Open verified snapshot/, /Score and rank/]);
  await expect(steps.getByRole("button").first()).toHaveAccessibleName(/^Data\. Open verified snapshot\. Done\. time: [\d.,]+ ms\./);
  await steps.getByRole("button").first().focus();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(steps.getByRole("button").nth(1)).toHaveAttribute("aria-pressed", "true");
  await expect(searchOnly.getByText(/Counts the question’s words in each passage/)).toBeVisible();
  await flowFits(page, "knowledge search's steps");
  // Change the RAG selection while holding the original search and its top-three baseline fixed.
  await page.getByRole("table", { name: "Ranked passage scores" }).getByRole("row").filter({ has: page.getByRole("rowheader", { name: "1", exact: true }) })
    .getByRole("checkbox", { name: /^Include in model input / }).press("Space");
  await page.getByRole("table", { name: "Ranked passage scores" }).getByRole("row").filter({ has: page.getByRole("rowheader", { name: "4", exact: true }) })
    .getByRole("checkbox", { name: /^Include in model input / }).press("Space");
  const excludedRank = searchReceipt.candidates[0];
  const includedRank = searchReceipt.candidates[3];
  await captureStage("search");
  await page.getByRole("button", { name: "Build model input stage", exact: true }).press("Enter");
  const provider = page.getByRole("combobox", { name: "Answer provider", exact: true });
  const sampling = page.getByLabel("Sampling top-k", { exact: true });
  await provider.selectOption("ollama");
  await page.getByText("Sampling settings", { exact: true }).press("Enter");
  await expect(sampling).toBeVisible();
  await expect(sampling).toHaveAttribute("placeholder", "Runtime default");
  await captureStage("ollama-sampling");
  await provider.selectOption("native");
  await expect(sampling).toHaveAttribute("placeholder", "All candidates");
  await page.getByRole("combobox", { name: "Answer model run", exact: true }).selectOption(run.id);
  await page.getByRole("combobox", { name: "Answer model saved step", exact: true }).selectOption("3");
  await activate("Pin answer model");
  // A short allowance keeps this real CPU acceptance quick; the app default is larger.
  await page.getByLabel("New token budget", { exact: true }).fill("4");
  const actionSteps = page.getByRole("list", { name: "Preview and generate" });
  const compareAction = actionSteps.getByRole("button", { name: "Compare answers", exact: true });
  await expect(actionSteps.getByRole("listitem")).toHaveCount(2);
  await expect(actionSteps.getByText("Preview this input first.", { exact: true })).toBeVisible();
  await expect(compareAction).toBeDisabled();
  const contextRequests: string[] = [];
  page.on("request", event => {
    const path = new URL(event.url()).pathname;
    if (event.method() === "POST" && ["/api/knowledge/prompt-preview", "/api/knowledge/compare"].includes(path))
      contextRequests.push(path);
  });
  await activate("Preview model input");
  await expect(page.getByRole("region", { name: "Reviewed model input" })).toBeVisible();
  await expect(actionSteps.getByText("Input checked. Compare answers when ready.", { exact: true })).toBeVisible();
  await expect(compareAction).toBeEnabled();
  expect(contextRequests).toEqual(["/api/knowledge/prompt-preview"]);
  await expect(page.getByRole("table", { name: "Where this model input comes from" })).toBeVisible();
  await page.getByRole("group", { name: "Input segments" }).getByRole("button", { name: "Question", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Selected input segment" })).toContainText("Your question from the saved search");
  expect(contextRequests).toEqual(["/api/knowledge/prompt-preview"]);
  await page.getByText("What is absent, what changes, and what does this cost?", { exact: true }).press("Enter");
  await expect(page.getByText(/No earlier conversation or callable tools/)).toBeVisible();
  await page.setViewportSize({ width: 390, height: 900 });
  const counts = page.getByLabel("Selected segment counts");
  await counts.scrollIntoViewIfNeeded();
  await expect(counts.getByText("In first window", { exact: true })).toBeInViewport();
  const inputScroll = page.getByRole("region", { name: "Where this model input comes from", exact: true });
  await expect(inputScroll).toHaveAttribute("tabindex", "0");
  await inputScroll.focus();
  await expect(inputScroll).toBeFocused();
  await inputScroll.press("End");
  await captureStage("input");
  // Inspect actual overflow, then restore strict fit before generating.
  await page.getByRole("combobox", { name: "Context policy", exact: true }).selectOption("take_suffix");
  await expect(compareAction).toBeDisabled();
  await expect(actionSteps.getByText("Preview this input first.", { exact: true })).toBeVisible();
  const suffixResponse = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/prompt-preview" && response.request().method() === "POST");
  await activate("Preview model input");
  const suffixReply = await suffixResponse;
  expect(suffixReply.request().postDataJSON().generation.top_k).toBeNull();
  const suffix = (await suffixReply.json()).arms[1];
  expect(suffix.context.omitted_input_tokens).toBeGreaterThan(0);
  await expect(page.getByLabel("Decoded first input window", { exact: true })).toHaveText(suffix.first_window_decoded_input);
  expect(suffix.passage_windows.some((item: { first_window: string }) => item.first_window === "full")).toBe(true);
  const inputRows = page.getByRole("table", { name: "Where this model input comes from" }).getByRole("row");
  expect(await inputRows.count()).toBe(suffix.segments.length + 1);
  for (let index = 0; index < suffix.segments.length; index++) {
    const segment = suffix.segments[index];
    const start = Buffer.byteLength(Array.from(suffix.text as string).slice(0, segment.start).join(""));
    const end = Buffer.byteLength(Array.from(suffix.text as string).slice(0, segment.end).join(""));
    const indices = suffix.pieces.flatMap((piece: { byte_start: number; byte_end: number }, i: number) =>
      piece.byte_start < end && piece.byte_end > start ? [i] : []);
    const cells = inputRows.nth(index + 1).getByRole("cell");
    await expect(cells.nth(2)).toHaveText(String(indices.length));
    await expect(cells.nth(3)).toHaveText(String(indices.filter((i: number) => i >= suffix.context.omitted_input_tokens).length));
  }
  await captureStage("input-window");
  await page.getByRole("combobox", { name: "Context policy", exact: true }).selectOption("require_fit");
  await sampling.press("ArrowUp");
  await expect(sampling).toHaveValue("1");
  await activate("Preview model input");
  const compare = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/compare" && response.request().method() === "POST");
  await activate("Compare answers");
  const compareReply = await compare;
  expect(compareReply.request().postDataJSON().generation.top_k).toBe(1);
  expect(contextRequests).toEqual([
    "/api/knowledge/prompt-preview", "/api/knowledge/prompt-preview", "/api/knowledge/prompt-preview", "/api/knowledge/compare",
  ]);
  const job = await compareReply.json();
  await expect.poll(async () => (await (await request.get(`/api/knowledge/work/${job.id}`)).json()).state).toBe("complete");
  const status = await (await request.get(`/api/knowledge/work/${job.id}`)).json();
  const original = await (await request.get(`/api/knowledge/comparisons/${status.result_id}`)).json();
  expect(original.arms).toHaveLength(2);
  expect(original.preview.arms[1].text).toContain("Falcon uses three servers.");
  expect(original.preview.selected_chunk_ids).toContain(includedRank.chunk_id);
  expect(original.preview.selected_chunk_ids).not.toContain(excludedRank.chunk_id);
  expect(original.arms.every((arm: { output_ids: number[] }) => arm.output_ids.length === 4)).toBeTruthy();
  await page.getByRole("button", { name: "Answer and check stage", exact: true }).press("Enter");
  await expect(page.getByRole("region", { name: "Answer comparison" })).toBeVisible();
  await page.getByRole("link", { name: "Link to this saved attempt", exact: true }).click();
  await page.reload();
  const answerComparison = page.getByRole("region", { name: "Answer comparison" });
  await expect(answerComparison).toBeVisible();
  const recordedPreview = original.measurements.input_preview_wall_ms;
  expect(recordedPreview).toBeGreaterThanOrEqual(0);
  await expect(answerComparison.locator("header dl dd")).toHaveText(duration(recordedPreview));
  expect(await (await request.get(`/api/knowledge/comparisons/${status.result_id}`)).json()).toEqual(original);
  await captureStage("answers");
  await answerComparison.screenshot({ path: info.outputPath("knowledge-comparison-focused-1440-light.png"),
    animations: "disabled", style: ".shell__header { visibility: hidden !important; }" });
  const [without, withRag] = original.preview.arms;
  const modelOnly = answerComparison.getByLabel("Original output for Model only");
  const rag = answerComparison.getByLabel("Original output for Model with RAG");
  await expect(modelOnly).toHaveText(original.arms[0].output);
  await expect(rag).toHaveText(original.arms[1].output);
  const route = answerComparison.getByRole("table", { name: "Passages from search to model input" });
  const first = route.getByRole("row").filter({ hasText: excludedRank.chunk_id.slice(0, 8) });
  await expect(first.getByRole("rowheader")).toContainText("Rank 1");
  await expect(first.getByRole("cell")).toHaveText(["Top search result", "Not chosen"]);
  const fourth = route.getByRole("row").filter({ hasText: includedRank.chunk_id.slice(0, 8) });
  await expect(fourth.getByRole("rowheader")).toContainText("Rank 4");
  await expect(fourth.getByRole("cell").first()).toHaveText("Outside top search results");
  const fourthIndex = withRag.included_chunk_ids.indexOf(includedRank.chunk_id);
  if (fourthIndex < 0) {
    await expect(fourth).toContainText("Left out to fit the context limit");
  } else {
    await expect(fourth).toContainText(`Reference [${fourthIndex + 1}]`);
  }
  await activate("Read exact input for Model only");
  await expect(answerComparison.getByText("Reopen the exact saved model input")).toBeFocused();
  await expect(answerComparison.getByRole("heading", { name: "Exact model input · Model only" })).toBeVisible();
  await expect(answerComparison.getByLabel("Decoded first input window")).toHaveText(without.first_window_decoded_input);
  await activate("Read exact input for Model with RAG");
  await expect(answerComparison.getByRole("heading", { name: "Exact model input · Model with RAG" })).toBeVisible();
  await expect(answerComparison.getByLabel("Decoded first input window")).toHaveText(withRag.first_window_decoded_input);
  const opened = withRag.included_chunk_ids[0];
  const originalRank = searchReceipt.candidates.find((candidate: { chunk_id: string; rank: number }) => candidate.chunk_id === opened).rank;
  await activate("Reference [1]");
  await expect(answerComparison.getByRole("region", { name: "Selected input segment" })).toContainText(`Rank ${originalRank} in the saved search`);
  expect(contextRequests).toEqual([
    "/api/knowledge/prompt-preview", "/api/knowledge/prompt-preview", "/api/knowledge/prompt-preview", "/api/knowledge/compare",
  ]);
  await captureStage("saved-exact-input");
  await page.setViewportSize({ width: 390, height: 900 });
  const tableScroll = answerComparison.getByRole("region", { name: "Passages from search to model input" });
  const routeOverflows = await tableScroll.evaluate(element => element.scrollWidth > element.clientWidth + 1);
  if (routeOverflows) {
    await expect(tableScroll).toHaveAttribute("tabindex", "0");
    await tableScroll.focus();
    await expect(tableScroll).toBeFocused();
    await tableScroll.press("ArrowRight");
  } else {
    await expect(tableScroll).not.toHaveAttribute("tabindex", "0");
  }
  await activate("Inspect this passage in search");
  await expect(page.getByRole("heading", { name: `Passage at rank ${originalRank}`, exact: true })).toBeFocused();
  await expect(page.getByRole("button", { name: `Inspect rank ${originalRank}`, exact: true })).toHaveAttribute("aria-pressed", "true");
  const followupPosts: string[] = [];
  page.on("request", outgoing => {
    if (outgoing.method() === "POST") followupPosts.push(new URL(outgoing.url()).pathname);
  });
  await activate("Find passages stage");
  await page.getByRole("textbox", { name: "Question", exact: true }).fill("Saffron meteor");
  const missing = page.waitForResponse(response => new URL(response.url()).pathname === "/api/knowledge/search" && response.request().method() === "POST");
  await activate("Find passages");
  const missingJob = await (await missing).json();
  await expect(page.getByRole("heading", { name: "No ranked passages", exact: true })).toBeVisible();
  await expect(page.getByText(/No indexed passage contains a matching word/)).toBeVisible();
  const missingStatus = await (await request.get(`/api/knowledge/work/${missingJob.id}`)).json();
  const missingReceipt = await (await request.get(`/api/knowledge/searches/${missingStatus.result_id}`)).json();
  expect(missingReceipt).toMatchObject({ question: "Saffron meteor", no_match_reason: "no_matching_terms", selected_chunk_ids: [] });
  await activate("Build model input");
  await expect(page.getByText(/There are no selected passages/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Preview model input", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Compare answers", exact: true })).toBeDisabled();
  await expect(page.getByRole("region", { name: "Reviewed model input" })).toHaveCount(0);
  expect(followupPosts).toEqual(["/api/knowledge/search"]);
  expect(await (await request.get(`/api/knowledge/comparisons/${status.result_id}`)).json()).toEqual(original);
  await captureStage("no-match");
  await page.getByRole("link", { name: "Knowledge-base guide", exact: true }).press("Enter");
  for (const [label, source] of [["Job timestamps", "service.py"], ["Ollama request options", "ollama.py"],
    ["Comparison measurements", "workflow.py"]]) {
    const link = page.getByRole("link", { name: label, exact: true });
    await expect(link).toHaveAttribute("href", `/guides/source/server/modellab/knowledge/${source}`);
    await link.press("Enter");
    await expect(page.getByRole("heading", { name: source, exact: true })).toBeVisible();
    await page.goBack();
  }
  expect(external).toEqual([]);
  expect(errors).toEqual([]);
});
