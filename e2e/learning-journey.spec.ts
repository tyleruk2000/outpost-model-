import { expect, type Locator, type Page, type Request, type Response, type Route, type TestInfo, test as base } from "@playwright/test";
import type { ChatApiCompletion, ChatEvent, ChatRequest, DoneEvent, ExperimentRecord, GenStep, InspectResult, NeuronCalculation, OneStepResult, PromptEvent, RunInfo, RunLosses, SurpriseResult, TraceResult } from "../web/src/api/types";

/** Explore shows one panel at a time: show another from its panel index, folded into a button on a phone. */
async function showExplorePanel(page: Page, name: string) {
  const index = page.getByRole("navigation", { name: "Panels on this page" });
  const toggle = index.getByRole("button", { expanded: false });
  if (await toggle.isVisible()) await toggle.press("Enter");
  await index.getByRole("link", { name, exact: true }).press("Enter");
}

const test = base.extend<{ localTraffic: void }>({
  localTraffic: [async ({ context, page, baseURL }, use) => {
    const origin = new URL(baseURL!).origin;
    const errors: string[] = [];
    await context.route("**/*", route => {
      const url = route.request().url();
      if (new URL(url).origin === origin) return route.fallback();
      errors.push("Request outside the lab: " + url);
      return route.abort("blockedbyclient");
    });
    await context.routeWebSocket(url => url.origin !== origin, socket => {
      errors.push("Socket outside the lab: " + socket.url());
      return socket.close();
    });
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    await use();
    expect(errors).toEqual([]);
  }, { auto: true }],
});

const finalStep = 6;

function mainNav(page: Page) {
  return page.getByRole("navigation", { name: "Main" });
}

function responseAt(page: Page, path: string, method = "POST", matches = (response: Response) => true) {
  return page.waitForResponse(response =>
    new URL(response.url()).pathname === path && response.request().method() === method && matches(response));
}

function readReply(response: Response, body: Buffer | undefined) {
  expect(response.ok(), body?.toString("utf8")).toBeTruthy();
  if (!body) throw new Error("The disposable lab did not return a Chat stream.");
  const events: ChatEvent[] = body.toString("utf8").split("\n")
    .filter(line => line.startsWith("data: "))
    .map(line => JSON.parse(line.slice(6)));
  const prompt = events.find((event): event is PromptEvent => "prompt" in event)!;
  const first = events.find((event): event is GenStep => "index" in event && event.index === 0)!;
  const done = events.find((event): event is DoneEvent => "done" in event)!;
  expect(prompt?.ids?.length).toBeGreaterThan(0);
  expect(prompt.generation?.revision).toMatch(/^[a-f0-9]{64}$/);
  expect(first?.sampling_evidence).toBeDefined();
  expect(done?.stop_reason).toMatch(/^(newline|token_limit)$/);
  return { prompt, first, done };
}

function recordedPercent(value: number) {
  return value > 0 && value < 0.0005 ? "<0.1%" : (value * 100).toFixed(1) + "%";
}

async function capture(info: TestInfo, target: Locator, name: string) {
  if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
  // Keep the sticky app header clear of the measured panel before cropping.
  await target.evaluate(element => element.scrollIntoView({ block: "center", behavior: "instant" }));
  await target.screenshot({ path: info.outputPath(name + ".png"), animations: "disabled" });
}

async function phoneWidth(page: Page) {
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
}

function keyboardActivate(locator: Locator) {
  return locator.press("Enter");
}

test("learns from uploaded text, compares two real runs and uses their saved weights offline", async ({ page, request }, info) => {
  test.setTimeout(120_000);
  const name = "Offline learning text";
  let datasetId = "";
  let tokeniserId = "";
  let baselineId = "";
  let variantId = "";
  let experimentUrl = "";

  await test.step("upload a text file, paste a note and read both saved sources", async () => {
    await page.goto("/datasets"); // "/" opens the start screen while the lab is empty
    await page.getByRole("button", { name: "New dataset" }).first().click();
    await page.getByRole("textbox", { name: "Name", exact: true }).fill(name);
    await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("upload");
    const fileText = "The birds are near the river. After the rain, the stones shine.\n".repeat(500);
    await page.getByLabel("Choose files", { exact: true }).setInputFiles({ name: "river.txt", mimeType: "text/plain", buffer: Buffer.from(fileText) });
    await expect(page.getByText("Uploaded", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Add source", exact: true }).click();
    await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("text");
    await page.getByRole("textbox", { name: "Title", exact: true }).fill("Field note");
    await page.getByRole("textbox", { name: "Text", exact: true }).fill("Note from the river: the birds were quiet.\n".repeat(60));
    await page.getByRole("button", { name: "Add source", exact: true }).click();
    await page.getByRole("button", { name: "Make dataset", exact: true }).click();
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page).toHaveURL(/\/datasets\/[\da-f]+/);
    datasetId = new URL(page.url()).pathname.split("/").at(-1)!;
    const sources = page.getByRole("region", { name: "Sources", exact: true });
    await expect(sources.getByRole("heading", { name: "river.txt" })).toBeVisible();
    await expect(sources.getByRole("heading", { name: "Field note" })).toBeVisible();
    await expect(sources.getByText(/^Uploaded file · 1 file · [\d,]+ characters/)).toBeVisible();
    await expect(sources.getByText(/^Pasted text · 1 file · [\d,]+ characters/)).toBeVisible();
    await expect(page.getByText("Ready", { exact: true })).toBeVisible();
  });

  await test.step("build the default byte-pair tokeniser and inspect encoded tokens", async () => {
    await mainNav(page).getByRole("link", { name: "Tokenisers" }).click();
    await page.getByRole("button", { name: "New tokeniser" }).first().click();
    await page.getByRole("combobox", { name: "Dataset" }).selectOption(datasetId);
    await expect(page.getByRole("radio", { name: /^Byte-pair/ })).toBeChecked();
    await page.getByRole("button", { name: "Make tokeniser", exact: true }).click();
    const row = page.getByRole("row").filter({ has: page.getByRole("link", { name: new RegExp(` · ${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`) }) });
    await expect(row.getByRole("cell", { name: "Ready" })).toBeVisible();
    await row.getByRole("link").click();
    tokeniserId = new URL(page.url()).pathname.split("/").at(-1)!;
    const pieces = page.getByRole("listbox", { name: "Tokens of the text" });
    const workbench = page.getByRole("region", { name: "Try it", exact: true });
    await workbench.getByRole("textbox").fill("the birds");
    await expect(pieces.getByRole("option").first()).toBeVisible();
    await expect(pieces).toContainText(/birds|bird/);
    expect(await pieces.getByRole("option").count()).toBeLessThan("the birds".length);
  });

  await test.step("queue the baseline and variant behind an active Tiny run", async () => {
    await mainNav(page).getByRole("link", { name: "Train" }).click();
    // The menu opens Train on its short experiment; a run of your own is the next tab.
    await page.getByRole("navigation", { name: "Train", exact: true }).getByRole("link", { name: "A run of your own", exact: true }).click();
    await page.getByRole("combobox", { name: "Dataset" }).selectOption(datasetId);
    await page.getByRole("combobox", { name: "Tokeniser" }).selectOption(tokeniserId);
    await page.getByRole("button", { name: "Tiny", exact: true }).click();
    // Every setting past the dataset, tokeniser and preset is one action away (changed on purpose).
    await page.locator("summary", { hasText: "Every setting, one line each" }).click();
    await page.getByRole("combobox", { name: "Device" }).selectOption("cpu");
    await page.getByRole("textbox", { name: "Training steps" }).fill("5000");
    await page.getByRole("button", { name: "Start training", exact: true }).click();
    await expect(page).toHaveURL(/\/runs\/[\da-f]+$/);
    const activeUrl = new URL(page.url()).pathname;
    const status = page.getByRole("region", { name: "Run status" });
    await expect(status.getByText("Running", { exact: true })).toBeVisible();

    await mainNav(page).getByRole("link", { name: "Train" }).click();
    await page.getByRole("link", { name: "Guided experiments", exact: true }).click();
    await page.getByRole("combobox", { name: "Dataset", exact: true }).selectOption(datasetId);
    await page.getByRole("combobox", { name: "Tokeniser", exact: true }).selectOption(tokeniserId);
    const preset = page.getByRole("listitem", { name: "No causal mask", exact: true });
    await expect(page.getByText(/Both runs will queue behind run/)).toBeVisible();
    // Keep the browser's real guided experiment, dataset and tokeniser. Shorten
    // both runs through the server's supported overrides to fit this test.
    await page.route(new URL("/api/experiments", page.url()).href, async route => {
      if (route.request().method() !== "POST") return route.fallback();
      const body = route.request().postDataJSON();
      expect(body).toMatchObject({ catalogue_id: "no_causal_mask", dataset_id: datasetId, tokeniser_id: tokeniserId });
      await route.continue({ postData: JSON.stringify({
        ...body, overrides: { steps: finalStep, warmup_steps: 0, eval_interval: 3, checkpoint_interval: 3, device: "cpu" },
      }) });
    });
    const queued = responseAt(page, "/api/experiments");
    await preset.getByRole("button", { name: "Run both", exact: true }).click();
    const accepted = await queued;
    expect(accepted.ok(), await accepted.text()).toBeTruthy();
    const experiment: ExperimentRecord = await accepted.json();
    [baselineId, variantId] = experiment.run_ids as [string, string];
    expect(experiment.runs?.map(run => [run.id, run.status, run.experiment?.role]))
      .toEqual([[baselineId, "queued", "baseline"], [variantId, "queued", "variant"]]);
    for (const run of experiment.runs!) expect(run.config).toMatchObject({
      dataset_id: datasetId, tokeniser_id: tokeniserId, steps: finalStep, device: "cpu", n_layer: 2, n_head: 2, block_size: 64,
      use_causal_mask: run.id === baselineId,
    });
    experimentUrl = "/experiments/" + experiment.id;
    await expect(page).toHaveURL(new RegExp(experimentUrl + "$"));
    await expect(page.getByText("Queued", { exact: true })).toHaveCount(2);
    await page.goto(activeUrl);
    await status.getByRole("button", { name: "Stop", exact: true }).click();
    await expect(status.getByText(/^Stopped at step/)).toBeVisible();
  });

  await test.step("open Compare for both completed runs and read their measured results", async () => {
    await page.goto(experimentUrl);
    await expect(page.getByText("Finished", { exact: true }).first()).toBeVisible({ timeout: 45_000 });
    await expect.poll(async () => Promise.all([baselineId, variantId].map(async id => {
      const response = await request.get("/api/runs/" + id);
      const run: RunInfo = await response.json();
      return [run.status, run.step, run.checkpoints];
    })), { timeout: 45_000 }).toEqual([
      ["finished", finalStep, [3, finalStep]], ["finished", finalStep, [3, finalStep]],
    ]);

    await mainNav(page).getByRole("link", { name: "Runs" }).click();
    for (const id of [baselineId, variantId]) await page.getByRole("row").filter({ has: page.getByRole("link", { name: id, exact: true }) }).getByRole("checkbox", { name: `Compare ${id}`, exact: true }).check();
    await page.getByRole("button", { name: "Compare selected" }).click();
    await expect(page).toHaveTitle("Compare runs · Model lab");
    const table = page.getByRole("table", { name: "Final losses and speed" });
    for (const id of [baselineId, variantId]) {
      const response = await request.get("/api/runs/" + id + "/losses");
      expect(response.ok()).toBeTruthy();
      const measurements: RunLosses = await response.json();
      expect(measurements.steps.map(step => step.step)).toEqual([1, 2, 3, 4, 5, finalStep]);
      const last = measurements.evals.at(-1)!;
      expect(last.step).toBe(finalStep);
      expect(Number.isFinite(last.val_loss)).toBe(true);
      expect(last.sample.length).toBeGreaterThan(0);
      const row = table.getByRole("row").filter({ has: page.locator('a[href="/runs/' + id + '"]') });
      await expect(row.getByRole("cell", { name: "Finished", exact: true })).toBeVisible();
      const validation = await row.getByRole("cell").nth(3).innerText();
      expect(Number(validation)).toBeCloseTo(last.val_loss, 3);
    }
    const settings = page.getByRole("table", { name: "Settings that differ", exact: true });
    const mask = settings.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "No causal mask", exact: true }) });
    await expect(mask.getByRole("cell")).toHaveText(["off", "on"]);
    await capture(info, table, "compare-desktop");
  });

  await test.step("walk three stages, switch off one head and see real changed odds", async () => {
    await page.goto("/runs/" + baselineId);
    await page.getByRole("link", { name: "Open step 6 in Explore" }).click();
    // Explore opens on the next-token odds; the walkthrough reads its trace when shown.
    const traced = responseAt(page, "/api/inspect/trace");
    await showExplorePanel(page, "Walkthrough");
    const traceResponse = await traced;
    expect(traceResponse.ok()).toBeTruthy();
    expect(traceResponse.request().postDataJSON()).toMatchObject({ run_id: baselineId, step: finalStep });
    const trace: TraceResult = await traceResponse.json();
    const walk = page.getByRole("region", { name: "Walkthrough", exact: true });
    const current = walk.getByTestId("walk-current");
    await expect(current).toHaveAttribute("data-step", trace.steps[0]!.id);
    const nextStages = trace.steps.slice(1, 4);
    expect(nextStages).toHaveLength(3);
    for (const stage of nextStages) {
      await keyboardActivate(walk.getByRole("button", { name: "Next step", exact: true }));
      await expect(current).toHaveAttribute("data-step", stage.id);
      await expect(current.getByRole("heading", { name: stage.title, exact: true })).toBeVisible();
    }
    await capture(info, current, "walkthrough-desktop");

    await showExplorePanel(page, "Which parts made the answer");
    const changed = responseAt(page, "/api/inspect", "POST", response => !!response.request().postDataJSON()?.ablation);
    const switches = page.getByRole("table", { name: "Parts to switch off" });
    const head = switches.getByRole("button", { name: "Switch off layer 0, head 0, now on" });
    await keyboardActivate(head);
    const edited = await changed;
    expect(edited.ok()).toBeTruthy();
    expect(edited.request().postDataJSON()).toMatchObject({
      run_id: baselineId, step: finalStep, ablation: { mode: "zero" },
    });
    const data: InspectResult = await edited.json();
    const previous = new Map(data.odds?.baseline?.map(candidate => [candidate.id, candidate.prob]));
    expect(previous.size).toBeGreaterThan(0);
    expect(data.odds?.raw.some(candidate => {
      const before = previous.get(candidate.id);
      return before !== undefined && Math.abs(candidate.prob - before) > 1e-7;
    })).toBe(true);
    await expect(page.getByRole("list", { name: "Switched off", exact: true })).toContainText(/Layer 0, head 0/i);
    await showExplorePanel(page, "Next-token odds");
    const odds = page.getByRole("region", { name: "Next-token odds", exact: true });
    await expect(odds.getByLabel(/^Switched off against the whole model, after/)).toBeVisible();
  });

  await test.step("score a real passage in Surprise and read its token probabilities", async () => {
    await showExplorePanel(page, "Surprise");
    const surprise = page.getByRole("region", { name: "Surprise", exact: true });
    const passage = "The stones shine after the rain.";
    await surprise.getByRole("textbox").fill(passage);
    const scored = responseAt(page, "/api/inspect/surprise", "POST", response => response.request().postDataJSON()?.text === passage);
    await keyboardActivate(surprise.getByRole("button", { name: "Score this text", exact: true }));
    const response = await scored;
    expect(response.ok()).toBeTruthy();
    expect(response.request().postDataJSON()).toMatchObject({ run_id: baselineId, step: finalStep, text: passage });
    const result: SurpriseResult = await response.json();
    expect(result.tokens[0]!.loss).toBeNull();
    expect(result.tokens.slice(1).every(token => token.prob! > 0 && Number.isFinite(token.loss))).toBe(true);
    expect(result.tokens.map(token => token.token.text).join("")).toBe(passage);
    await expect(surprise.getByText(/surprise at every token/i)).toBeVisible();
    await expect(surprise.getByText(/the first token: nothing to predict it from/i)).toBeVisible();
    await capture(info, surprise.locator(".surprise__chart"), "surprise-desktop");
  });

  await test.step("open and repeat a real training update from saved step 3", async () => {
    await page.goto("/runs/" + baselineId);
    const first = responseAt(page, "/api/runs/" + baselineId + "/one-step");
    await keyboardActivate(page.getByRole("link", { name: "Open one step from step 3" }));
    const firstReply = await first;
    expect(firstReply.ok()).toBeTruthy();
    const one: OneStepResult = await firstReply.json();
    expect(one).toMatchObject({ run_id: baselineId, from_step: 3, step: 4, steps: 1 });
    const again = responseAt(page, "/api/runs/" + baselineId + "/one-step");
    await keyboardActivate(page.getByRole("button", { name: "Step again", exact: true }).first());
    const repeated = await again;
    expect(repeated.ok()).toBeTruthy();
    const two: OneStepResult = await repeated.json();
    expect(two).toMatchObject({ run_id: baselineId, from_step: 3, step: 5, steps: 2 });
    expect(two.history).toHaveLength(2);
    expect(two.history[0]).toEqual(one.history[0]);
    expect(two.history.every(entry => Number.isFinite(entry.loss_before) && Number.isFinite(entry.loss_after))).toBe(true);
    await expect(page.getByText(/Step 5 of the run, the last of 2 taken here, from the checkpoint at step 3/)).toBeVisible();
    await expect(page.getByRole("table", { name: "Each step's loss before and after its update" }).getByRole("row")).toHaveCount(3);
  });

  await test.step("enable the local chat API and send one real completion", async () => {
    await mainNav(page).getByRole("link", { name: "Settings" }).click();
    const apiSwitch = page.getByRole("switch", { name: "Chat API", exact: true });
    await expect(apiSwitch).not.toBeChecked();
    await apiSwitch.press("Space");
    await expect(apiSwitch).toBeChecked();
    const models = page.getByRole("combobox", { name: "Model", exact: true });
    await expect(models).toBeVisible();
    const names = await models.getByRole("option").allTextContents();
    const model = names.find(name => name.includes(baselineId))!;
    expect(model).toBeTruthy();
    await models.selectOption(model);
    const completion = await request.post("/v1/chat/completions", { data: {
      model, messages: [{ role: "user", content: "The birds near the river" }],
      max_tokens: 4, temperature: 0, stream: false,
    } });
    expect(completion.ok(), await completion.text()).toBeTruthy();
    const data: ChatApiCompletion = await completion.json();
    expect(data).toMatchObject({ model, object: "chat.completion", choices: [{ message: { role: "assistant" } }] });
    expect(data.usage.completion_tokens).toBeGreaterThan(0);
    expect(data.usage.completion_tokens).toBeLessThanOrEqual(4);
    // Restore the switch for the other browser journeys sharing this disposable server.
    await apiSwitch.press("Space");
    await expect(apiSwitch).not.toBeChecked();
  });

  for (const [width, height, theme] of [[1280, 900, "light"], [390, 844, "dark"]] as const) {
    await test.step("compare two real first Chat decisions at " + width + " px", async () => {
      await page.setViewportSize({ width, height });
      await keyboardActivate(page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme === "light" ? "Light" : "Dark", exact: true }));
      const chatPath = `/chat?run=${baselineId}&step=${finalStep}`;
      await page.goto(chatPath);
      await expect(page).toHaveTitle("Chat · Model lab");
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
      const label = "Try a temperature experiment";
      const lesson = page.getByRole("region", { name: label, exact: true });
      await keyboardActivate(lesson.getByText(label, { exact: true }));
      const message = "  The birds near the river  ";
      const requests: ChatRequest[] = [];
      const seeChat = (request: Request) => {
        if (request.method() === "POST" && new URL(request.url()).pathname === "/api/chat") requests.push(request.postDataJSON());
      };
      const chatRoute = "**/api/chat";
      const replies = new Map<string | null, Buffer>();
      const captureChat = async (route: Route) => {
        // Chromium's debugging protocol can discard a no-store SSE body.
        const response = await route.fetch({ maxRedirects: 0 });
        const body = await response.body();
        replies.set(route.request().postData(), body);
        await route.fulfill({ response, body });
      };
      await page.route(chatRoute, captureChat);
      page.on("request", seeChat);
      try {
        const draft = lesson.getByRole("textbox", { name: "Experiment message" });
        await draft.fill(message);
        await lesson.getByRole("combobox", { name: "Second temperature" }).selectOption("1.5");
        expect(requests).toHaveLength(0);
        const responseAtTemperature = (temperature: number) => responseAt(page, "/api/chat", "POST",
          response => response.request().postDataJSON().temperature === temperature);
        const responses = Promise.all([responseAtTemperature(0), responseAtTemperature(1.5)]);
        await keyboardActivate(lesson.getByRole("button", { name: "Run both replies", exact: true }));
        const [zero, warm] = (await responses).map(response => readReply(response, replies.get(response.request().postData())));
        expect(requests).toHaveLength(2);
        expect(requests[0]).toEqual({
          run_id: baselineId, step: finalStep, messages: [{ role: "you", text: message }],
          seed: 0, max_new_tokens: 24, top_k: null, use_cache: true, temperature: 0, inspect_reply: true,
        });
        expect(requests[1]).toEqual({ ...requests[0], temperature: 1.5 });
        expect(warm!.prompt.generation?.revision).toBe(zero!.prompt.generation?.revision);
        expect(warm!.prompt.ids).toEqual(zero!.prompt.ids);
        const verdict = zero!.first.token.id === warm!.first.token.id ? "Same first token" : "Different first tokens";
        await expect(lesson.getByRole("heading", { name: verdict, exact: true })).toBeVisible();
        for (const [temperature, stream] of [[0, zero!], [1.5, warm!]] as const) {
          const card = lesson.getByRole("region", { name: `Temperature ${temperature}`, exact: true });
          await expect(card.getByText(`ID ${stream.first.token.id}`, { exact: true })).toBeVisible();
          const chances = card.locator(".temperature-experiment__chances dd");
          await expect(chances).toHaveText([
            recordedPercent(stream.first.sampling_evidence!.base_prob), recordedPercent(stream.first.sampling_evidence!.prob),
          ]);
          await expect(card.getByTestId("experiment-reply-status")).toHaveText(stream.done.stop_reason === "newline"
            ? "Ended at a newline." : "Reached the reply limit.");
          if (stream.done.text === "") await expect(card.getByText("No text before the newline.")).toBeVisible();
          else expect(await card.getByTestId("experiment-reply-text").textContent()).toBe(stream.done.text);
        }
        await expect(page).toHaveURL(new RegExp(chatPath.replace("?", "\\?") + "$"));
        const viewportDoesNotOverflow = () => page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
        await expect.poll(viewportDoesNotOverflow).toBe(true);
        await capture(info, lesson.getByTestId("temperature-results"), width === 1280 ? "chat-temperature" : "chat-temperature-phone");

        const zeroCard = lesson.getByRole("region", { name: "Temperature 0", exact: true });
        await keyboardActivate(zeroCard.getByRole("button", { name: "Explain this reply" }));
        const path = lesson.getByRole("region", { name: "Inside this reply" });
        await expect(path.getByRole("heading", { name: "Inside this reply" })).toBeFocused();
        const inspected = responseAt(page, "/api/chat/inspect-token");
        await keyboardActivate(path.getByRole("button", { name: "Calculate this token’s path", exact: true }));
        const calculated = await inspected;
        expect(calculated.ok(), await calculated.text()).toBeTruthy();
        const retained = zero!.prompt.ids!.slice(-zero!.prompt.window!);
        expect(zero!.prompt.generation?.format).toBe("checkpoint");
        expect(calculated.request().postDataJSON()).toEqual({
          run_id: baselineId, step: finalStep, ids: retained, revision: zero!.prompt.generation?.revision,
          format: zero!.prompt.generation?.format,
        });
        const result: TraceResult = await calculated.json();
        expect(result.tokens.map(token => token.id)).toEqual(retained);
        await expect(path.getByRole("heading", { name: "Reconstructed from the saved weights" })).toBeVisible();
        await expect.poll(viewportDoesNotOverflow).toBe(true);

        if (width === 1280) {
          await keyboardActivate(page.getByText("Reply settings (optional)", { exact: true }));
          await page.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("1");
          const conversation = page.getByRole("region", { name: "Conversation", exact: true });
          const ordinary = "A separate conversation";
          await conversation.getByRole("textbox", { name: "Your message" }).fill(ordinary);
          const chatted = responseAt(page, "/api/chat");
          await keyboardActivate(conversation.getByRole("button", { name: "Send", exact: true }));
          const ordinaryResponse = await chatted;
          expect(ordinaryResponse.request().postDataJSON()).toMatchObject({
            run_id: baselineId, step: finalStep, temperature: 1, max_new_tokens: 1, messages: [{ role: "you", text: ordinary }],
          });
          const ordinaryStream = readReply(ordinaryResponse, replies.get(ordinaryResponse.request().postData()));
          await keyboardActivate(conversation.getByRole("button", { name: "Explain this reply" }));
          const walkthroughs = page.getByRole("region", { name: "Inside this reply", exact: true });
          await expect(walkthroughs).toHaveCount(2);
          const ordinaryPath = walkthroughs.first();
          await expect(ordinaryPath.getByRole("heading", { name: "Inside this reply" })).toBeFocused();
          await expect(ordinaryPath).toContainText("Reply 1 · token 1 of 1");
          expect(ordinaryStream.first.index).toBe(0);
          await expect(lesson.getByRole("heading", { name: verdict, exact: true })).toBeVisible();
        }
      } finally {
        page.off("request", seeChat);
        await page.unroute(chatRoute, captureChat);
      }
    });
  }

  for (const theme of ["light", "dark"] as const) {
    await test.step("calculate a saved neuron's real output at 390 px in " + theme, async () => {
      await page.setViewportSize({ width: 390, height: 844 });
      const themeName = theme === "light" ? "Light" : "Dark";
      await keyboardActivate(page.getByRole("group", { name: "Theme" }).getByRole("button", { name: themeName, exact: true }));
      const root = page.locator("html");
      await expect(root).toHaveAttribute("data-theme", theme);
      await page.goto("/learn?lesson=neurons-and-neural-networks");
      await expect(page).toHaveTitle("Learning path · Model lab");
      await expect(root).toHaveAttribute("data-theme", theme);
      const lesson = page.getByRole("region", { name: "Checkpoint experiment" });
      await lesson.getByRole("combobox", { name: "Run", exact: true }).selectOption(baselineId);
      await lesson.getByRole("combobox", { name: "Saved step", exact: true }).selectOption(String(finalStep));
      const prompt = "The birds near the river";
      await lesson.getByRole("textbox", { name: "Prompt" }).fill(prompt);
      const measured = responseAt(page, "/api/runs/" + baselineId + "/neurons/calculation");
      await keyboardActivate(lesson.getByRole("button", { name: "Calculate", exact: true }));
      const response = await measured;
      expect(response.ok()).toBeTruthy();
      expect(response.request().postDataJSON()).toEqual({ step: finalStep, text: prompt, position: null, layer: 0, neuron: 0 });
      const calculation: NeuronCalculation = await response.json();
      expect(calculation).toMatchObject({ run_id: baselineId, step: finalStep, layer: 0, neuron: 0 });
      expect(calculation.position).toBe(calculation.tokens.length - 1);
      const result = lesson.getByRole("region", { name: "Measured neuron calculation" });
      // The lesson names the run and gives the short form of its id, as the run's header does.
      await expect(result).toContainText(` · ${baselineId.slice(0, 6)} · saved step 6 · layer 0 · neuron 0`);
      await expect(result).not.toContainText(baselineId);
      await expect(result).toContainText("neuron’s output, " + Number(calculation.activation.toPrecision(6)));
      await keyboardActivate(result.getByText(/^Inspect all \d+ inputs$/));
      const products = result.getByRole("table", { name: "All inputs, weights and products" });
      await expect(products.getByRole("row")).toHaveCount(1 + calculation.dimensions.input_width);
      const firstProduct = Number(await products.getByRole("row").nth(1).getByRole("cell").last().innerText());
      expect(firstProduct).toBeCloseTo(calculation.inputs[0]! * calculation.weights[0]!, 6);
      await keyboardActivate(result.getByText(/^Inspect all \d+ inputs$/));
      await capture(info, result.locator(".neuron-bars"), "neuron-phone-" + theme);
      await phoneWidth(page);

      if (theme === "light" && process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await page.setViewportSize({ width: 1280, height: 900 });
        await capture(info, result.locator(".neuron-bars"), "neuron-desktop");
        await page.setViewportSize({ width: 390, height: 844 });
      }

      await keyboardActivate(page.getByRole("link", { name: /^Next lesson/ }));
      await expect(page.getByRole("heading", { name: "Attention and the transformer", level: 2 })).toBeFocused();
      await keyboardActivate(page.getByRole("link", { name: "Read this lesson in the learning path guide" }));
      await expect(page).toHaveURL(/\/guides\/learning-path#attention-and-the-transformer$/);
      await expect(page.getByRole("heading", { name: "Attention and the transformer", level: 2 })).toBeFocused();
      await phoneWidth(page);

      await page.goto(`/chat?run=${baselineId}&step=${finalStep}`);
      await expect(root).toHaveAttribute("data-theme", theme);
      await keyboardActivate(page.getByText("Reply settings (optional)", { exact: true }));
      await page.getByRole("spinbutton", { name: "Maximum new tokens" }).fill("1");
      await keyboardActivate(page.getByText("Explore context", { exact: true }));
      const chat = page.getByRole("region", { name: "Conversation", exact: true });
      await chat.getByRole("textbox", { name: "Your message" }).fill("The birds near the river. ".repeat(28).trim());
      await keyboardActivate(chat.getByRole("button", { name: "Send", exact: true }));
      const context = page.getByRole("figure", { name: /^What the model reads for reply 1/ });
      await expect(context).toContainText(/\d+ dropped \(drawn shorter\)/);
      await expect(context).toContainText("+1 written by this step");
      const newToken = context.getByRole("img", { name: /written after the last prediction/ });
      await newToken.focus();
      await expect(newToken).toBeFocused();
      await expect(context.locator(".context-bar__readout")).toContainText("written after the last prediction");
      const labels = await context.locator(".context-bar__track").evaluate(track => {
        const limit = track.querySelector(".context-bar__window-label > :last-child")!.getBoundingClientRect();
        const fresh = track.querySelector(".context-bar__unread-label")!.getBoundingClientRect();
        return { limit: limit.right, fresh: fresh.left };
      });
      expect(labels.limit).toBeLessThan(labels.fresh);
      await phoneWidth(page);
      await capture(info, context, "chat-context-phone-" + theme);
    });
  }
});
