import { expect, test, type Locator } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const training = "café " + "ab ".repeat(26) + "lights.";
const validation = "🌙 Moon Z!";
const savedSource = training + validation;
const dropped = "Scrap.";
const authoredSource = dropped + "\n\n" + savedSource;

test("reads an authored dataset and traces its saved text through three fitted tokenisers", async ({ page, request, baseURL }, info) => {
  test.setTimeout(90_000);
  page.setDefaultTimeout(12_000);
  const system = await request.get("/api/system");
  expect(system.ok()).toBe(true);
  assertDisposableDataDir((await system.json()).data_dir);

  const errors: string[] = [];
  const timeline: unknown[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Unexpected request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  const posts: { pathname: string; body: unknown }[] = [];
  page.on("request", outgoing => {
    if (outgoing.method() === "POST") posts.push({ pathname: new URL(outgoing.url()).pathname, body: outgoing.postDataJSON() });
  });
  const capture = async (panel: Locator, name: string) => {
    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 950 });
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect.poll(() => page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)))
        .toBeLessThanOrEqual(width);
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await panel.screenshot({ path: info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`),
          animations: "disabled", style: ".shell__header { position: static !important; }" });
      }
    }
    await page.setViewportSize({ width: 1440, height: 950 });
    await page.getByRole("button", { name: "Light", exact: true }).press("Enter");
  };
  await page.setViewportSize({ width: 1440, height: 950 });
  expect(Array.from(training)).toHaveLength(90);
  expect(Array.from(validation)).toHaveLength(9);
  const created = await request.post("/api/datasets", { data: {
    name: "Signal cards", private: false,
    sources: [{ type: "text", title: "North station", text: authoredSource }],
    cleaning: [{ name: "min_length", min_chars: 20 }],
  } });
  expect(created.ok(), await created.text()).toBe(true);
  const datasetId = (await created.json()).id;
  const path = `/datasets/${datasetId}`;
  const dataset = await (await request.get(`/api${path}`)).json();
  expect(dataset).toMatchObject({ status: "ready", train_chars: 90, val_chars: 9, stats: { chars: 99 },
    cleaning: { passages_in: 2, passages_out: 1 },
  });

  await page.goto(path);
  await expect(page).toHaveTitle("Signal cards · Model lab");
  await expect(page.getByRole("figure", { name: "From source text to a training dataset" })).toContainText("1 recorded cleaning step");
  await expect(page.getByRole("table", { name: "Saved text split" })).toContainText("90 characters (91%)");
  await capture(page.getByRole("region", { name: "How this dataset got here" }), "overview");
  await page.getByText("Read the build history", { exact: true }).press("Enter");
  await expect(page.getByText(/from the recorded source “North station”/)).toBeVisible();
  timeline.push(["Read the build history", "source and pipeline advice", "View data"]);

  const tabs = page.getByRole("navigation", { name: "Dataset views" });
  await page.getByRole("link", { name: "Read the saved text", exact: true }).press("Enter");
  await expect(page).toHaveURL(`${path}?view=data`);
  const readAll = page.getByRole("button", { name: "Show all saved text", exact: true });
  await readAll.press("Enter");
  await expect(page.getByLabel("All saved training text")).toHaveJSProperty("textContent", training);
  await expect(page.getByLabel("All saved validation text")).toHaveJSProperty("textContent", validation);
  await capture(page.getByRole("region", { name: "Saved dataset text" }), "all-saved-text");
  await page.getByRole("button", { name: "Back to pages", exact: true }).press("Enter");
  await page.getByLabel("Dataset split", { exact: true }).selectOption("val");
  await expect(page.getByLabel("Saved text on this page")).toHaveJSProperty("textContent", validation);
  timeline.push(["Read the saved text → Show all saved text", [training, validation], "Back to pages → Validation"]);

  await tabs.getByRole("link", { name: "Statistics", exact: true }).press("Enter");
  await expect(page.getByRole("heading", { name: "Text statistics" })).toBeVisible();
  await expect(page.getByText(/Counts cover the cleaned files before they were split/)).toBeVisible();
  await expect(page.getByRole("table", { name: "Files", exact: true })).toContainText("North station");
  await capture(page.locator(".dataset-stats").locator("section").first(), "statistics");
  const search = page.getByRole("region", { name: "Search the text" });
  const find = search.getByRole("button", { name: "Search text", exact: true });
  await expect(find).toBeDisabled();
  await search.getByRole("textbox", { name: "Word or phrase" }).fill("moon");
  await search.getByRole("combobox", { name: "Search in", exact: true }).selectOption("val");
  await find.press("Enter");
  await expect(search.getByRole("status")).toHaveText("1 match for moon in validation text. Search complete.");
  await expect(search.getByRole("list", { name: "Matching passages" }).locator("mark")).toHaveText("Moon");
  timeline.push(["Statistics → Search text", "99 prepared characters and one matching Moon in validation text", "Pipeline"]);

  await tabs.getByRole("link", { name: "Pipeline", exact: true }).press("Enter");
  const pipeline = page.getByRole("region", { name: "Dataset pipeline" });
  const cleaning = pipeline.locator(".pipeline__stage").filter({ has: page.getByRole("heading", { name: "Cleaning funnel" }) });
  const sources = pipeline.locator(".pipeline__stage").filter({ has: page.getByRole("heading", { name: "Source documents" }) });
  await expect(sources.getByRole("listitem")).toContainText("Source 1 · North station");
  const rule = cleaning.getByRole("button", { name: /Short passages dropped/ });
  await rule.press("Enter");
  await expect(rule).toBeFocused();
  await expect(rule).toHaveAttribute("aria-pressed", "true");
  const example = cleaning.getByRole("region", { name: /Recorded examples for/ });
  await expect(example.getByText(dropped, { exact: false })).toBeVisible();
  await expect(example.getByText("min_chars = 20")).not.toBeVisible();
  await example.getByText("Rule settings", { exact: true }).press("Enter");
  await expect(example.getByText("min_chars = 20")).toBeVisible();
  await example.getByText("Rule settings", { exact: true }).press("Enter");
  await capture(cleaning, "pipeline-cleaning");
  timeline.push(["Pipeline → Short passages dropped", "one discarded short passage and saved character counts", "Build report"]);

  await tabs.getByRole("link", { name: "Build report", exact: true }).press("Enter");
  const report = page.getByRole("region", { name: "Build report", exact: true });
  await expect(report.getByText("Preparation complete")).toBeVisible();
  await expect(report.getByText("Cleaning recorded 2 input passages and 1 output passage.", { exact: false })).toBeVisible();
  await expect(report.getByRole("table", { name: "What this build used" })).toContainText("Observed processor time");
  await capture(report.getByRole("region", { name: "What this build used", exact: true }), "build-report");
  expect(posts).toEqual([{ pathname: `/api${path}/search`, body: { query: "moon", split: "val" } }]);
  timeline.push(["Build report", "recorded timing and files", "Make a tokeniser from it"]);
  await page.getByRole("link", { name: "Make a tokeniser from it" }).press("Enter");
  await expect(page.getByRole("combobox", { name: "Dataset", exact: true })).toHaveValue(datasetId);

  const ids: Record<string, string> = {};
  for (const type of ["char", "word", "bpe"]) {
    const fit = await request.post("/api/tokenisers", { data: { dataset_id: datasetId, type,
      ...(type === "word" ? { vocab_size: 64 } : type === "bpe" ? { vocab_size: 264 } : {}),
    } });
    expect(fit.ok(), await fit.text()).toBe(true);
    ids[type] = (await fit.json()).id;
    await expect.poll(async () => (await (await request.get(`/api/tokenisers/${ids[type]}`)).json()).status).toBe("ready");
  }

  for (const [type, id] of Object.entries(ids)) {
    const tokeniserPath = `/tokenisers/${id}`;
    const vocab = await (await request.get(`/api${tokeniserPath}/vocab?with_revision=true`)).json();
    await page.goto(tokeniserPath);
    await expect(page).toHaveTitle(`${type === "char" ? "Character" : type === "word" ? "Whole-word" : "Byte-pair"} tokeniser · Model lab`);
    const open = page.getByRole("button", { name: "View dataset as tokens" });
    // The fitting check is one action away, after Try it.
    await page.getByText("Check the training text has not changed since fitting", { exact: true }).click();
    const fitting = page.getByRole("region", { name: "Saved fitting input" });
    const verify = fitting.getByRole("button", { name: "Verify fitting text", exact: true });
    await expect(verify).toBeEnabled();
    const before = posts.filter(post => post.pathname.endsWith("/fitting-input/verify")).length;
    await open.press("Enter");
    const viewer = page.getByRole("region", { name: "Saved dataset text" });
    const source = viewer.getByLabel("Saved text on this page");
    await expect(source).toHaveJSProperty("textContent", training);
    await expect(viewer.getByText(/compares the recorded fitting input with the relevant part of this split/)).toBeVisible();
    expect(posts.filter(post => post.pathname.endsWith("/fitting-input/verify"))).toHaveLength(before);
    const fitResponse = page.waitForResponse(res => res.url().endsWith("/fitting-input/verify"));
    await verify.press("Enter");
    const receipt = await (await fitResponse).json();
    expect(receipt).toMatchObject({ status: "verified", scope: { coverage: "full_split", code_points: 90, utf8_bytes: 91 } });
    await expect(fitting.getByText("The checked current training text matches the recorded fitting input.")).toBeVisible();
    const currentNote = await viewer.getByText("Current saved training text", { exact: true }).evaluate(node => node.parentElement?.textContent);
    const result = page.waitForResponse(response => response.url().includes(`${tokeniserPath}/encode?with_revision=true`)
      && response.request().postDataJSON().text === training);
    await viewer.getByRole("button", { name: "Tokenise this page", exact: true }).press("Enter");
    const encoded = await (await result).json();
    expect(encoded.revision).toBe(vocab.revision);
    await expect(viewer.getByText(/A token is one piece of text/)).toBeVisible();
    await expect(viewer.getByText(/uses each ID to look up a row of weights/)).toBeVisible();
    await expect(viewer.getByLabel("Token ids on this page")).toHaveText(encoded.tokens.map((token: { id: number }) => token.id).join(" "));
    const strip = viewer.getByRole("listbox", { name: "Token pieces on this page" });
    const index = type === "char" ? 3 : 0;
    const token = encoded.tokens[index];
    expect(vocab.tokens.find((entry: { id: number }) => entry.id === token.id)).toEqual(token);
    const button = strip.getByRole("option").nth(index);
    await button.press("Enter");
    const inspector = page.getByRole("region", { name: "Inspect a piece" });
    const wanted = type === "char" ? "é" : type === "word" ? "café" : "c";
    await expect(source.locator("mark")).toHaveJSProperty("textContent", wanted);
    await viewer.getByRole("button", { name: "Read selected source piece" }).press("Enter");
    await expect(inspector.getByRole("heading", { name: "Inspect a piece" })).toBeFocused();
    await expect(inspector.getByRole("heading", { name: `Saved ID ${token.id}` })).toBeVisible();
    await expect(inspector.getByLabel("Matching input characters").locator("mark")).toHaveJSProperty("textContent", wanted);
    const selectedBytes = type === "bpe" ? "1–1" : null;
    if (type === "bpe") {
      await expect(inspector.getByText(new RegExp(`Selected UTF-8 bytes ${selectedBytes}`))).toBeVisible();
      const rules = await (await request.get(`/api${tokeniserPath}/merges?with_revision=true`)).json();
      expect(rules.revision).toBe(vocab.revision);
      const learned = rules.merges.find((rule: { new: { text: string } }) => rule.new.text === " ab");
      const occurrence = encoded.tokens.findIndex((piece: { id: number }) => piece.id === learned.new.id);
      await strip.getByRole("option").nth(occurrence).press("Enter");
      await expect(source.locator("mark")).toHaveJSProperty("textContent", " ab");
      await expect(inspector.getByRole("heading", { name: `Saved ID ${learned.new.id}` })).toBeVisible();
      await expect(inspector.getByText(/Selected UTF-8 bytes 6–8/)).toBeVisible();
      await expect(inspector.getByText(`${learned.count} neighbouring pairs counted when this rule was learned.`)).toBeVisible();
    } else {
      await expect(inspector.getByText(type === "char" ? "Input characters 4–4." : "Input characters 1–4.")).toBeVisible();
    }
    const readVocab = page.getByText("Browse the saved vocabulary", { exact: true });
    await readVocab.press("Enter");
    const table = page.getByRole("table", { name: "Vocabulary", exact: true });
    const vocabEntry = table.getByRole("button", { name: `Inspect vocabulary ID ${token.id}`, exact: true });
    await expect(vocabEntry).toBeVisible();
    await vocabEntry.press("Enter");
    await expect(inspector.getByRole("heading", { name: `Saved ID ${token.id}` })).toBeVisible();
    await viewer.getByLabel("Dataset split", { exact: true }).selectOption("val");
    await expect(source).toHaveJSProperty("textContent", validation);
    const heldBack = page.waitForResponse(response => response.url().includes(`${tokeniserPath}/encode?with_revision=true`)
      && response.request().postDataJSON().text === validation);
    await viewer.getByRole("button", { name: "Tokenise this page", exact: true }).press("Enter");
    const valEncoded = await (await heldBack).json();
    expect(valEncoded.revision).toBe(vocab.revision);
    const valToken = valEncoded.tokens[0];
    if (type === "bpe") expect(valToken.id).toBe(240);
    else expect(valToken.id).toBe(0);
    await strip.getByRole("option").first().press("Enter");
    await expect(source.locator("mark")).toHaveJSProperty("textContent", "🌙");
    await expect(inspector.getByRole("heading", { name: `Saved ID ${valToken.id}` })).toBeVisible();
    await expect(inspector.getByText(/North station.*Source 1.*Document 1.*Cleaned document character 91/)).toBeVisible();
    if (type === "bpe") await expect(inspector.getByText("Enclosing input characters 1–1. Selected UTF-8 bytes 1–1.")).toBeVisible();
    else await expect(inspector.getByText("Input characters 1–1.")).toBeVisible();
    if (type === "bpe") {
      await expect(inspector.getByLabel("Bytes in the enclosing input characters").locator("mark")).toHaveText("f0");
    }
    await capture(inspector, `source-piece-${type}`);
    if (type === "bpe") {
      await page.setViewportSize({ width: 390, height: 950 });
      const scroll = page.getByRole("region", { name: "Saved vocabulary entries" });
      await scroll.focus();
      await expect(scroll).toBeFocused();
      await scroll.press("Home");
      await scroll.evaluate(node => { node.scrollLeft = 0; });
      await scroll.press("ArrowRight");
      await expect.poll(() => scroll.evaluate(node => node.scrollLeft)).toBeGreaterThan(0);
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
      if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
        await scroll.screenshot({ path: info.outputPath("bpe-vocabulary-390-light.png"),
          animations: "disabled", style: ".shell__header { position: static !important; }" });
      }
    }
    expect(currentNote).toContain("Verify fitting text compares the recorded fitting input");
    timeline.push([type, currentNote, receipt, token, selectedBytes, valToken]);
  }
  expect(errors).toEqual([]);
  await writeFile(info.outputPath("journey-evidence.json"), JSON.stringify({ timeline, posts, dataset }, null, 2));
});
