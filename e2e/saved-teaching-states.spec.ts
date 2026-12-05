import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { assertDisposableDataDir } from "./disposable-data.mjs";

test("saved text, dictionary and count states explain their evidence and recover by keyboard", async ({ page, context, request, baseURL }, info) => {
  test.setTimeout(180_000);
  page.setDefaultTimeout(12_000);
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const consoleErrors: string[] = [];
  const errors: string[] = [], posts: string[] = [], records: unknown[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push("Non-local request: " + route.request().url());
    return route.abort("blockedbyclient");
  });
  await context.routeWebSocket(url => url.host !== new URL(origin).host, socket => {
    errors.push("Non-local socket: " + socket.url());
    return socket.close();
  });
  page.on("console", message => { if (message.type() === "error") consoleErrors.push(message.text()); });
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", req => { if (req.method() === "POST") posts.push(new URL(req.url()).pathname); });
  const main = page.getByRole("main");
  async function capture(name: string) {
    await expect(main).toBeVisible();
    await expect(page.locator("vite-error-overlay")).toHaveCount(0);
    for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
      await page.setViewportSize({ width, height: 950 });
      await page.getByRole("button", { name: theme, exact: true }).press("Enter");
      expect(await page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      const focus = name.includes("error-controlled") || name.includes("unavailable-controlled") ? main.getByRole("alert").first()
        : name.startsWith("ngram-") && !["ngram-empty", "ngram-missing"].includes(name) ? main.getByRole("heading", { name: "Fitted counts", exact: true })
        : name === "map-model-jobs" ? main.getByRole("region", { name: "Models" })
        : name === "dataset-held-back-recovered" ? main.getByRole("heading", { name: "Saved dataset text", exact: true }) : main;
      await focus.scrollIntoViewIfNeeded();
      await page.screenshot({ path: info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`), animations: "disabled" });
    }
    records.push({ name, url: page.url(), title: await page.title(), text: await main.innerText() });
  }
  for (const [path, heading] of [["/datasets", "Datasets"], ["/tokenisers", "Tokenisers"], ["/ngram", "N-gram lab"]]) {
    await page.goto(path);
    await expect(main.getByRole("heading", { name: heading, exact: true })).toBeVisible();
    const catalogue = await (await request.get(path === "/ngram" ? "/api/ngram/models" : `/api${path}`)).json();
    const empty = path === "/ngram" ? catalogue.models.length === 0 : catalogue.length === 0;
    if (path === "/ngram" && empty) await expect(main.getByRole("heading", { name: "No saved count models" })).toBeVisible();
    await capture(path.slice(1) + (empty ? "-empty" : "-catalogue"));
  }
  for (const path of ["/datasets/000000000000", "/tokenisers/000000000000", "/ngram/00000000000000000000000000000000"]) {
    await page.goto(path);
    await expect(main.getByRole("alert").first()).toBeVisible();
    await capture(path.split("/")[1] + "-missing");
  }
  const authored = "ab".repeat(900);
  const d = await request.post("/api/datasets", { data: { name: "State review letters", sources: [{ type: "text", title: "Alternating letters", text: authored }] } });
  expect(d.ok(), await d.text()).toBe(true);
  const dataset = await d.json();
  const t = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(t.ok()).toBe(true);
  const tokeniser = await t.json();
  const textRoute = `**/api/datasets/${dataset.id}/data?*`;
  await context.route(textRoute, route => route.fulfill({ status: 503, json: { error: { code: "review_text_unavailable", message: "Saved text is temporarily unavailable.", hint: "Try reading this saved split again." } } }));
  await page.goto(`/datasets/${dataset.id}?view=data`);
  await expect(main.getByRole("alert")).toContainText("Saved text is temporarily unavailable.");
  await capture("dataset-text-read-error-controlled");
  await context.unroute(textRoute);
  await main.getByRole("button", { name: "Try again", exact: true }).press("Enter");
  await expect(main.getByLabel("Saved text on this page")).toHaveText(authored.slice(0,512));
  await main.getByLabel("Dataset split", { exact: true }).selectOption("val");
  await expect(main.getByLabel("Saved text on this page")).toHaveText("ab".repeat(90));
  await capture("dataset-held-back-recovered");

  await page.goto(`/tokenisers/${tokeniser.id}`);
  await main.getByRole("button", { name: "View dataset as tokens" }).press("Enter");
  await expect(main.getByRole("button", { name: "Tokenise this page", exact: true })).toBeVisible();
  await context.route(textRoute, route => route.fulfill({ status: 404, json: { error: { code: "review_source_unavailable", message: "The linked source text is unavailable.", hint: "Restore the saved dataset to read its text." } } }));
  await main.getByLabel("Dataset split", { exact: true }).selectOption("val");
  await expect(main.getByRole("alert")).toContainText("The linked source text is unavailable.");
  await capture("tokeniser-source-unavailable-controlled");
  await context.unroute(textRoute);
  await main.getByRole("button", { name: "Try again", exact: true }).press("Enter");
  await expect(main.getByLabel("Saved text on this page")).toHaveText("ab".repeat(90));

  const fit = await request.post("/api/ngram/fit", { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id, order: 3 } });
  expect(fit.ok(), await fit.text()).toBe(true);
  const job = await fit.json();
  await expect.poll(async () => (await (await request.get(`/api/ngram/jobs/${job.job_id}`)).json()).state).toBe("completed");
  const model = (await (await request.get(`/api/ngram/jobs/${job.job_id}`)).json()).result.model_id;
  await page.goto(`/ngram/${model}`);
  await main.getByRole("textbox", { name: "Prompt", exact: true }).fill("ab");
  await main.getByRole("button", { name: "Inspect counts", exact: true }).press("Enter");
  await expect(main.getByText(/followed the history 809 times out of 809/)).toBeVisible();
  await capture("ngram-seen-row");
  await main.getByRole("textbox", { name: "Prompt", exact: true }).fill("Z");
  await main.getByRole("button", { name: "Inspect counts", exact: true }).press("Enter");
  await expect(main.getByText(/this history never occurred/i)).toContainText("1 / 3");
  await capture("ngram-unknown-history");
  const inspectRoute = `**/api/ngram/models/${model}/inspect`;
  await context.route(inspectRoute, route => route.fulfill({ status: 409, json: { error: { code: "review_table_unavailable", message: "The saved count table is unavailable.", hint: "Restore the saved model and try the lookup again." } } }));
  await main.getByRole("button", { name: "Inspect counts", exact: true }).press("Enter");
  await expect(main.getByRole("alert")).toContainText("The saved count table is unavailable.");
  await capture("ngram-lookup-error-controlled");
  await context.unroute(inspectRoute);
  await main.getByRole("button", { name: "Try again", exact: true }).press("Enter");
  await expect(main.getByRole("alert")).toHaveCount(0);
  await expect(main.getByText(/this history never occurred/i)).toContainText("1 / 3");
  await page.reload();
  await expect(main.getByRole("heading", { name: "State review letters · trigram" })).toBeVisible();
  await expect(main.getByRole("heading", { name: "What the model looked up" })).toHaveCount(0);
  await capture("ngram-reopened-saved-table");

  const beforeMap = posts.length;
  await page.goto("/map");
  await main.getByRole("button", { name: "Models", exact: true }).press("Enter");
  await expect(main.getByRole("region", { name: "Models" })).toContainText("An embedding model turns a question or passage into a vector");
  await capture("map-model-jobs");
  await main.getByRole("link", { name: "Inspect an embedding model", exact: true }).press("Enter");
  await expect(page).toHaveURL(/\/embeddings\/inspect$/);
  expect(posts).toHaveLength(beforeMap);
  expect(errors).toEqual([]);
  expect(consoleErrors.filter(message => !/Failed to load resource:.*(?:404|409|503)/.test(message))).toEqual([]);
  await writeFile(info.outputPath("state-evidence.json"), JSON.stringify({ records, posts, errors, consoleErrors, dataset, tokeniser, model }, null, 2));
});
