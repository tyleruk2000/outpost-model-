import { expect, type APIRequestContext, test } from "@playwright/test";

test.use({ actionTimeout: 12_000 });

async function until<T>(read: () => Promise<T>, done: (value: T) => boolean): Promise<T> {
  for (let i = 0; i < 200; i++) {
    const value = await read();
    if (done(value)) return value;
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  throw new Error("Timed out waiting for the lab.");
}

/** A dataset, a character tokeniser and a bigram count model, made through the lab's own API. */
async function countModel(request: APIRequestContext): Promise<string> {
  const text = "the cat sat on the mat. a dog ran to the cat and the hat sat on a mat. ".repeat(40);
  const dataset = await (await request.post("/api/datasets", { data: { name: "Classic fixture", private: false, sources: [{ type: "text", title: "Cats", text }] } })).json();
  await until(async () => (await request.get(`/api/datasets/${dataset.id}`)).json(), d => d.status === "ready");
  const tokeniser = await (await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } })).json();
  await until(async () => (await request.get(`/api/tokenisers/${tokeniser.id}`)).json(), t => t.status === "ready");
  const job = await (await request.post("/api/ngram/fit", { data: { dataset_id: dataset.id, tokeniser_id: tokeniser.id, order: 2 } })).json();
  await until(async () => (await request.get(`/api/ngram/jobs/${job.job_id}`)).json(), j => j.state !== "running");
  const { models } = await (await request.get("/api/ngram/models")).json();
  return models[0].id;
}

test("fit three classic models on a count model's IDs and walk the tree by keyboard", async ({ page, context, baseURL, request }) => {
  test.setTimeout(120_000);
  const origin = new URL(baseURL!).origin;
  const problems: string[] = [];
  await context.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    problems.push("Non-local request: " + route.request().url());
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", e => problems.push(e.message));

  await page.goto("/classic");
  await expect(page.getByText("No saved count model yet")).toBeVisible();
  const model = await countModel(request);

  await page.goto("/classic");
  const main = page.getByRole("main");
  await main.getByRole("button", { name: "Build the table and fit", exact: true }).press("Enter");
  await expect(main.getByRole("heading", { name: /5\. Every model on the same 128 held-back rows/ })).toBeVisible();
  await expect(main.getByText("The server computed the same score.")).toBeVisible();
  const table = main.getByRole("table", { name: "Comparison of every model" });
  for (const name of ["Training share only", "Logistic regression", "Decision tree, depth 3", "Gradient boosting, 50 trees", "N-gram (bigram)"])
    await expect(table.getByRole("rowheader", { name, exact: true })).toBeVisible();

  const outline = main.getByRole("tree", { name: "Decision tree of depth 3, as an outline" });
  await outline.getByRole("treeitem").first().focus();
  await page.keyboard.press("ArrowDown");
  const second = outline.getByRole("treeitem").nth(1);
  await expect(second).toBeFocused();
  await expect(second).toHaveAttribute("aria-selected", "true");
  await second.scrollIntoViewIfNeeded();
  await expect(second).toBeInViewport();

  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth))).toBeLessThanOrEqual(390);
  expect(model).toMatch(/^[0-9a-f]{32}$/);

  await page.goto("/classic/timings");
  await expect(main.getByText(/runs needed/)).toBeVisible();
  // Other specs share this data folder and may have saved GPT runs before this one, so the
  // empty state is shown by answering the runs list with no runs; the real list is checked next.
  await page.route(/\/api\/runs\?read_only=true$/, route => route.fulfill({ json: [] }));
  await page.goto("/classic/clusters");
  await expect(main.getByText("No saved GPT step yet")).toBeVisible();
  await page.unroute(/\/api\/runs\?read_only=true$/);
  const runs: { kind: string; checkpoints: number[]; steps_available?: number[] }[] = await (await request.get("/api/runs?read_only=true")).json();
  await page.goto("/classic/clusters");
  if (runs.some(run => run.kind === "gpt" && (run.steps_available ?? run.checkpoints).length > 0))
    await expect(main.getByRole("combobox", { name: "GPT run" })).toBeVisible();
  else await expect(main.getByText("No saved GPT step yet")).toBeVisible();
  expect(problems).toEqual([]);
});
