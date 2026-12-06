import { expect, test } from "@playwright/test";
import { countModel } from "./classic-fixture";

test.use({ actionTimeout: 12_000 });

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
