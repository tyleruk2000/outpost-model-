import { execFileSync } from "node:child_process";
import { expect, test } from "@playwright/test";

const path = "/api/knowledge/practice";

test("opens recorded real ranks and replies with an illustrated evidence path", async ({ page, baseURL }, info) => {
  const fetched: string[] = [];
  const errors: string[] = [];
  page.on("request", request => fetched.push(new URL(request.url()).pathname));
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin
    ? route.fallback() : route.abort());
  await page.goto("/knowledge");
  await page.getByRole("link", { name: "Try RAG patterns" }).press("Enter");
  await expect(page.getByRole("heading", { name: "Find the right note before answering" })).toBeVisible();
  expect(fetched).not.toContain(path + "/example");
  await page.getByRole("button", { name: "Open recorded example" }).press("Enter");
  const flow = page.getByRole("figure", { name: "Follow this question from notes to reply" });
  await expect(flow.getByText("Can I lift it straight away? XR-71", { exact: true })).toBeVisible();
  const words = flow.getByRole("listitem").filter({ hasText: "Choose words for search" });
  const diagram = page.getByRole("figure", { name: "Passage movement from fusion to answer" });
  const selected = diagram.getByRole("region", { name: "Selected passage" });
  const recipe = page.getByText("Search words used for these saved replies").locator("..");
  await page.getByRole("radio", { name: "Question as asked" }).press("Space");
  await expect(words.getByText("Can I lift it straight away?", { exact: true })).toBeVisible();
  await expect(diagram.getByText("Would supply (not generated)")).toBeVisible();
  await expect(recipe).toContainText("Can I lift it straight away? XR-71");
  const support = page.getByRole("region", { name: "Passage ranks and scores" }).getByRole("row", {
    name: /Juniper relay XR-71 transfer latch/,
  });
  await expect(support).toContainText("— / 0.0000");
  await page.getByRole("radio", { name: "Resolved question" }).press("Space");
  await expect(words.getByText("Can I lift it straight away? XR-71", { exact: true })).toBeVisible();
  await expect(diagram.getByText("Supplied to Qwen")).toBeVisible();
  await expect(page.getByRole("button", { name: "Read cited passage [2]" })).toBeVisible();
  await page.getByRole("button", { name: "Read cited passage [2]" }).press("Enter");
  await expect(page.locator("#rag-practice-marker-2")).toHaveAttribute("open", "");
  await page.getByRole("combobox", { name: "Practice question", exact: true }).selectOption("paraphrase");
  await expect(flow.getByText("First support rank 1 → 3")).toBeVisible();
  const latch = diagram.getByRole("button", { name: "Fused rank 1: Juniper relay XR-71 transfer latch" });
  const first = diagram.getByRole("button", { name: "Reordered rank 1: Juniper relay XR-71 identification" });
  await expect(latch).toHaveAttribute("aria-pressed", "true");
  await expect(selected).toContainText("Left out at reordered rank 3");
  await expect(selected).toContainText("Allow ten minutes after the status turns amber");
  await first.press("Enter");
  await expect(selected).toContainText("Supplied as passage 1");
  await expect(selected).toContainText("a blue inventory label");
  await expect(diagram.locator('path[data-selected="true"]')).toHaveCount(2);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(page.getByText("0 supporting passages among 2 sent by the reranked arm")).toBeVisible();
  await page.getByRole("combobox", { name: "Passages given to Qwen", exact: true }).selectOption("fused_context");
  await expect(page.getByText("Correct for this question")).toBeVisible();
  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 1000 });
    await first.press("Space");
    await expect(first).toHaveAttribute("aria-pressed", "true");
    await latch.press("Enter");
    await expect(latch).toHaveAttribute("aria-pressed", "true");
    const scroll = diagram.getByRole("region", { name: "Scrollable passage ranks" });
    expect(await scroll.evaluate(el => el.scrollWidth > el.clientWidth)).toBe(width === 390);
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
      await expect.poll(() => page.evaluate(() => Math.max(document.body.scrollWidth, document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
      await scroll.evaluate(el => { el.scrollLeft = 0; });
      await diagram.screenshot({ path: info.outputPath(`passage-paths-${width}-${theme}.png`) });
      if (width === 390) {
        await scroll.press("ArrowRight");
        await expect.poll(() => scroll.evaluate(el => el.scrollLeft)).toBeGreaterThan(0);
        await scroll.evaluate(el => { el.scrollLeft = el.scrollWidth; });
        await diagram.screenshot({ path: info.outputPath(`passage-paths-${width}-${theme}-end.png`) });
      }
    }
  }
  await page.getByRole("combobox", { name: "Practice question", exact: true }).selectOption("ambiguous");
  await expect(page.getByText("A subject is needed")).toBeVisible();
  expect(fetched.filter(item => item === path + "/example")).toHaveLength(1);
  expect(fetched).not.toContain(path + "/answer");
  expect(errors).toEqual([]);
});

test("runs the exact public practice via the local preview and preserves a reopened answer", async ({ page, request, baseURL }) => {
  test.skip(process.env.MODELLAB_RAG_PRACTICE_E2E !== "1", "Needs the exact isolated local MiniLM and Qwen model");
  test.setTimeout(90_000);
  await page.goto("/knowledge/practice");
  await page.getByRole("combobox", { name: "Practice question", exact: true }).selectOption("topic-switch");
  await page.getByText("Try the same exercise with local tools").press("Enter");
  await page.getByRole("button", { name: "Find passages", exact: true }).press("Enter");
  await expect(page.getByText("See the same passages change places")).toBeVisible();
  await page.getByRole("button", { name: "Review model inputs", exact: true }).press("Enter");
  await expect(page.getByText("Exact reviewed requests")).toBeVisible();
  await page.getByRole("button", { name: "Compare local answers", exact: true }).press("Enter");
  await expect(page.getByText("Read the actual answer and its evidence")).toBeVisible();
  await expect(page.locator(".kb-practice-reply blockquote")).toContainText("violet");
  const saved = page.getByRole("link", { name: "Reopen this saved attempt" });
  const href = await saved.getAttribute("href");
  expect(href).toMatch(/saved\/[a-f0-9]{32}$/);
  await saved.press("Enter");
  await expect(page.getByRole("heading", { name: "Saved practice attempt" })).toBeVisible();
  await expect(page.locator(".kb-practice-reply blockquote")).toContainText("violet");
  const response = await request.get(path + "/saved/" + href?.split("/").at(-1));
  const observation = await response.json();
  expect(observation.evidence.answers.preview.model.digest).toBe("6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f");
  expect(observation.evidence.answers.arms.find((row: { name: string }) => row.name === "retrieved").metrics.prompt_eval_count).toBeGreaterThan(0);
  const cli = JSON.parse(execFileSync("../server/.venv/bin/python", [
    "../examples/knowledge_base.py", "--base-url", baseURL!, "practice", "saved", observation.id,
  ], { encoding: "utf8" }));
  expect(cli.digest).toBe(observation.digest);

});
