import { expect, test } from "@playwright/test";
import { assertDisposableDataDir } from "./disposable-data.mjs";

const topics = [
  { path: "resources", summary: "How to choose a tool for an experiment", primary: "TensorFlow Playground" },
  { path: "downloads", summary: "How downloads and preparation fit together", primary: "In progress" },
  { path: "storage", summary: "How saved steps use disk space", primary: "Local disk" },
  { path: "settings", summary: "How other programs use the chat API", primary: "Local chat API" },
] as const;

test("shows support status and actions first, then opens their background by keyboard", async ({ page, request, baseURL }, info) => {
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const origin = new URL(baseURL!).origin;
  const refused: string[] = [];
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => {
    const outgoing = route.request();
    const url = new URL(outgoing.url());
    if (url.origin === origin && ["GET", "HEAD"].includes(outgoing.method())) return route.fallback();
    refused.push(`${outgoing.method()} ${url.origin}${url.pathname}`);
    return route.abort();
  });
  const main = page.getByRole("main");
  const checkWidth = async (width: number) => {
    const scrollWidth = await page.evaluate(() => Math.max(document.documentElement.scrollWidth, document.body.scrollWidth));
    expect(scrollWidth).toBeLessThanOrEqual(width);
  };
  const capture = async (path: string, variant: string) => {
    if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
    await page.screenshot({ path: info.outputPath(`${path}-${variant}.png`), animations: "disabled",
      mask: [page.locator(".shell__status"), page.locator(".shell__data-path")] });
  };

  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 844 });
    const variant = `${width}-${theme.toLowerCase()}`;
    await page.goto("/resources");
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    for (const { path, summary: label, primary } of topics) {
      await page.goto(`/${path}`);
      const summary = main.getByText(label, { exact: true });
      const disclosure = summary.locator("..");
      const result = main.getByRole(path === "resources" ? "link" : "heading", { name: primary, exact: true });
      await expect(result).toBeInViewport();
      await expect(disclosure).not.toHaveAttribute("open");
      await expect(disclosure.getByText("What the result means.", { exact: true })).toBeHidden();
      await checkWidth(width);
      await capture(path, variant);
      await summary.press("Enter");
      await expect(summary).toBeFocused();
      await expect(disclosure).toHaveAttribute("open", "");
      await expect(disclosure.getByText("What the result means.", { exact: true })).toBeVisible();
      await expect(disclosure.getByRole("link", { name: "Start from zero: the learning path" })).toHaveAttribute("href", "/learn");
      await checkWidth(width);
      await page.keyboard.press("Space");
      await expect(summary).toBeFocused();
      await expect(disclosure).not.toHaveAttribute("open");
      await expect(result).toBeInViewport();
    }

    await page.goto("/recorder");
    await expect(main.getByText(/separate Outpost library.*Outpost and Ollama run offline/)).toBeInViewport();
    const first = main.getByRole("heading", { name: /^(Get a local model|Set up the isolated instance)$/ }).first();
    await expect(first).toBeInViewport();
    const diagram = main.getByRole("img", { name: "Inside the offline recorder" });
    await expect(diagram).toBeVisible();
    const followsSetup = await main.getByRole("button", { name: "Prepare", exact: true }).evaluate(prepare => {
      const image = document.querySelector('img[alt="Inside the offline recorder"]');
      return image !== null && Boolean(prepare.compareDocumentPosition(image) & Node.DOCUMENT_POSITION_FOLLOWING);
    });
    expect(followsSetup).toBe(true);
    await checkWidth(width);
    await capture("recorder", variant);
  }
  expect(refused).toEqual([]);
  expect(errors).toEqual([]);
});
