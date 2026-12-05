import { expect, test } from "@playwright/test";

for (const theme of ["light", "dark"] as const) {
  test(`reads the bundled guides by keyboard at phone width in ${theme} theme`, async ({ context, page, baseURL }, info) => {
    const requests: string[] = [];
    const errors: string[] = [];
    const origin = new URL(baseURL!).origin;
    await context.route("**/*", route => {
      const url = route.request().url();
      if (new URL(url).origin === origin) {
        requests.push(url);
        return route.fallback();
      }
      errors.push(`Request outside the lab: ${url}`);
      return route.abort("blockedbyclient");
    });
    await context.routeWebSocket(url => url.origin !== origin, socket => {
      errors.push(`Socket outside the lab: ${socket.url()}`);
      return socket.close();
    });
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(choice => localStorage.setItem("modellab.theme", choice), theme);

    await page.goto("/guides");
    await expect(page).toHaveTitle("Guides · Model lab");
    const search = page.getByRole("searchbox", { name: "Search guides" });
    await search.focus();
    await page.keyboard.type("MODELLAB_THREADS");
    // The search field's help comes straight after it, then the guide contents.
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: "Help with Search guides", exact: true })).toBeFocused();
    await page.keyboard.press("Tab");
    const readme = page.getByRole("navigation", { name: "Guide contents" }).getByRole("link", { name: "Model lab", exact: true });
    await expect(readme).toBeFocused();
    // The index is prose-only; opening the README now loads its learning-flow diagram.
    expect(requests.some(url => url.includes("mermaid.core") || /\/diagram-[^/]+\.js/.test(url))).toBe(false);
    await page.keyboard.press("Enter");

    const main = page.getByRole("main");
    await expect(main.getByRole("heading", { name: "Model lab", level: 1 })).toBeFocused();
    const screenshot = main.getByRole("img", { name: /^Explore: one checkpoint opened up/ });
    await expect.poll(() => screenshot.evaluate(image => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    const learningFlow = main.getByRole("img", { name: "From example text to a model you can inspect" });
    await expect.poll(() => learningFlow.evaluate(image => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);

    const outline = main.getByText("On this page", { exact: true });
    await outline.focus();
    await page.keyboard.press("Enter");
    const section = main.getByRole("navigation", { name: "On this page" }).getByRole("link", { name: "Install and first run" });
    await section.focus();
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "Install and first run" })).toBeFocused();
    const code = main.locator(".guide-code").first();
    await code.getByRole("button", { name: "Copy code", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect(code.getByRole("status")).toHaveText("Copied");
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(await code.locator("pre").textContent());

    const source = main.locator('a[href="/guides/source/server/modellab/model/gpt.py"]').first();
    await source.focus();
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "gpt.py" })).toBeFocused();
    await page.goto("/guides/source/server/modellab/model/gpt.py#L8-L12");
    await expect(main.locator("#L8")).toBeFocused();
    await expect(main.locator("#L12")).toHaveAttribute("data-selected", "true");
    const tops = await main.locator("#L8, #L9, #L10, #L11, #L12").evaluateAll(rows =>
      rows.map(row => row.getBoundingClientRect().top));
    expect(tops).toHaveLength(5);
    expect(tops.every((top, index) => index === 0 || top > tops[index - 1]!)).toBe(true);
    await expect(main.locator("#L8")).toBeInViewport();
    await expect(main.locator("#L12")).toBeInViewport();
    const paneWidth = await main.getByRole("region", { name: "Source of gpt.py" }).evaluate(pane => pane.scrollWidth);
    expect(paneWidth).toBeLessThan(10_000);
    expect(await main.evaluate(element => element.scrollWidth)).toBeLessThanOrEqual(390);

    await page.goto("/guides/concepts-following-one-token");
    const diagram = main.getByRole("img", { name: "One forward pass" });
    await expect(diagram).toBeVisible();
    await expect.poll(() => diagram.evaluate(image => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    const svg = decodeURIComponent((await diagram.getAttribute("src"))!.slice("data:image/svg+xml,".length));
    const ink = await page.locator("html").evaluate(root => getComputedStyle(root).getPropertyValue("--ink-1").trim());
    expect(svg).toContain(ink);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    if (process.env.MODELLAB_LEARNING_SCREENSHOTS) {
      await diagram.evaluate(image => image.scrollIntoView({ block: "center", behavior: "instant" }));
      await diagram.screenshot({ path: info.outputPath(`guides-diagram-${theme}.png`) });
    }

    await page.goto("/guides/unknown-guide");
    await expect(main.getByRole("heading", { name: "Guide unavailable" })).toBeVisible();
    await main.getByRole("link", { name: "Guide contents", exact: true }).press("Enter");
    await expect(main.getByRole("searchbox", { name: "Search guides" })).toBeVisible();
    expect(errors).toEqual([]);
  });
}
