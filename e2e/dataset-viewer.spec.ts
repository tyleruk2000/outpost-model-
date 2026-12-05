import { expect, test } from "@playwright/test";

test("read saved splits and inspect the same page through its real tokeniser", async ({ page, request, baseURL }, info) => {
  const text = "Rain on the 🌙. ".repeat(90) + "End of the diary.";
  const chars = Array.from(text);
  const cut = chars.length - Math.floor(chars.length / 10);
  const made = await request.post("/api/datasets", { data: { name: "Rain diary", private: true,
    sources: [{ type: "text", title: "Diary", text }] } });
  expect(made.ok()).toBe(true);
  const dataset = await made.json();
  const tok = await request.post("/api/tokenisers", { data: { type: "char", dataset_id: dataset.id } });
  expect(tok.ok()).toBe(true);
  const { id } = await tok.json();
  const vocab = await (await request.get(`/api/tokenisers/${id}/vocab`)).json();
  const ids = new Map(vocab.map((t: { text: string; id: number }) => [t.text, t.id]));
  const problems: string[] = [];
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", msg => { if (msg.type() === "error") problems.push(msg.text()); });
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === new URL(baseURL!).origin) return route.continue();
    problems.push("Non-local request");
    return route.abort();
  });

  for (const width of [390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(`/datasets/${dataset.id}`);
    await page.getByRole("link", { name: "View data" }).press("Enter");
    const saved = page.getByLabel("Saved text on this page");
    await expect(saved).toHaveJSProperty("textContent", chars.slice(0, 512).join(""));
    await page.getByRole("button", { name: "Next page" }).press("Enter");
    await expect(saved).toHaveJSProperty("textContent", chars.slice(512, 1024).join(""));
    const viewer = page.getByRole("region", { name: "Saved dataset text" });
    if (process.env.MODELLAB_VIEWER_SCREENSHOTS) await viewer.screenshot({ path: info.outputPath(`dataset-${width}.png`) });
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.getByRole("button", { name: "Previous page" }).press("Enter");
    await expect(saved).toHaveJSProperty("textContent", chars.slice(0, 512).join(""));
    await page.getByLabel("Dataset split", { exact: true }).selectOption("val");
    const heldBack = chars.slice(cut).join("");
    await expect(saved).toHaveJSProperty("textContent", heldBack);

    await page.goto(`/tokenisers/${id}`);
    await page.getByRole("button", { name: "View dataset as tokens" }).press("Enter");
    await page.getByLabel("Dataset split", { exact: true }).selectOption("val");
    await expect(saved).toHaveJSProperty("textContent", heldBack);
    await page.getByRole("button", { name: "Tokenise this page", exact: true }).press("Enter");
    const expectedIds = Array.from(heldBack, char => ids.get(char) ?? 0);
    await expect(page.getByLabel("Token ids on this page")).toHaveText(expectedIds.join(" "));
    await expect(page.getByRole("listbox", { name: "Token pieces on this page" }).locator(".token")).toHaveCount(expectedIds.length);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    if (process.env.MODELLAB_VIEWER_SCREENSHOTS) await viewer.screenshot({ path: info.outputPath(`tokens-${width}.png`) });
  }
  expect(problems).toEqual([]);
});
