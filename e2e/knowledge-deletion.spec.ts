import { expect, test, type APIRequestContext, type Locator } from "@playwright/test";

/**
 * Deleting saved knowledge-base evidence on its own page through the shared preview and
 * confirmation (server: kind `knowledge-snapshot`, modellab/deletion_evidence_kinds.py), by
 * keyboard: focus moves to the question, Escape closes it and gives focus back to the opener,
 * and after the deletion focus goes to the line saying what went. No model is run.
 */
async function savedSnapshot(request: APIRequestContext, title: string): Promise<string> {
  const made = await request.post("/api/datasets", { data: { name: title, private: false,
    sources: [{ type: "text", title: "Falcon note", text: "Falcon uses three servers. Its coordinator is Mira.\n".repeat(4) }] } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset = await made.json() as { id: string };
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const selection = { dataset_id: dataset.id, recipe: { size: 80, overlap: 8 }, confirm_private: false };
  const previewed = await request.post("/api/knowledge/preview", { data: selection });
  expect(previewed.ok(), await previewed.text()).toBeTruthy();
  const { digest } = await previewed.json() as { digest: string };
  const started = await request.post("/api/knowledge/prepare", { data: { ...selection, expected_digest: digest } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const work = await started.json() as { id: string };
  let result = "";
  await expect.poll(async () => {
    const status = await (await request.get(`/api/knowledge/work/${work.id}`)).json() as { state: string; result_id: string | null };
    result = status.result_id ?? "";
    return status.state;
  }).toBe("complete");
  return result;
}

for (const [width, theme] of [[390, "dark"], [1280, "light"]] as const) {
  test(`a saved document snapshot is deleted through the shared preview by keyboard at ${width}px in ${theme}`, async ({ page, request }) => {
    const id = await savedSnapshot(request, `Knowledge deletion at ${width}`);
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
    await page.goto(`/knowledge/snapshots/${id}`);
    const main = page.getByRole("main");
    const press = async (locator: Locator) => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press("Enter"); };
    const fits = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    const opener = main.getByRole("button", { name: "Review deletion", exact: true }).first();
    await press(opener);
    const name = `Delete snapshot ${id.slice(0, 8)}?`;
    const question = main.getByRole("region", { name });
    await expect(question).toBeFocused();
    await expect(question.getByText(`knowledge_bases/snapshots/${id}`, { exact: true })).toBeVisible();
    await expect(question.getByText(/There are no dependent copies/)).toBeVisible();
    await fits();
    await page.keyboard.press("Escape");
    await expect(question).toHaveCount(0);
    await expect(opener).toBeFocused();
    await press(opener);
    await press(main.getByRole("region", { name }).getByRole("button", { name: "Permanently delete listed copies", exact: true }));
    await expect(main.getByText(new RegExp(`^Deleted Document snapshot ${id.slice(0, 8)} \\(2 files, `))).toBeFocused();
    await expect(page).toHaveURL(/\/knowledge$/);
    await fits();
    expect((await request.get(`/api/knowledge/snapshots/${id}`)).status()).toBe(404);
  });
}
