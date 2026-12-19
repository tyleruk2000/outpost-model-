import { expect, test, type Locator } from "@playwright/test";
import { randomUUID } from "node:crypto";

/**
 * Deleting one own Qwen example set from Storage through the shared preview and
 * confirmation (server: kind `qwen-example-set`, modellab/deletion_model_kinds.py), by
 * keyboard: focus moves to the question, Escape closes it and gives focus back to the
 * opener, and after the deletion focus goes to the line saying what went. The set is
 * imported through the lab's own upload route; no model is run.
 */
const rows = [0, 1, 2].map(i => JSON.stringify({ id: `case-${i}`, family: `family-${i}`,
  split: i === 0 ? "train" : i === 1 ? "validation" : "final", system: "Answer from the notes.",
  passages: [{ marker: "1", text: `Note ${i}.` }], question: `Question ${i}?`, reference: `Answer ${i}.` })).join("\n");

for (const [width, theme] of [[390, "dark"], [1280, "light"]] as const) {
  test(`an own example set is deleted from Storage by keyboard at ${width}px in ${theme}`, async ({ page, request }) => {
    const name = `Examples at ${width}`;
    const made = await request.post("/api/fine-tuning/qwen/examples", {
      headers: { "content-type": "application/x-ndjson",
        "x-qwen-import": JSON.stringify({ display_name: name, reviewed: true, private: false, operation_id: randomUUID() }) },
      data: rows });
    expect(made.ok(), await made.text()).toBeTruthy();
    const { examples_id: id } = await made.json() as { examples_id: string };

    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
    await page.goto("/storage");
    const press = async (locator: Locator) => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press("Enter"); };
    const fits = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    const group = page.getByRole("region", { name: "Own example sets", exact: true });
    const opener = group.getByRole("button", { name: `Delete: Own example set “${name}” (3 rows)`, exact: true });
    await press(opener);
    const question = page.getByRole("region", { name: `Delete own example set “${name}” (3 rows)?` });
    await expect(question).toBeFocused();
    await expect(question.getByText(`qwen-examples/${id}`, { exact: true })).toBeVisible();
    await fits();
    await page.keyboard.press("Escape");
    await expect(question).toHaveCount(0);
    await expect(opener).toBeFocused();
    await press(opener);
    await press(page.getByRole("region", { name: `Delete own example set “${name}” (3 rows)?` })
      .getByRole("button", { name: "Delete what is listed", exact: true }));
    await expect(page.getByText(new RegExp(`^Deleted own example set “${name}” \\(3 rows\\)`))).toBeFocused();
    await fits();
    const left = await (await request.get("/api/fine-tuning/qwen/examples")).json() as { examples_id: string }[];
    expect(left.map(set => set.examples_id)).not.toContain(id);
  });
}
