import { expect, test, type APIRequestContext, type Locator } from "@playwright/test";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../web/src/api/types";

/**
 * Deleting a run's snapshots and then the run itself, on the run's page and on Storage,
 * through the shared preview and confirmation (server: kinds `run` and `run-snapshots`).
 * Keyboard only: focus moves to the question, Escape closes it and gives focus back to
 * the opener, and after a deletion focus goes to the line saying what went.
 */
async function finishedRun(request: APIRequestContext, title: string): Promise<string> {
  const text = Array.from({ length: 24 }, (_, index) => `Line ${index}: the tide turns and the gulls settle.\n`).join("");
  const made = await request.post("/api/datasets", { data: { name: title, private: false, sources: [{ type: "text", title: "Notes", text }] } });
  expect(made.ok(), await made.text()).toBeTruthy();
  const dataset: DatasetInfo = await made.json();
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const fitted = await request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } });
  expect(fitted.ok(), await fitted.text()).toBeTruthy();
  const tokeniser: TokeniserInfo = await fitted.json();
  const started = await request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 12, batch_size: 2, dropout: 0, steps: 3, checkpoint_interval: 3, snapshot_interval: 1,
    eval_interval: 3, learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "random",
    sample_prompt: "Line", warmup_steps: 0, seed: 7,
  } } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status, { timeout: 60_000 }).toBe("finished");
  return run.id;
}

for (const width of [390, 1280]) {
  test(`a run's snapshots, then the run, are deleted through the shared preview by keyboard at ${width}px`, async ({ page, request }) => {
    const id = await finishedRun(request, `Deletion at ${width}`);
    await page.setViewportSize({ width, height: 844 });
    await page.goto(`/runs/${id}`);
    const main = page.getByRole("main");
    const press = async (locator: Locator) => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press("Enter"); };
    const fits = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    const snapshots = main.getByRole("button", { name: "Delete the snapshots", exact: true });
    await press(snapshots);
    const question = main.getByRole("region", { name: "Delete the snapshots?" });
    await expect(question).toBeFocused();
    await expect(question.getByText(`runs/${id}/snapshots`, { exact: true })).toBeVisible();
    await fits();
    await page.keyboard.press("Escape");
    await expect(question).toHaveCount(0);
    await expect(snapshots).toBeFocused();
    await press(snapshots);
    await press(main.getByRole("region", { name: "Delete the snapshots?" }).getByRole("button", { name: /^Delete \d+ snapshots?$/ }));
    await expect(main.getByText(/^Deleted \d+ snapshots?/)).toBeFocused();
    await expect.poll(async () => (await (await request.get(`/api/runs/${id}`)).json()).snapshots).toEqual([]);

    const remove = main.getByRole("button", { name: "Delete this run", exact: true });
    await press(remove);
    const asked = main.getByRole("region", { name: "Delete this run?" });
    await expect(asked).toBeFocused();
    await expect(asked.getByText(`runs/${id}`, { exact: true })).toBeVisible();
    await fits();
    await press(asked.getByRole("button", { name: "Delete the run", exact: true }));
    await expect(page).toHaveURL(/\/runs$/);
    await expect(main.getByText(`Deleted run ${id}.`)).toBeFocused();
    expect((await request.get(`/api/runs/${id}`)).status()).toBe(404);
  });
}

test("an archived run's question gives its archive copy's recorded size and holds Restore while open (lab-826)", async ({ page, request }) => {
  const { mkdtempSync, rmSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const archive = mkdtempSync(join(tmpdir(), "modellab-e2e-archive-"));
  try {
    const saved = await request.put("/api/settings", { data: { archive_dir: archive } });
    expect(saved.ok(), await saved.text()).toBeTruthy();
    const id = await finishedRun(request, "Archived before deletion");
    const moved = await request.post(`/api/runs/${id}/archive`);
    expect(moved.status(), await moved.text()).toBe(202);
    await expect.poll(async () => (await (await request.get(`/api/runs/${id}`)).json()).archived, { timeout: 30_000 }).toBe(true);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/storage");
    const row = page.getByRole("main").getByRole("group").filter({ has: page.getByRole("link", { name: "GPT run" }) }).filter({ hasText: id });
    const restore = row.getByRole("button", { name: "Restore", exact: true });
    await expect(restore).toBeEnabled();
    const opener = row.getByRole("button", { name: "Delete", exact: true });
    await opener.focus();
    await opener.press("Enter");
    const question = row.getByRole("region", { name: `Delete GPT run ${id}?` });
    await expect(question).toBeFocused();
    await expect(question.getByText(/^Its 1 checkpoint and 2 snapshots in the archive folder, [0-9.,]+ (bytes|kB|MB) as recorded when it was archived$/)).toBeVisible();
    await expect(question.getByText(/sizes as the lab recorded them, not measured now/)).toBeVisible();
    await expect(restore).toBeDisabled();
    await expect(row.getByText("Restore waits while the deletion question is open.")).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.keyboard.press("Escape");
    await expect(opener).toBeFocused();
    await expect(restore).toBeEnabled();
    await opener.press("Enter");
    const confirm = row.getByRole("region", { name: `Delete GPT run ${id}?` }).getByRole("button", { name: "Confirm deletion", exact: true });
    await confirm.focus();
    await confirm.press("Enter");
    await expect.poll(async () => (await request.get(`/api/runs/${id}`)).status()).toBe(404);
  } finally {
    await request.put("/api/settings", { data: { archive_dir: null } });
    rmSync(archive, { recursive: true, force: true });
  }
});

test("a run is deleted from Storage through the same preview, at phone width", async ({ page, request }) => {
  const id = await finishedRun(request, "Deletion from Storage");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/storage");
  const main = page.getByRole("main");
  const row = main.getByRole("group").filter({ has: page.getByRole("link", { name: "GPT run" }) }).filter({ hasText: id });
  const opener = row.getByRole("button", { name: "Delete", exact: true });
  await opener.focus();
  await opener.press("Enter");
  const question = row.getByRole("region", { name: `Delete GPT run ${id}?` });
  await expect(question).toBeFocused();
  await expect(question.getByText(`runs/${id}`, { exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.keyboard.press("Escape");
  await expect(opener).toBeFocused();
  await opener.press("Enter");
  const confirm = row.getByRole("region", { name: `Delete GPT run ${id}?` }).getByRole("button", { name: "Confirm deletion", exact: true });
  await confirm.focus();
  await confirm.press("Enter");
  await expect.poll(async () => (await request.get(`/api/runs/${id}`)).status()).toBe(404);
});
