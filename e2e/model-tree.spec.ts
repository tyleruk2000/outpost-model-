import { expect, test } from "@playwright/test";
import { readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fineTune } from "./model-tree-fixture";

test("grows a real model tree from a fine-tune by keyboard, and its files and numbers match", async ({ page, request, baseURL }, info) => {
  test.setTimeout(180_000);
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
  await page.route("**/*", route => new URL(route.request().url()).origin === new URL(baseURL!).origin ? route.continue() : route.abort());
  const child = await fineTune(request);
  const runFolder = join(process.env.MODELLAB_E2E_DATA!, "runs", child.id);
  const before = readdirSync(runFolder, { recursive: true }).map(String).sort();

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/model-tree");
  await expect(page).toHaveTitle("Model tree · Model lab");
  const main = page.getByRole("main");
  await main.getByRole("combobox", { name: "Fine-tune to grow from", exact: true }).selectOption(child.id);
  await main.getByRole("combobox", { name: "Adapter rank", exact: true }).selectOption("2");
  const grown = page.waitForResponse(response => response.url().includes("/api/model-tree/trees/") && response.ok());
  await main.getByRole("button", { name: "Grow the tree", exact: true }).press("Enter");
  const tree = await (await grown).json();
  await expect(main.getByRole("heading", { name: "Your tree" })).toBeVisible();
  expect(tree.fine_tune_run).toBe(child.id);
  expect(tree.merge_check.within).toBe(true);
  // The full fine-tune's held-back loss is the run's own last validation loss.
  const run = await (await request.get(`/api/runs/${child.id}`)).json();
  expect(Math.abs(tree.nodes[1].held_back_loss - run.last_val_loss)).toBeLessThan(1e-6);
  // Each node's file is on disk at the size the screen shows.
  const folder = join(process.env.MODELLAB_E2E_DATA!, "model_tree", tree.id);
  for (const node of tree.nodes) expect(statSync(join(folder, node.files.at(-1))).size).toBe(node.file_bytes);

  // Choose the adapter by keyboard: its evidence heading takes focus.
  const adapter = main.getByRole("list", { name: /The model tree/ }).getByRole("button", { name: /Adapter \(LoRA, rank 2\)/ });
  await adapter.focus();
  await page.keyboard.press("Enter");
  await expect(main.getByRole("heading", { name: "Adapter (LoRA, rank 2): how it was made" })).toBeFocused();
  await expect(main.getByText(/never more than its rank of 2/)).toBeVisible();
  const quantised = main.getByRole("list", { name: /The model tree/ }).getByRole("button", { name: /4-bit copy/ });
  await quantised.focus();
  await page.keyboard.press("Enter");
  await expect(main.getByRole("heading", { name: "4-bit copy: how it was made" })).toBeFocused();

  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 1000 });
    await page.getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.screenshot({ path: info.outputPath(`model-tree-${width}-${theme}.png`), fullPage: true });
  }
  expect(readdirSync(runFolder, { recursive: true }).map(String).sort()).toEqual(before);
  expect(errors).toEqual([]);
});
