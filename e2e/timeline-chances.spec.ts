/**
 * The run timeline's "Next-token chances" panel on an authored CPU run with five saves
 * (steps 0 to 60). It checks the panel shows the route's own numbers, then captures the
 * panel at 1440 px in both themes and at 390 px in the light theme. With
 * MODELLAB_SCREENSHOTS_DIR set the pictures are written there under the README's names
 * (timeline-chances-<width>-<theme>.png); otherwise they are attached to the test's output.
 * The panel is captured on its own, so the shell's host address and data folder are not in
 * the picture.
 */

import { expect, test } from "@playwright/test";
import type { TimelineChances } from "../web/src/api/types";
import { formatProbability } from "../web/src/components/format";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";

const text = Array.from({ length: 24 }, (_, index) =>
  `Harbour note ${index}. The oar slips into the water. Two gulls turn over the boats.`).join("\n");

test("the run timeline follows the same next tokens' chances through every save", async ({ page, request, baseURL }, info) => {
  test.setTimeout(240_000);
  const origin = new URL(baseURL!).origin;
  const errors: string[] = [];
  await page.context().route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });

  const dataset = await createDataset(request, {
    name: "Authored harbour timeline notes", private: false, sources: [{ type: "text", title: "Harbour notes", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 16, batch_size: 8, dropout: 0, steps: 60, checkpoint_interval: 15, eval_interval: 15,
    learning_rate: 0.01, weight_decay: 0.1, grad_clip: 1, sampling: "random", warmup_steps: 0, seed: 71,
    save_initial: true, sample_prompt: "The oar",
  });
  const finished = await waitForRun(request, run.id, { timeout: 180_000 });
  expect(finished.checkpoints).toEqual([0, 15, 30, 45, 60]);

  const answers: TimelineChances[] = [];
  page.on("response", async response => {
    if (new URL(response.url()).pathname === `/api/runs/${run.id}/timeline/chances` && response.ok()) {
      answers.push(await response.json() as TimelineChances);
    }
  });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/runs/${run.id}/timeline`);
  const panel = page.getByRole("region", { name: "Next-token chances" });
  await panel.getByRole("button", { name: "Follow the next-token chances", exact: true }).press("Enter");
  await expect(panel.getByText("After the last token of the prompt, the five tokens likeliest at step 60")).toBeVisible();
  await expect(panel.getByText(/Read \d+ of \d+ steps/)).toHaveCount(0);
  // The middle save, so the chart's marker sits between the first and the last.
  const slider = page.getByRole("slider", { name: "Step" });
  await slider.focus();
  await slider.press("ArrowRight");
  await slider.press("ArrowRight");
  await expect(page.getByText("Step 30 · 3 of 5")).toBeVisible();
  const table = panel.getByRole("table", { name: "Step 30" });
  await expect(table).toBeVisible();

  // The candidates were chosen at step 60 and read at every save; the table shows the
  // route's own chances at step 30, which with every other token's share add up to 1.
  const chosen = answers.find(answer => answer.steps.length === 1 && answer.steps[0] === 60);
  expect(chosen?.candidates).toHaveLength(5);
  const same = answers.filter(answer => answer.candidates.join() === chosen!.candidates.join());
  expect([...new Set(same.flatMap(answer => answer.steps))].sort((a, b) => a - b)).toEqual([0, 15, 30, 45, 60]);
  const at = same.find(answer => answer.steps.includes(30))!;
  const k = at.steps.indexOf(30);
  const rows = table.getByRole("row");
  await expect(rows).toHaveCount(7);
  for (const [c, id] of chosen!.candidates.entries()) {
    await expect(rows.nth(c + 1).getByRole("cell").nth(1)).toHaveText(String(id));
    await expect(rows.nth(c + 1).getByRole("cell").nth(2)).toHaveText(formatProbability(at.chances[k]![c]!));
  }
  await expect(rows.nth(6).getByRole("cell").nth(1)).toHaveText(formatProbability(at.others[k]!));
  // The route rounds each of the six shares to 4 places, so the sum may be 6 × 0.00005 off.
  const total = at.chances[k]!.reduce((sum, chance) => sum + chance, at.others[k]!);
  expect(Math.abs(total - 1)).toBeLessThanOrEqual(0.0003);

  for (const [width, theme] of [[1440, "Light"], [1440, "Dark"], [390, "Light"]] as const) {
    await page.setViewportSize({ width, height: width === 1440 ? 1000 : 844 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
    await noPageOverflow(page, width);
    await expect(table).toBeVisible();
    const name = `timeline-chances-${width}-${theme.toLowerCase()}.png`;
    const path = process.env.MODELLAB_SCREENSHOTS_DIR ? `${process.env.MODELLAB_SCREENSHOTS_DIR}/${name}` : info.outputPath(name);
    // The step control stays at the top of the screen as the page scrolls, and would cover
    // part of the panel. Neither picture includes the shell's header with its host address.
    if (width === 1440) {
      // The window is made just tall enough for the control and the whole panel, the panel is
      // scrolled to sit just under the control, and the picture starts at the control.
      const needed = await panel.evaluate(section => {
        const control = document.querySelector(".timeline__scrubber")!;
        return parseFloat(getComputedStyle(control).top) + control.getBoundingClientRect().height + section.getBoundingClientRect().height;
      });
      await page.setViewportSize({ width, height: Math.ceil(needed) + 2 });
      const { gap, ...clip } = await panel.evaluate(async section => {
        const control = document.querySelector(".timeline__scrubber")!;
        window.scrollBy(0, section.getBoundingClientRect().top - control.getBoundingClientRect().bottom);
        await new Promise(requestAnimationFrame);
        const top = control.getBoundingClientRect(), bottom = section.getBoundingClientRect();
        return { x: Math.floor(top.left), y: Math.floor(top.top), width: Math.ceil(top.width), height: Math.ceil(bottom.bottom - top.top), gap: bottom.top - top.bottom };
      });
      expect(Math.abs(gap), "the panel sits just under the step control").toBeLessThanOrEqual(1);
      expect(clip.y + clip.height, "the control and the panel fit in the window").toBeLessThanOrEqual(page.viewportSize()!.height);
      await page.screenshot({ path, clip, animations: "disabled" });
    } else {
      // At 390 px the page cannot scroll the panel up under the taller control, so the window
      // is made as tall as the page and the panel alone is pictured where it stands.
      await page.setViewportSize({ width, height: await page.evaluate(() => document.documentElement.scrollHeight) });
      await page.evaluate(() => window.scrollTo(0, 0));
      await noPageOverflow(page, width);
      await panel.screenshot({ path, animations: "disabled" });
    }
  }
  expect(errors).toEqual([]);
});
