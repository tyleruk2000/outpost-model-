import { expect, type Page, test } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// A run's progress at twice the text size, alone and with the suite's wider text
// (e2e/widen-text.ts), in both themes, with large step counts (lab-97v):
// - on the run's own page at 390 px, "step 98,765 of 100,000" beside its bar stays within the
//   window, queued, running and stopped (it reached 391, 406 and 420 px);
// - in the shell's header at 1440 px, the active-run readout with the CPU and RAM meters
//   stays within the window (they reached 1,821 to 1,903 px), every figure still in the page.
//   At twice the size that window is 45rem wide in the page's text, so since lab-tmd the shell
//   takes the phone's layout there (Layout.css; e2e/header-text-range.spec.ts checks every
//   width and size), and the Device fold opens within the header, as on a phone.
// The run is a real finished one, shown as the server would show a long run part-way.

const sizes = {
  "twice the text size": "html { font-size: 200% !important; }",
  "wider text at twice the size": `${WIDER}\nhtml { font-size: 200% !important; }`,
};
const STEP = 98_765;
const TOTAL = 100_000;

async function finishedRun(page: Page): Promise<string> {
  const request = page.request;
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const text = Array.from({ length: 20 }, (_, index) => `Lighthouse log ${index}. The lamp turned all night.`).join("\n");
  const dataset = await createDataset(request, {
    name: "Lighthouse log for the run readout at twice the text size", private: true,
    sources: [{ type: "text", title: "Lighthouse log", text }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const run = await startRun(request, "gpt", {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 1, n_embd: 32, block_size: 32,
    seed: 3, dropout: 0, use_layer_norm: true, batch_size: 2, steps: 2, checkpoint_interval: 2, eval_interval: 2,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sample_prompt: "The", warmup_steps: 0, sampling: "random",
  });
  await waitForRun(request, run.id);
  return run.id;
}

/** Shows `runId`, in the list and on its own, as `status` at step 98,765 of 100,000. */
async function showAs(page: Page, runId: string, status: string) {
  await page.unrouteAll({ behavior: "ignoreErrors" });
  const mark = (item: RunInfo) => item.id === runId ? { ...item, status, step: STEP, total_steps: TOTAL } : item;
  await page.route(/\/api\/runs(\?.*)?$/, async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: (await answer.json() as RunInfo[]).map(mark) });
  });
  await page.route(new RegExp(`/api/runs/${runId}$`), async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: mark(await answer.json() as RunInfo) });
  });
  // The widest figures the meter shows: the whole processor (its share runs 0 to 100), memory in gigabytes.
  await page.route(/\/api\/hardware$/, async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: {
      ...await answer.json(), run_id: runId, step: STEP, cpu_percent: 100, rss_bytes: 12_345_678_901, system_total_bytes: 68_719_476_736,
    } });
  });
}

/** What is drawn inside `scope` past the window's right edge (or before its left). */
async function pastTheEdge(page: Page, scope: string, width: number): Promise<string[]> {
  return page.locator(scope).first().evaluate((root, edge) => [root, ...root.querySelectorAll("*")]
    .filter(element => element.getClientRects().length > 0)
    .map(element => ({ element, box: element.getBoundingClientRect() }))
    .filter(({ box }) => box.width > 0 && (box.left < -0.5 || box.right > edge + 0.5))
    .map(({ element, box }) => `${element.tagName.toLowerCase()}.${String(element.className).trim().split(/\s+/).join(".")} "${(element.textContent ?? "").trim().slice(0, 30)}" [${Math.round(box.left)}..${Math.round(box.right)}]`), width);
}

/**
 * The header's parts a person reads (as `header-layout.spec.ts` lists them) that overlap one
 * another or reach outside the header's box. Before lab-97v the readout and the meters, given
 * no room to shrink, were drawn under the theme switch: inside the window, but unreadable.
 */
async function headerClashes(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const header = document.querySelector(".shell__header")!;
    const frame = header.getBoundingClientRect();
    const selectors = [".brand", ".shell__status-toggle", ".shell__machine .header-item", ".active-run", ".meter__gauge",
      ".live-notice__text", ".theme-switch", ".theme-control .control-help button"];
    const parts = selectors.flatMap(selector => [...header.querySelectorAll(selector)]
      .filter(element => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden")
      .map((element, index) => ({ name: `${selector} ${index}`, box: element.getBoundingClientRect() })));
    const found: string[] = [];
    const span = (box: DOMRect) => `[${Math.round(box.left)}..${Math.round(box.right)} × ${Math.round(box.top)}..${Math.round(box.bottom)}]`;
    for (const [index, { name, box }] of parts.entries()) {
      if (box.left < frame.left - 0.5 || box.right > frame.right + 0.5 || box.top < frame.top - 0.5 || box.bottom > frame.bottom + 0.5) {
        found.push(`${name} outside the header ${span(box)}`);
      }
      for (const other of parts.slice(index + 1)) {
        const b = other.box;
        if (box.left < b.right - 0.5 && b.left < box.right - 0.5 && box.top < b.bottom - 0.5 && b.top < box.bottom - 0.5) {
          found.push(`${name} ${span(box)} over ${other.name} ${span(b)}`);
        }
      }
    }
    return found;
  });
}

// A list read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("the run page's step count keeps within 390 px at twice the text size, queued, running and stopped", async ({ page }) => {
  test.setTimeout(120_000);
  const runId = await finishedRun(page);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto("/");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    for (const status of ["queued", "running", "stopped"]) {
      await showAs(page, runId, status);
      for (const [size, css] of Object.entries(sizes)) {
        await page.goto(`/runs/${runId}`);
        await page.addStyleTag({ content: css });
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        const label = `${status}, ${theme}, ${size}`;
        const progress = page.locator(".run-header__status .progress__text");
        // The whole count is in the page, read as one piece.
        await expect(progress).toHaveText("step 98,765 of 100,000");
        await expect.poll(() => pastTheEdge(page, ".run-header__status", 390), { message: `${label}: the status row past the window` })
          .toEqual([]);
        await noPageOverflow(page, 390, label);
      }
    }
  }
});

test("the header's run readout and meters keep within 1440 px at twice the text size", async ({ page }) => {
  test.setTimeout(120_000);
  const runId = await finishedRun(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto("/");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    for (const status of ["queued", "running", "paused"]) {
      await showAs(page, runId, status);
      for (const [size, css] of Object.entries(sizes)) {
        await page.goto("/guides");
        await expect(page.getByRole("main")).toBeVisible();
        await page.addStyleTag({ content: css });
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        const label = `${status}, ${theme}, ${size}`;
        const header = page.getByRole("banner");
        const readout = header.locator(".active-run");
        await expect(readout).toBeVisible();
        // Every figure stays in the page, for a screen reader as for the eye.
        await expect(readout.locator(".active-run__step")).toHaveText("step 98,765 / 100,000");
        await expect(readout).toContainText(`Run ${runId.slice(0, 6)}`);
        await expect.poll(() => pastTheEdge(page, ".shell__header", 1440), { message: `${label}: the header past the window` })
          .toEqual([]);
        await expect.poll(() => headerClashes(page), { message: `${label}: the header's parts overlapping` }).toEqual([]);
        await noPageOverflow(page, 1440, label);
        // The readout is still reached by keyboard.
        await readout.focus();
        await expect(readout).toBeFocused();
        // The phone's layout at this size: the menu folds behind its button too.
        await expect(page.getByRole("navigation", { name: "Main" }).getByRole("button", { name: /^Menu/ })).toBeVisible();
        // The computer, the device and the meter are one key away behind the Device button,
        // opened within the header, inside the window, nothing overlapping; Escape shuts it.
        const toggle = header.getByRole("button", { name: "Computer and device" });
        await expect(toggle).toBeVisible();
        await toggle.focus();
        await page.keyboard.press("Enter");
        await expect(toggle).toHaveAttribute("aria-expanded", "true");
        await expect(header.getByText("Computer", { exact: true })).toBeVisible();
        await expect(header.getByRole("link", { name: /^Fastest device/ })).toBeVisible();
        if (status !== "queued") {
          const meter = header.getByRole("group", { name: "Hardware now" });
          await expect(meter).toContainText("CPU100%");
          await expect(meter).toContainText("RAM12.3 GB");
        }
        await expect.poll(() => pastTheEdge(page, ".shell__header", 1440), { message: `${label}: the open fold past the window` })
          .toEqual([]);
        await expect.poll(() => headerClashes(page), { message: `${label}: the open fold's parts overlapping` }).toEqual([]);
        await noPageOverflow(page, 1440, `${label}, the fold open`);
        // Tab goes into the fold, to the device's link; Escape from there shuts it.
        await page.keyboard.press("Tab");
        await expect(header.locator(".shell__fold a").first()).toBeFocused();
        await page.keyboard.press("Escape");
        await expect(toggle).toHaveAttribute("aria-expanded", "false");
        await expect(toggle).toBeFocused();
      }
    }
  }
});
