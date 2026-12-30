import { expect, type Page, test } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";
import { assertDisposableDataDir } from "./disposable-data.mjs";
import { createDataset, fitTokeniser, startRun, waitForRun } from "./helpers/records";
import { WIDER } from "./widen-text";

// The shell's header across the whole range a reader can set (lab-tmd): windows 320 to
// 1920 px wide, the text at 100 to 200% of its size, in the system's typeface and in the
// suite's wider text (e2e/widen-text.ts), in both themes, in its fullest state: a run
// training with its readout and the hardware meter, a long computer name and the networked
// lab's "Network mode". At each, none of the header's parts overlaps another or reaches
// outside the header, nothing in it reaches past the window, the page does not scroll
// sideways, and what a part shows is not cut short. Before lab-tmd the header kept its
// one-row layout by the window's width alone, so with larger text its parts were drawn over
// one another: at 1024 px from 125% (the meter under the theme switch) and at 175 and 200%
// (the readout under it), at 790 px at every size (at 100% the meter under the switch), at
// 1440 px from 125%, and at 320 px with wider text at twice the size the theme switch reached
// 342 px. Its layouts now follow the frame's width in the page's own text (Layout.css): the
// phone's to 48rem, the computer and the meter folded to 59rem, the computer folded to 75rem (and
// wider whenever its name is longer than its 16rem: a cut name's tooltip is out of the keyboard's
// and a finger's reach).

const widths = [320, 360, 390, 480, 600, 700, 768, 769, 790, 850, 960, 1024, 1180, 1280, 1440, 1600, 1920];
/** The first whole pixel past each of the shell's widths (Layout.css) at `scale`: the tightest fit of each layout. */
const justPast = (scale: number) => [48, 59, 75].map(rem => Math.floor(rem * 16 * scale / 100) + 1).filter(width => width <= 1920);
const scales = [100, 125, 150, 175, 200];
const fonts = { "the system's typeface": "", "the wider text": WIDER };
const STEP = 98_765;
const TOTAL = 100_000;
const MACHINE = "The long computer in the back room by the window";
/** A name that fills most of its 16rem in the wider text (22 characters of 0.7 em) and so stays in the row. */
const FILLS = "The back room computer";

async function finishedRun(page: Page): Promise<string> {
  const request = page.request;
  assertDisposableDataDir((await (await request.get("/api/system")).json()).data_dir);
  const text = Array.from({ length: 20 }, (_, index) => `Harbour log ${index}. The tide came in at dawn.`).join("\n");
  const dataset = await createDataset(request, {
    name: "Harbour log for the header across text sizes", private: true,
    sources: [{ type: "text", title: "Harbour log", text }],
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

/** The header at its fullest: `runId` training at step 98,765 of 100,000, the widest meter figures, a long name, network mode. */
async function fullest(page: Page, runId: string, machine = MACHINE) {
  const mark = (item: RunInfo) => item.id === runId ? { ...item, status: "running", step: STEP, total_steps: TOTAL } : item;
  await page.route(/\/api\/runs(\?.*)?$/, async route => {
    if (route.request().method() !== "GET") return route.fallback();
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: (await answer.json() as RunInfo[]).map(mark) });
  });
  await page.route(/\/api\/hardware$/, async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: {
      ...await answer.json(), run_id: runId, step: STEP, cpu_percent: 100, rss_bytes: 12_345_678_901, system_total_bytes: 68_719_476_736,
    } });
  });
  await page.route(/\/api\/system$/, async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: { ...await answer.json(), machine, network: true } });
  });
}

/** Sets the reader's text size and typeface, replacing what was set before. */
async function textAt(page: Page, scale: number, font: string) {
  await page.evaluate(css => {
    let style = document.getElementById("e2e-text-range");
    if (!style) {
      style = document.createElement("style");
      style.id = "e2e-text-range";
      document.head.append(style);
    }
    style.textContent = css;
  }, `${font}\nhtml { font-size: ${scale}% !important; }`);
}

/**
 * What is wrong with the header as drawn: parts a person reads that overlap one another or
 * reach outside the header's box (as `header-layout.spec.ts` lists them), anything in the
 * header past the window's edges, a part whose text is cut short, and page scroll.
 */
async function faults(page: Page, width: number): Promise<string[]> {
  return page.evaluate(edge => {
    const header = document.querySelector(".shell__header")!;
    const frame = header.getBoundingClientRect();
    const shown = (element: Element) => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden";
    const span = (box: DOMRect) => `[${Math.round(box.left)}..${Math.round(box.right)} × ${Math.round(box.top)}..${Math.round(box.bottom)}]`;
    const found: string[] = [];
    const selectors = [".brand", ".shell__status-toggle", ".shell__machine .header-item", ".active-run", ".meter__gauge",
      ".live-notice__text", ".shell__status > .shell__warning", ".theme-switch", ".theme-control .control-help button"];
    const parts = selectors.flatMap(selector => [...header.querySelectorAll(selector)].filter(shown)
      .map((element, index) => ({ name: `${selector} ${index}`, box: element.getBoundingClientRect() })));
    // An open fold floats over the page by design; its parts are measured against one another only.
    const fold = header.querySelector(".shell__status[data-open='true']");
    for (const [index, { name, box }] of parts.entries()) {
      if (!fold && (box.left < frame.left - 0.5 || box.right > frame.right + 0.5 || box.top < frame.top - 0.5 || box.bottom > frame.bottom + 0.5)) {
        found.push(`${name} outside the header ${span(box)} of ${span(frame)}`);
      }
      for (const other of parts.slice(index + 1)) {
        const b = other.box;
        if (box.left < b.right - 0.5 && b.left < box.right - 0.5 && box.top < b.bottom - 0.5 && b.top < box.bottom - 0.5) {
          found.push(`${name} ${span(box)} over ${other.name} ${span(b)}`);
        }
      }
    }
    for (const element of [header, ...header.querySelectorAll("*")].filter(shown)) {
      const box = element.getBoundingClientRect();
      if (box.width > 0 && (box.left < -0.5 || box.right > edge + 0.5)) found.push(`${element.tagName.toLowerCase()}.${String(element.className).trim().split(/\s+/).join(".")} past the window ${span(box)}`);
      // Cut short: text hidden by its own box's overflow (a visually hidden line is 1 px wide on
      // purpose). The one exception is a computer's name too long for its 16rem in the row, which
      // is cut with an ellipsis by design (the owner's decision of 29 December 2026), reachable by
      // Tab and drawn whole on focus or hover.
      const cutName = element.matches(".shell__header[data-name-cut='true'] .machine-name[tabindex='0']")
        && getComputedStyle(element).textOverflow === "ellipsis";
      if (!cutName && box.width > 1 && element.scrollWidth > element.clientWidth + 1 && getComputedStyle(element).overflowX !== "visible") {
        found.push(`${element.tagName.toLowerCase()}.${String(element.className).trim().split(/\s+/).join(".")} cut short (${element.scrollWidth} of ${element.clientWidth} px)`);
      }
    }
    const scroll = Math.max(document.body.scrollWidth, document.documentElement.scrollWidth);
    if (scroll > edge) found.push(`page scroll: ${scroll} px`);
    return found;
  }, width);
}

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("the header keeps its parts apart and within the window from 320 to 1920 px at 100 to 200% text", async ({ page }) => {
  test.setTimeout(600_000);
  const runId = await finishedRun(page);
  const failures: string[] = [];
  // Past 75rem the computer stands in the row whatever its name's length: a long one is cut short.
  for (const machine of [MACHINE, FILLS]) for (const theme of ["light", "dark"] as const) {
    await page.unrouteAll();
    await fullest(page, runId, machine);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/guides");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    await page.goto("/guides");
    const header = page.getByRole("banner");
    await expect(header.locator(".active-run__step")).toHaveText("step 98,765 / 100,000");
    await expect(header.getByRole("group", { name: "Hardware now" })).toContainText("CPU100%");
    await expect(header.getByText("Network mode")).toBeAttached();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    for (const [fontName, font] of Object.entries(fonts)) {
      for (const scale of scales) {
        await textAt(page, scale, font);
        for (const width of [...new Set([...widths, ...justPast(scale)])].sort((a, b) => a - b)) {
          await page.setViewportSize({ width, height: 900 });
          // Laid out again at once; one more frame lets the container queries settle.
          await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
          const found = await faults(page, width);
          // Which layout it took: past 75rem the computer stands in the row.
          const rowWidth = 75 * 16 * scale / 100;
          const folded = await page.locator(".shell__status-toggle").isVisible();
          if (width > rowWidth && folded) found.push("the Device button shown");
          if (found.length) failures.push(`${width} px, ${scale}%, ${fontName}, ${theme}, "${machine}": ${found.join("; ")}`);
        }
      }
    }
  }
  expect(failures, failures.join("\n")).toEqual([]);
});

test("at the usual text size a computer name that fits keeps the whole row from 1201 px, and a longer one is cut short in it", async ({ page }) => {
  const runId = await finishedRun(page);
  await fullest(page, runId);
  await page.route(/\/api\/system$/, async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: { ...await answer.json(), machine: FILLS, network: true } });
  });
  const header = page.getByRole("banner");
  const toggle = header.getByRole("button", { name: "Computer and device" });
  // 1201 px is the first width past 75rem; a 1280 px window with a 17 px scroll bar holds 1263.
  for (const width of [1201, 1263, 1280, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/guides");
    await expect(header.locator(".active-run__step")).toHaveText("step 98,765 / 100,000");
    await expect(header.locator(".machine-name"), `${width} px`).toHaveText(FILLS);
    await expect(header.locator(".machine-name"), `${width} px: the computer in the row`).toBeVisible();
    await expect(header.getByRole("link", { name: /^Fastest device/ }), `${width} px`).toBeVisible();
    await expect(toggle, `${width} px: no Device button`).toBeHidden();
    expect(await faults(page, width), `${width} px`).toEqual([]);
  }
  // A name longer than its room stays in the row at 1920 px, cut short with an ellipsis (the owner's
  // decision of 29 December 2026). Its whole text is in the page for a screen reader, it can be
  // reached by Tab, and on focus or hover the whole name is drawn below it.
  await page.unroute(/\/api\/system$/);
  await page.route(/\/api\/system$/, async route => {
    const answer = await route.fetch();
    await route.fulfill({ response: answer, json: { ...await answer.json(), machine: MACHINE, network: true } });
  });
  await page.setViewportSize({ width: 1920, height: 900 });
  await page.goto("/guides");
  const name = header.locator(".machine-name");
  await expect(name).toBeVisible();
  await expect(toggle).toBeHidden();
  await expect(name).toHaveText(MACHINE);
  await expect.poll(() => name.evaluate(element => element.scrollWidth - element.clientWidth)).toBeGreaterThan(0);
  expect(await name.evaluate(element => getComputedStyle(element).textOverflow)).toBe("ellipsis");
  expect(await faults(page, 1920)).toEqual([]);
  const tip = () => name.evaluate(element => {
    const after = getComputedStyle(element, "::after");
    return { shown: after.display !== "none", text: after.content };
  });
  expect((await tip()).shown).toBe(false);
  await header.getByRole("link", { name: "Model lab", exact: true }).focus();
  for (let n = 0; n < 6 && !(await name.evaluate(element => element === document.activeElement)); n++) await page.keyboard.press("Tab");
  await expect(name).toBeFocused();
  expect(await tip()).toEqual({ shown: true, text: JSON.stringify(MACHINE) });
  // The drawn name stays inside the window.
  expect(await name.evaluate(element => {
    const box = element.getBoundingClientRect();
    return box.right <= window.innerWidth;
  })).toBe(true);
});

test("with smaller text a 760 px window keeps the wider layout and its header row", async ({ page }) => {
  // 760 px is a phone's width to a media query, but at 87.5% it is 54rem of the page's text, so
  // the shell takes the wider layout; its header row must not take the phone's height of 0.
  await page.setViewportSize({ width: 760, height: 900 });
  await page.goto("/guides");
  await textAt(page, 87.5, "");
  await expect(page.getByRole("navigation", { name: "Main" }).getByRole("button", { name: /^Menu/ })).toBeHidden();
  // The header keeps its row (it had none: 1 px tall, its parts drawn over the menu). Controls
  // keep a phone's 2.75rem height at this width (tokens.css), which reaches 1 px past the row.
  await expect.poll(() => page.locator(".shell__header").evaluate(header => header.getBoundingClientRect().height)).toBeGreaterThan(30);
  await expect.poll(async () => (await faults(page, 760)).filter(fault => !/^\.theme-switch 0 outside the header/.test(fault))).toEqual([]);
});

/** The header's controls in the page's order, as drawn, each named by its label or its text. */
async function headerControls(page: Page): Promise<string[]> {
  return page.getByRole("banner").evaluate(header => [...header.querySelectorAll("a[href], button, [tabindex='0']")]
    .filter(element => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden")
    .map(element => element.getAttribute("aria-label") ?? element.textContent!.trim().slice(0, 24)));
}

test("the header's Device fold, its keyboard order and the phone's menu work across text sizes", async ({ page }) => {
  test.setTimeout(300_000);
  const runId = await finishedRun(page);
  await fullest(page, runId);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/guides");
  await page.evaluate(() => localStorage.setItem("modellab.theme", "dark"));
  await page.goto("/guides");
  const header = page.getByRole("banner");
  const nav = page.getByRole("navigation", { name: "Main" });
  await expect(header.locator(".active-run__step")).toHaveText("step 98,765 / 100,000");
  const failures: string[] = [];
  for (const [fontName, font] of Object.entries(fonts)) {
    for (const scale of [100, 150, 200]) {
      await textAt(page, scale, font);
      for (const width of [390, 790, 1024, 1440, 1920]) {
        const label = `${width} px, ${scale}%, ${fontName}`;
        await page.setViewportSize({ width, height: 900 });
        await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));
        // Tab goes through the header's controls in the page's order: no layout moves one.
        const order = await headerControls(page);
        await header.getByRole("link", { name: "Model lab" }).focus();
        const tabbed = [order[0]!];
        for (let step = 1; step < order.length; step++) {
          await page.keyboard.press("Tab");
          tabbed.push(await page.evaluate(() => {
            const at = document.activeElement!;
            return at.getAttribute("aria-label") ?? at.textContent!.trim().slice(0, 24);
          }));
        }
        expect(tabbed, `${label}: the keyboard's order`).toEqual(order);
        expect(order.findIndex(name => name.startsWith("Running")), `${label}: the readout before the theme switch`)
          .toBeLessThan(order.indexOf("Auto"));
        // The computer, the device and the meter are shown, or one key away with the name whole.
        const toggle = header.getByRole("button", { name: "Computer and device" });
        if (await toggle.isVisible()) {
          await toggle.focus();
          await page.keyboard.press("Enter");
          await expect(toggle, label).toHaveAttribute("aria-expanded", "true");
          const name = header.locator(".machine-name");
          await expect(name, label).toBeVisible();
          await expect(header.getByRole("link", { name: /^Fastest device/ }), label).toBeVisible();
          await expect(header.getByRole("group", { name: "Hardware now" }), label).toBeVisible();
          await expect.poll(() => name.evaluate(element => element.scrollWidth - element.clientWidth), { message: `${label}: the name cut short` })
            .toBeLessThanOrEqual(0);
          const found = await faults(page, width);
          if (found.length) failures.push(`${label}, the fold open: ${found.join("; ")}`);
          await page.keyboard.press("Escape");
          await expect(toggle, label).toHaveAttribute("aria-expanded", "false");
          await expect(toggle, label).toBeFocused();
        } else {
          await expect(header.locator(".machine-name"), label).toBeVisible();
          await expect(header.getByRole("group", { name: "Hardware now" }), label).toBeVisible();
          // In the row the long name is cut short, so it is one of the stops Tab makes, above.
          await expect(header.locator(".machine-name"), label).toHaveAttribute("tabindex", "0");
        }
        // In the phone's layout, chosen by the text's size as well as the window's, the menu
        // folds behind its button, which the keyboard reaches next after the header, and opens.
        const menu = nav.getByRole("button", { name: /^Menu/ });
        const phone = await page.locator(".shell-frame").evaluate(frame =>
          frame.getBoundingClientRect().width <= 48 * parseFloat(getComputedStyle(document.documentElement).fontSize));
        await expect(menu, `${label}: the Menu button ${phone ? "shown" : "hidden"}`).toBeVisible({ visible: phone });
        if (phone) {
          await header.locator("button, a[href]").filter({ visible: true }).last().focus();
          await page.keyboard.press("Tab");
          await expect(menu, label).toBeFocused();
          await page.keyboard.press("Enter");
          await expect(menu, label).toHaveAttribute("aria-expanded", "true");
          await expect(nav.getByRole("link").first(), label).toBeVisible();
          await page.keyboard.press("Tab");
          await expect(nav.getByRole("link").first(), label).toBeFocused();
          await page.keyboard.press("Escape");
          await expect(menu, label).toHaveAttribute("aria-expanded", "false");
          await expect(menu, label).toBeFocused();
        } else {
          await expect(nav.getByRole("link").first(), label).toBeVisible();
        }
      }
    }
  }
  expect(failures, failures.join("\n")).toEqual([]);
});
