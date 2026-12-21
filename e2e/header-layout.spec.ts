import { type APIRequestContext, type APIResponse, expect, type Page, test } from "@playwright/test";

// The header while a run trains: at 1024, 1280 and 1440 px its parts stay inside its one row
// and none overlaps another (the run's readout once wrapped to four lines and ran under the
// CPU and RAM readings, the theme switch and the device); at 390 px nothing is wider than the
// window. Light and dark; what the header folds is reached by keyboard.

async function json(response: Promise<APIResponse>) {
  const answer = await response;
  expect(answer.ok(), await answer.text()).toBeTruthy();
  return answer.json();
}

/** A GPT run long enough to be training for the whole test (it is stopped at the end). */
async function longRun(request: APIRequestContext): Promise<string> {
  const text = Array.from({ length: 30 }, (_, index) => `Line ${index}: the hen planted the wheat and the cat slept.`).join("\n");
  const dataset = await json(request.post("/api/datasets", { data: { name: `Header hen ${Date.now()}`, sources: [{ type: "text", title: "Hen", text }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokeniser = await json(request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } }));
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const run = await json(request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 2, n_head: 2, n_embd: 32, block_size: 32,
    batch_size: 4, dropout: 0, steps: 100000, checkpoint_interval: 100000, eval_interval: 100000, eval_iters: 1, learning_rate: 0.003,
    warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "The", seed: 7,
  } } }));
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("running");
  return run.id;
}

type Box = { name: string; left: number; right: number; top: number; bottom: number };

/** The header's box and the boxes of the parts a person reads, as drawn (hidden parts left out). */
async function headerParts(page: Page): Promise<{ header: Box; parts: Box[]; pageWidth: number }> {
  return page.evaluate(() => {
    const box = (element: Element, name: string) => {
      const rect = element.getBoundingClientRect();
      return { name, left: rect.left, right: rect.right, top: rect.top, bottom: rect.bottom };
    };
    const header = document.querySelector(".shell__header")!;
    const selectors = [".brand", ".shell__status-toggle", ".shell__machine .header-item", ".active-run", ".meter__gauge",
      ".live-notice__text", ".theme-switch", ".theme-control .control-help button"];
    const parts = selectors.flatMap(selector => [...header.querySelectorAll(selector)]
      .filter(element => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden")
      .map((element, index) => box(element, `${selector} ${index}`)));
    return { header: box(header, "header"), parts, pageWidth: document.documentElement.scrollWidth };
  });
}

function overlaps(a: Box, b: Box): boolean {
  return a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
}

test("the header keeps every part in its row, none overlapping, while a run trains", async ({ page, request }) => {
  const runId = await longRun(request);
  try {
    for (const theme of ["light", "dark"] as const) {
      await page.setViewportSize({ width: 1440, height: 900 });
      await page.goto("/runs");
      await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
      for (const width of [1024, 1280, 1440]) {
        await page.setViewportSize({ width, height: 900 });
        await page.goto("/runs");
        const header = page.getByRole("banner");
        await expect(header.getByRole("link", { name: new RegExp(`Run ${runId.slice(0, 6)}`) })).toContainText("Running");
        await expect(header.getByRole("group", { name: "Hardware now" })).toContainText("CPU");
        await expect(header.getByRole("group", { name: "Hardware now" })).toContainText("RAM");
        const { header: frame, parts, pageWidth } = await headerParts(page);
        expect(pageWidth, `${width} px ${theme}`).toBe(width);
        for (const part of parts) {
          expect(part.left, `${part.name} at ${width} px`).toBeGreaterThanOrEqual(frame.left);
          expect(part.right, `${part.name} at ${width} px`).toBeLessThanOrEqual(frame.right);
          expect(part.top, `${part.name} at ${width} px`).toBeGreaterThanOrEqual(frame.top);
          expect(part.bottom, `${part.name} at ${width} px`).toBeLessThanOrEqual(frame.bottom);
        }
        for (const [index, part] of parts.entries()) {
          for (const other of parts.slice(index + 1)) {
            expect(overlaps(part, other), `${part.name} and ${other.name} at ${width} px ${theme}`).toBe(false);
          }
        }
        // The readout keeps every figure: the step and the total, written in full.
        await expect(header.locator(".active-run__step")).toHaveText(/^step [\d,]+ \/ 100,000$/);
        // The computer and device are on show, or one key away behind the Device button.
        const toggle = header.getByRole("button", { name: "Computer and device" });
        if (await toggle.isVisible()) {
          await toggle.focus();
          await page.keyboard.press("Enter");
          await expect(toggle).toHaveAttribute("aria-expanded", "true");
          await expect(header.getByText("Computer", { exact: true })).toBeVisible();
          const device = header.getByRole("link", { name: /^Fastest device/ });
          await expect(device).toBeVisible();
          await page.keyboard.press("Tab");
          await expect(device.or(header.locator(".shell__machine a")).first()).toBeVisible();
          // The open panel floats over the page, below the header, and Escape closes it.
          const panel = (await header.locator(".shell__machine").boundingBox())!;
          expect(panel.y).toBeGreaterThanOrEqual(frame.bottom - 1);
          expect(panel.x + panel.width).toBeLessThanOrEqual(width);
          await page.keyboard.press("Escape");
          await expect(toggle).toHaveAttribute("aria-expanded", "false");
          await expect(toggle).toBeFocused();
        } else {
          await expect(header.getByText("Computer", { exact: true })).toBeVisible();
          await expect(header.getByRole("link", { name: /^Fastest device/ })).toBeVisible();
        }
        // The theme's line is one "?" away; the help opens by keyboard.
        const help = header.locator(".theme-control .control-help button").first();
        await help.focus();
        await page.keyboard.press("Enter");
        await expect(header.getByText("Chooses the colour set", { exact: false }).last()).toBeVisible();
        await page.keyboard.press("Enter");
      }
      // A phone: the header may take more than one row, but nothing is wider than the window
      // and its parts do not overlap.
      await page.setViewportSize({ width: 390, height: 844 });
      await page.goto("/runs");
      await expect(page.getByRole("banner").getByRole("link", { name: new RegExp(`Run ${runId.slice(0, 6)}`) })).toBeVisible();
      const phone = await headerParts(page);
      expect(phone.pageWidth).toBeLessThanOrEqual(390);
      for (const [index, part] of phone.parts.entries()) {
        expect(part.right, part.name).toBeLessThanOrEqual(390);
        for (const other of phone.parts.slice(index + 1)) expect(overlaps(part, other), `${part.name} and ${other.name} at 390 px`).toBe(false);
      }
    }
  } finally {
    await request.post(`/api/runs/${runId}/stop`);
    await expect.poll(async () => (await (await request.get(`/api/runs/${runId}`)).json()).status, { timeout: 30_000 }).toBe("stopped");
  }
});
