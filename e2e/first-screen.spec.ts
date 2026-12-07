import { type APIRequestContext, type APIResponse, expect, test } from "@playwright/test";

// A page's first picture is in its first screen, before any scroll.

async function json(response: Promise<APIResponse>) {
  const answer = await response;
  expect(answer.ok(), await answer.text()).toBeTruthy();
  return answer.json();
}

/** A small finished GPT run on authored text, trained on the CPU (about 2 s). */
async function smallRun(request: APIRequestContext): Promise<{ id: string }> {
  const text = Array.from({ length: 30 }, (_, index) => `Line ${index}: the hen planted the wheat and the cat slept.`).join("\n");
  const dataset = await json(request.post("/api/datasets", { data: { name: `First screen hen story ${Date.now()}`, sources: [{ type: "text", title: "Hen", text }] } }));
  await expect.poll(async () => (await (await request.get(`/api/datasets/${dataset.id}`)).json()).status).toBe("ready");
  const tokeniser = await json(request.post("/api/tokenisers", { data: { dataset_id: dataset.id, type: "char" } }));
  await expect.poll(async () => (await (await request.get(`/api/tokenisers/${tokeniser.id}`)).json()).status).toBe("ready");
  const run = await json(request.post("/api/runs", { data: { kind: "gpt", config: {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 16, block_size: 16,
    batch_size: 2, dropout: 0, steps: 6, checkpoint_interval: 3, eval_interval: 3, eval_iters: 1, learning_rate: 0.003,
    warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, sampling: "random", sample_prompt: "The", seed: 91,
  } } }));
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  return run;
}

// The run page on a phone (390 x 844): the summary strip is compact, so the top of the
// loss chart is in the first screen without scrolling; the rest of the facts are one
// disclosure away; nothing scrolls sideways. Light and dark.
test("the run page's loss chart starts in the first screen on a phone", async ({ page, request }) => {
  const run = await smallRun(request);
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto(`/runs/${run.id}`);
    await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.reload();
    const strip = page.getByRole("region", { name: "This run at a glance", exact: true });
    await expect(strip.getByText("6 of 6 updates", { exact: true })).toBeVisible();
    const loss = page.getByRole("heading", { name: "Loss", exact: true });
    await expect(loss).toBeVisible();
    const chart = page.locator("div.run-chart").filter({ has: loss }).locator("svg.chart__svg").first();
    // At least the top 40 px of the drawing is in the first screen, before any scroll.
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    const top = (await chart.boundingBox())!.y;
    expect(top + 40).toBeLessThanOrEqual(844);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    // Every fact and its line is one action away, by keyboard.
    const more = strip.getByRole("button", { name: "All six facts and what they mean", exact: true });
    await more.focus();
    await page.keyboard.press("Enter");
    await expect(strip.getByRole("button", { name: "Show only the key facts", exact: true })).toHaveAttribute("aria-expanded", "true");
    await expect(strip.getByText("Trained", { exact: true })).toBeVisible();
    await expect(strip).toContainText("A uniform guess over");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
});

// The run page at 1440 x 900: the selected step's links, "Open model diagram" among them, are
// in the first screen, and so is the top of the loss chart. Light and dark.
test("the run page's model diagram link and loss chart are in the first screen at 1440 px", async ({ page, request }) => {
  const run = await smallRun(request);
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto(`/runs/${run.id}`);
    await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.reload();
    const diagram = page.getByRole("link", { name: /^Open model diagram at step \d+$/ });
    await expect(diagram).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    const box = (await diagram.boundingBox())!;
    expect(box.y + box.height).toBeLessThanOrEqual(900);
    const loss = page.getByRole("heading", { name: "Loss", exact: true });
    const chart = page.locator("div.run-chart").filter({ has: loss }).locator("svg.chart__svg").first();
    expect((await chart.boundingBox())!.y + 40).toBeLessThanOrEqual(900);
  }
});

// Explore at 1440 x 900: the first panel (Next-token odds) shows its bars in the first
// screen; the step's lesson follows the panels and is still on the page.
test("Explore's odds bars start in the first screen at 1440 px", async ({ page, request }) => {
  const run = await smallRun(request);
  await page.setViewportSize({ width: 1440, height: 900 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto(`/explore?run=${run.id}&step=6`);
    await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.reload();
    const bars = page.getByRole("list", { name: /^The likeliest next tokens after / });
    await expect(bars).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    // At least the first two bars are in the first screen.
    expect((await bars.boundingBox())!.y + 60).toBeLessThanOrEqual(900);
    await expect(page.getByRole("listbox", { name: "Tokens of the prompt", exact: true })).toBeVisible();
    await expect(page.getByRole("heading", { name: "5. Look inside one saved model", exact: true })).toBeAttached();
  }
});

// A lesson step on a phone (390 x 844): the app's header keeps to one row on a lesson, so
// the step's title, its text and its exercise's own button are in the first screen; the
// Menu and the skip link still work. Light and dark.
test("a lesson step and its exercise fit the first screen on a phone, with the menu and skip link kept", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const steps = [
    { path: "/courses/how-a-language-model-writes/text-to-tokens?step=2", title: "Bigger pieces for common text", control: { role: "button" as const, name: "Check" } },
    { path: "/courses/how-a-model-learns/loss-and-ln-v?step=1", title: "A penalty for each prediction", control: { role: "button" as const, name: "Check" } },
    { path: "/courses/how-a-language-model-writes/text-to-tokens?step=1", title: "A model reads pieces, not words", control: { role: "textbox" as const, name: "Your answer" } },
  ];
  for (const theme of ["light", "dark"] as const) for (const step of steps) {
    await page.goto(step.path);
    await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
    await page.reload();
    const main = page.getByRole("main");
    await expect(main.getByRole("heading", { name: step.title, level: 2 })).toBeInViewport();
    const control = main.getByRole(step.control.role, { name: step.control.name, exact: true });
    await expect(control).toBeVisible();
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    const box = (await control.boundingBox())!;
    expect(box.y + box.height, `${step.path} ${theme}`).toBeLessThanOrEqual(844);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  }
  // The menu still opens, and the skip link still reaches the screen.
  const menu = page.getByRole("button", { name: /^Menu/ });
  await expect(menu).toBeInViewport();
  await menu.press("Enter");
  await expect(menu).toHaveAttribute("aria-expanded", "true");
  await expect(page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Courses", exact: true })).toBeVisible();
  await page.reload();
  // The step's title takes focus when it opens, so the keyboard reaches the skip link
  // from the start of the page: it shows at the top and moves focus to the screen.
  await expect(page.getByRole("main").getByRole("heading", { level: 2 })).toBeFocused();
  await page.keyboard.press("Tab");
  const skip = page.getByRole("link", { name: "Skip to the screen", exact: true });
  await skip.focus();
  await expect(skip).toBeInViewport();
  await skip.press("Enter");
  await expect(page.locator("#main")).toBeFocused();
});
