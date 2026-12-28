import { readFileSync } from "node:fs";
import { type BrowserContext, expect, type Page, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

/*
 * Use a model from the Hub (`/hub-model`), the whole lesson in a real browser, on the
 * suite's own lab as it is: no CLIPSeg files, and the lesson's environment named at a path
 * that does not exist (playwright.config.ts), so the run step reads the same on the owner's
 * Mac as on Linux, apart from the notice its platform should give, which the test names.
 *
 * Every step, at 390 and 1440 px in both themes: it opens with only `GET /api/hub-lesson`
 * from the lesson's routes, nothing leaves the computer, the page does not scroll sideways
 * and nothing is logged as an error. Steps 3 and 4 (the run and the commands) are covered
 * with a run in `hub-lesson-run.spec.ts`, and step 2's keyboard reading in
 * `hub-lesson-code.spec.ts`.
 */

const STEPS = [
  { path: "/hub-model", heading: "Use a model from the Hub", level: 1 },
  { path: "/hub-model/card", heading: "Read the card", level: 2 },
  { path: "/hub-model/code", heading: "Read the code", level: 2 },
  { path: "/hub-model/run", heading: "Run it here", level: 2 },
  { path: "/hub-model/yourself", heading: "Run it yourself", level: 2 },
  { path: "/hub-model/kinds", heading: "Other kinds of model", level: 2 },
] as const;

/** Refuse and record anything that would leave this computer; record the lesson's own reads. */
async function guard(context: BrowserContext, page: Page, baseURL: string | undefined, errors: string[], reads: string[]) {
  const origin = new URL(baseURL!).origin;
  await context.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin === origin) {
      if (url.pathname.startsWith("/api/hub-lesson")) reads.push(`${route.request().method()} ${url.pathname}`);
      return route.fallback();
    }
    errors.push(`Request outside the lab: ${url.href}`);
    return route.abort("blockedbyclient");
  });
  await context.routeWebSocket((url) => url.origin !== origin, (socket) => {
    errors.push(`Socket outside the lab: ${socket.url()}`);
    return socket.close();
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => { if (message.type() === "error") errors.push(message.text()); });
}

const noPageScroll = (page: Page, width: number) => noPageOverflow(page, width);

for (const theme of ["light", "dark"] as const) {
  test(`opens every step of the Hub lesson with nothing leaving the lab, at 390 and 1440 px, ${theme} theme`, async ({ context, page, baseURL }) => {
    test.setTimeout(120_000);
    const errors: string[] = [];
    const reads: string[] = [];
    await guard(context, page, baseURL, errors, reads);
    await page.addInitScript((choice) => localStorage.setItem("modellab.theme", choice), theme);
    const status = await (await page.request.get("/api/hub-lesson")).json();
    expect(status.model_files).toBe("absent");
    expect(status.environment).toEqual({ present: false, absolute: true, python: "/nonexistent/modellab-e2e/hub-models/python" });

    for (const width of [390, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      for (const step of STEPS) {
        reads.length = 0;
        await page.goto(step.path);
        const main = page.getByRole("main");
        await expect(main.getByRole("heading", { name: step.heading, level: step.level })).toBeVisible();
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        await expect(main.getByText(/not built/i)).toHaveCount(0);
        await noPageScroll(page, width);
        await expect.poll(() => reads, { message: `${step.path} at ${width} px` }).toEqual(["GET /api/hub-lesson"]);
      }
    }
    expect(errors).toEqual([]);
  });
}

test("each step shows what this lab has, by keyboard", async ({ context, page, baseURL }) => {
  const errors: string[] = [];
  const reads: string[] = [];
  await guard(context, page, baseURL, errors, reads);
  await context.grantPermissions(["clipboard-read", "clipboard-write"], { origin: new URL(baseURL!).origin });
  await page.setViewportSize({ width: 390, height: 844 });
  const status = await (await page.request.get("/api/hub-lesson")).json();
  const system = await (await page.request.get("/api/system")).json();

  // Step 1: the files are not downloaded; the button names the size.
  await page.goto("/hub-model/card");
  const main = page.getByRole("main");
  await expect(main.getByText("Not downloaded").first()).toBeVisible();
  await expect(main.getByRole("button", { name: "Download CLIPSeg (604.6 MB)", exact: true })).toBeVisible();

  // The step list moves by keyboard and names the open step.
  const steps = page.getByRole("navigation", { name: "Steps of this lesson" });
  await steps.getByRole("button", { name: "Step 1 of 5: Read the card" }).click();
  await steps.getByRole("link", { name: "Read the card" }).focus();
  await page.keyboard.press("ArrowDown");
  await expect(page).toHaveURL(/\/hub-model\/code$/);
  await expect(steps.getByRole("link", { name: "Read the code" })).toBeFocused();
  await expect(steps.getByRole("link", { name: "Read the code" })).toHaveAttribute("aria-current", "page");

  // Step 2: the card map, and the code as a listbox the arrow keys move through.
  await expect(main.getByRole("region", { name: "SAM 3’s card: which block to read" })).toBeVisible();
  const code = main.getByRole("listbox", { name: /CLIPSeg’s example/ });
  await code.focus();
  await page.keyboard.press("ArrowDown");
  await expect(code.getByRole("option", { name: /^Line 1252/ })).toHaveAttribute("aria-selected", "true");

  // Step 3: the notice this platform should give, and no Run.
  await page.goto("/hub-model/run");
  const first = !status.sandbox ? "Not available on this computer" : "The lesson’s environment is not installed";
  test.info().annotations.push({ type: "platform", description: `${system.operating_system}: step 3's first notice is “${first}”` });
  const readiness = main.getByRole("region", { name: "Before this step can run" });
  await expect(readiness.getByRole("heading", { name: first })).toBeVisible();
  await expect(main.getByRole("button", { name: "Run", exact: true })).toHaveCount(0);

  // Step 4: the commands with this lab's folders, copied by keyboard.
  await page.goto("/hub-model/yourself");
  const run = main.getByRole("region", { name: /^Command 4/ });
  await expect(run.locator("pre")).toContainText(`--model "${status.paths.model_folder}"`);
  await expect(main.getByRole("region", { name: "What the commands need" })).toContainText("CLIPSeg is not downloaded yet");
  const copy = run.getByRole("button", { name: /^Copy/ });
  await copy.focus();
  await page.keyboard.press("Enter");
  await expect(run.getByRole("status")).toHaveText("Copied");
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(await run.locator("pre").textContent());
  await expect(main.getByRole("region", { name: "What it prints" })).toContainText("a cat | 0.9595 | (96, 228)");

  // Step 5: each kind says whether the lab has it.
  await page.goto("/hub-model/kinds");
  const table = main.getByRole("table");
  await expect(table.getByText(/^In the lab/).first()).toBeVisible();
  await expect(table.getByText(/^Not in the lab yet/).first()).toBeVisible();
  expect(errors).toEqual([]);
});

test("the Hub lesson respects reduced motion on every step", async ({ context, page, baseURL }) => {
  const errors: string[] = [];
  await guard(context, page, baseURL, errors, []);
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const step of STEPS) {
    await page.goto(step.path);
    await expect(page.getByRole("main").getByRole("heading", { name: step.heading, level: step.level })).toBeVisible();
    const moving = await page.evaluate(() => [...document.querySelectorAll("main *")].filter((node) => {
      const style = getComputedStyle(node);
      return parseFloat(style.animationDuration) > 0 || parseFloat(style.transitionDuration) > 0;
    }).length);
    expect(moving, step.path).toBe(0);
  }
  expect(errors).toEqual([]);
});

test("Check the Hub's answer fits a phone: its tables scroll inside their frames, not the page", async ({ context, page, baseURL }) => {
  // The recorded answer of `POST /api/hub-lesson/check`, answered here, so nothing leaves the computer.
  const answer = JSON.parse(readFileSync(new URL("../web/src/features/hubLesson/fixtures/check.json", import.meta.url), "utf8"));
  const errors: string[] = [];
  await guard(context, page, baseURL, errors, []);
  await page.route("**/api/hub-lesson/check", (route) => route.fulfill({ json: answer }));
  await page.setViewportSize({ width: 390, height: 844 });
  for (const size of ["100%", "200%"]) {
    await page.goto("/hub-model/card");
    await page.addStyleTag({ content: `html { font-size: ${size} !important; }` });
    const main = page.getByRole("main");
    await main.getByRole("button", { name: "Check the Hub now", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect(main.getByText(/^Asked the Hub at/)).toBeVisible();
    // Wider than the phone, the table scrolls in its frame, which then takes the keyboard.
    const frame = main.getByRole("region", { name: "SAM 3: recorded and now" });
    await expect(frame).toHaveAttribute("tabindex", "0");
    await noPageScroll(page, 390);
  }
  expect(errors).toEqual([]);
});
