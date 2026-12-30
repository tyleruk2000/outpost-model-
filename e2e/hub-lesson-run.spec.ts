import { readFileSync } from "node:fs";
import { expect, type Page, type Route, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

/*
 * Use a model from the Hub, step 3 (`/hub-model/run`), in a real browser.
 *
 * The first test reads the suite's own lab as it is: no model files and no lesson
 * environment, so the step says what keeps it from running, the same on any computer
 * (which notice comes first depends on the platform, and the test names it).
 *
 * The others answer the run's routes here, as other specs answer theirs (own-qwen-fixture.ts),
 * because the suite's lab cannot run CLIPSeg: the status is the lab's real reply with the
 * files marked ready, and a run's reply is the server's real reply after a run of its
 * stand-in child (`web/src/features/hubLesson/fixtures/standInRun.json`, kept equal to the
 * route by `server/tests/test_hub_lesson_run_reply.py`), with scores made here. The picture
 * is a JPEG made in the browser with an EXIF orientation of 6, so it is stored 64 × 32 and
 * shown 32 × 64. Nothing here is a measurement of CLIPSeg.
 */

const standIn = JSON.parse(readFileSync(new URL("../web/src/features/hubLesson/fixtures/standInRun.json", import.meta.url), "utf8"));
const GRID = 352;

/** "a cat" scores 0.9 in the top-left eighth of the grid, "a remote" 0.6 in a band, "a blanket" 0.1 everywhere. */
function scores(): string {
  const values = new Float32Array(3 * GRID * GRID);
  for (let row = 0; row < GRID; row++) {
    for (let col = 0; col < GRID; col++) {
      const at = row * GRID + col;
      values[at] = row < 44 && col < 44 ? 0.9 : 0.2;
      values[GRID * GRID + at] = row >= 200 && row < 230 ? 0.6 : 0.3;
      values[2 * GRID * GRID + at] = 0.1;
    }
  }
  return Buffer.from(values.buffer).toString("base64");
}

type Phase = "none" | "running" | "stopped" | "finished";

const summary = (run: Record<string, unknown>) => ({ id: run.id, state: run.state, stage: run.stage, stages: run.stages, error: run.error });

function runIn(phase: Exclude<Phase, "none">) {
  const finished = { ...standIn, maps: scores(), reply: { ...standIn.reply, image_width: 32, image_height: 64 }, picture_width: 64, picture_height: 32, picture_type: "jpeg" };
  if (phase === "finished") return finished;
  return { ...finished, state: phase, stage: phase === "running" ? "running_model" : null, reply: null, maps: null, finished_at: phase === "running" ? null : finished.finished_at,
    stages: phase === "running" ? standIn.stages.slice(0, 2) : standIn.stages.slice(0, 2) };
}

/** A 64 × 32 JPEG, left half red and right half blue, with an EXIF orientation of 6 (turn 90° clockwise to show). */
async function rotatedJpeg(page: Page): Promise<Buffer> {
  const bytes: number[] = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 32;
    const context = canvas.getContext("2d")!;
    context.fillStyle = "rgb(220, 0, 0)";
    context.fillRect(0, 0, 32, 32);
    context.fillStyle = "rgb(0, 0, 220)";
    context.fillRect(32, 0, 32, 32);
    const blob = await new Promise<Blob>((resolve) => canvas.toBlob((made) => resolve(made!), "image/jpeg", 0.95));
    const jpeg = new Uint8Array(await blob.arrayBuffer());
    // APP1 "Exif": a big-endian TIFF header and one IFD entry, Orientation (0x0112) = 6.
    const tiff = [0x4d, 0x4d, 0x00, 0x2a, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0];
    const body = [0x45, 0x78, 0x69, 0x66, 0, 0, ...tiff];
    const app1 = [0xff, 0xe1, ((body.length + 2) >> 8) & 0xff, (body.length + 2) & 0xff, ...body];
    return [jpeg[0]!, jpeg[1]!, ...app1, ...jpeg.slice(2)];
  });
  return Buffer.from(bytes);
}

interface Lab {
  phase: Phase;
  posts: { headers: Record<string, string>; body: Buffer | null; url: string }[];
  stops: number;
  refuse: boolean;
  accepted: number;
}

async function answerRuns(page: Page, lab: Lab, picture: () => Buffer) {
  await page.route("**/api/hub-lesson", async (route: Route) => {
    const real = await (await route.fetch()).json();
    const latest = lab.phase === "none" ? null : summary(runIn(lab.phase));
    await route.fulfill({ json: { ...real, model_files: "ready", picture: "ready", sandbox: true,
      environment: { present: true, absolute: true, python: "/stand-in/python" }, latest_run: latest } });
  });
  await page.route("**/api/hub-lesson/runs", async (route: Route) => {
    const request = route.request();
    lab.posts.push({ headers: request.headers(), body: request.postDataBuffer(), url: request.url() });
    if (lab.refuse) {
      return route.fulfill({ status: 409, json: { error: { code: "training_busy", message: "A training run is using the model slot.",
        hint: "Wait for that work to finish, then run again. A run here does not wait in a queue." } } });
    }
    lab.accepted++;
    lab.phase = lab.accepted === 1 ? "running" : "finished";
    return route.fulfill({ json: summary(runIn(lab.phase)) });
  });
  await page.route("**/api/hub-lesson/runs/latest", (route: Route) =>
    lab.phase === "none"
      ? route.fulfill({ status: 404, json: { error: { code: "hub_run_absent", message: "There is no run yet.", hint: "Run the model from step 3." } } })
      : route.fulfill({ json: runIn(lab.phase) }));
  await page.route("**/api/hub-lesson/runs/latest/picture", (route: Route) =>
    route.fulfill({ body: picture(), headers: { "Content-Type": "image/jpeg", "Cache-Control": "no-store" } }));
  await page.route(`**/api/hub-lesson/runs/${standIn.id}/stop`, (route: Route) => {
    lab.stops++;
    lab.phase = "stopped";
    return route.fulfill({ json: summary(runIn("stopped")) });
  });
}

async function guard(page: Page, baseURL: string | undefined, errors: string[]) {
  const origin = new URL(baseURL!).origin;
  await page.context().route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${url.href}`);
    return route.abort("blockedbyclient");
  });
  await page.context().routeWebSocket((url) => url.origin !== origin, (socket) => {
    errors.push(`Socket outside the lab: ${socket.url()}`);
    return socket.close();
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => { if (message.type() === "error" && !message.text().includes("409")) errors.push(message.text()); });
}

const noPageScroll = (page: Page, width: number) => noPageOverflow(page, width);

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("says what keeps step 3 from running in this lab, and reads only the status", async ({ page, baseURL }) => {
  const errors: string[] = [];
  await guard(page, baseURL, errors);
  const reads: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.pathname.startsWith("/api/hub-lesson")) reads.push(`${request.method()} ${url.pathname}`);
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/hub-model/run");
  const main = page.getByRole("main");
  await expect(main.getByRole("heading", { name: "Run it here", level: 2 })).toBeVisible();
  const system = await (await page.request.get("/api/system")).json();
  const status = await (await page.request.get("/api/hub-lesson")).json();
  const first = !status.sandbox ? "Not available on this computer"
    : !status.environment.present ? "The lesson’s environment is not installed" : "CLIPSeg is not downloaded yet";
  test.info().annotations.push({ type: "platform", description: `${system.operating_system}: the first notice is “${first}”` });
  const readiness = main.getByRole("region", { name: "Before this step can run" });
  await expect(readiness.getByRole("heading", { name: first })).toBeVisible();
  if (status.sandbox && !status.environment.present) await expect(readiness).toContainText("uv sync --locked --python 3.13");
  // Without sandbox-exec nothing downloaded would let the step run, so only the platform is said.
  if (status.sandbox) await expect(readiness.getByRole("heading", { name: "CLIPSeg is not downloaded yet" })).toBeVisible();
  else await expect(readiness.getByRole("heading", { name: "CLIPSeg is not downloaded yet" })).toHaveCount(0);
  await expect(main.getByRole("button", { name: "Run", exact: true })).toHaveCount(0);
  await expect(main.getByText("No run yet")).toBeVisible();
  await noPageScroll(page, 390);
  expect(reads).toEqual(["GET /api/hub-lesson"]);
  expect(errors).toEqual([]);
});

for (const theme of ["light", "dark"] as const) {
  test(`runs and stops by keyboard, draws the result over a turned JPEG, and redraws it after a reload, ${theme} theme`, async ({ page, baseURL }, info) => {
    const errors: string[] = [];
    await guard(page, baseURL, errors);
    await page.addInitScript((choice) => localStorage.setItem("modellab.theme", choice), theme);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/hub-model/run");
    const jpeg = await rotatedJpeg(page);
    const lab: Lab = { phase: "none", posts: [], stops: 0, refuse: false, accepted: 0 };
    await answerRuns(page, lab, () => jpeg);
    await page.reload();
    const main = page.getByRole("main");

    // A refusal first: the lab is busy. The message says which work, and what to do.
    lab.refuse = true;
    const run = main.getByRole("button", { name: "Run", exact: true });
    await run.focus();
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "The model slot is busy" })).toBeVisible();
    await expect(main.getByRole("alert")).toContainText("A training run is using the model slot.");
    await expect(run).toBeFocused();
    await noPageScroll(page, 390);
    await page.screenshot({ path: info.outputPath(`hub-run-390-${theme}-busy.png`), fullPage: true });

    // Run by keyboard: the same button becomes Stop and keeps the focus; Enter stops it.
    lab.refuse = false;
    await page.keyboard.press("Enter");
    const stop = main.getByRole("button", { name: "Stop", exact: true });
    await expect(stop).toBeFocused();
    await expect(main.getByRole("list", { name: "Stages of this run" })).toContainText("In the model process");
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "Stopped" })).toBeVisible();
    await expect(run).toBeFocused();
    expect(lab.stops).toBe(1);
    const sent = lab.posts.at(-1)!;
    expect(sent.body?.length ?? 0).toBe(0);
    expect(JSON.parse(sent.headers["x-hub-lesson-request"]!)).toMatchObject({ phrases: ["a cat", "a remote", "a blanket"], picture: "example" });
    expect(new URL(sent.url).search).toBe("");

    // Run again: the result, drawn at the model process's 32 × 64, over the picture turned the same way.
    await page.keyboard.press("Enter");
    await expect(main.getByRole("heading", { name: "Result" })).toBeVisible();
    const picture = main.locator(".hub-mask__picture");
    await expect(picture).toHaveAttribute("width", "32");
    await expect(picture).toHaveAttribute("height", "64");
    const colours = await picture.evaluate((canvas: HTMLCanvasElement) => {
      const context = canvas.getContext("2d")!;
      return [context.getImageData(16, 8, 1, 1).data, context.getImageData(16, 56, 1, 1).data].map((pixel) => [...pixel].slice(0, 3));
    });
    expect(colours[0]![0]).toBeGreaterThan(150); // top: the stored picture's left, red
    expect(colours[0]![2]).toBeLessThan(80);
    expect(colours[1]![2]).toBeGreaterThan(150); // bottom: its right, blue
    expect(colours[1]![0]).toBeLessThan(80);
    await expect(main.getByText(/may not line up/)).toHaveCount(0);
    const box = await picture.boundingBox();
    const layers = main.locator(".hub-mask__layer");
    await expect(layers).toHaveCount(3);
    for (let index = 0; index < 3; index++) expect(await layers.nth(index).boundingBox()).toEqual(box);
    expect(box!.height / box!.width).toBeCloseTo(2, 1);

    // The numbers, the legend and the keyboard read-out.
    await expect(main.getByRole("table", { name: /^Each phrase’s numbers at the threshold 0.50/ })).toBeVisible();
    await expect(main.getByRole("list", { name: "The phrases, their colours and their masks" })).toContainText("a cat, blue: 1,936 of 123,904 squares (1.56%) at or above 0.50");
    const mask = main.getByRole("group", { name: /^Your picture with each phrase’s mask/ });
    await mask.focus();
    await page.keyboard.press("Shift+ArrowDown");
    await expect(page.getByTestId("mask-readout")).toHaveText("row 16, column 0: a cat 0.9000, a remote 0.3000, a blanket 0.1000");
    await noPageScroll(page, 390);
    await page.screenshot({ path: info.outputPath(`hub-run-390-${theme}-result.png`), fullPage: true });

    // Typing and the threshold stay quick with the result on the page.
    await page.evaluate(() => {
      (window as unknown as { longTasks: number[] }).longTasks = [];
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) (window as unknown as { longTasks: number[] }).longTasks.push(entry.duration);
      }).observe({ type: "longtask" });
    });
    const typing = Date.now();
    await main.getByRole("textbox", { name: "Phrase 4" }).pressSequentially("a sofa", { delay: 20 });
    const typed = Date.now() - typing;
    const slider = main.getByRole("slider", { name: "Threshold" });
    await slider.focus();
    await page.keyboard.press("ArrowLeft");
    await expect(main.getByRole("table", { name: /^Each phrase’s numbers at the threshold 0.45/ })).toBeVisible();
    const timings = await page.evaluate(() => ({
      decode: performance.getEntriesByName("hub-lesson.decode").map((entry) => entry.duration),
      statistics: performance.getEntriesByName("hub-lesson.statistics").map((entry) => entry.duration),
      layer: performance.getEntriesByName("hub-lesson.mask-layer").map((entry) => entry.duration),
      longTasks: (window as unknown as { longTasks: number[] }).longTasks,
    }));
    info.annotations.push({ type: "timings (ms)", description: JSON.stringify({ ...timings, typedSixCharactersAt20msEach: typed }) });
    console.log(`hub run step timings, ${theme}: ${JSON.stringify({ ...timings, typedSixCharactersAt20msEach: typed })}`);
    expect(Math.max(...timings.longTasks, 0)).toBeLessThan(200);

    // A reload draws the same result again from the lab.
    await page.reload();
    await expect(main.getByRole("heading", { name: "Result" })).toBeVisible();
    await expect(main.locator(".hub-mask__picture")).toHaveAttribute("height", "64");
    await page.setViewportSize({ width: 1440, height: 1000 });
    await noPageScroll(page, 1440);
    await page.screenshot({ path: info.outputPath(`hub-run-1440-${theme}-result.png`), fullPage: true });

    expect(JSON.stringify(await page.evaluate(() => ({ ...localStorage })))).not.toMatch(/a cat|a remote|a sofa/);
    expect(errors).toEqual([]);
  });
}

test("respects reduced motion on the run step", async ({ page, baseURL }) => {
  const errors: string[] = [];
  await guard(page, baseURL, errors);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/hub-model/run");
  await expect(page.getByRole("heading", { name: "Run it here", level: 2 })).toBeVisible();
  const moving = await page.evaluate(() => [...document.querySelectorAll("main *")].filter((node) => {
    const style = getComputedStyle(node);
    return parseFloat(style.animationDuration) > 0 || parseFloat(style.transitionDuration) > 0;
  }).length);
  expect(moving).toBe(0);
  expect(errors).toEqual([]);
});
