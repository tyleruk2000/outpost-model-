/**
 * A chart that starts empty follows its container once its data comes (lab-b30).
 *
 * A run's processor chart has no point while the run holds only its first hardware
 * reading (processor use is measured since the reading before, so the first has none);
 * its chart frame is drawn when the next reading arrives on the live stream. Here the
 * lab's own readings of a finished three-step run are served that way: the first alone,
 * then the next as a `run.hardware` event once the empty chart has been seen (with a
 * stand-in processor figure if the run was too short to have one). The chart
 * must then take its frame's width, and keep following it as the window changes, with
 * no page scroll at 390 px or at desktop width.
 */
import { expect, test, type Locator, type Page } from "@playwright/test";
import type { RunHardwareRow, RunInfo } from "../web/src/api/types";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser } from "./helpers/records";

const DESKTOP = { width: 1440, height: 900 };
const PHONE = { width: 390, height: 844 };
/** Not measured: served only when the run's own later readings have no processor figure. */
const STAND_IN_CPU_PERCENT = 12.5;

/** The svg's drawn width against the width of the frame it should fill, in whole pixels. */
async function widths(chart: Locator) {
  return chart.evaluate((figure) => {
    const frame = figure.querySelector(".chart__plot") as HTMLElement;
    const svg = figure.querySelector("svg.chart__svg") as SVGSVGElement;
    return { svg: Number(svg.getAttribute("width")), frame: Math.round(frame.getBoundingClientRect().width) };
  });
}

async function followsItsFrame(chart: Locator, page: Page, viewport: { width: number }) {
  await expect.poll(async () => {
    const { svg, frame } = await widths(chart);
    return Math.abs(svg - frame);
  }, { message: `the chart fills its frame at ${viewport.width} px` }).toBeLessThanOrEqual(1);
  await noPageOverflow(page, viewport.width);
}

let run: RunInfo;
let readings: RunHardwareRow[];

test.beforeAll(async ({ request }) => {
  const text = Array.from({ length: 30 }, (_, index) => `Line ${index}. The kettle sings by the window.\n`).join("");
  const dataset = await createDataset(request, { name: "Chart width text", sources: [{ type: "text", title: "Kettle", text }] });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const config = {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1, n_head: 2, n_embd: 32,
    block_size: 16, batch_size: 2, dropout: 0, steps: 3, eval_interval: 3, checkpoint_interval: 3,
    learning_rate: 0.003, weight_decay: 0.1, grad_clip: 1, sampling: "epochs", warmup_steps: 0, seed: 5,
    sample_prompt: "Line",
  };
  const started = await request.post("/api/runs", { data: { kind: "gpt", config } });
  expect(started.ok(), await started.text()).toBeTruthy();
  run = await started.json();
  await expect.poll(async () => (await (await request.get(`/api/runs/${run.id}`)).json()).status).toBe("finished");
  readings = await (await request.get(`/api/runs/${run.id}/hardware`)).json();
  // A run shorter than the sampling interval has a reading at its start and one at its end.
  expect(readings.length).toBeGreaterThanOrEqual(2);
  // The lab gives no processor share measured over less than a tenth of a second
  // (MIN_CPU_SECONDS in server/modellab/hardware.py). This run often takes less than that
  // from its first reading to its last (0.07 s on 26 December 2026), so neither reading
  // has a processor figure. This spec tests the chart's width, not the sampler: then the
  // last reading is served with a stand-in figure, marked here, so the chart has a point.
  if (!readings.slice(1).some((row) => row.cpu_percent !== null)) {
    const last = readings.length - 1;
    readings[last] = { ...readings[last]!, cpu_percent: STAND_IN_CPU_PERCENT };
  }
});

for (const [name, start, other] of [["desktop", DESKTOP, PHONE], ["phone", PHONE, DESKTOP]] as const) {
  test(`a processor chart that starts empty follows its frame, starting at ${name} width`, async ({ page, context, baseURL }) => {
    const origin = new URL(baseURL!).origin;
    const problems: string[] = [];
    await context.route("**/*", (route) => {
      if (new URL(route.request().url()).origin === origin) return route.fallback();
      problems.push(`Unexpected browser origin ${route.request().url()}`);
      return route.abort("blockedbyclient");
    });
    page.on("pageerror", (error) => problems.push(error.message));

    // The first reading alone, as a run that has just started holds it. Processor use
    // is measured since the reading before, so the first normally has none.
    const [first, ...later] = readings;
    await page.route(`**/api/runs/${run.id}/hardware`, (route) => route.fulfill({ json: [{ ...first!, cpu_percent: null }] }));
    // The live stream holds back until the empty chart has been seen, then brings the next readings.
    let release!: () => void;
    const released = new Promise<void>((resolve) => { release = resolve; });
    await page.route("**/api/events", async (route) => {
      await released;
      const events = later.map((row) => `data: ${JSON.stringify({ ...row, type: "run.hardware", run_id: run.id })}\n\n`).join("");
      // A long retry, so the stream does not come back (and refetch) while the test reads the page.
      await route.fulfill({ status: 200, contentType: "text/event-stream", body: `retry: 600000\n\n${events}` });
    });

    await page.setViewportSize(start);
    await page.goto(`/runs/${run.id}#hardware`);
    const processor = page.locator(".run-chart").filter({ has: page.getByRole("heading", { name: "Processor", exact: true }) });
    const chart = processor.locator("figure.chart");
    // The run has finished, so its empty processor chart says why it has no figure.
    await expect(chart.getByText(/^No processor use was recorded for this run\./)).toBeVisible();
    await noPageOverflow(page, start.width);

    release();
    await expect(chart.locator("svg.chart__svg")).toBeVisible();
    await followsItsFrame(chart, page, start);
    // The fallback width is 640 px: at 390 px the frame is narrower than that.
    if (start === PHONE) expect((await widths(chart)).svg).toBeLessThan(390);

    await page.setViewportSize(other);
    await followsItsFrame(chart, page, other);
    await page.setViewportSize(start);
    await followsItsFrame(chart, page, start);
    expect(problems).toEqual([]);
  });
}
