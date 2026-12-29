import { mkdirSync, writeFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import type { RunInfo, RunMetrics } from "../web/src/api/types";
import { flowFits } from "./helpers/flowFits";
import { noPageOverflow } from "./helpers/layout";
import { createDataset, fitTokeniser } from "./helpers/records";

test("reads actual training measurements at an initial save, a snapshot and a final save", async ({
  context, page, request, baseURL,
}, info) => {
  const origin = new URL(baseURL!).origin;
  const problems: string[] = [];
  await context.route("**/*", route => {
    const destination = new URL(route.request().url()).origin;
    if (destination === origin) return route.fallback();
    problems.push(`Unexpected browser origin ${destination}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => problems.push(error.message));
  page.on("console", message => { if (["error", "warning"].includes(message.type())) problems.push(message.text()); });

  const authored = Array.from({ length: 42 }, (_, index) =>
    `Orchard log ${index}. Rain falls on the pears. A wren calls from the gate.\n`).join("");
  const dataset = await createDataset(request, {
    name: "Authored orchard logs", sources: [{ type: "text", title: "Orchard logs", text: authored }],
  });
  const tokeniser = await fitTokeniser(request, { dataset_id: dataset.id, type: "char" });
  const config = {
    dataset_id: dataset.id, tokeniser_id: tokeniser.id, device: "cpu", n_layer: 1,
    n_head: 2, n_embd: 32, block_size: 16, batch_size: 2, dropout: 0, steps: 3,
    checkpoint_interval: 3, snapshot_interval: 2, eval_interval: 3, learning_rate: 0.003, weight_decay: 0.1,
    grad_clip: 1, sampling: "epochs", sample_prompt: "Orchard", warmup_steps: 0, seed: 71, save_initial: true,
    measure_weight_updates: true, measure_phases: true,
  };
  const started = await request.post("/api/runs", { data: { kind: "gpt", config } });
  expect(started.ok(), await started.text()).toBeTruthy();
  const run: RunInfo = await started.json();
  const runUrl = `/api/runs/${run.id}`;
  await expect.poll(async () => (await (await request.get(runUrl)).json()).status).toBe("finished");
  const finished: RunInfo = await (await request.get(runUrl)).json();
  expect(finished.checkpoints).toEqual([0, 3]);
  expect(finished.snapshots).toEqual([2]);
  const observed: RunMetrics = await (await request.get(`${runUrl}/metrics`)).json();
  expect(observed.evals.map(row => row.step)).toEqual([3]);
  expect(observed.steps.map(row => row.input_tokens)).toEqual([32, 32, 32]);
  expect(observed.steps.every(row => (row.weight_update_norm ?? 0) > 0)).toBeTruthy();

  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/microscope?run=${run.id}&step=0&compare=3&view=metrics`);
  await expect(page.getByRole("heading", { name: "Model microscope", exact: true })).toBeVisible();
  const panel = page.getByRole("region", { name: "Training measurements", exact: true });
  const starting = panel.getByRole("region", { name: "Saved step 0", exact: true });
  await expect(starting).toContainText("The saved weights precede the first update.");
  await expect(starting).toContainText("No evaluation was recorded at step 0.");
  await expect(starting).toContainText("0 input positions processed");
  await expect(panel.getByRole("region", { name: "Compared saved step 3" })).toContainText("96 input positions processed");

  await expect(page.getByRole("combobox", { name: "Saved step" })).toHaveValue("0");
  await page.getByRole("combobox", { name: "Saved step" }).selectOption("2");
  await expect(page).toHaveURL(/step=2/);
  const middle = panel.getByRole("region", { name: "Saved step 2", exact: true });
  await expect(middle).toContainText("No evaluation was recorded at step 2.");
  await expect(middle).toContainText("Later evaluation at step 3.");
  await expect(middle).toContainText("64 input positions processed");
  await expect(middle).toContainText("Weight movement");
  await expect(middle).toContainText("(CPU, FP64)");
  expect(observed.steps.every(row => row.weight_update_device === "cpu")).toBeTruthy();
  // How the CPU measurement was made: three steps, reached by keyboard.
  await panel.getByText("How the measurement was made", { exact: true }).press("Enter");
  const howGroup = panel.getByRole("group", { name: /one tab stop/ });
  await expect(howGroup.getByRole("button")).toHaveCount(3);
  await panel.getByText("How the measurement was made", { exact: true }).press("Enter");

  await panel.getByText("Prediction quality charts", { exact: true }).press("Enter");
  const chart = panel.getByRole("group", { name: /loss.*against step/i });
  const readout = panel.getByRole("figure", { name: /loss.*against step/i }).getByTestId("chart-readout");
  await chart.press("Home");
  await chart.press("ArrowRight");
  await expect(readout).toContainText("Step 2: Selected save");
  await expect(readout).toContainText("Validation loss on held-back text");
  await expect(readout).toContainText("at step 3");
  const logScale = panel.getByRole("checkbox", { name: "Log scale" });
  await logScale.check();
  await chart.press("Home");
  await chart.press("ArrowRight");
  await expect(readout).toContainText("Step 2: Selected save. Update batch loss");
  await logScale.uncheck();
  await expect(page.getByRole("combobox", { name: "Saved step" })).toHaveValue("2");
  await panel.getByText("Raw measurements and equations", { exact: true }).press("Enter");
  const table = panel.getByRole("table", { name: "Recorded numeric rows" });
  const movement = table.getByRole("row").filter({ hasText: "Weight movement (L2 distance)" });
  await expect(movement.first()).toContainText(String(observed.steps[1]!.weight_update_norm));
  await panel.getByText("Raw measurements and equations", { exact: true }).press("Enter");

  const saveEvidence = process.env.MODELLAB_METRICS_EVIDENCE === "1";
  if (saveEvidence) {
    mkdirSync(info.outputDir, { recursive: true });
    writeFileSync(info.outputPath("metrics-receipt.json"), JSON.stringify({
      run_id: run.id,
      checkpoints: finished.checkpoints,
      snapshots: finished.snapshots,
      config,
      steps: observed.steps,
      evals: observed.evals.map(({ step, train_loss, val_loss }) => ({ step, train_loss, val_loss,
        train_perplexity: Math.exp(train_loss), val_perplexity: Math.exp(val_loss) })),
    }, null, 2) + "\n");
  }
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 1000 });
    for (const theme of ["Light", "Dark"]) {
      await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
      await expect(page.locator("html")).toHaveAttribute("data-theme", theme.toLowerCase());
      await noPageOverflow(page, width);
      if (saveEvidence) {
        await chart.press("Home");
        await chart.press("ArrowRight");
        const label = `training-measurements-${width}-${theme.toLowerCase()}.png`;
        const path = info.outputPath(label);
        await panel.screenshot({ path, style: ".shell__header { visibility: hidden !important; }" });
        await info.attach(label, { path, contentType: "image/png" });
      }
    }
  }

  await panel.getByText("Processor, memory and timing", { exact: true }).press("Enter");
  await expect(panel.getByText("Where the time goes", { exact: true })).toBeVisible();
  await expect(panel.getByText(/A recorded timing interval covers steps 1–3/).first()).toBeVisible();
  await expect(panel.getByText("This run used the CPU for training.")).toBeVisible();
  await noPageOverflow(page, 390);
  await panel.getByRole("link", { name: "Open this run" }).press("Enter");
  await expect(page).toHaveURL(/\?step=2&compare=3$/);
  const metricsLink = page.getByRole("link", { name: "Read training measurements at saved step 2" });
  await expect(metricsLink).toBeVisible();
  await metricsLink.press("Enter");
  await expect(page).toHaveURL(/step=2&compare=3&view=metrics$/);
  await expect(middle).toContainText("No evaluation was recorded at step 2.");
  await expect(panel.getByRole("region", { name: "Compared saved step 3", exact: true })).toContainText("Evaluation at saved step 3.");

  // Exercise a run with no available hardware history while retaining the actual published update rows.
  await page.route(`${origin}${runUrl}/hardware`, route => route.fulfill({ json: [] }));
  await page.reload();
  await expect(page.getByRole("heading", { name: "Saved history entry expired" })).toBeVisible();
  await page.getByRole("button", { name: "Reopen step 2", exact: true }).press("Enter");
  await expect(middle).toContainText("No evaluation was recorded at step 2.");
  await expect(panel.getByRole("region", { name: "Compared saved step 3", exact: true })).toContainText("Evaluation at saved step 3.");
  await panel.getByText("Processor, memory and timing", { exact: true }).press("Enter");
  await expect(panel.getByRole("heading", { name: "No hardware readings" })).toBeVisible();
  const speed = panel.getByRole("figure", { name: "Tokens per second against step" });
  await speed.getByRole("group").press("Home");
  await speed.getByRole("group").press("ArrowRight");
  await expect(speed.getByTestId("chart-readout")).toContainText("Step 2: Selected save. Tokens per second");
  await expect(panel.getByText(/Evaluation and saving happen outside this interval/)).toBeVisible();

  // The same rows as if measured on MPS (lab-7va): this machine's run trained on the CPU, so the
  // rows are the run's own with the device and the two halves of the time a measured MPS row carries.
  const mpsRows = observed.steps.map(row => ({ ...row, weight_update_device: "mps",
    weight_update_copy_s: row.weight_update_measure_s! / 2, weight_update_compare_s: row.weight_update_measure_s! / 2 }));
  await page.route(`${origin}${runUrl}/metrics`, route => route.fulfill({ json: { ...observed, steps: mpsRows } }));
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto(`/microscope?run=${run.id}&step=2&compare=3&view=metrics`);
  // The page's saved history entry has expired, as above; reopen the step by keyboard.
  await page.getByRole("button", { name: "Reopen step 2", exact: true }).press("Enter");
  await expect(middle).toContainText("(MPS, FP32)");
  await panel.getByText("Learning controls and weight charts", { exact: true }).press("Enter");
  await expect(panel.getByText(/Measured on MPS in 32-bit numbers \(FP32\).*at most 0\.0031% of its value/)).toBeVisible();
  await panel.getByText("Learning controls and weight charts", { exact: true }).press("Enter");
  await panel.getByText("How the measurement was made", { exact: true }).press("Enter");
  const mpsGroup = panel.getByRole("group", { name: /one tab stop/ });
  await expect(mpsGroup.getByRole("button")).toHaveCount(5);
  await mpsGroup.getByRole("button").first().focus();
  await page.keyboard.press("ArrowRight");
  await expect(mpsGroup.getByRole("button").nth(1)).toBeFocused();
  await panel.getByText("The steps as a table", { exact: true }).press("Enter");
  await expect(panel.getByRole("table", { name: /as a table/ })).toContainText("Copy the group sums to the CPU");
  await flowFits(page, "How the MPS measurement was made");
  for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width: 390, height: 1000 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme }).click();
    await noPageOverflow(page, 390, `MPS rows, ${theme}`);
    if (process.env.MODELLAB_METRICS_EVIDENCE === "1") {
      const label = `training-measurements-mps-390-${theme.toLowerCase()}.png`;
      await panel.screenshot({ path: info.outputPath(label), style: ".shell__header { visibility: hidden !important; }" });
    }
  }
  expect(problems).toEqual([]);
});
