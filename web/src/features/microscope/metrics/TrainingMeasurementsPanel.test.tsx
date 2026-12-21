import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { beforeEach, expect, it } from "vitest";
import type { RunEvalRow, RunInfo, RunMetrics, RunStepRow } from "../../../api/types";
import { fakeEventSource, fakeFetch } from "../../../test/fakes";
import { renderWithApp } from "../../../test/render";
import { TrainingMeasurementsPanel } from "./TrainingMeasurementsPanel";

const id = "0123456789ab";
const run: RunInfo = {
  id, kind: "gpt", config: { sampling: "epochs" }, status: "finished", step: 3, total_steps: 3,
  checkpoints: [0, 3], snapshots: [2], steps_available: [0, 2, 3],
  error: null, created_at: "2026-12-01T00:00:00Z", last_train_loss: null, last_val_loss: null,
};
const steps = [1, 2, 3].map(step => ({
  type: "run.step", run_id: id, step, loss: Math.log(4), lr: 0.001, grad_norm: 2, grad_clip: 1,
  tokens_per_s: 32, input_tokens: 16, step_duration_s: 0.5, epoch: 1, epochs_done: step / 3,
  weight_update_norm: step === 2 ? 0 : 0.02, weight_update_measure_s: 0.0001,
})) satisfies RunStepRow[];
const evals = [{ type: "run.eval", run_id: id, step: 3, train_loss: Math.log(2), val_loss: Math.log(3),
  layers: [], sample: "keep generated text out of the numeric raw rows" }] satisfies RunEvalRow[];

beforeEach(() => fakeEventSource());

function setRows(body: RunMetrics) {
  fakeFetch({ [`/api/runs/${id}/metrics`]: { body } });
}

function ChooseStep() {
  const [step, setStep] = useState(0);
  return <>
    <button onClick={() => setStep(2)}>Read the middle save</button>
    <TrainingMeasurementsPanel run={run} step={step} comparisonStep={3} vocabSize={32} />
  </>;
}

it("separates an initial save, an unevaluated intermediate save and the actual later evaluation", async () => {
  const user = userEvent.setup();
  setRows({ steps, evals });
  renderWithApp(<ChooseStep />);
  const initial = await screen.findByRole("region", { name: "Saved step 0" });
  const final = screen.getByRole("region", { name: "Compared saved step 3" });
  expect(within(initial).getByText(/The saved weights precede the first update/)).toBeVisible();
  expect(within(initial).getByText(/No evaluation was recorded at step 0/)).toBeVisible();
  expect(initial).toHaveTextContent("0 input positions processed");
  expect(final).toHaveTextContent("48 input positions processed");
  expect(final).toHaveTextContent("Held-back validation loss 1.1 nats per token · perplexity 3");

  await user.click(screen.getByRole("button", { name: "Read the middle save" }));
  const middle = screen.getByRole("region", { name: "Saved step 2" });
  expect(screen.getByRole("link", { name: "Open this run" })).toHaveAttribute("href", `/runs/${id}?step=2&compare=3`);
  expect(within(middle).getByText(/No evaluation was recorded at step 2/)).toBeVisible();
  expect(within(middle).getByText(/Later evaluation at step 3/)).toBeVisible();
  expect(within(middle).getByText("Weight movement")).toHaveTextContent("Weight movement 0");
  expect(middle).toHaveTextContent("Clipped at 1");
  await user.click(screen.getByText("Prediction quality charts"));
  const plot = await screen.findByRole("group", { name: /loss.*against step/i });
  act(() => plot.focus());
  await user.keyboard("{Home}{ArrowRight}");
  expect(within(screen.getByRole("region", { name: "Training measurements" })).getByText(/Step 2: Selected save/)).toBeVisible();
  await user.click(screen.getByText("Raw measurements and equations"));
  expect(await screen.findByRole("table", { name: "Recorded numeric rows" })).toBeVisible();
  expect(screen.queryByText(evals[0]!.sample)).not.toBeInTheDocument();
});

it.each([true, false])("shows each evaluation’s actual saved weights when its location is connected: %s", async connected => {
  const user = userEvent.setup();
  const evaluation = evals[0]!;
  setRows({ steps, evals: [{ ...evaluation, step: 2 }, evaluation] });
  renderWithApp(<TrainingMeasurementsPanel run={{ ...run, checkpoint_location_connected: connected }}
    step={2} comparisonStep={3} vocabSize={32} />);
  await user.click(await screen.findByText("Prediction quality charts"));
  const table = within(screen.getByRole("table", { name: "Recorded evaluations in nats per token" }));
  const snapshot = table.getByRole("row", { name: /^2 / });
  const checkpoint = table.getByRole("row", { name: /^3 / });
  expect(within(snapshot).getByRole("cell", { name: connected ? "Snapshot" : "Unavailable" })).toBeVisible();
  expect(within(checkpoint).getByRole("cell", { name: connected ? "Checkpoint" : "Unavailable" })).toBeVisible();
  const plot = screen.getByRole("figure", { name: /loss.*against step/i });
  const markers = Array.from(plot.querySelectorAll(".chart__marker--selected title"), title => title.textContent);
  expect(markers).toEqual(["Selected save, step 2", "Compared save, step 3"]);
});

it("writes learning rates as plain decimals, in the summary and the exact raw rows (lab-1tt)", async () => {
  const user = userEvent.setup();
  setRows({ steps: steps.map(row => ({ ...row, lr: row.step === 2 ? 3e-4 : 1.25e-7 })), evals });
  renderWithApp(<ChooseStep />);
  await user.click(await screen.findByRole("button", { name: "Read the middle save" }));
  const middle = screen.getByRole("region", { name: "Saved step 2" });
  expect(within(middle).getByText(/^Learning rate/)).toHaveTextContent("Learning rate 0.0003");
  await user.click(screen.getByText("Raw measurements and equations"));
  const rows = within(await screen.findByRole("table", { name: "Recorded numeric rows" }));
  const rates = rows.getAllByRole("row").filter(row => within(row).queryByRole("rowheader", { name: "Learning rate" }));
  expect(rates.map(row => row.lastElementChild?.textContent)).toEqual(expect.arrayContaining(["0.0003", "0.000000125"]));
  expect(rates.every(row => !/e-/.test(row.textContent ?? ""))).toBe(true);
});

it("keeps legacy token counts and unmeasured movement unavailable", async () => {
  const user = userEvent.setup();
  setRows({ steps: [{ type: "run.step", run_id: id, step: 2, loss: 2, lr: 0.001, grad_norm: 2, tokens_per_s: 32 }], evals: [] });
  renderWithApp(<TrainingMeasurementsPanel run={{ ...run, config: { ...run.config, grad_clip: 1 } }} step={2} vocabSize={32} />);
  expect(await screen.findByText(/Exact input positions unavailable/)).toBeVisible();
  expect(screen.getByText(/Weight movement was not recorded/)).toBeVisible();
  const saved = screen.getByRole("region", { name: "Saved step 2" });
  expect(saved).toHaveTextContent("Gradient norm before clipping 2");
  expect(saved).toHaveTextContent("Configured clipping limit 1");
  expect(saved).not.toHaveTextContent("Clipped at 1");
  await user.click(screen.getByText("Learning controls and weight charts"));
  expect(await screen.findByRole("figure", { name: "Gradient norm against step" })).toHaveTextContent("Configured clipping limit 1");
});

it.each(["empty", "failed"])("keeps keyboard-readable update speed when hardware is %s", async (status) => {
  const user = userEvent.setup();
  fakeFetch({
    [`/api/runs/${id}/metrics`]: { body: { steps, evals } },
    [`/api/runs/${id}/hardware`]: status === "empty" ? { body: [] }
      : { status: 500, body: { error: { code: "metrics_unreadable", message: "No hardware receipt", hint: null } } },
  });
  renderWithApp(<TrainingMeasurementsPanel run={run} step={2} vocabSize={32} />);
  await user.click(await screen.findByText("Processor, memory and timing"));
  const scope = await screen.findByRole("figure", { name: "Tokens per second against step" });
  expect(await screen.findByText(status === "empty" ? "No hardware readings" : "No hardware receipt")).toBeVisible();
  act(() => within(scope).getByRole("group").focus());
  await user.keyboard("{Home}{ArrowRight}");
  expect(within(scope).getByTestId("chart-readout")).toHaveTextContent("Step 2: Selected save. Tokens per second 32");
  expect(screen.getByText(/Evaluation and saving happen outside this interval/)).toBeVisible();
});

it("links directly to the training measurements guide", async () => {
  setRows({ steps, evals });
  renderWithApp(<TrainingMeasurementsPanel run={run} step={2} vocabSize={32} />);
  const panel = screen.getByRole("region", { name: "Training measurements" });
  expect(within(panel).getByRole("link", { name: "Read the training measurements guide" }))
    .toHaveAttribute("href", "/guides/read-training-measurements");
  await within(panel).findByRole("region", { name: "Saved step 2" });
});

it("defines loss in nats and perplexity before the first reading, with the glossary one action away", async () => {
  setRows({ steps, evals });
  renderWithApp(<TrainingMeasurementsPanel run={run} step={3} vocabSize={32} />);
  const save = await screen.findByRole("region", { name: "Saved step 3" });
  const terms = screen.getByText(/^Loss is −ln/);
  expect(terms).toHaveTextContent(
    "Loss is −ln of the chance the model gave each real next token, averaged; it is measured in nats. Lower means the real tokens were given higher chances. "
    + "Perplexity is e (2.718…) raised to the loss: about as unsure as choosing evenly among that many tokens.");
  expect(terms.compareDocumentPosition(save) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(await within(terms).findByRole("link", { name: "nats" })).toHaveAttribute("href", expect.stringContaining("glossary"));
  expect(await within(terms).findByRole("link", { name: "Perplexity" })).toHaveAttribute("href", expect.stringContaining("glossary"));
});
