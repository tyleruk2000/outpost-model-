import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useParams } from "react-router";
import { beforeEach, expect, it, vi } from "vitest";
import type { DatasetInfo, RunInfo, RunMetrics, TokeniserInfo } from "../../api/types";
import { RunView } from "../runs/RunView";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { TrainScreen } from "./TrainScreen";

const RUN = "585858585858";
const DATA = "111111111111";
const TOK = "222222222222";
const OTHER = "333333333333";
const CREATED = "2026-11-30T12:00:00+00:00";
const START = "POST /api/training-lesson/runs";
const RUN_URL = `/api/runs/${RUN}`;
const COMPARE = `POST ${RUN_URL}/training-lesson`;

const dataset: DatasetInfo = {
  id: DATA, name: "Garden notes", files: [], skipped: [], preview: "", source_dir: null,
  train_chars: 2500, val_chars: 600, created_at: CREATED, status: "ready",
};
const tokeniser: TokeniserInfo = {
  id: TOK, dataset_id: DATA, status: "ready", type: "char", vocab_size: 24, created_at: CREATED, error: null,
};
function run(overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id: RUN, kind: "gpt", status: "finished", step: 24, total_steps: 24, error: null,
    created_at: CREATED, checkpoints: [0, 12, 24], last_train_loss: 2, last_val_loss: 4,
    config: { training_lesson: 1, trained_on: { training_lesson: 1 }, dataset_id: DATA, tokeniser_id: TOK },
    ...overrides,
  };
}
const metrics: RunMetrics = {
  steps: [],
  evals: [0, 12, 24].map(step => ({
    type: "run.eval", run_id: RUN, step, sample: `sample at ${step}`, train_loss: 2, val_loss: 3, layers: [],
  })),
};
const settings = { prompt: "\n", device: "cpu", max_new_tokens: 120, temperature: 0.8, seed: 1, top_k: 20, use_cache: true };
function answer(later = 24, matched = true) {
  return {
    run_id: RUN, inputs: { dataset_id: DATA, tokeniser_id: TOK, tokeniser_sha256: "hash", split_ids_sha256: { train: "train", val: "val" } },
    earlier: { step: 0, revision: "initial", evaluation: { train_loss: 3, val_loss: 3, sample: "unique initial sample", sample_settings: settings } },
    later: { step: later, revision: "later", evaluation: { train_loss: 2, val_loss: 4, sample: "unique later sample", sample_settings: settings } },
    prompt: { tokens: [{ id: 1, text: "e" }], position: 0, original_length: 2, retained_length: 1, dropped_prefix: 1, unknown: [], unknown_original: [] },
    loss_windows: { matched, reason: matched ? null : "Recipe unavailable for the chosen steps.", recipe: matched ? {
      evaluator_version: 1, window_selection: "uniform_random_windows_with_replacement", split_ids_sha256: { train: "train", val: "val" },
      seed: 2, batches: 20, batch_size: 4, block_size: 64, units: "nats_per_token",
    } : null },
    candidates: [{ id: 3, text: " ", earlier_prob: 0.03, later_prob: 0.023, earlier_rank: 1, later_rank: 1 },
      { id: 9, text: "r", earlier_prob: 0.001, later_prob: 0.021, earlier_rank: null, later_rank: 2 }],
    weight: { name: "tok_emb.weight", row: 1, column: 0, earlier: 0.02, later: 0.01, delta: -0.01 },
  };
}
const refusal = (status: number, code: string, message: string) => ({ status, body: { error: { code, message } } });
function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return {
    "/api/kinds": { body: [] },
    "/api/datasets": { body: [dataset] },
    "/api/tokenisers": { body: [tokeniser] },
    [RUN_URL]: { body: run() },
    [`${RUN_URL}/metrics`]: { body: metrics },
    [`${RUN_URL}/hardware`]: { body: [] },
    [`/api/tokenisers/${TOK}`]: { body: tokeniser },
    // The loss explanation, drawn under the loss chart, shows its code excerpt.
    "/api/source/loss": { body: { name: "loss", file: "server/modellab/model/gpt.py", start_line: 1, code: "# loss" } },
    ...overrides,
  };
}
function AdmittedRun() {
  return <p>Admitted run {useParams().id}</p>;
}
function view(path: string, actualRun = true) {
  return renderWithApp(<Routes>
    <Route path="/train/*" element={<TrainScreen />} />
    <Route path="/runs/:id" element={actualRun ? <RunView /> : <AdmittedRun />} />
  </Routes>, { path });
}
function deferred() {
  let release!: (response: Response) => void;
  const response = new Promise<Response>(resolve => { release = resolve; });
  return { response, send: (body: unknown) => release(Response.json(body)) };
}
const form = () => screen.getByRole("region", { name: "From saved starting weights to trained weights" });
const comparison = () => within(form()).getByRole("button", { name: "Compare saved steps" });
const shown = () => screen.getByRole("region", { name: "Comparison evidence" });
const prompt = () => within(form()).getByRole("textbox", { name: "Text to continue" });

beforeEach(() => { fakeEventSource(); sessionStorage.clear(); });

it("starts one real lesson with the selected saved IDs and opens the admitted run", async () => {
  const admission = deferred();
  const requests: unknown[] = [];
  fakeFetch(routes({ [START]: init => { requests.push(JSON.parse(String(init?.body))); return admission.response; } }));
  view(`/train/lesson?dataset_id=${DATA}&tokeniser_id=${TOK}`, false);
  const start = await screen.findByRole("button", { name: "Start short training run" });
  expect(screen.getByRole("heading", { name: "Watch training change a model" })).toBeInTheDocument();
  expect(screen.getByLabelText("Saved dataset")).toHaveValue(DATA);
  expect(screen.getByLabelText("Saved tokeniser")).toHaveValue(TOK);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
  expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
  fireEvent.click(start);
  fireEvent.click(start);
  expect(start).toBeDisabled();
  expect(screen.getByText("Asking the training queue…")).toBeInTheDocument();
  expect(requests).toEqual([{ dataset_id: DATA, tokeniser_id: TOK }]);
  admission.send(run({ status: "queued", queue_position: 1 }));
  expect(await screen.findByText(`Admitted run ${RUN}`)).toBeInTheDocument();
});

it("names each tokeniser choice by its method, size and short id, not its full id (lab-bnc)", async () => {
  fakeFetch(routes());
  view(`/train/lesson?dataset_id=${DATA}&tokeniser_id=${TOK}`, false);
  await screen.findByRole("button", { name: "Start short training run" });
  const choice = within(screen.getByLabelText("Saved tokeniser")).getByRole("option", { name: /222222/ });
  expect(choice).toHaveTextContent("Character · 24 tokens · 222222");
  expect(choice.textContent).not.toContain(TOK);
});
it("preselects the newest ready dataset and tokeniser and carries the learner's phrase to the run page", async () => {
  sessionStorage.clear();
  fakeFetch(routes({
    "/api/datasets": { body: [dataset, { ...dataset, id: OTHER, name: "Older notes", created_at: "2026-11-01T12:00:00+00:00" }] },
    [START]: { body: run({ status: "queued", queue_position: 1 }) },
  }));
  view("/train/lesson");
  const start = await screen.findByRole("button", { name: "Start short training run" });
  expect(screen.getByLabelText("Saved dataset")).toHaveValue(DATA);
  expect(screen.getByLabelText("Saved tokeniser")).toHaveValue(TOK);
  expect(start).toBeEnabled();
  fireEvent.change(screen.getByRole("textbox", { name: "Your phrase (optional)" }), { target: { value: "The red hen" } });
  expectEveryControlExplained();
  start.focus();
  fireEvent.click(start);
  expect(await within(await screen.findByRole("region", { name: "From saved starting weights to trained weights" }))
    .findByRole("textbox", { name: "Text to continue" })).toHaveValue("The red hen");
  // The pressed button is gone with the lesson page, so focus moves to the run's heading, not the page body.
  expect(screen.getByRole("heading", { level: 1, name: `Run ${RUN.slice(0, 6)}` })).toHaveFocus();
});

it("shows loading, empty and unready inputs without inventing a lesson tokeniser", async () => {
  const catalogue = deferred();
  fakeFetch(routes({
    "/api/datasets": () => catalogue.response,
    "/api/tokenisers": { body: [
      { ...tokeniser, status: "training" },
      { ...tokeniser, id: OTHER, dataset_id: OTHER },
    ] },
  }));
  view(`/train/lesson?dataset_id=${DATA}&tokeniser_id=${OTHER}`);
  expect(screen.getByText("Loading saved datasets and tokenisers…")).toBeInTheDocument();
  catalogue.send([dataset, { ...dataset, id: OTHER, name: "Unready notes", status: "building" }]);
  expect(await screen.findByRole("button", { name: "Start short training run" })).toBeDisabled();
  expect(screen.getByText(/no ready tokeniser for this dataset/i)).toBeInTheDocument();
  expect(screen.getByText(/saved selection is unavailable/i)).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: /Unready notes/ })).toBeNull();
});

it("shows an empty catalogue with a route to make a dataset", async () => {
  fakeFetch(routes({ "/api/datasets": { body: [] } }));
  view("/train/lesson");
  expect(await screen.findByRole("heading", { name: "No dataset is ready yet" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open Datasets" })).toHaveAttribute("href", "/datasets");
});

it("shows queue and validation refusals and only retries when asked", async () => {
  let requests = 0;
  fakeFetch(routes({ [START]: () => ++requests === 1
    ? refusal(409, "queue_full", "The training queue is full.")
    : refusal(422, "invalid_request", "This dataset and tokeniser no longer match.") }));
  view(`/train/lesson?dataset_id=${DATA}&tokeniser_id=${TOK}`);
  const user = userEvent.setup();
  const start = await screen.findByRole("button", { name: "Start short training run" });
  await user.click(start);
  expect(await screen.findByRole("alert")).toHaveTextContent("The training queue is full.");
  expect(requests).toBe(1);
  await user.click(start);
  expect(await screen.findByRole("alert")).toHaveTextContent("This dataset and tokeniser no longer match.");
  expect(requests).toBe(2);
});

it("presents step-zero loss and sample in the dashboard even if no updates took place", async () => {
  fakeFetch(routes({
    [RUN_URL]: { body: run({ status: "stopped", step: 0, checkpoints: [0] }) },
    [`${RUN_URL}/metrics`]: { body: { steps: [], evals: [metrics.evals[0]] } },
  }));
  // Samples is a tile of the run page; the address opens it.
  view(`/runs/${RUN}#samples`);
  expect(await screen.findByRole("heading", { name: "From saved starting weights to trained weights" })).toBeInTheDocument();
  expect(await screen.findByRole("region", { name: /^Loss$/ })).toBeInTheDocument();
  expect(screen.getByRole("region", { name: /^Samples$/ })).toHaveTextContent("sample at 0");
  expect(comparison()).toBeDisabled();
  expect(form()).toHaveTextContent("Only one checkpoint is saved.");
  // With no update recorded, neither the speed nor the gradient norm is drawn.
  expect(screen.queryByRole("region", { name: "Speed" })).toBeNull();
  expect(screen.queryByRole("region", { name: "Gradient norm" })).toBeNull();
});

it("keeps legacy bare markers in the ordinary dashboard and labels the actual earliest saved step", async () => {
  fakeFetch(routes({ [RUN_URL]: { body: run({ config: { training_lesson: 1 }, checkpoints: [12, 24] }) } }));
  view(`/runs/${RUN}`);
  expect(await screen.findByText("Earliest saved step 12 follows 12 updates.")).toBeInTheDocument();
  expect(screen.queryByRole("region", { name: "From saved starting weights to trained weights" })).toBeNull();
});

it("chooses exact steps, uses one chance scale and preserves unmatched or unavailable evidence", async () => {
  const compare = vi.fn((init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body));
    return { body: answer(body.later_step, body.later_step === 24) };
  });
  fakeFetch(routes({ [COMPARE]: compare }));
  view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  expect(within(form()).getByLabelText("Earlier checkpoint")).toHaveValue("0");
  expect(within(form()).getByLabelText("Later checkpoint")).toHaveValue("24");
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  expect(shown()).toHaveTextContent("Held-back loss rose");
  expect(shown()).toHaveTextContent("0.1%");
  expect(shown()).toHaveTextContent("Outside the leading five");
  expect(shown()).toHaveTextContent("unique initial sample");
  expect(shown()).toHaveTextContent("unique later sample");
  expect(shown()).toHaveTextContent("1 earlier token was dropped");
  expect(compare).toHaveBeenCalledTimes(1);
  await user.selectOptions(within(form()).getByLabelText("Later checkpoint"), "12");
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  expect(shown()).toHaveTextContent("Recipe unavailable for the chosen steps.");
  expect(shown()).not.toHaveTextContent("Held-back loss rose");
});

it("requires private consent, aborts on choice and ignores late responses", async () => {
  const old = deferred();
  const requests: RequestInit[] = [];
  fakeFetch(routes({
    [RUN_URL]: { body: run({ config: { training_lesson: 1, trained_on: { training_lesson: 1, dataset_private: true, dataset_id: DATA, dataset_name: "Garden notes" } } }) },
    [COMPARE]: init => {
      requests.push(init!);
      return requests.length === 1 ? old.response : { body: answer(12) };
    },
  }));
  view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  expect(comparison()).toBeDisabled();
  const consent = within(form()).getByRole("checkbox", { name: "Use this private model" });
  await user.click(consent);
  await user.click(comparison());
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(JSON.parse(String(requests[0]?.body))).toEqual({ earlier_step: 0, later_step: 24, text: "rose", confirm_private: true });
  await user.selectOptions(within(form()).getByLabelText("Later checkpoint"), "12");
  expect(requests[0]?.signal?.aborted).toBe(true);
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  await act(() => old.send(answer(24)));
  expect(shown()).toHaveTextContent("Step 12");
  expect(shown()).not.toHaveTextContent("Step 24");
  await user.click(consent);
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
  expect(comparison()).toBeDisabled();
});

it("clears results on checkpoint or archive activity and never changes a missing selection", async () => {
  fakeFetch(routes({ [COMPARE]: { body: answer() } }));
  const { client } = view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  act(() => eventSources[0]?.emit({ type: "run.checkpoint", run_id: RUN, step: 24 }));
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  act(() => eventSources[0]?.emit({ type: "storage.progress", run_id: RUN, action: "archive", status: "running", done: 0, total: 1, error: null }));
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
  expect(comparison()).toBeDisabled();
  act(() => {
    eventSources[0]?.emit({ type: "storage.progress", run_id: RUN, action: "archive", status: "done", done: 1, total: 1, error: null });
    client.setQueryData(["runs", RUN], run({ checkpoints: [0, 12], archived: true, archive_connected: false }));
  });
  await waitFor(() => expect(form()).toHaveTextContent("A selected checkpoint is unavailable."));
  expect(within(form()).getByLabelText("Later checkpoint")).toHaveValue("24");
  expect(form()).toHaveTextContent(/reconnect/i);
  expect(comparison()).toBeDisabled();
});

it("lets a failed compare be tried again and cancels an active request explicitly", async () => {
  const pending = deferred();
  let request: RequestInit | undefined;
  const compare = vi.fn((init: RequestInit | undefined) => {
    request = init;
    return compare.mock.calls.length === 1
      ? refusal(409, "checkpoint_changed", "The checkpoint changed while reading it.")
      : pending.response;
  });
  fakeFetch(routes({ [COMPARE]: compare }));
  view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  await user.click(comparison());
  expect(await within(form()).findByRole("alert")).toHaveTextContent("The checkpoint changed while reading it.");
  await user.click(comparison());
  await user.click(within(form()).getByRole("button", { name: "Cancel comparison" }));
  expect(request?.signal?.aborted).toBe(true);
  expect(comparison()).toBeEnabled();
  await act(() => pending.send(answer()));
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
});

it("aborts an in-flight reading when the run is removed", async () => {
  const pending = deferred();
  let removed = false;
  let request: RequestInit | undefined;
  fakeFetch(routes({
    [RUN_URL]: () => removed ? refusal(404, "run_not_found", "This run was removed.") : { body: run() },
    [COMPARE]: init => { request = init; return pending.response; },
  }));
  const { client } = view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  await user.click(comparison());
  await waitFor(() => expect(request).toBeDefined());
  removed = true;
  await act(() => client.invalidateQueries({ queryKey: ["runs", RUN], exact: true }));
  expect(await screen.findByRole("alert")).toHaveTextContent("This run was removed.");
  expect(request?.signal?.aborted).toBe(true);
  await act(() => pending.send(answer()));
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
});

it("clears evidence as soon as a continuation is requested", async () => {
  const continuation = deferred();
  const stopped = run({ status: "stopped", step: 12, checkpoints: [0, 12] });
  fakeFetch(routes({
    [RUN_URL]: { body: stopped },
    [COMPARE]: { body: answer(12) },
    [`POST ${RUN_URL}/continue`]: () => continuation.response,
  }));
  view(`/runs/${RUN}`);
  const startOver = await screen.findByRole("button", { name: "Continue from step 12" });
  const user = userEvent.setup();
  await user.type(prompt(), "rose");
  await user.click(comparison());
  await screen.findByRole("region", { name: "Comparison evidence" });
  await user.click(startOver);
  expect(screen.queryByRole("region", { name: "Comparison evidence" })).toBeNull();
  expect(comparison()).toBeDisabled();
  await act(() => continuation.send({ ...stopped, status: "queued", queue_position: 2 }));
  expect(form()).toHaveTextContent("Waiting in the training queue at position 2.");
  expect(within(form()).getByLabelText("Later checkpoint")).toHaveValue("12");
});

it.each([
  ["lost response", () => Promise.reject(new TypeError("Failed to fetch"))],
  ["unreadable response", () => new Response("{", { status: 200 })],
])("asks the person to check Runs after a %s before they can start another run", async (_reason, loseReceipt) => {
  let accepted = 0;
  const receipts = fakeFetch(routes({
    "/api/runs": () => ({ body: accepted ? [run()] : [] }),
    [START]: () => {
      accepted++;
      return accepted === 1 ? loseReceipt() : { body: run() };
    },
  }));
  const { client } = view(`/train/lesson?dataset_id=${DATA}&tokeniser_id=${TOK}`, false);
  await client.fetchQuery({ queryKey: ["runs"], queryFn: async () => (await fetch("/api/runs")).json() });
  const button = await screen.findByRole("button", { name: "Start short training run" });
  const user = userEvent.setup();
  await user.click(button);
  const recovery = await screen.findByRole("alert");
  expect(within(recovery).getByRole("link", { name: "Check Runs" })).toHaveAttribute("href", "/runs");
  expect(recovery).toHaveTextContent("The run may already be in Runs.");
  expect(client.getQueryState(["runs"])?.isInvalidated).toBe(true);
  expect(button).toBeDisabled();
  fireEvent.submit(button.closest("form")!);
  await user.selectOptions(screen.getByLabelText("Saved tokeniser"), TOK);
  expect(button).toBeDisabled();
  expect(receipts.mock.calls.filter(([path]) => path === "/api/training-lesson/runs")).toHaveLength(1);
  // Said before the button lifts the guard: a second start may make a second run.
  expect(recovery).toHaveTextContent("I’ve checked Runs lets you start again. If the earlier start did go through, that makes a second run.");
  await user.click(within(recovery).getByRole("button", { name: "I’ve checked Runs" }));
  expect(button).toBeEnabled();
  expect(accepted).toBe(1);
  await user.click(button);
  expect(await screen.findByText(`Admitted run ${RUN}`)).toBeInTheDocument();
  expect(accepted).toBe(2);
});

it.each(["untouched", "explicit", "compared"] as const)("handles late metrics when the default comparison is %s", async action => {
  const running = run({ status: "running", step: 12, checkpoints: [0, 12] });
  const lagging = { ...metrics, evals: metrics.evals.slice(0, 2) };
  fakeFetch(routes({
    [RUN_URL]: { body: running },
    [`${RUN_URL}/metrics`]: { body: lagging },
    [COMPARE]: { body: answer(12) },
  }));
  const { client } = view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  const later = within(form()).getByLabelText("Later checkpoint");
  const user = userEvent.setup();
  expect(later).toHaveValue("");
  act(() => { client.setQueryData(["runs", RUN], run()); });
  await waitFor(() => expect(later).toHaveValue("12"));
  if (action === "explicit") {
    await user.selectOptions(later, "24");
    await user.selectOptions(later, "12");
  } else if (action === "compared") {
    await user.type(prompt(), "rose");
    await user.click(comparison());
    await screen.findByRole("region", { name: "Comparison evidence" });
  }
  act(() => { client.setQueryData(["runs", RUN, "metrics"], metrics); });
  const checkpoints = within(form()).getByRole("list", { name: "Planned checkpoints" });
  const finalStep = within(checkpoints).getByText("Step 24 · after 24 updates").closest("li")!;
  await waitFor(() => expect(finalStep).toHaveTextContent("Saved and measured"));
  expect(later).toHaveValue(action === "untouched" ? "24" : "12");
  if (action === "untouched") {
    act(() => { client.setQueryData(["runs", RUN], run({ checkpoints: [0, 12] })); });
    await waitFor(() => expect(form()).toHaveTextContent("A selected checkpoint is unavailable."));
    expect(later).toHaveValue("24");
  }
});

it("shows a queued planned step as waiting before any checkpoint is saved", async () => {
  fakeFetch(routes({
    [RUN_URL]: { body: run({ status: "queued", step: 0, checkpoints: [], queue_position: 2 }) },
    [`${RUN_URL}/metrics`]: { body: { steps: [], evals: [] } },
  }));
  view(`/runs/${RUN}`);
  await screen.findByRole("region", { name: "From saved starting weights to trained weights" });
  expect(form()).toHaveTextContent("Waiting in the training queue at position 2.");
  expect(form()).toHaveTextContent("No checkpoints are saved yet.");
  expect(form()).not.toHaveTextContent("A selected checkpoint is unavailable.");
  expect(within(form()).getByLabelText("Earlier checkpoint")).toHaveDisplayValue("Step 0 · waiting to save");
  expect(comparison()).toBeDisabled();
});
