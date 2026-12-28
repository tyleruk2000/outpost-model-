import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import copying from "./copyingFixture.json";
import trained from "./copyingTrainedFixture.json";
import fixture from "./interventionsFixture.json";
import { InterventionScreen } from "./InterventionScreen";

// Every reply is the server's own (server/tests/test_interventions_copying_fixture.py): a run
// barely trained on the copying text, and one trained through Train for 2,000 updates.
expect(copying.real_model).toBe(false);
const ready = copying.average_ready.result;

function mount(result: typeof ready | typeof trained.average_ready.result, routes: Replies = {}) {
  const RUN = result.source.run_id;
  const run = {
    id: RUN, kind: "gpt", status: "completed", created_at: "2026-12-28T05:00:00Z", checkpoints: [result.source.step], snapshots: [],
    steps_available: [result.source.step], config: { n_layer: 2, n_embd: 32, dataset_id: "d", tokeniser_id: "t" },
  };
  const manifest = {
    run_id: RUN, step: result.source.step, revision: result.source.revision, kind: "gpt", format: "checkpoint", file_bytes: 1,
    architecture: result.architecture, settings: {}, tokeniser: { id: "t", ...result.tokeniser }, capabilities: [],
  };
  const net = fakeFetch({
    "/api/runs?read_only=true": { body: [run] },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    [`POST /api/runs/${RUN}/model-state`]: { text: JSON.stringify(manifest) },
    "/api/interventions/overview": { body: fixture.overview_empty },
    "/api/interventions/records": { body: { maps: [], kept: fixture.overview_empty.kept } },
    [`/api/interventions/copying?run_id=${RUN}`]: { body: copying.copying_run },
    ...routes,
  });
  renderWithApp(<Routes><Route path="/intervene" element={<InterventionScreen />} /></Routes>, { path: "/intervene" });
  return net;
}

const section = () => within(screen.getByRole("region", { name: /8\. A task the lab writes: copying/ }));
const posts = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.filter(([, init]) => init?.method === "POST").map(([input]) => String(input).replace(/^https?:\/\/[^/]+/, ""));

beforeEach(() => window.sessionStorage.clear());
afterEach(() => vi.unstubAllGlobals());

it("makes the copying dataset, says what was made, focuses that line and links to Train with it filled in", async () => {
  const user = userEvent.setup();
  const net = mount(ready, { "POST /api/interventions/copying-dataset": { body: { ...copying.dataset, made: true } } });
  await screen.findByText(/This run was trained on the fixed form/, {}, { timeout: 5000 });
  const seed = section().getByRole("textbox", { name: "Seed" });
  await user.clear(seed);
  await user.type(seed, "12x");
  expect(section().getByRole("button", { name: "Make the copying dataset" })).toBeDisabled();
  await user.clear(seed);
  await user.type(seed, "0");
  await user.click(section().getByRole("button", { name: "Make the copying dataset" }));
  const line = await section().findByText(/^Made the dataset “Copying task, fixed length, seed 0, 20,000 lines”/);
  await waitFor(() => expect(line.closest("[role=status]")).toHaveFocus());
  expect(JSON.parse(String(net.mock.calls.find(([input]) => String(input).endsWith("/copying-dataset"))![1]!.body))).toEqual({ form: "fixed", seed: 0 });
  expect(section().getByRole("link", { name: "Train on it" })).toHaveAttribute("href",
    `/train?dataset_id=${copying.dataset.dataset_id}&tokeniser_id=${copying.dataset.tokeniser_id}&steps=2000&learning_rate=0.001&seed=0`);
  expect(section().getByText(/^In the lab’s own tries through Train, on the processor, these settings taught 5 of 5 runs to copy/)).toHaveTextContent(
    /With Train’s default learning rate of 0\.003 instead, 3 of 9 learnt; the others kept a validation loss near 2\.94/);

  expect(section().getByText(/a character tokeniser of 29 tokens/)).toBeInTheDocument();
  expectEveryControlExplained();
});

it("shows the server's words when the dataset cannot be made", async () => {
  const user = userEvent.setup();
  mount(ready, { "POST /api/interventions/copying-dataset": { status: 409, body: { error: { code: "storage_full", message: "The lab's storage is full.", hint: "Delete something on Storage." } } } });
  await screen.findByText(/This run was trained on the fixed form/, {}, { timeout: 5000 });
  await user.click(section().getByRole("button", { name: "Make the copying dataset" }));
  expect(await section().findByText("The lab's storage is full.")).toBeInTheDocument();
});

it("offers nothing for a run not trained on the copying text, and says why", async () => {
  mount(ready, { [`/api/interventions/copying?run_id=${ready.source.run_id}`]: { body: copying.copying_other } });
  expect(await screen.findByText(/This run was not trained on the lab’s copying text/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(section().queryByRole("button", { name: "Average over 50 pairs" })).toBeNull();
});

it("fills section 2 with the pair the lab writes and moves focus to the line that says so", async () => {
  const user = userEvent.setup();
  mount(ready);
  await user.click(await section().findByRole("button", { name: "Check a pair the lab writes" }, { timeout: 5000 }));
  expect(screen.getByRole("textbox", { name: "Clean" })).toHaveValue(copying.copying_run.pair.clean);
  expect(screen.getByRole("textbox", { name: "Corrupted" })).toHaveValue(copying.copying_run.pair.corrupted);
  await waitFor(() => expect(section().getByText(/^Section 2 now holds/)).toHaveFocus());
});

it("runs the average with its progress, stops it, and says nothing was kept, with focus on that line", async () => {
  const user = userEvent.setup();
  let stopped = false;
  const net = mount(ready, {
    "POST /api/interventions/average": { status: 202, body: copying.average_running },
    "POST /api/interventions/status": () => ({ body: stopped ? copying.average_stopped : copying.average_running }),
    "POST /api/interventions/cancel": () => { stopped = true; return { body: copying.average_stopping }; },
  });
  await screen.findByText(/^Step 20, revision/, {}, { timeout: 5000 });
  await user.click(section().getByRole("button", { name: "Average over 50 pairs" }));
  expect(await section().findByText(/0 of 2,150 patched runs over the written pairs/)).toBeInTheDocument();
  await user.click(section().getByRole("button", { name: "Stop" }));
  expect(await section().findByText("Stopped. Nothing was kept.", {}, { timeout: 5000 })).toBeInTheDocument();
  expect(section().getByText("Stopped. Nothing was kept.")).toHaveFocus();
  expect(posts(net)).toContain("/api/interventions/cancel");
  // Polling ends with the job: no status is read after it stopped.
  const reads = posts(net).filter(path => path.endsWith("/status")).length;
  await act(() => new Promise(resolve => setTimeout(resolve, 1500)));
  expect(posts(net).filter(path => path.endsWith("/status")).length).toBe(reads);
});

it("says no average is drawn when too few written pairs pass, lists the refused ones, and still shows the probe", async () => {
  const user = userEvent.setup();
  mount(ready, {
    "POST /api/interventions/average": { status: 202, body: copying.average_ready },
    "POST /api/interventions/status": { body: copying.average_ready },
  });
  await screen.findByText(/^Step 20, revision/, {}, { timeout: 5000 });
  await user.click(section().getByRole("button", { name: "Average over 50 pairs" }));
  expect(await section().findByText(/^0 of 50 written pairs passed every check\. The lesson draws averages only from 10/)).toBeInTheDocument();
  expect(section().getByText("The 50 pairs refused, and which check each failed (each prompt starts with a newline, not shown)")).toBeInTheDocument();
  // The page says the run has not learnt the task, how it was trained against the suggestion, and why the probe still reads the letter.
  expect(section().getByText(/^This saved step has not learnt to copy/)).toHaveTextContent(
    /trained with a learning rate of 0\.003 \(the lesson suggests 0\.001\) and 20 updates \(the lesson suggests 2,000\)\..*validation loss near 2\.94.*shows nothing about how the task is done.*whether it copies or not\./);
  expect(section().getAllByText(/failed “The model gets the clean prompt right”/).length).toBeGreaterThan(0);
  expect(section().queryByRole("heading", { name: "Residual stream, averaged" })).toBeNull();
  expect(section().getByRole("heading", { name: "How well a probe reads the changed letter" })).toBeInTheDocument();
  expect(section().getByRole("heading", { name: "The control: the same probe on shuffled labels" })).toBeInTheDocument();
  expect(section().getByText(/does not show that the model uses it there/)).toBeInTheDocument();
  expect(section().getByText(/trained on the clean prompts of 1,500 written pairs \(seed 2\) and scored on 400 others \(seed 3\)/)).toBeInTheDocument();
});

it("draws the averaged maps of a run that learned to copy, with their tables and the sentences their rules allow", async () => {
  const user = userEvent.setup();
  const result = trained.average_ready.result;
  mount(result, {
    [`/api/interventions/copying?run_id=${result.source.run_id}`]: { body: { ...copying.copying_run } },
    "POST /api/interventions/average": { status: 202, body: trained.average_ready },
    "POST /api/interventions/status": { body: trained.average_ready },
  });
  await screen.findByText(/^Step 2,000, revision/, {}, { timeout: 5000 });
  await user.click(section().getByRole("button", { name: "Average over 50 pairs" }));
  const usable = result.average.usable;
  expect(await section().findByText(`${usable} of 50 written pairs passed every check; the averages below are over those ${usable}.`)).toBeInTheDocument();
  expect(section().getByRole("heading", { name: "Residual stream, averaged" })).toBeInTheDocument();
  expect(section().getByRole("heading", { name: "Heads, averaged" })).toBeInTheDocument();
  expect(section().getByText(new RegExp(`^On average over the ${usable} usable pairs, copying the residual stream restores 0\\.5 or more at after embeddings, letter 4 \\(changed\\) \\(position 4\\)`))).toBeInTheDocument();
  expect(section().getByRole("table", { name: /Residual stream, averaged: each cell is the mean restored share/ })).toBeInTheDocument();
  expect(section().getByText(/Shares do not add up|do not add/)).toBeInTheDocument();
  // A mean that prints above 1 (block 0 head 1 in this fixture) is marked and listed, as on the single-pair maps.
  const above = result.average.heads.mean!.flat().filter((value: number) => Number(value.toFixed(3)) > 1).length;
  expect(above).toBeGreaterThan(0);
  expect(section().getByText(/^▲ block 0, head 1: mean 1\.\d{3}\. ▲ marks a mean above 1/)).toBeInTheDocument();
  expect(section().getByRole("table", { name: /Heads, averaged/ })).toHaveTextContent(/1\.\d{3} ▲/);
});
