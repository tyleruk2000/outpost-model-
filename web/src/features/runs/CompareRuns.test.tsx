import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { A, B, compareLosses, compareRoutes, compareRun, tinyConfig, trainedOn } from "./compareFixtures";
import { RunsScreen } from "./RunsScreen";
import { catalogueFixture } from "../microscope/architecture/architectureFixtures";

function Where() {
  const location = useLocation();
  return <p data-testid="where">{`${location.pathname}${location.search}`}</p>;
}

function renderAt(path: string) {
  return renderWithApp(
    <>
      <Routes>
        <Route path="/runs/*" element={<RunsScreen />} />
      </Routes>
      <Where />
    </>,
    { path },
  );
}

const never = () => new Promise<Response>(() => undefined);

describe("Runs list: selecting runs to compare", () => {
  beforeEach(() => fakeEventSource());

  it("shows each run's queue place, experiment, disk and a checkbox, and compares the chosen ones", async () => {
    const runs = [
      compareRun(A, { experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "baseline" } }),
      compareRun(B, { status: "queued", queue_position: 2, disk_bytes: 431_000, experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "variant" } }),
      compareRun("cccccc333333", { disk_bytes: null }),
    ];
    fakeFetch(compareRoutes(runs));
    renderAt("/runs");
    const rowB = (await screen.findByRole("link", { name: B })).closest("tr") as HTMLElement;
    expect(rowB).toHaveTextContent("Queued");
    expect(rowB).toHaveTextContent("second in the queue");
    expect(rowB).toHaveTextContent("431 kB");
    expect(within(rowB).getByRole("link", { name: /Attention only \(no MLP\)/ })).toHaveAttribute("href", "/experiments/e0e0e0e0e0e0");
    expect(rowB).toHaveTextContent("variant");
    const rowA = screen.getByRole("link", { name: A }).closest("tr") as HTMLElement;
    expect(rowA).toHaveTextContent("4.2 MB");
    expect(screen.getByRole("link", { name: "cccccc333333" }).closest("tr")).toHaveTextContent("not measured");

    const compare = screen.getByRole("button", { name: "Compare selected" });
    expect(compare).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare ${A}` }));
    expect(compare).toBeDisabled();
    expect(screen.getByText(/Choose at least two runs/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare ${B}` }));
    expect(compare).toBeEnabled();
    await userEvent.click(compare);
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/compare?ids=${A},${B}`);
  });
});

describe("Runs list on a phone", () => {
  beforeEach(() => fakeEventSource());
  afterEach(() => vi.unstubAllGlobals());

  it("shows each run as a stacked item with its figures named, and compares the chosen ones oldest first", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === "(max-width: 48rem)", addEventListener: () => undefined, removeEventListener: () => undefined }));
    fakeEventSource();
    const older = compareRun(A, { created_at: "2026-11-28T10:00:00+00:00", experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "baseline" } });
    const newer = compareRun(B, { created_at: "2026-11-28T11:00:00+00:00", status: "queued", queue_position: 1 });
    fakeFetch(compareRoutes([newer, older]));
    renderAt("/runs");
    const list = await screen.findByRole("list", { name: "Training runs" });
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    const first = items[0] as HTMLElement;
    expect(within(first).getByRole("link", { name: B })).toHaveAttribute("href", `/runs/${B}`);
    expect(first).toHaveTextContent("next in the queue");
    expect(within(first).getByText("Disk").nextElementSibling).toHaveTextContent("4.2 MB");
    expect(within(first).getByText("Last validation loss").nextElementSibling).toHaveTextContent("1.900");
    expect(within(items[1] as HTMLElement).getByRole("link", { name: /Attention only \(no MLP\)/ })).toHaveAttribute("href", "/experiments/e0e0e0e0e0e0");
    await userEvent.click(within(first).getByRole("checkbox", { name: `Compare ${B}` }));
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare ${A}` }));
    await userEvent.click(screen.getByRole("button", { name: "Compare selected" }));
    // Oldest first: the baseline before the run made after it, whatever order they were ticked in.
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/compare?ids=${A},${B}`);
  });
});

describe("Compare runs", () => {
  beforeEach(() => fakeEventSource());

  it.each(["mixed", "encoder only"])("routes %s run comparisons to same-encoder evaluation before fetching losses", async (choice) => {
    const fetch = fakeFetch(compareRoutes([
      compareRun(A, choice === "mixed" ? {} : { kind: "embedding", checkpoints: [0, 12] }),
      compareRun(B, { kind: "embedding", checkpoints: [0, 24] }),
    ]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(await screen.findByRole("link", { name: `Evaluate this encoder · ${B.slice(0, 6)}` }))
      .toHaveAttribute("href", `/embeddings/evaluate?run=${B}&step=24`);
    expect(screen.queryByRole("region", { name: "Loss" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.every(([input]) => !String(input).endsWith("/losses"))).toBe(true);
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
  });

  it("says it is loading", () => {
    fakeFetch(compareRoutes(undefined, { [`/api/runs/${A}`]: never }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(screen.getByText("Loading the runs…")).toBeInTheDocument();
  });

  it("asks for two runs when fewer are given", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A}`);
    expect(await screen.findByRole("heading", { name: "Choose two or more runs" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "trackio" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Choose runs" })).toHaveAttribute("href", "/runs");
  });

  it("shows the server's error for a run that is not there", async () => {
    fakeFetch(
      compareRoutes(undefined, {
        [`/api/runs/${B}`]: { status: 404, body: { error: { code: "run_not_found", message: `There is no run ${B}.`, hint: "Choose a run from the list." } } },
      }),
    );
    renderAt(`/runs/compare?ids=${A},${B}`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(`There is no run ${B}.`);
    expect(alert).toHaveTextContent("Choose a run from the list.");
  });

  it("asks for the losses, never the metrics", async () => {
    const fetch = fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(document.querySelectorAll("path[data-series]")).toHaveLength(4));
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    const paths = fetch.mock.calls.map(([input]) => String(input));
    expect(paths).toContain(`/api/runs/${A}/losses`);
    expect(paths.some((path) => path.includes("/metrics"))).toBe(false);
  });

  it("draws one training and one validation series per run, by step or by tokens seen", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(loss.querySelectorAll("path[data-series]")).toHaveLength(4));
    const names = [...loss.querySelectorAll("path[data-series]")].map((path) => path.getAttribute("data-series"));
    // Both runs trained on the same text: they are named by their short ids, and the name they share is given once.
    expect(names).toEqual(["Run aaaaaa training", "Run aaaaaa validation", "Run bbbbbb training", "Run bbbbbb validation"]);
    expect(screen.getByText("Every run here trained on Built-in sample, so each is named by its short id.")).toBeVisible();
    // The legend is the text alternative: every series with its last value.
    expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("Run bbbbbb validation 2.3 at step 500");
    await userEvent.click(within(loss).getByRole("radio", { name: "Tokens seen" }));
    expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("Run bbbbbb validation 2.3 at tokens seen 1,024,000");
    expect(within(loss).getByText(/same next-token targets on the same text/)).toBeVisible();
    const help = within(loss).getByRole("button", { name: "Help with comparing loss" });
    await userEvent.click(help);
    expect(within(loss).getByText(/changes only the horizontal axis/)).toBeVisible();
    expect(within(loss).getByRole("radio", { name: "Tokens seen" })).toBeChecked();
  });

  it("lists the final losses, speed and peak memory, saying when a run recorded none", async () => {
    fakeFetch(compareRoutes([compareRun(A), compareRun(B, { hardware_summary: null })]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const table = await screen.findByRole("table", { name: "Final losses and speed" });
    const rowA = within(table).getByRole("rowheader", { name: /aaaaaa/ }).closest("tr") as HTMLElement;
    await waitFor(() => expect(rowA).toHaveTextContent("1.900"));
    expect(rowA).toHaveTextContent("1.800");
    expect(rowA).toHaveTextContent("41,234 tokens/s");
    expect(rowA).toHaveTextContent("512 MB");
    expect(rowA).toHaveTextContent("no GPU used");
    const rowB = within(table).getByRole("rowheader", { name: /bbbbbb/ }).closest("tr") as HTMLElement;
    expect(rowB).toHaveTextContent("2.300");
    expect(within(rowB).getAllByText("not recorded")).toHaveLength(3);
  });

  it("lists only the settings that differ, in the form's words", async () => {
    const variant = compareRun(B, { config: { ...tinyConfig, learning_rate: 0.05, use_mlp: false } });
    fakeFetch(compareRoutes([compareRun(A), variant]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const table = await screen.findByRole("table", { name: "Settings that differ" });
    await waitFor(() => expect(within(table).getAllByRole("row")).toHaveLength(3));
    expect(screen.getAllByRole("region", { name: "Settings that differ" })).toHaveLength(1);
    expect(within(table).getByRole("rowheader", { name: "Learning rate" }).closest("tr")).toHaveTextContent("0.0030.05");
    expect(within(table).getByRole("rowheader", { name: "No MLP" }).closest("tr")).toHaveTextContent("offon");
    expect(within(table).queryByRole("rowheader", { name: "Layers" })).not.toBeInTheDocument();
  });

  it("says when every setting is the same", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(await screen.findByText(/Every setting is the same/)).toBeInTheDocument();
  });

  it("warns when the runs trained on different data", async () => {
    const other = compareRun(B, { config: { ...tinyConfig, trained_on: trainedOn({ dataset_fingerprint: "e".repeat(64) }) } });
    fakeFetch(compareRoutes([compareRun(A), other]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const warning = await screen.findByRole("note", { name: "Before you compare" });
    expect(warning).toHaveTextContent(/trained on different data/);
    const table = screen.getByRole("table", { name: "Settings that differ" });
    expect(within(table).getByRole("rowheader", { name: "Dataset fingerprint" })).toBeInTheDocument();
  });

  it("names each run in full when they trained on differently named data, the tokeniser from the list", async () => {
    const other = compareRun(B, { config: { ...tinyConfig, tokeniser_id: "t1", trained_on: trainedOn({ dataset_name: "Notes" }) } });
    fakeFetch(compareRoutes([compareRun(A, { config: { ...tinyConfig, tokeniser_id: "t1" } }), other], {
      "/api/tokenisers": { body: [{ id: "t1", type: "bpe", vocab_size: 300, dataset_id: "d1", status: "ready", created_at: "", error: null }] },
    }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const table = await screen.findByRole("table", { name: "Final losses and speed" });
    expect(await within(table).findByRole("rowheader", { name: "Notes · byte-pair tokeniser · bbbbbb" })).toBeInTheDocument();
    expect(within(table).getByRole("rowheader", { name: "Built-in sample · byte-pair tokeniser · aaaaaa" })).toBeInTheDocument();
    expect(screen.queryByText(/Every run here trained on/)).not.toBeInTheDocument();
  });

  it("does not invent generation settings for historical comparison samples", async () => {
    fakeFetch(compareRoutes([compareRun(A), compareRun(B, { config: { ...tinyConfig, block_size: 16 } })]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const samples = await screen.findByRole("region", { name: "Samples" });
    expect(samples).toHaveTextContent("The comparison records do not include generation settings for these samples.");
    expect(samples).toHaveTextContent("The same written prompt can produce different token IDs or fit different context lengths.");
    expect(samples).not.toHaveTextContent("200 tokens");
    expect(samples).not.toHaveTextContent("only because their models do");
    const links = within(samples).getAllByRole("link", { name: "Open run details" });
    expect(links.map(link => link.getAttribute("href"))).toEqual([`/runs/${A}#samples`, `/runs/${B}#samples`]);
  });

  it("shows the samples side by side at the nearest matching evaluations", async () => {
    const losses = compareLosses(2.3, "teh cta");
    losses.evals = losses.evals.map((row) => (row.step === 250 ? { ...row, step: 240, sample: "teh cta at 240" } : row));
    fakeFetch(compareRoutes(undefined, { [`/api/runs/${B}/losses`]: { body: losses } }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const samples = await screen.findByRole("region", { name: "Samples" });
    await waitFor(() => expect(samples).toHaveTextContent("the cat at 500"));
    expect(samples).toHaveTextContent("teh cta at 500");
    const slider = within(samples).getByRole("slider", { name: "Evaluation step" });
    // The steps of either run's evaluations: 50, 100, 240, 250 and 500.
    fireEvent.change(slider, { target: { value: "3" } });
    expect(samples).toHaveTextContent("the cat at 250");
    expect(samples).toHaveTextContent("teh cta at 240");
    expect(samples).toHaveTextContent("step 240");
  });

  it("adds a live evaluation to a training run's losses", async () => {
    const running = compareRun(B, { status: "running", step: 250, hardware_summary: null });
    const partial = compareLosses(2.3, "teh cta");
    partial.evals = partial.evals.slice(0, 3);
    fakeFetch(compareRoutes([compareRun(A), running], { [`/api/runs/${B}/losses`]: { body: partial } }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent(/bbbbbb validation [\d.]+ at step 250/));
    act(() =>
      eventSources[0]?.emit({ type: "run.eval", run_id: B, step: 300, train_loss: 2.4, val_loss: 2.5, sample: "live", layers: [] }),
    );
    await waitFor(() => expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("bbbbbb validation 2.5 at step 300"));
  });
});

describe("Compare the selected saved models", () => {
  beforeEach(() => fakeEventSource());

  it("keeps both questions visible when a GPT and a retrieval encoder are selected", async () => {
    const requests = fakeFetch(compareRoutes([
      compareRun(A, { checkpoints: [0, 12], snapshots: [] }),
      compareRun(B, { kind: "embedding", checkpoints: [0, 24], snapshots: [] }),
    ]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const lesson = await screen.findByRole("region", { name: "Compare saved models" });
    expect(within(lesson).getByText(/predicts the next token/i)).toBeVisible();
    expect(within(lesson).getByText(/ranks passages for a question/i)).toBeVisible();
    expect(within(lesson).getByText(/different tasks.*separate evidence/i)).toBeVisible();
    expect(within(within(lesson).getByRole("region", { name: "Model A" })).getByRole("option", { name: "Step 0 · starting weights" })).toBeInTheDocument();
    expect(within(lesson).getByRole("link", { name: /Evaluate this encoder/ })).toHaveAttribute("href", `/embeddings/evaluate?run=${B}&step=24`);
    expect(requests.mock.calls.every(([, init]) => init?.method !== "POST")).toBe(true);
  });


  it("describes the shared retrieval task of two encoders without opening either runtime", async () => {
    const requests = fakeFetch(compareRoutes([
      compareRun(A, { kind: "embedding", checkpoints: [0, 12], snapshots: [] }),
      compareRun(B, { kind: "minilm", checkpoints: [0, 24], snapshots: [] }),
    ]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const lesson = await screen.findByRole("region", { name: "Compare saved models" });
    expect(within(lesson).getByText(/Both models rank passages.*candidate passages and relevance grades match/)).toBeVisible();
    expect(within(lesson).queryByText(/Different tasks need separate evidence/)).not.toBeInTheDocument();
    expect(within(lesson).getAllByRole("link", { name: /Evaluate this encoder/ })).toHaveLength(2);
    expect(requests.mock.calls.every(([path, init]) => init?.method !== "POST" && !String(path).includes("/minilm/"))).toBe(true);
  });

  it("waits for both private choices and shows exactly the verified saved sources", async () => {
    const user = userEvent.setup();
    const source = catalogueFixture({ n_embd: 36, tie_weights: true }).manifest;
    const record = { ...tinyConfig, trained_on: trainedOn({ dataset_private: true }) };
    const requests = fakeFetch(compareRoutes([
      compareRun(A, { config: record, checkpoints: [0, 12], snapshots: [] }),
      compareRun(B, { config: record, checkpoints: [0, 24], snapshots: [] }),
    ], {
      [`POST /api/runs/${A}/model-state`]: { body: { ...source, run_id: A, step: 0 } },
      [`POST /api/runs/${B}/model-state`]: { body: { ...source, run_id: B, step: 24, revision: "e".repeat(64) } },
    }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const panel = await screen.findByRole("region", { name: "Compare saved models" });
    const first = within(panel).getByRole("region", { name: "Model A" });
    const second = within(panel).getByRole("region", { name: "Model B" });
    await user.selectOptions(within(first).getByRole("combobox", { name: "Saved step for A" }), "0");
    const verify = within(panel).getByRole("button", { name: "Verify saved GPT models" });
    expect(verify).toBeDisabled();
    await user.click(within(first).getByRole("checkbox", { name: "Use this private model" }));
    expect(verify).toBeDisabled();
    expect(requests.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
    await user.click(within(second).getByRole("checkbox", { name: "Use this private model" }));
    await user.click(verify);
    expect(await within(first).findByText(source.revision)).toBeVisible();
    expect(await within(second).findByText("e".repeat(64))).toBeVisible();
    expectEveryControlExplained();
    const posts = requests.mock.calls.filter(([, init]) => init?.method === "POST")
      .map(([url, init]) => [url, JSON.parse(String(init?.body))]);
    expect(posts).toEqual([
      [`/api/runs/${A}/model-state`, { step: 0, format: "checkpoint", confirm_private: true }],
      [`/api/runs/${B}/model-state`, { step: 24, format: "checkpoint", confirm_private: true }],
    ]);
    await user.click(within(second).getByRole("checkbox", { name: "Use this private model" }));
    expect(within(panel).queryByText(source.revision)).not.toBeInTheDocument();
    expect(verify).toBeDisabled();
    await user.click(within(second).getByRole("checkbox", { name: "Use this private model" }));
    expect(verify).toBeEnabled();
    expect(within(panel).queryByText(source.revision)).not.toBeInTheDocument();
    expect(requests.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(2);
  });
  it("uses separate loss charts for different sampled evaluation populations", async () => {
    const second = compareRun(B, { config: { ...tinyConfig, seed: 29 } });
    fakeFetch(compareRoutes([compareRun(A), second]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    expect(within(loss).getByText(/the runs used different sampled windows/i)).toBeVisible();
    expect(within(loss).getAllByRole("list", { name: "Latest values" })).toHaveLength(2);
  });
});

it.each([true, false])("requires an explicit shared text check and verifies candidate alignment (same vocabulary %s)", async match => {
  fakeEventSource();
  const user = userEvent.setup();
  const manifest = catalogueFixture().manifest;
  const first = { ...manifest, run_id: A, step: 250 };
  const second = { ...manifest, run_id: B, step: 500, revision: "e".repeat(64),
    tokeniser: { ...manifest.tokeniser, sha256: (match ? "b" : "c").repeat(64) } };
  const observed: unknown[] = [];
  const piece = { id: 1, text: "r", kind: "piece", bytes_hex: null };
  const fetch = fakeFetch(compareRoutes([
    compareRun(A, { checkpoints: [0, 250] }), compareRun(B),
  ], {
    [`POST /api/runs/${A}/model-state`]: { body: first },
    [`POST /api/runs/${B}/model-state`]: { body: second },
    "POST /api/model-prompt/observe": init => {
      const body = JSON.parse(String(init?.body));
      observed.push(body);
      const source = body.primary.run_id === A ? first : second;
      const p = source === first ? 0.1 : 0.3;
      return { body: {
        version: 1, mode: "cpu_eval_uncached", dtype: "float32",
        input: { kind: "text", ids: [1], pieces: [piece], first: 0, total: 1, position: 0, absolute_position: 0, inspector_crop: 0 },
        primary: { source, embedding: { token: [1], position: null, combined: [1] },
          evidence: { kind: "prediction", top: [piece], logits: [1, 2], probabilities: [1 - p, p] } },
        comparison: null, candidates: { ids: [1], pieces: [piece], primary_omitted_mass: 1 - p, comparison_omitted_mass: null },
      } };
    },
  }));
  renderAt(`/runs/compare?ids=${A},${B}`);
  await user.click(await screen.findByRole("button", { name: "Verify saved GPT models" }));
  const response = await screen.findByRole("region", { name: "Compare responses to one input" });
  expect(observed).toEqual([]);
  await user.type(within(response).getByRole("textbox", { name: "Text for both models" }), "r");
  expect(observed).toEqual([]);
  await user.click(within(response).getByRole("button", { name: "Compare this input" }));
  await within(response).findByRole("region", { name: "Response B" });
  expect(observed).toMatchObject([
    { primary: { run_id: A, expected_revision: first.revision, step: 250, format: "checkpoint" }, input: { kind: "text", text: "r" } },
    { primary: { run_id: B, expected_revision: second.revision, step: 500, format: "checkpoint" }, input: { kind: "text", text: "r" } },
  ]);
  const alignment = within(response).queryByRole("table", { name: "Chances for the same vocabulary IDs" });
  if (match) expect(alignment).toHaveTextContent(/10%.*30%.*20/);
  else {
    expect(alignment).not.toBeInTheDocument();
    expect(within(response).getByText(/each vocabulary defines its own token IDs/i)).toBeVisible();
  }
  expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/generate"))).toBe(false);
});

it("explains a matched held-back target and preserves the loss when its probability underflows", async () => {
  fakeEventSource();
  const user = userEvent.setup();
  const manifest = catalogueFixture().manifest;
  const first = { ...manifest, run_id: A, step: 500 };
  const second = { ...manifest, run_id: B, step: 500, revision: "e".repeat(64) };
  const identity = (selected: typeof first, nats: number) => ({
    source: { run_id: selected.run_id, step: selected.step, format: selected.format, revision: selected.revision },
    dataset_id: "dddddddddddd", dataset_fingerprint: "f".repeat(64), mean_nats_per_target: nats,
  });
  const target = { id: 1, text: "r", kind: "piece", bytes_hex: null };
  const other = { ...target, id: 0, text: "a" };
  fakeFetch(compareRoutes(undefined, {
    [`POST /api/runs/${A}/model-state`]: { body: first },
    [`POST /api/runs/${B}/model-state`]: { body: second },
    "POST /api/model-prompt/score-matched": { body: {
      version: 1, mode: "cpu_eval_uncached", dtype: "float32", metric: "nats_per_target",
      primary: identity(first, 1000), comparison: identity(second, Math.LN2), prefix: [other, target],
      population: { split: "validation", text_sha256: "a".repeat(64), ids_sha256: "b".repeat(64),
        tokeniser_sha256: manifest.tokeniser.sha256, target_ids_sha256: "c".repeat(64), first_index: 1, targets: 1, max_history: 8 },
      examples: [{ index: 1, history: 1, target, primary_loss: 1000, comparison_loss: Math.LN2 }],
    } },
  }));
  renderAt(`/runs/compare?ids=${A},${B}`);
  await user.click(await screen.findByRole("button", { name: "Verify saved GPT models" }));
  const validation = await screen.findByRole("region", { name: "Check the same held-back targets" });
  await user.click(within(validation).getByRole("button", { name: "Score the matched validation prefix" }));
  expect(await within(validation).findByText(/received only the earlier tokens/)).toBeVisible();
  const flowA = within(validation).getByRole("figure", { name: "Follow target 1 through model A" });
  const flowB = within(validation).getByRole("figure", { name: "Follow target 1 through model B" });
  expect(within(flowA).getByText("a chance below display precision")).toBeVisible();
  expect(within(flowA).getByText("1000 nats")).toBeVisible();
  expect(within(flowB).getByText("50%")).toBeVisible();
  expect(within(flowB).getByText("0.693147 nats")).toBeVisible();
  expect(within(flowB).getByText("Chance assigned to r, ID 1.")).toBeVisible();
  expect(within(validation).getByRole("link", { name: /Read how loss measures/ })).toBeVisible();
});

describe("Comparing runs made here only", () => {
  beforeEach(() => fakeEventSource());

  // Pinned on 21 December 2026, before comparisons learned runs on other machines: a
  // comparison of local runs must stay exactly as it was (ids React makes are replaced,
  // since they follow the shape of the component tree, not what is shown).
  it.each([
    ["two finished runs", [compareRun(A), compareRun(B)]],
    ["a run without a hardware summary and different settings", [compareRun(A), compareRun(B, { hardware_summary: null, config: { ...tinyConfig, seed: 3 } })]],
  ])("renders %s exactly as before", async (name, runs) => {
    const fetch = fakeFetch(compareRoutes(runs));
    renderAt(`/runs/compare?ids=${A},${B}`);
    await screen.findByRole("table", { name: "Final losses and speed" });
    await waitFor(() => expect(document.querySelectorAll("path[data-series]").length).toBeGreaterThan(0));
    await waitFor(() => expect(screen.queryAllByText(/^Loading/)).toHaveLength(0));
    const html = document.body.innerHTML.replace(/«r[0-9a-z]+»|:r[0-9a-z]+:|_r_[0-9a-z]+_/g, "«id»");
    await expect(html).toMatchFileSnapshot(`./__snapshots__/CompareRuns.local.${name.replace(/\W+/g, "-")}.html`);
    expect(fetch.mock.calls.some(([input]) => String(input).includes("/api/fleet/"))).toBe(false);
  });
});

// ---------------------------------------------------------------- runs on other machines

const MACHINE = "ab".repeat(16);
const REMOTE = "0123456789ab";
const REMOTE_KEY = `m:${MACHINE}:${REMOTE}`;
const HEARD = 1_766_300_000;

function environment(overrides: Record<string, unknown> = {}) {
  return { lab_version: "0.1.0+658a1609", torch_version: "2.9.1", python_version: "3.13.1", operating_system: "Darwin", machine: "arm64",
    recorded_at: "2026-12-21T08:00:00+00:00", devices: ["cpu", "mps"], threads: 5, ...overrides };
}

function comparedRun(key: string, overrides: Record<string, unknown> = {}) {
  const remote = key.startsWith("m:");
  return {
    key, where: remote ? "machine" : "here", run_id: remote ? REMOTE : key, kind: "gpt", status: "finished", step: 14, total_steps: 14,
    machine: remote ? { id: MACHINE, name: "Desk", removed: false, heard_at: HEARD, checked_at: HEARD, lab_version_now: "0.1.0+658a1609" } : null,
    private: false, settings: { seed: 0, n_layer: 2, device: "auto" }, data: { train: "1".repeat(64), validation: "2".repeat(64), tokeniser: "3".repeat(64) },
    environment: environment(), summary: { peak_rss_bytes: 512_000_000, peak_gpu_bytes: null, mean_tokens_per_s: 41_234, duration_s: 2, device: "cpu" },
    device: "cpu", final_val_loss: 2.3,
    rows: { steps: 14, evals: 2, set_aside: 0, complete: true, damaged: false, capped: false, diverged: false },
    measures: { mean_tokens_per_s: 41_234.5, median_tokens_per_s_after_warmup: 45_000, steps_after_warmup: 4, step_time_to_target: 0.239, target_reached_at_step: 14 },
    evals: remote ? [{ step: 7, train_loss: 2.6, val_loss: 2.5, sample: "remote at 7" }, { step: 14, train_loss: 2.2, val_loss: 2.3, sample: "remote at 14" }] : null,
    evals_thinned: false, tokens_per_step: 2048,
    ...overrides,
  };
}

function fleetAnswer(overrides: Record<string, unknown> = {}, runs = [comparedRun(A), comparedRun(REMOTE_KEY)]) {
  return {
    runs, warmup_steps: 10, target: { value: 2.3, default: 2.3, chosen: false },
    like_for_like: { settings_checked: ["n_layer", "seed"], settings_differ: [], same_settings: true, data_checked: ["train", "validation", "tokeniser"], same_data: true },
    losses: [{ run: REMOTE_KEY, against: A, steps_compared: 14, evals_compared: 2, identical: true, first_difference: null, largest_difference: null, differing: 0 }],
    versions: { state: "same", values: ["0.1.0+658a1609", "0.1.0+658a1609"] },
    devices: { values: ["cpu", "cpu"], same_kind: true },
    reasons: [],
    ...overrides,
  };
}

const comparePath = (ids: string, target?: string) => `/api/fleet/compare?${new URLSearchParams(target ? { ids, target } : { ids })}`;

function fleetRoutes(answer: unknown = fleetAnswer(), extra = {}) {
  return compareRoutes(undefined, {
    [comparePath(`${A},${REMOTE_KEY}`)]: { body: answer },
    "/api/fleet/machines": { body: [] },
    ...extra,
  });
}

describe("Comparing a run here with a run on another machine", () => {
  beforeEach(() => fakeEventSource());

  it("shows where each run trained, with every remote value labelled as that machine's report", async () => {
    const fetch = fakeFetch(fleetRoutes());
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const where = await screen.findByRole("table", { name: /Where each run trained/ });
    for (const column of ["Machine", "Device used", "CPU threads", "Lab version", "PyTorch"]) {
      expect(within(where).getByRole("columnheader", { name: column })).toBeInTheDocument();
    }
    const remote = within(where).getByRole("link", { name: "Desk · 012345" }).closest("tr") as HTMLElement;
    expect(remote).toHaveTextContent(/reported by Desk at/);
    expect(within(where).getByRole("link", { name: "Desk · 012345" })).toHaveAttribute("href", `/machines/${MACHINE}/runs/${REMOTE}`);
    expect(remote).toHaveTextContent("0.1.0+658a1609");
    const local = within(where).getByRole("link", { name: "aaaaaa" }).closest("tr") as HTMLElement;
    expect(local).toHaveTextContent("This lab");
    expect(local).not.toHaveTextContent(/reported by/);
    const speed = screen.getByRole("table", { name: /Speed and memory/ });
    expect(within(speed).getByRole("link", { name: "Desk · 012345" }).closest("tr")).toHaveTextContent(/reported by Desk at/);
    expect(within(speed).getAllByText("41,235 tokens/s")).toHaveLength(2);
    expect(within(speed).getAllByText("0.239 s")).toHaveLength(2);
    expect(screen.getByText("Every run recorded the same lab version, with the commit its code came from.")).toBeInTheDocument();
    // Read from this lab only; the only fleet request is the comparison itself.
    const fleet = fetch.mock.calls.map(([input]) => String(input)).filter((path) => path.includes("/api/fleet/"));
    expect(fleet.every((path) => path.startsWith("/api/fleet/compare?"))).toBe(true);
    expectEveryControlExplained();
  });

  it("says exactly what was checked equal and that the losses are identical", async () => {
    fakeFetch(fleetRoutes());
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const like = await screen.findByRole("region", { name: "Like for like?" });
    expect(like).toHaveTextContent("Yes, as far as the runs recorded.");
    expect(like).toHaveTextContent("the 2 settings the runs trained with (n_layer, seed), the seed among them");
    expect(like).toHaveTextContent("hashes of the training text, the validation text and the tokeniser");
    const loss = await screen.findByRole("region", { name: "Loss" });
    expect(loss).toHaveTextContent("At all 14 steps both recorded, Desk · 012345 and aaaaaa have the same training-batch loss, and the same validation loss at all 2 evaluations, to the last digit recorded.");
    await waitFor(() => expect(loss.querySelectorAll("path[data-series]")).toHaveLength(4));
    expect([...loss.querySelectorAll("path[data-series]")].map((path) => path.getAttribute("data-series")))
      .toEqual(["aaaaaa training", "aaaaaa validation", "Desk · 012345 training", "Desk · 012345 validation"]);
  });

  it("says from which step the losses differ, by how much, and offers causes without asserting one", async () => {
    const differ = fleetAnswer({
      losses: [{ run: REMOTE_KEY, against: A, steps_compared: 14, evals_compared: 2, identical: false,
        first_difference: { step: 3, what: "training batch", values: [3.1234567, 3.1234571], difference: 4e-7 }, largest_difference: 0.00213, differing: 9 }],
    }, [comparedRun(A), comparedRun(REMOTE_KEY, { device: "mps", environment: environment({ torch_version: "2.8.0", threads: 4 }) })]);
    fakeFetch(fleetRoutes(differ));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    expect(loss).toHaveTextContent("The first step both recorded at which they differ is step 3: the training batch loss of Desk · 012345 is 3.1234571 and of aaaaaa 3.1234567, a difference of 0.0000004.");
    expect(loss).toHaveTextContent("The largest difference at any step both recorded is 0.00213 (9 of 16 matched values differ).");
    expect(loss).toHaveTextContent("Possible causes, not measured here");
    expect(loss).toHaveTextContent("the device: cpu and mps");
    expect(loss).toHaveTextContent("PyTorch 2.9.1 and 2.8.0");
    expect(loss).toHaveTextContent("the number of CPU threads: 5 and 4");
    expect(loss).not.toHaveTextContent(/faster|slower|learns better/);
  });

  it("does not compare memory across kinds of device, and never names a faster machine", async () => {
    const answer = fleetAnswer({ devices: { values: ["cpu", "mps"], same_kind: false } },
      [comparedRun(A), comparedRun(REMOTE_KEY, { device: "mps", summary: { peak_rss_bytes: 900_000_000, peak_gpu_bytes: 70_000_000, mean_tokens_per_s: 9, duration_s: 1, device: "mps" } })]);
    fakeFetch(fleetRoutes(answer));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const speed = await screen.findByRole("region", { name: "Speed and memory" });
    expect(speed).toHaveTextContent("Peak memory: not comparable: different kinds of memory. The runs used cpu and mps");
    expect(document.body).not.toHaveTextContent(/faster|slower/i);
  });

  it("says lab versions differ only when both name a commit, and that it cannot tell otherwise", async () => {
    fakeFetch(fleetRoutes(fleetAnswer({ versions: { state: "differ", values: ["0.1.0+658a1609", "0.1.0+41c5934f"] } })));
    const { unmount } = renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(await screen.findByText(/Lab versions differ: the training code may differ/)).toBeInTheDocument();
    unmount();
    fakeFetch(fleetRoutes(fleetAnswer({ versions: { state: "unknown", values: ["0.1.0+658a1609", "0.1.0"] } },
      [comparedRun(A), comparedRun(REMOTE_KEY, { environment: environment({ lab_version: "0.1.0" }) })])));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(await screen.findByText(/Whether these labs ran the same code cannot be told: Desk · 012345 recorded its lab/)).toBeInTheDocument();
    expect(screen.queryByText(/Lab versions differ/)).not.toBeInTheDocument();
  });

  it("asks for the comparison again with a typed target loss", async () => {
    const chosen = fleetAnswer({ target: { value: 2.5, default: 2.3, chosen: true } });
    const fetch = fakeFetch(fleetRoutes(undefined, { [comparePath(`${A},${REMOTE_KEY}`, "2.5")]: { body: chosen } }));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const input = await screen.findByRole("spinbutton", { name: "Target validation loss" });
    expect(input).toHaveAttribute("placeholder", "2.300");
    expect(screen.getByRole("columnheader", { name: "Training-step time to reach 2.300" })).toBeInTheDocument();
    await userEvent.type(input, "2.5");
    expect(await screen.findByRole("columnheader", { name: "Training-step time to reach 2.500" })).toBeInTheDocument();
    expect(fetch.mock.calls.map(([path]) => String(path))).toContain(comparePath(`${A},${REMOTE_KEY}`, "2.5"));
    await userEvent.clear(input);
    await userEvent.type(input, "-1");
    expect(screen.getByRole("alert")).toHaveTextContent("Type a loss above 0");
  });

  it("offers neither saved-model comparison nor training by hand, and says why in one sentence", async () => {
    const fetch = fakeFetch(fleetRoutes());
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(await screen.findByText(/the weights of a run on another machine stay on that machine/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Verify saved GPT models" })).not.toBeInTheDocument();
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([path]) => String(path).includes(REMOTE) && !String(path).startsWith("/api/fleet/compare"))).toBe(false);
  });

  it("says why the runs are not like for like instead of comparing their speed", async () => {
    const answer = fleetAnswer({
      like_for_like: { settings_checked: ["n_layer", "seed"], settings_differ: ["seed"], same_settings: false, same_data: true },
      reasons: [{ code: "still_training", run: REMOTE_KEY }, { code: "copy_capped", run: REMOTE_KEY }, { code: "different_settings", run: null }],
    }, [comparedRun(A), comparedRun(REMOTE_KEY, { status: "running", settings: { seed: 1, n_layer: 2 } })]);
    fakeFetch(fleetRoutes(answer));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const like = await screen.findByRole("region", { name: "Like for like?" });
    expect(like).toHaveTextContent("Not yet.");
    expect(like).toHaveTextContent("Desk · 012345 was still training or waiting (as last fetched from Desk), so its numbers will change. Open its page to fetch the rest.");
    expect(like).toHaveTextContent("The copy of Desk · 012345 is full (a copy keeps at most 200,000 rows of each kind). The rest stays on Desk.");
    expect(like).toHaveTextContent("The runs were trained with different settings (seed)");
    expect(screen.queryByRole("table", { name: /Speed and memory/ })).not.toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Speed and memory" })).toHaveTextContent("Not compared until the runs are like for like");
    expect(screen.queryByText(/Identical losses/)).not.toBeInTheDocument();
    const settings = screen.getByRole("table", { name: "Settings that differ" });
    expect(within(settings).getByRole("rowheader", { name: "Seed" }).closest("tr")).toHaveTextContent("01");
  });

  it("has its own words for a copy this lab no longer keeps, naming the machine", async () => {
    fakeFetch(fleetRoutes(undefined, {
      [comparePath(`${A},${REMOTE_KEY}`)]: { status: 404, body: { error: { code: "fleet_remote_run_unknown", entry: REMOTE_KEY, message: "This lab has no record.", hint: "Refresh." } } },
      "/api/fleet/machines": { body: [{ machine: MACHINE, name: "Desk" }] },
    }));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(await screen.findByRole("heading", { name: "No copy of that run here" })).toBeInTheDocument();
    expect(await screen.findByText(/keeps no copy of run 0123456789ab from the machine Desk: the copy was forgotten here, or the run was never sent from this lab/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Choose runs" })).toHaveAttribute("href", "/runs");
  });

  it("says it is loading, and shows the lab's error", async () => {
    fakeFetch(fleetRoutes(undefined, { [comparePath(`${A},${REMOTE_KEY}`)]: never }));
    const { unmount } = renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(screen.getByText("Reading the runs and the copies kept here…")).toBeInTheDocument();
    unmount();
    fakeFetch(fleetRoutes(undefined, { [comparePath(`${A},${REMOTE_KEY}`)]: { status: 409, body: { error: { code: "unsafe_fleet_store", message: "The lab could not safely open its record of machines.", hint: "chmod" } } } }));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    expect(await screen.findByRole("alert")).toHaveTextContent("The lab could not safely open its record of machines.");
  });

  it.each([
    ["not a run id", `${A},nonsense`, "not a run"],
    ["an upper-case machine", `${A},m:${MACHINE.toUpperCase()}:${REMOTE}`, "not a run"],
    ["a run part too short", `${A},m:${MACHINE}:${REMOTE.slice(1)}`, "not a run"],
    ["nine runs, one on a machine", [...Array.from({ length: 8 }, (_, index) => index.toString(16).padStart(12, "0")), REMOTE_KEY].join(","), "at most 8 are compared at once"],
  ])("refuses an address with %s, in words, and asks for nothing", async (_, ids, words) => {
    const fetch = fakeFetch(fleetRoutes());
    renderAt(`/runs/compare?ids=${encodeURIComponent(ids)}`);
    expect(await screen.findByRole("alert")).toHaveTextContent(words);
    expect(fetch.mock.calls.some(([path]) => String(path).startsWith("/api/runs/") || String(path).startsWith("/api/fleet/compare"))).toBe(false);
  });

  it("shows a hostile copy's text as text, and unusable numbers as not recorded", async () => {
    const hostile = comparedRun(REMOTE_KEY, {
      machine: { id: MACHINE, name: "Desk‮gnp.exe", removed: true, heard_at: HEARD, checked_at: HEARD, lab_version_now: null },
      environment: environment({ torch_version: "<b>2.9</b>", threads: "NaN" }),
      measures: { mean_tokens_per_s: 1e300, median_tokens_per_s_after_warmup: "Infinity", steps_after_warmup: -3, step_time_to_target: null, target_reached_at_step: null },
      evals: [{ step: 7, train_loss: 2.6, val_loss: 2.5, sample: "<img src=x onerror=alert(1)>" }, { step: -1, train_loss: "NaN", val_loss: 1e300, sample: 4 }],
      summary: { peak_rss_bytes: -5, peak_gpu_bytes: 1.5, mean_tokens_per_s: "1", duration_s: null, device: "cpu" },
    });
    fakeFetch(fleetRoutes(fleetAnswer({}, [comparedRun(A), hostile])));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const where = await screen.findByRole("table", { name: /Where each run trained/ });
    expect(within(where).getByRole("link", { name: "Deskgnp.exe · 012345" })).toBeInTheDocument();
    expect(where).toHaveTextContent("removed from this lab; the copy stays");
    expect(where).toHaveTextContent("<b>2.9</b>");
    expect(document.querySelector("img")).toBeNull();
    const speed = screen.getByRole("table", { name: /Speed and memory/ });
    const row = within(speed).getByRole("link", { name: "Deskgnp.exe · 012345" }).closest("tr") as HTMLElement;
    expect(within(row).getAllByText("not recorded").length).toBeGreaterThanOrEqual(2);
    // 14 steps were recorded, so an unusable median is not recorded, not "fewer than 11 steps".
    expect(row).not.toHaveTextContent("fewer than 11 steps");
    const samples = await screen.findByRole("region", { name: "Samples" });
    expect(samples).toHaveTextContent("<img src=x onerror=alert(1)>");
    expect(document.body.innerHTML).not.toMatch(/NaN|Infinity/);
  });

  it("says a run has fewer than 11 steps only when it has", async () => {
    const short = comparedRun(REMOTE_KEY, {
      rows: { steps: 8, evals: 1, set_aside: 0, complete: true, damaged: false, capped: false, diverged: false },
      measures: { mean_tokens_per_s: 41_234.5, median_tokens_per_s_after_warmup: null, steps_after_warmup: 0, step_time_to_target: 0.2, target_reached_at_step: 8 },
    });
    const untimed = comparedRun(A, { measures: { mean_tokens_per_s: null, median_tokens_per_s_after_warmup: null, steps_after_warmup: 3, step_time_to_target: null, target_reached_at_step: 14 } });
    fakeFetch(fleetRoutes(fleetAnswer({}, [untimed, short])));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    const speed = await screen.findByRole("table", { name: /Speed and memory/ });
    expect(within(speed).getByRole("link", { name: "Desk · 012345" }).closest("tr")).toHaveTextContent("fewer than 11 steps");
    const here = within(speed).getByRole("link", { name: "aaaaaa" }).closest("tr") as HTMLElement;
    expect(here).not.toHaveTextContent("fewer than 11 steps");
    expect(within(here).getAllByText("not recorded").length).toBeGreaterThanOrEqual(2);
  });

  it("draws runs on one chart when they drew the same windows, even with another learning rate", async () => {
    const answer = fleetAnswer({
      like_for_like: { settings_checked: ["learning_rate", "seed"], settings_differ: ["learning_rate"], same_settings: false, same_data: true },
      reasons: [{ code: "different_settings", run: null }],
    }, [comparedRun(A, { settings: { seed: 0, batch_size: 32, block_size: 64, learning_rate: 0.003 } }),
      comparedRun(REMOTE_KEY, { settings: { seed: 0, batch_size: 32, block_size: 64, learning_rate: 0.01 } })]);
    fakeFetch(fleetRoutes(answer));
    const { unmount } = renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    let loss = await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(loss.querySelectorAll("path[data-series]")).toHaveLength(4));
    expect(within(loss).getAllByRole("list", { name: "Latest values" })).toHaveLength(1);
    expect(loss).not.toHaveTextContent(/different sampled windows/);
    unmount();
    const seeds = fleetAnswer({
      like_for_like: { settings_checked: ["seed"], settings_differ: ["seed"], same_settings: false, same_data: true },
      reasons: [{ code: "different_settings", run: null }],
    }, [comparedRun(A, { settings: { seed: 0, batch_size: 32, block_size: 64 } }), comparedRun(REMOTE_KEY, { settings: { seed: 1, batch_size: 32, block_size: 64 } })]);
    fakeFetch(fleetRoutes(seeds));
    renderAt(`/runs/compare?ids=${A},${REMOTE_KEY}`);
    loss = await screen.findByRole("region", { name: "Loss" });
    expect(await within(loss).findByText(/different sampled windows/)).toBeInTheDocument();
    expect(within(loss).getAllByRole("list", { name: "Latest values" })).toHaveLength(2);
  });
});
