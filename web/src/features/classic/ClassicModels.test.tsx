import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { holdFrames } from "../../test/frames";
import { renderWithApp } from "../../test/render";
import { ClassicModels } from "./ClassicModels";
import { treePath, type ClusterResult, type FitResult, type TreeNode } from "./api";

const modelId = "a".repeat(32);
const split = { text_sha256: "d".repeat(64), ids_sha256: "e".repeat(64), tokens: 50 };
const evidence = { dataset_id: "123456abcdef", tokeniser_id: "abcdef123456", dataset_fingerprint: "1".repeat(64), tokeniser_sha256: "2".repeat(64), splits: { train: split, val: split } };
const countModel = { id: modelId, dataset_id: evidence.dataset_id, tokeniser_id: evidence.tokeniser_id, dataset_name: "Hen story", dataset_private: false,
  input_evidence: evidence, tokeniser_type: "char", token_location_id: "local", order: 2, alpha: 1, vocab_size: 30, training_tokens: 50, contexts: 4, pairs: 6, fit_seconds: 0.004, saved_bytes: 1234 };
const limits = { max_train_rows: 50000, held_rows: 128, max_rounds: 200, max_boost_depth: 4, learning_rate: 0.1, max_tree_depth: 6, max_k: 8, curve_max_k: 12, max_cluster_rows: 8192, min_timing_runs: 8 };
const held = (log_loss: number, accuracy: number) => ({ log_loss, accuracy, true_yes: 1, false_yes: 0, true_no: 2, false_no: 1 });
const leaf = (index: number, depth: number, rows: number, positives: number, value: number): TreeNode =>
  ({ index, depth, rows, positives, value, feature: null, threshold: null, left: null, right: null, gain: 0 });
// A depth-1 tree on "pieces since the last word start" (feature 0), cut at 2.5.
const tree: TreeNode[] = [{ index: 0, depth: 0, rows: 10, positives: 3, value: 4 / 12, feature: 0, threshold: 2.5, left: 1, right: 2, gain: 1.5 },
  leaf(1, 1, 6, 0, 1 / 8), leaf(2, 1, 4, 3, 4 / 6)];
const rows = [
  { position: 1, previous_piece: "t", piece_before_that: null, next_piece: "h", features: [1, 1, 0, 1, 0], target: 0 as const },
  { position: 2, previous_piece: "h", piece_before_that: "t", next_piece: "e", features: [2, 1, 0, 1, 0], target: 0 as const },
  { position: 3, previous_piece: "e", piece_before_that: "h", next_piece: " ", features: [3, 1, 0, 1, 0], target: 1 as const },
  { position: 4, previous_piece: " ", piece_before_that: "e", next_piece: "c", features: [1, 1, 1, 0, 0], target: 0 as const },
];
const weights = [0.8, 0, -0.5, 0.1, 0.3], mean = [2, 1, 0.25, 0.75, 0], scale = [1, 1, 0.5, 0.5, 1], bias = -1;
const score = (f: number[]) => bias + f.reduce((s, v, i) => s + weights[i]! * (v - mean[i]!) / scale[i]!, 0);
const fit: FitResult = {
  model_id: modelId, dataset_id: evidence.dataset_id, dataset_name: "Hen story", tokeniser_type: "char", vocab_size: 30, reference: null,
  features: ["since_word_start", "previous_length", "previous_starts_word", "previous_ends_letter", "previous_ends_punctuation"].map((name, i) =>
    ({ name, label: ["Tokens since the last word start", "Characters in the previous token", "Previous token starts a word", "Previous token ends in a letter", "Previous token ends in punctuation"][i]! })),
  word_start_ids: 2,
  table: { train_tokens: 11, val_tokens: 5, train_rows: 10, train_capped: false, max_train_rows: 50000, held_rows: 4, train_yes: 3, held_yes: 1, preview: rows },
  held_rows: rows,
  baseline: { ...held(0.61, 0.75), share: 0.3, log_odds: Math.log(0.3 / 0.7) },
  logistic: { mean, scale, weights, bias, losses: [Math.log(2), 0.6, 0.5], fit_seconds: 0.002, train_log_loss: 0.5, held: held(0.45, 0.75),
    held_scores: rows.map(r => score(r.features)), stored_numbers: 16 },
  trees: [1, 2, 3].map(depth => ({ depth, nodes: tree, fit_seconds: 0.001, train_log_loss: 0.4, held: held(0.42, 0.75), stored_numbers: 4 })),
  boosting: { rounds: 2, depth: 1, learning_rate: 0.1, base_score: Math.log(0.3 / 0.7), trees: [tree.map(n => ({ ...n, value: n.feature === null ? (n.index === 1 ? -1 : 2) : 0 })), tree],
    train_losses: [0.61, 0.55, 0.5], held_losses: [0.62, 0.57, 0.58], fit_seconds: 0.01, held: held(0.58, 0.75), held_scores: [0, 0, 0, 0], stored_numbers: 9 },
  compare: { ngram: { order: 2, history: 1, held: held(0.7, 0.5), held_yes: [0.1, 0.2, 0.3, 0.4], fit_seconds: 0.004, stored_numbers: 10 }, gpt: null },
};
const clusters: ClusterResult = {
  run_id: "111111111111", step: 120, rows: 3, width: 32, untrained: null, untrained_missing: "This run did not keep its step 0 weights.",
  trained: { curve: [{ k: 2, inertia: 4 }, { k: 3, inertia: 0 }], k: 2, inertia: 4, iterations: 2, projection_share: 0.8, initial_ids: [0, 2],
    clusters: [{ index: 0, size: 2, pieces: [{ id: 0, text: " ", distance: 0.1 }, { id: 1, text: ".", distance: 0.2 }] }, { index: 1, size: 1, pieces: [{ id: 2, text: "e", distance: 0 }] }],
    points: [{ id: 0, text: " ", x: 0, y: 0, cluster: 0 }, { id: 1, text: ".", x: 1, y: 0, cluster: 0 }, { id: 2, text: "e", x: 5, y: 5, cluster: 1 }],
    centres: [{ x: 0.5, y: 0 }, { x: 5, y: 5 }] },
};
const gptRun = { id: "111111111111", kind: "gpt", status: "finished", steps_available: [0, 120], checkpoints: [0, 120], config: { dataset_id: "x", tokeniser_id: "y" } };
const sources = Object.fromEntries(["classic_table", "classic_logistic", "classic_tree", "classic_boosting", "classic_ngram_word_start", "classic_kmeans", "classic_linear"]
  .map(name => ["/api/source/" + name, { body: { name, title: name, file: "server/modellab/classic/table.py", start_line: 1, code: "x = 1" } }]));

function mount(routes: Replies = {}, path = "/classic") {
  const net = fakeFetch({ ...sources, "/api/classic/limits": { body: limits }, "/api/ngram/models": { body: { models: [countModel], limits: {} } },
    "/api/runs?read_only=true": { body: [] }, ...routes });
  renderWithApp(<Routes><Route path="/classic/:view?" element={<ClassicModels />} /></Routes>, { path });
  return net;
}

it("says in its first lines which saved work each view reads, linking the N-gram lab (lab-sf8.2)", async () => {
  mount();
  const lede = (await screen.findByText(/^Logistic regression, decision trees/)).closest("p")!;
  expect(within(lede).getByRole("link", { name: "N-gram lab" })).toHaveAttribute("href", "/ngram");
  expect(lede).toHaveTextContent("a trained GPT’s embedding rows, or your runs’ timings");
});

it("shows the loading state while the saved count models are read", async () => {
  mount({ "/api/ngram/models": () => new Promise(() => undefined) });
  expect(await screen.findByText("Loading saved count models…")).toBeInTheDocument();
});

it("invites the person to fit a count model first when there is none", async () => {
  mount({ "/api/ngram/models": { body: { models: [], limits: {} } } });
  expect(await screen.findByText("No saved count model yet")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open the N-gram lab" })).toHaveAttribute("href", "/ngram");
});

it("shows the error state with a retry when the models cannot be read", async () => {
  mount({ "/api/ngram/models": { status: 500, body: { error: { code: "broken", message: "The catalogue is unreadable.", hint: "Try again." } } } });
  expect(await screen.findByText("The catalogue is unreadable.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("fits, then follows one held-back row through every model with the real arithmetic", async () => {
  const user = userEvent.setup();
  let posted: unknown;
  const net = mount({
    "POST /api/classic/fit": init => { posted = JSON.parse(String(init?.body)); return { body: { job_id: "j1" } }; },
    "/api/classic/jobs/j1": { body: { state: "completed", stage: "gpt", done: 0, total: 0, elapsed_seconds: 0.5, result: fit } },
  });
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  expect(posted).toEqual({ model_id: modelId, boost_rounds: 50, boost_depth: 3, reference: null });
  expect(await screen.findByRole("heading", { name: /1\. The table every model learns from/ })).toBeInTheDocument();
  expect(screen.getByText("Finished in 0.50 s on this computer.")).toBeInTheDocument();
  // The default row is the first held-back yes: position 3, "e" then a space.
  const picker = screen.getByRole("combobox", { name: "Held-back row" });
  expect(picker).toHaveValue("2");
  const expected = score(rows[2]!.features);
  expect(screen.getByText(/The server computed the same score/)).toHaveTextContent(`= ${Number(expected.toPrecision(4))}.`);
  // Down the tree: 3 > 2.5, so "no, go right" to the leaf with (3 + 1) ÷ (4 + 2).
  const walk = screen.getByRole("heading", { name: "Worked example: position 3" }).nextElementSibling!;
  expect(walk).toHaveTextContent("This row’s value is 3: no, go right.");
  expect(walk).toHaveTextContent("(3 + 1) ÷ (4 + 2) = 66.7%");
  expect(treePath(tree, rows[2]!.features)).toEqual([0, 2]);
  // Boosting round 1: before = base score; leaf 2 holds 2, so after = base + 0.1 × 2.
  const base = Math.log(0.3 / 0.7);
  expect(screen.getByText(/Tree 1 moved held-back position 3/)).toHaveTextContent(`= ${Number((base + 0.2).toPrecision(4))}`);
  // Every model is in the comparison, scored on the same rows.
  const table = screen.getByRole("table", { name: "Comparison of every model" });
  for (const name of ["Training share only", "Logistic regression", "Decision tree, depth 3", "Gradient boosting, 2 trees", "N-gram (bigram)"])
    expect(within(table).getByRole("rowheader", { name })).toBeInTheDocument();
  await user.selectOptions(picker, "0");
  expect(screen.getByRole("heading", { name: "Worked example: position 1" })).toBeInTheDocument();
  expectEveryControlExplained();
  expect(net.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1);
});

it("walks the drawn tree by keyboard, focusing and selecting each box", async () => {
  const user = userEvent.setup();
  mount({
    "POST /api/classic/fit": { body: { job_id: "j1" } },
    "/api/classic/jobs/j1": { body: { state: "completed", stage: "gpt", done: 0, total: 0, elapsed_seconds: 0.5, result: fit } },
  });
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  const outline = await screen.findByRole("tree", { name: "Decision tree of depth 3, as an outline" });
  const items = within(outline).getAllByRole("treeitem");
  items[0]!.focus();
  await user.keyboard("{ArrowDown}");
  await waitFor(() => expect(within(outline).getAllByRole("treeitem")[1]).toHaveFocus());
  expect(within(outline).getAllByRole("treeitem")[1]).toHaveAttribute("aria-selected", "true");
  expect(screen.getByText(/A leaf: 0 of its 6 training rows were yes/)).toBeInTheDocument();
  await user.keyboard("{ArrowLeft}");
  await waitFor(() => expect(within(outline).getAllByRole("treeitem")[0]).toHaveFocus());
  expect(screen.getByText(/lowered the training log loss of its 10 rows by 1.5 nats/)).toBeInTheDocument();
  await user.selectOptions(screen.getByRole("combobox", { name: "Tree depth" }), "1");
  expect(screen.getByRole("tree", { name: "Decision tree of depth 1, as an outline" })).toBeInTheDocument();
});

it("moves focus along the outline without waiting for a frame", async () => {
  // A focus move that waits for the next frame can race the redraw on a slow machine; this
  // holds every frame, so focus must follow the selection as soon as it is drawn.
  const user = userEvent.setup();
  mount({
    "POST /api/classic/fit": { body: { job_id: "j1" } },
    "/api/classic/jobs/j1": { body: { state: "completed", stage: "gpt", done: 0, total: 0, elapsed_seconds: 0.5, result: fit } },
  });
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  const outline = await screen.findByRole("tree", { name: "Decision tree of depth 3, as an outline" });
  const frames = holdFrames();
  try {
    within(outline).getAllByRole("treeitem")[0]!.focus();
    await user.keyboard("{End}");
    const last = within(outline).getAllByRole("treeitem").at(-1)!;
    await waitFor(() => expect(last).toHaveAttribute("aria-selected", "true"));
    expect(last).toHaveFocus();
    frames.run();
    expect(last).toHaveFocus();
  } finally { frames.release(); }
});

it("does not pull focus back to the outline after a key that leaves the selection where it was", async () => {
  // Home on the first box selects what is already selected, so nothing is drawn again; a focus
  // move kept waiting for that redraw would fire on the next unrelated one, such as a new depth.
  const user = userEvent.setup();
  mount({
    "POST /api/classic/fit": { body: { job_id: "j1" } },
    "/api/classic/jobs/j1": { body: { state: "completed", stage: "gpt", done: 0, total: 0, elapsed_seconds: 0.5, result: fit } },
  });
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  const outline = await screen.findByRole("tree", { name: "Decision tree of depth 3, as an outline" });
  within(outline).getAllByRole("treeitem")[0]!.focus();
  await user.keyboard("{Home}");
  expect(within(outline).getAllByRole("treeitem")[0]).toHaveFocus();
  const depth = screen.getByRole("combobox", { name: "Tree depth" });
  depth.focus();
  await user.selectOptions(depth, "1");
  expect(await screen.findByRole("tree", { name: "Decision tree of depth 1, as an outline" })).toBeInTheDocument();
  expect(depth).toHaveFocus();
});

it("shows a failed fit as an error with its hint", async () => {
  const user = userEvent.setup();
  mount({
    "POST /api/classic/fit": { body: { job_id: "j2" } },
    "/api/classic/jobs/j2": { body: { state: "failed", stage: "checking", done: 0, total: 0, elapsed_seconds: 0.1,
      error: { code: "input_evidence_mismatch", message: "The original tokeniser has changed.", hint: "Fit a new count model." } } },
  });
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  expect(await screen.findByText("The original tokeniser has changed.")).toBeInTheDocument();
  expect(screen.getByText("Fit a new count model.")).toBeInTheDocument();
});

it("clusters: shows the empty state when no GPT has a saved step", async () => {
  mount({}, "/classic/clusters");
  expect(await screen.findByText("No saved GPT step yet")).toBeInTheDocument();
});

it("clusters: groups the chosen step and says why there is no step 0 picture", async () => {
  const user = userEvent.setup();
  let posted: unknown;
  mount({ "/api/runs?read_only=true": { body: [gptRun] },
    "POST /api/classic/clusters": init => { posted = JSON.parse(String(init?.body)); return { body: { job_id: "c1" } }; },
    "/api/classic/jobs/c1": { body: { state: "completed", stage: "clustering", done: 0, total: 0, elapsed_seconds: 0.2, result: clusters } } }, "/classic/clusters");
  await user.click(await screen.findByRole("button", { name: "Group the embedding rows" }));
  expect(posted).toEqual({ run_id: "111111111111", step: 120, k: 4 });
  expect(await screen.findByText(/This run did not keep its step 0 weights/)).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /3 tokens drawn as dots coloured by their cluster/ })).toBeInTheDocument();
  expect(screen.getByText("Cluster 1").closest("li")).toHaveTextContent("2 tokens");
  expectEveryControlExplained();
});

it("timings: says how many more runs are needed, then shows the fit with held-back runs", async () => {
  mount({ "/api/classic/timings": { body: { runs: [], skipped: [], device: null, min_runs: 8, fit: null } } }, "/classic/timings");
  expect(await screen.findByText("0 of 8 runs needed")).toBeInTheDocument();
});

it("timings: draws measured against predicted and names the held-back miss", async () => {
  const runs = Array.from({ length: 8 }, (_, i) => ({ run_id: `${i}`.repeat(12), created_at: `2026-12-0${i + 1}`, steps_timed: 10, parameters: 1000 * (i + 1),
    tokens_per_batch: 64, device: "cpu", ms_per_step: 2 + i, held_back: i % 4 === 3, predicted_ms: 2 + i + 0.5 }));
  mount({ "/api/classic/timings": { body: { runs, skipped: [], device: "cpu", min_runs: 8,
    fit: { bias: 1.5, weights: [1000, 0], fit_runs: 6, held_runs: 2, held_mean_absolute_ms: 0.5, held_mean_only_ms: 2.25 } } } }, "/classic/timings");
  expect(await screen.findByRole("img", { name: /8 runs: measured against predicted/ })).toBeInTheDocument();
  expect(screen.getByText(/missed by 0.5 ms on average; always guessing the fitted runs’ mean would have missed by 2.25 ms/)).toBeInTheDocument();
  expect(screen.getAllByText("held back")).toHaveLength(2);
});

it("timings: shows an error with a retry when the runs cannot be read", async () => {
  mount({ "/api/classic/timings": { status: 500, body: { error: { code: "broken", message: "Runs are unreadable.", hint: "Try again." } } } }, "/classic/timings");
  expect(await screen.findByText("Runs are unreadable.")).toBeInTheDocument();
});

it("opens with the count model, GPT and step named in the address", async () => {
  const user = userEvent.setup();
  let posted: unknown;
  const run = { ...gptRun, config: { dataset_id: evidence.dataset_id, tokeniser_id: evidence.tokeniser_id, input_evidence: evidence } };
  mount({ "/api/runs?read_only=true": { body: [run] },
    "POST /api/classic/fit": init => { posted = JSON.parse(String(init?.body)); return { body: { job_id: "j3" } }; },
    "/api/classic/jobs/j3": () => new Promise(() => undefined) }, `/classic?model=${modelId}&run=111111111111&step=0`);
  await user.click(await screen.findByRole("button", { name: "Build the table and fit" }));
  expect(posted).toEqual({ model_id: modelId, boost_rounds: 50, boost_depth: 3, reference: { run_id: "111111111111", step: 0 } });
  expect(screen.getByRole("button", { name: "Stop fitting" })).toBeInTheDocument();
});
