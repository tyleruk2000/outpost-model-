import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { DebuggerPanel } from "./DebuggerPanel";
import { expectEveryControlExplained } from "../../../test/explained";

const source = { runId: "0123456789ab", step: 0, revision: "a".repeat(64), confirmPrivate: true };
const pair = { primary: source, comparison: { ...source, step: 1, revision: "b".repeat(64) } };
const token = "a".repeat(32);
const checksum = "c".repeat(64);
const base = "/api/model-debugger";
const probe = { name: "tok_emb.weight", row: 0, column: 0, rows: 1, columns: 4, batch_row: 0, position: 0, layer: 0, head: 0 };
const expectedSource = { run_id: source.runId, step: source.step, expected_revision: source.revision, confirm_private: true };
const prediction = { logits: [-0.5, 0.5], probabilities: [0.2689414, 0.7310586], target: 1, target_probability: 0.7310586 };
const capture = {
  checksum,
  record: {
    version: 1, source: { run_id: source.runId, step: source.step, revision: source.revision, format: "checkpoint" },
    vocabulary: { id: "0123456789ef", type: "char", sha256: "d".repeat(64) },
    build: { vocab_size: 2, n_layer: 1, n_head: 1, n_embd: 4, block_size: 2, dropout: 0.25,
      use_position: true, use_causal_mask: true, use_residual: true, use_layer_norm: true, use_mlp: true, tie_weights: true },
    training: { seed: "71", batch_size: 1, steps: 3, learning_rate: 0.003, weight_decay: 0.1, warmup_steps: 2, grad_clip: 1,
      sampling: "random" },
    state_policy: "saved_cpu_dropout_rng", torch_version: "2.15.0", device: "cpu", intraop_threads: 1, interop_threads: 1,
    update: 1, probe,
    window: { ...probe, canonical_name: "tok_emb.weight", aliases: ["head.weight"], shape: [2, 4],
      dtype: "float32", order: "row-major" },
    prepare: {
      batch: { sampling: "random", epoch: null, stream_tokens: 6, ids_sha256: "e".repeat(64), starts: [1], inputs: [[0, 1]], targets: [[1, 0]] },
      tokens: [1, 2], displayed_row: 0, piece_ids: [0, 1, 0], pieces: ["a", "b", "a"], decoded_input_and_final_target: "aba",
    },
    embedding: { token_id: 0, feature_start: 0, token_values: [0.1], position_values: [0.2], before_dropout: [0.3], after_dropout: [0.4] },
    forward: { feature_start: 0, key_start: 0, residual_in: [0.4], residual_out: [0.23],
      attention_before_dropout: [1, 0], attention_after_dropout: [1.33333, 0] },
    prediction, loss: { mean_nats: 0.313, positions: 2, per_position: [[0.313, 0.313]] },
    gradient: { norm_before: 1.25, limit: 1, clipped: true, scale: 0.8, before: [0.5], after: [0.4] },
    optimiser: { betas: [0.9, 0.999], epsilon: 1e-8, weight_decay: 0.1, learning_rate: 0.0015, before: null,
      after: { step: 1, first: [0.04], second: [0.00016] }, arithmetic: null },
    weights: { before: [0.1], after: [0.098], delta: [-0.002], changed_cells: 1, maximum_absolute_change: 0.002 },
    evaluation: { mode: "evaluation_after", prediction, mean_nats: 0.312 },
  },
};

const response = { token, phase: "ready", capture };
const start = () => screen.getByRole("button", { name: "Capture next update" });
const stage = (title: string) => screen.getByRole("heading", { name: title });

function panel(selection: MicroscopeSelectionPair | null = pair) {
  return <MemoryRouter><MicroscopeSelectionContext.Provider value={selection}>
    <DebuggerPanel />
  </MicroscopeSelectionContext.Provider></MemoryRouter>;
}

function setup(extra: Routes = {}) {
  const fetch = fakeFetch({
    [`POST ${base}/start`]: { body: { phase: "preparing", token } },
    [`POST ${base}/status`]: { body: response },
    [`POST ${base}/cancel`]: { body: { phase: "cancelled", token } },
    ...extra,
  });
  const view = render(panel());
  return { ...view, fetch };
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
});

describe("the captured training debugger", () => {
  it("names the token behind each scored ID with the save's own vocabulary", async () => {
    const user = userEvent.setup();
    const pieces = [{ id: 0, text: "a", kind: "piece", bytes_hex: null }, { id: 1, text: " ", kind: "piece", bytes_hex: null }];
    const { fetch } = setup({ "POST /api/model-tensors/vocabulary": { body: {
      source: { run_id: source.runId, step: source.step, revision: source.revision, format: "checkpoint" }, pieces } } });
    await user.click(await screen.findByRole("button", { name: "Capture next update" }));
    await user.click(await screen.findByRole("button", { name: "Score the next token" }));
    expect(screen.getByText(/The target is ID/)).toHaveTextContent("The target is ID 1, the token “␣”. Its probability is 0.73106.");
    const bars = screen.getByRole("list", { name: "Top recorded training probabilities" });
    expect(within(bars).getAllByRole("listitem").map(item => item.textContent))
      .toEqual(["ID 1 · ␣ · target0.73106", "ID 0 · a0.26894"]);
    expect(within(bars).getByRole("meter", { name: "Probability for ID 1, token ␣" })).toBeVisible();
    const call = fetch.mock.calls.find(([url]) => url === "/api/model-tensors/vocabulary");
    expect(JSON.parse(String(call?.[1]?.body))).toEqual({ primary: expectedSource });
  });

  it("waits and reads the vocabulary again when the saved model reader is still busy", async () => {
    const user = userEvent.setup();
    const pieces = [{ id: 0, text: "a", kind: "piece", bytes_hex: null }, { id: 1, text: " ", kind: "piece", bytes_hex: null }];
    let reads = 0;
    setup({ "POST /api/model-tensors/vocabulary": () => ++reads < 3
      ? { status: 409, body: { error: { code: "model_state_busy", message: "A saved model inspection is already in progress.", hint: null } } }
      : { body: { source: { run_id: source.runId, step: source.step, revision: source.revision, format: "checkpoint" }, pieces } } });
    await user.click(await screen.findByRole("button", { name: "Capture next update" }));
    await user.click(await screen.findByRole("button", { name: "Score the next token" }, { timeout: 4_000 }));
    expect(reads).toBe(3);
    expect(screen.getByText(/The target is ID/)).toHaveTextContent("The target is ID 1, the token “␣”.");
  });

  it("keeps waiting while the server may still be within its limits: 45 seconds of work plus the child's start", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      let reads = 0;
      // About 70 seconds of "running" at one read every 350 ms: past the old 150-read budget.
      setup({ [`POST ${base}/status`]: () => ++reads < 200 ? { body: { token, phase: "running" } } : { body: response } });
      fireEvent.click(await screen.findByRole("button", { name: "Capture next update" }));
      const settled = () => screen.queryByRole("heading", { name: "Prepare the batch" })
        ?? screen.queryByText("The training capture took too long.");
      for (let step = 0; step < 1_000 && !settled(); step++) await act(() => vi.advanceTimersByTimeAsync(350));
      expect(screen.queryByText("The training capture took too long.")).toBeNull();
      expect(stage("Prepare the batch")).toBeVisible();
      expect(reads).toBe(200);
    } finally {
      vi.useRealTimers();
    }
  }, 30_000);

  it("starts on explicit action and presents nine offline frames with an unchanged checksum", async () => {
    const user = userEvent.setup();
    const { fetch } = setup();
    expect(fetch).not.toHaveBeenCalled();
    expect(screen.getByText(/uses the primary saved step 0/)).toBeVisible();
    await screen.findByRole("button", { name: "Capture next update" });
    expectEveryControlExplained();
    await user.click(await screen.findByRole("button", { name: "Capture next update" }));
    expect(await screen.findByRole("heading", { name: "Prepare the batch" })).toBeVisible();
    // The piece names are read once the capture is ready; this fake answers that read with 404.
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([`${base}/start`, `${base}/status`, "/api/model-tensors/vocabulary"]);
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual({ source: expectedSource, probe });
    await user.click(screen.getByText("Captured data and source", { exact: true }));
    expect(screen.getByText(checksum)).toBeVisible();
    const original = screen.getByLabelText("Captured frame data").textContent;

    for (const title of ["Read the embeddings", "Run the transformer", "Score the next token", "Measure the loss",
      "Backpropagate gradients", "Apply AdamW", "Compare the weights", "Check the same input"]) {
      await user.click(screen.getByRole("button", { name: "Next stage" }));
      expect(stage(title)).toBeVisible();
      if (title === "Score the next token") expect(screen.getByText(/vocabulary could not be read/)).toBeVisible();
      if (title === "Measure the loss") expect(screen.getByText(/Its loss is the negative log of that probability/))
        .toHaveTextContent("−ln(0.73106), recorded as 0.313.");
    }
    await user.click(screen.getByRole("button", { name: "Previous stage" }));
    expect(stage("Compare the weights")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Replay" }));
    expect(stage("Prepare the batch")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Pause replay" }));
    expect(fetch).toHaveBeenCalledTimes(3);
    expect(screen.getByLabelText("Captured frame data").textContent).toBe(original);
    expect(screen.getByText(checksum)).toBeVisible();
    expect(JSON.stringify(localStorage)).not.toContain(token);
    expect(JSON.stringify(sessionStorage)).not.toContain(checksum);
  });

  it("leads with the action, then with the captured evidence, and keeps every choice it was made with", async () => {
    const user = userEvent.setup();
    const moved = { ...capture, record: { ...capture.record, probe: { ...probe, position: 1 } } };
    setup({ [`POST ${base}/status`]: { body: { ...response, capture: moved } } });
    const follows = (first: Element, second: Element) =>
      Boolean(first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING);
    const requirements = screen.getByText("Choose a save that can be captured");
    expect(follows(start(), requirements)).toBe(true);
    await user.click(screen.getByText("Choose an input position and parameter window"));
    const position = screen.getByRole("spinbutton", { name: "Input position" });
    await user.clear(position);
    await user.type(position, "1");
    await user.click(start());
    const evidence = await screen.findByRole("heading", { name: "Prepare the batch" });
    const again = screen.getByRole("button", { name: "Run a new capture" });
    expect(follows(evidence, again)).toBe(true);
    expect(follows(again, screen.getByText("Choose a save that can be captured"))).toBe(true);
    expect(screen.getByRole("spinbutton", { name: "Input position" })).toHaveValue(1);
    expect(screen.getByRole("group", { name: "Follow one input" })).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Record one weight window" })).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("says indices start at 0 before the first index field", async () => {
    const user = userEvent.setup();
    setup({});
    await user.click(screen.getByText("Choose an input position and parameter window"));
    const input = within(screen.getByRole("group", { name: "Follow one input" }));
    const note = input.getByText(/Indices start at 0/);
    const first = input.getByRole("spinbutton", { name: "Batch row" });
    expect(Boolean(note.compareDocumentPosition(first) & Node.DOCUMENT_POSITION_FOLLOWING)).toBe(true);
    expect(screen.getAllByText(/Indices start at 0/)).toHaveLength(1);
  });

  it("rounds the colour scale's ends while the cell readouts keep the recorded value", async () => {
    const user = userEvent.setup();
    const long = -0.02820904739201069;
    const changed = { ...capture, record: { ...capture.record,
      weights: { ...capture.record.weights, delta: [long], maximum_absolute_change: -long } } };
    setup({ [`POST ${base}/status`]: { body: { ...response, capture: changed } } });
    await user.click(start());
    await user.click(await screen.findByRole("button", { name: "Compare the weights" }));
    const scale = screen.getAllByRole("img", { name: /^Colour scale from/ }).map(item => item.getAttribute("aria-label"));
    expect(scale.join(" ")).not.toContain("0.02820904739201069");
    expect(scale).toContain("Colour scale from -0.028209 to 0.028209");
    await user.click(screen.getByText("Exact weight cells"));
    expect(screen.getByRole("table", { name: "Weights before and after the update" })).toHaveTextContent(String(long));
  });

  it("cancels an old request on a changed selection and discards its late frames", async () => {
    const user = userEvent.setup();
    let respond!: (result: { body: typeof response }) => void;
    const pending = new Promise<{ body: typeof response }>(resolve => { respond = resolve; });
    let oldSignal: AbortSignal | null | undefined;
    const { fetch, rerender } = setup({
      [`POST ${base}/status`]: init => { oldSignal = init?.signal; return pending; },
    });
    await user.click(start());
    await waitFor(() => expect(oldSignal).toBeDefined());
    rerender(panel({ primary: { ...source, confirmPrivate: false, step: 2, revision: "f".repeat(64) } }));
    expect(oldSignal?.aborted).toBe(true);
    await act(() => respond({ body: response }));
    await waitFor(() => expect(fetch.mock.calls.map(([url]) => url))
      .toEqual([`${base}/start`, `${base}/status`, `${base}/cancel`]));
    expect(JSON.parse(String(fetch.mock.calls[2]?.[1]?.body))).toEqual({ source: expectedSource, token });
    expect(start()).toBeVisible();
    expect(screen.queryByRole("heading", { name: "Prepare the batch" })).not.toBeInTheDocument();
  });

  it("cancels the acknowledged old capture when its start receipt arrives after disposal", async () => {
    const user = userEvent.setup();
    let respond!: (result: { body: { phase: string; token: string } }) => void;
    const pending = new Promise<{ body: { phase: string; token: string } }>(resolve => { respond = resolve; });
    const { fetch, rerender } = setup({ [`POST ${base}/start`]: () => pending });
    await user.click(start());
    rerender(panel(null));
    await act(() => respond({ body: { phase: "preparing", token } }));
    await waitFor(() => expect(fetch.mock.calls.map(([url]) => url)).toEqual([`${base}/start`, `${base}/cancel`]));
    expect(screen.queryByRole("heading", { name: "Prepare the batch" })).not.toBeInTheDocument();
  });
});
