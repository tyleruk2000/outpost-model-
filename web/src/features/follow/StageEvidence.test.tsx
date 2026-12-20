import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { ArithmeticReadout } from "./ArithmeticReadout";
import { expectEveryControlExplained } from "../../test/explained";
import { PredictionChange } from "./PredictionReadout";
import { StageEvidence } from "./StageEvidence";
import { StagePayloadFlow } from "./StagePayloadFlow";
import type { Lesson } from "./session";

const tokeniser = { id: "dictionary", type: "char", sha256: "saved-digest" } as const;
const source = { run_id: "run", step: 0, revision: "revision", format: "checkpoint" } as const;
const architecture = {
  vocab_size: 5, block_size: 16, n_embd: 8, n_head: 2, head_size: 4, n_layer: 2, dropout: 0,
  use_position: true, use_causal_mask: true, use_residual: true, use_layer_norm: true, use_mlp: true,
  tie_weights: true, parameter_count: 1928, parameter_bytes: 7712,
};
const pieces = [{ id: 0, text: "�", kind: "unknown", bytes_hex: null },
  { id: 1, text: "a", kind: "piece", bytes_hex: null }, { id: 2, text: " ", kind: "piece", bytes_hex: null },
  { id: 3, text: "\n", kind: "piece", bytes_hex: null }, { id: 4, text: "z", kind: "piece", bytes_hex: null }] as const;
const windowPieces = [pieces[1], pieces[2], pieces[1]];
const lesson: Lesson = {
  observation: {
    selection: { runId: source.run_id, step: source.step, revision: source.revision, confirmPrivate: false }, raw: "",
    manifest: { ...source, kind: "gpt", file_bytes: 8600, architecture, tokeniser, capabilities: [],
      settings: { seed: 1, batch_size: 1, steps: 32, learning_rate: 0.003, weight_decay: 0.1, warmup_steps: 0, grad_clip: 1, sampling: "random" } },
  },
  targets: {
    source, tokeniser, mode: "stream_window", split: "train", dataset: null, saved_shape: [1, 2], shown_shape: [1, 2], stream_tokens: 10,
    rows: [{ batch_row: null, stream_start: 4, column: 0, inputs: [1, 2], targets: [2, 1], ids: [1, 2, 1], pieces: windowPieces, decoded_text: "a a" }],
    mask: { enabled: true, input_positions: 2, positions: [0, 1], visible_counts: [1, 2], cells: [[true, false], [true, true]] },
    excerpt: null, next_batch: { status: "not_requested", update: null, sampling: null, epoch: null, reason: null },
  },
  stage: 0, position: 0, row: 0, layer: 0, head: 0, depth: "beginner", expires: Infinity, access: 0,
};

// One query client per test, kept across rerenders, so the vocabulary read is made once.
let client = testQueryClient();
afterEach(() => { client = testQueryClient(); vi.unstubAllGlobals(); });

function evidence(value: Lesson) {
  return <QueryClientProvider client={client}><MemoryRouter><StageEvidence lesson={value} /></MemoryRouter></QueryClientProvider>;
}

const vocabularyUrl = "/api/tokenisers/dictionary/vocab?with_revision=true";
const savedVocabulary = { revision: "saved-digest", tokens: pieces.map(({ id, text }) => ({ id, text })) };

function promptAt(position: number, build = architecture): NonNullable<Lesson["prompt"]> {
  return { version: 1, mode: "cpu_eval_uncached", dtype: "float32", comparison: null, candidates: null,
    input: { kind: "ids", ids: [1, 2], pieces: [pieces[1], pieces[2]], first: 0, total: 2, position,
      absolute_position: position, inspector_crop: 0 },
    primary: { source: { ...source, architecture: build, tokeniser },
      embedding: { token: [0.125, -0.75, 0, 0, 0, 0, 0, 0], position: build.use_position ? [0.25, 1.25, 0, 0, 0, 0, 0, 0] : null,
        combined: build.use_position ? [0.375, 0.5, 0, 0, 0, 0, 0, 0] : [0.125, -0.75, 0, 0, 0, 0, 0, 0] },
      evidence: { kind: "prediction", logits: [-3, -2, -1, 0, 2], probabilities: [0.006, 0.015, 0.04, 0.112, 0.827], top: [...pieces] } },
  };
}

function lastPositionCapture(width: 1 | 2, useCausalMask = false): NonNullable<Lesson["capture"]> {
  const position = width - 1;
  const row = lesson.targets.rows[0]!;
  const inputs = row.inputs.slice(0, width), targets = row.targets.slice(0, width);
  const prediction = { logits: [-3, -2, -1, 0, 2], probabilities: [0.006, 0.015, 0.04, 0.112, 0.827],
    target: targets[position]!, target_probability: width === 1 ? 0.04 : 0.015 };
  const probe = { name: "tok_emb.weight", rows: 1, columns: 1, row: inputs[position]!, column: 0, batch_row: 0, position, layer: 0, head: 0 };
  return { checksum: "c".repeat(64), record: {
    version: 1, chosen_window: { version: 1, start: 4, width }, source, vocabulary: tokeniser,
    build: { ...architecture, use_causal_mask: useCausalMask },
    training: { ...lesson.observation.manifest.settings, seed: "1" },
    device: "cpu", torch_version: "2.15", intraop_threads: 1, interop_threads: 1, state_policy: "dropout_disabled", update: 1,
    probe, window: { ...probe, canonical_name: probe.name, aliases: [], shape: [5, 8], dtype: "float32", order: "row-major" },
    prepare: { batch: { sampling: "random", epoch: null, stream_tokens: 10, ids_sha256: "e".repeat(64), starts: [4], inputs: [inputs], targets: [targets] },
      tokens: [1, width], displayed_row: 0, piece_ids: row.ids.slice(0, width + 1), pieces: row.pieces.slice(0, width + 1).map(piece => piece.text),
      decoded_input_and_final_target: row.decoded_text.slice(0, width + 1) },
    embedding: { token_id: inputs[position]!, feature_start: 0, token_values: [0.1], position_values: [0.2], before_dropout: [0.3], after_dropout: [0.3] },
    forward: { feature_start: 0, key_start: 0, residual_in: [0.3], residual_out: [0.23], attention_before_dropout: [1], attention_after_dropout: [1] },
    prediction, loss: { mean_nats: width === 1 ? 3.22 : 3.71, positions: width, per_position: [[3.22, 4.2].slice(0, width)] },
    gradient: { norm_before: 0.5, limit: 1, clipped: false, scale: 1, before: [0.5], after: [0.5] },
    optimiser: { betas: [0.9, 0.999], epsilon: 1e-8, weight_decay: 0.1, learning_rate: 0.003, before: null, after: null, arithmetic: null },
    weights: { before: [0.1], after: [0.098], delta: [-0.002], changed_cells: 1, maximum_absolute_change: 0.002 },
    evaluation: { mode: "evaluation_after", prediction, mean_nats: 3.65 },
  } };
}

it("names the source dataset, keeping its short id beside the name", () => {
  const dataset = { id: "29cdd6428fcb", current_fingerprint: null, recorded_fingerprint: "f", current_text_sha256: "t",
    recorded_text_sha256: "t", split_text_match: true, stream_ids_sha256: null };
  render(<QueryClientProvider client={client}><MemoryRouter><StageEvidence lesson={{ ...lesson, targets: { ...lesson.targets, dataset } }} datasetName="Review hen story" /></MemoryRouter></QueryClientProvider>);
  expect(screen.getByText("Review hen story")).toBeVisible();
  expect(screen.getByText("29cdd6")).toBeVisible();
  expect(screen.queryByText("29cdd6428fcb")).not.toBeInTheDocument();
  // The stream offset in words: four tokens of the training split come before this window.
  expect(screen.getByText(/This window starts 4 tokens into the training split\. The training split is saved as one long stream of token IDs/)).toBeVisible();
  expect(screen.queryByText(/token offset/)).not.toBeInTheDocument();
});

it("says a window at the very start of the training split starts at its first token, with no count to explain", () => {
  const rows = lesson.targets.rows.map(row => ({ ...row, stream_start: 0 }));
  render(<MemoryRouter><StageEvidence lesson={{ ...lesson, targets: { ...lesson.targets, rows } }} /></MemoryRouter>);
  expect(screen.getByText("This window starts at the first token of the training split.")).toBeVisible();
  expect(screen.queryByText(/this counts the tokens before the window/)).not.toBeInTheDocument();
});

it("shows a repeated token once in the dictionary and twice in the sequence", () => {
  const { rerender } = render(evidence({ ...lesson, stage: 2 }));
  expect(within(screen.getByRole("list", { name: "Saved example tokens" })).getAllByRole("listitem")).toHaveLength(3);
  const dictionary = screen.getByRole("table", { name: "Dictionary entries used here" });
  expect(within(dictionary).getAllByRole("row")).toHaveLength(3);
  expect(within(dictionary).getByRole("row", { name: "1 a 2" })).toBeInTheDocument();
  rerender(evidence({ ...lesson, stage: 3 }));
  const sequence = screen.getByRole("table", { name: "Stored token sequence" });
  expect(within(sequence).getByRole("row", { name: "2 a 1 Final target" })).toBeInTheDocument();
});

it("shows the saved architecture's repeated processing, shortcuts and shared weights", () => {
  render(evidence({ ...lesson, stage: 5, depth: "technical" }));
  const flow = screen.getByRole("figure", { name: "Saved model architecture" });
  expect(within(flow).getByText("2 Transformer blocks")).toBeInTheDocument();
  expect(within(flow).getByText("2 heads × 4 values")).toBeInTheDocument();
  expect(within(flow).getAllByText("Add incoming rows")).toHaveLength(2);
  expect(within(flow).getByText("Reuses token embedding weights")).toBeInTheDocument();
  expect(within(flow).getByText("2 positions × 5 scores")).toBeInTheDocument();
  expect(within(screen.getByRole("table", { name: "Saved weight shapes" })).getByRole("row", { name: /Position embedding 16 × 8/ })).toBeInTheDocument();
});

it("labels the real next-token target and pairs raw scores with measured chances", () => {
  fakeFetch({ [vocabularyUrl]: { body: savedVocabulary } });
  render(evidence({ ...lesson, stage: 11, prompt: promptAt(0) }));
  const table = screen.getByRole("table", { name: "Next-token probabilities" });
  // Changed on purpose: a space is named in words, as the Tiny update story names it.
  const target = within(table).getByRole("row", { name: /ID 2.*space.*Target.*-1.*4\.0%/ });
  expect(within(target).getByText("space")).toBeInTheDocument();
  expect(screen.getByText(/compare all 5 scores/i)).toBeInTheDocument();
});

it("follows a keyboard-selected feature into the matching token-plus-position calculation", async () => {
  const value = { ...lesson, stage: 6, position: 1, prompt: promptAt(1) };
  const { rerender } = render(evidence(value));
  const reading = () => within(screen.getByRole("region", { name: "Reading this visual" }));
  expect(reading().getByText(/space at position 1.*ID 2/)).toBeVisible();
  expect(reading().getByRole("status")).toHaveTextContent("Feature 0");
  const user = userEvent.setup();
  screen.getByRole("group", { name: /Token row.*Enter to choose/ }).focus();
  await user.keyboard("{ArrowRight}{Enter}");
  expect(reading().getByRole("status")).toHaveTextContent("Feature 1");
  expect(reading().getByRole("status")).toHaveTextContent("-0.75");
  rerender(evidence({ ...value, stage: 7, depth: "technical" }));
  expect(reading().getByRole("status")).toHaveTextContent("-0.75 + 1.25 = 0.5");
  expect(reading().getByRole("status")).toHaveTextContent("recorded float32 sum");
  expect(reading().getByRole("status")).toHaveTextContent("position-table row 1");
  expect(reading().getByText(/goes to the first Transformer block/)).toBeVisible();
});

it("shows the observed pass-through when position embeddings are disabled", () => {
  const build = { ...architecture, use_position: false };
  const value = { ...lesson, stage: 7, prompt: promptAt(0, build), observation: { ...lesson.observation,
    manifest: { ...lesson.observation.manifest, architecture: build } } };
  render(evidence(value));
  const reading = within(screen.getByRole("region", { name: "Reading this visual" }));
  expect(reading.getByText(/Position embeddings are switched off/)).toBeVisible();
  expect(reading.getByRole("status")).toHaveTextContent("0.125");
  expect(screen.queryByRole("group", { name: /Adding token and position vectors/ })).not.toBeInTheDocument();
});

it("identifies when a full-window prediction can read the expected token at a later input position", () => {
  const unmasked = { ...architecture, use_causal_mask: false };
  const value = { ...lesson, stage: 11, prompt: promptAt(0, unmasked), observation: { ...lesson.observation,
    manifest: { ...lesson.observation.manifest, architecture: unmasked } } };
  const { rerender } = render(evidence(value));
  expect(screen.getByText(/can read later input tokens, including the expected next token/)).toBeVisible();
  rerender(evidence({ ...value, position: 1, prompt: promptAt(1, unmasked) }));
  expect(screen.queryByText(/can read later input tokens/)).not.toBeInTheDocument();
});

it.each([12, 16])("stage %s warns for the batch average even with a final position selected", stage => {
  const value = { ...lesson, stage, position: 1, capture: lastPositionCapture(2) };
  const { rerender } = render(evidence(value));
  const notice = /batch average includes positions that can read their expected next token/;
  expect(screen.getByText(notice)).toBeVisible();
  rerender(evidence({ ...value, capture: lastPositionCapture(2, true) }));
  expect(screen.queryByText(notice)).not.toBeInTheDocument();
  rerender(evidence({ ...value, position: 0, capture: lastPositionCapture(1) }));
  expect(screen.queryByText(notice)).not.toBeInTheDocument();
});

it("updates the product chart and mask for the selected recorded key", async () => {
  const record = {
    prepare: { pieces: ["a", " "] }, probe: { position: 0, layer: 0, head: 0 },
    arithmetic: { query: [2, -3], keys: [[3, 1], [-2, 2]], values: [[3, 4], [1, 2]], dot_products: [3, -10],
      scaled_scores: [2.1213202, -7.071068], excluded: [false, true], probabilities: [1, 0], used_weights: [1, 0],
      mixed_values: [3, 4], mlp: null },
  };
  const { rerender } = render(<ArithmeticReadout record={record} />);
  expect(screen.getByRole("img", { name: "Signed query and key products" })).toBeInTheDocument();
  expect(screen.getByText("Masked position")).toBeVisible();
  const user = userEvent.setup();
  await user.selectOptions(screen.getByLabelText("Position to compare with"), "1");
  expectEveryControlExplained();
  await user.click(screen.getByText("Exact attention arithmetic"));
  expect(within(screen.getByRole("table", { name: "Query-key products" })).getByRole("row", { name: "1 -3 2 -6" })).toBeInTheDocument();
  expect(screen.getByText("Excluded by the mask")).toBeInTheDocument();
  expect(screen.getByText("−∞")).toBeInTheDocument();
  rerender(<ArithmeticReadout record={{ ...record, probe: { ...record.probe, position: 1 },
    arithmetic: { ...record.arithmetic, excluded: [false, false], probabilities: [0.9999, 0.0001] } }} />);
  expect(screen.queryByText("Masked position")).not.toBeInTheDocument();
});

it("puts both captures on one chance scale and names the change in calculation mode", () => {
  render(<PredictionChange dropout={0.1} name={id => id === 2 ? { text: "space", literal: false } : undefined}
    before={{ target: 2, target_probability: 0.1, probabilities: [0.6, 0.3, 0.1], logits: [1, 0, -1] }}
    after={{ target: 2, target_probability: 0.4, probabilities: [0.4, 0.2, 0.4], logits: [1, 0, 1] }} />);
  const table = screen.getByRole("table", { name: "Chances for the same input before and after the update" });
  const target = within(table).getByRole("row", { name: /ID 2.*Target.*10\.0%.*40\.0%/ });
  expect(target).toBeInTheDocument();
  expect(screen.getByText(/dropout also changed/i)).toBeInTheDocument();
});

it("connects the captured target chance to the selected and batch losses", () => {
  render(evidence({ ...lesson, stage: 12, position: 1, capture: lastPositionCapture(2, true) }));
  const table = within(screen.getByRole("table", { name: "From one answer to the batch loss" }));
  expect(table.getByRole("row", { name: /Chance.*1\.5%/ })).toBeInTheDocument();
  expect(table.getByRole("row", { name: /Position 1 loss.*4\.2/ })).toBeInTheDocument();
  expect(table.getByRole("row", { name: /Batch mean.*2 target positions.*3\.71/ })).toBeInTheDocument();
  expect(screen.getByText(/This batch was used for the update/)).toBeInTheDocument();
});

it("works out the loss for the followed position from the calculated prediction", () => {
  render(evidence({ ...lesson, stage: 12, prompt: promptAt(0) }));
  expect(screen.getByText("loss = −ln(chance) = −ln(0.04) = 3.219")).toBeVisible();
  expect(screen.getByText(/Loss for this position: 3\.219/)).toBeVisible();
  expect(screen.getByRole("img", { name: /loss curve.*chance 4\.0% and loss 3\.219 nats/ })).toBeVisible();
  expect(screen.getByRole("link", { name: "cross-entropy" })).toHaveAttribute("href", expect.stringContaining("glossary"));
});

it("asks for a prediction before the loss stage has a number to work from", () => {
  render(evidence({ ...lesson, stage: 12 }));
  expect(screen.getByText(/Calculate this prediction to see the loss for this one position/)).toBeVisible();
});

it.each([6, 7, 8, 10, 11, 12, 13, 14])("stage %s offers no capture on a save that cannot make one", stage => {
  const blocked = "This is the final scheduled step: it has no next training update.";
  render(<QueryClientProvider client={client}><MemoryRouter><StageEvidence lesson={{ ...lesson, stage }} captureUnavailable={blocked} /></MemoryRouter></QueryClientProvider>);
  expect(document.body).not.toHaveTextContent(/capture (an|one isolated) update/i);
  expect(document.body).toHaveTextContent(stage === 8 || stage >= 13 ? /which this save cannot make/ : /Calculate (this|a|the selected) prediction/);
});

it.each([10, 11])("stage %s names every candidate, outside the window too, from the verified vocabulary", async stage => {
  const read = fakeFetch({ [vocabularyUrl]: { body: savedVocabulary } });
  // A recorded capture carries no pieces of its own: only the window's rows (a, space) are known.
  render(evidence({ ...lesson, stage, position: 1, capture: lastPositionCapture(2) }));
  const table = await screen.findByRole("table", { name: stage === 10 ? "Raw output scores" : "Next-token probabilities" });
  expect(await within(table).findByRole("row", { name: /^ID 4 "z"/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /^ID 3 line break/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /^ID 0 unknown token/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /^ID 2 space/ })).toBeInTheDocument();
  expect(within(table).queryByRole("row", { name: /^ID \d+ [\d.−-]/ })).not.toBeInTheDocument();
  expect(screen.queryByText(/shown by its ID alone/)).not.toBeInTheDocument();
  expect(read).toHaveBeenCalledTimes(1);
});

it("reads no vocabulary when the calculated prediction already names every candidate shown", async () => {
  const read = fakeFetch({ [vocabularyUrl]: { body: savedVocabulary } });
  // A calculated prediction carries the pieces of its top candidates, so nothing needs the vocabulary.
  render(evidence({ ...lesson, stage: 11, position: 0, prompt: promptAt(0) }));
  const table = await screen.findByRole("table", { name: "Next-token probabilities" });
  expect(within(table).getByRole("row", { name: /^ID 4 "z"/ })).toBeInTheDocument();
  await new Promise(resolve => setTimeout(resolve, 50));
  expect(read.mock.calls.filter(([url]) => String(url).includes("/vocab"))).toHaveLength(0);
});

it("stage 16 names the candidates before and after the update from the verified vocabulary", async () => {
  fakeFetch({ [vocabularyUrl]: { body: savedVocabulary } });
  render(evidence({ ...lesson, stage: 16, position: 1, capture: lastPositionCapture(2) }));
  const table = screen.getByRole("table", { name: "Chances for the same input before and after the update" });
  expect(await within(table).findByRole("row", { name: /^ID 4 "z"/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /^ID 3 line break/ })).toBeInTheDocument();
});

it("shows IDs alone, and says why, when the tokeniser changed since the model was trained", async () => {
  fakeFetch({ [vocabularyUrl]: { body: { ...savedVocabulary, revision: "another-digest" } } });
  render(evidence({ ...lesson, stage: 10, position: 1, capture: lastPositionCapture(2) }));
  expect(await screen.findByText(/saved tokeniser has changed since this model was trained/)).toBeVisible();
  const table = screen.getByRole("table", { name: "Raw output scores" });
  expect(within(table).getByRole("row", { name: /^ID 4 [\d.−-]/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /^ID 2 space/ })).toBeInTheDocument();
});

it("waits and reads the vocabulary again while it is refused as busy, and says why when it cannot be read", async () => {
  let reads = 0;
  fakeFetch({ [vocabularyUrl]: () => ++reads < 3
    ? { status: 409, body: { error: { code: "tokeniser_busy", message: "Busy.", hint: null } } }
    : { body: savedVocabulary } });
  const { unmount } = render(evidence({ ...lesson, stage: 10, position: 1, capture: lastPositionCapture(2) }));
  const table = screen.getByRole("table", { name: "Raw output scores" });
  expect(await within(table).findByRole("row", { name: /^ID 4 "z"/ }, { timeout: 4_000 })).toBeInTheDocument();
  expect(reads).toBe(3);
  unmount();
  client = testQueryClient();
  fakeFetch({ [vocabularyUrl]: { status: 500, body: { error: { code: "internal", message: "Failed.", hint: null } } } });
  render(evidence({ ...lesson, stage: 10, position: 1, capture: lastPositionCapture(2) }));
  expect(await screen.findByText(/vocabulary could not be read/)).toBeVisible();
});

function flow(value: Lesson, captureUnavailable?: string) {
  const { unmount } = render(<StagePayloadFlow lesson={value} datasetName="Review hen story" captureUnavailable={captureUnavailable} />);
  const figure = screen.getByRole("figure", { name: "Your example at this stage: what goes in and what comes out" });
  const [input, operation, output] = within(figure).getAllByRole("listitem").map(item => item.textContent ?? "");
  unmount();
  return { input: input!, operation: operation!, output: output! };
}

it("carries the selected example's own tokens and IDs through the early stages", () => {
  const dataset = { id: "29cdd6428fcb", current_fingerprint: null, recorded_fingerprint: "f", current_text_sha256: "t",
    recorded_text_sha256: "t", split_text_match: true, stream_ids_sha256: null };
  const first = flow({ ...lesson, stage: 0, targets: { ...lesson.targets, dataset } });
  expect(first.input).toContain("“Review hen story” (29cdd6)");
  expect(first.output).toContain("“a␣a”; this window starts 4 tokens into the training split");
  expect(flow({ ...lesson, stage: 1 }).output).toContain("Training split of 10 tokens; this window starts 4 tokens into the training split");
  expect(flow({ ...lesson, stage: 2 }).output).toContain("5 entries; this window uses 2 of them");
  const ids = flow({ ...lesson, stage: 3 });
  expect(ids.input).toContain('"a" space "a"');
  expect(ids.output).toContain("1, 2, 1 (3 IDs)");
  expect(flow({ ...lesson, stage: 4 }).output).toContain('2 questions; position 0: ID 1 ("a") → expected ID 2 (space)');
  expect(flow({ ...lesson, stage: 5 }).output).toContain("1,928 parameters, saved at step 0");
  const oneBlock = { ...architecture, n_layer: 1 };
  expect(flow({ ...lesson, stage: 5, observation: { ...lesson.observation, manifest: { ...lesson.observation.manifest, architecture: oneBlock } } }).input)
    .toContain("5 vocabulary entries, 1 block, 8 features");
  // The most likely piece is named when the window holds it.
  const evidence = { kind: "prediction" as const, logits: [-3, 2, -1, 0, -2], probabilities: [0.006, 0.827, 0.04, 0.112, 0.015], top: [] };
  expect(flow({ ...lesson, stage: 11, prompt: { ...promptAt(0), primary: { ...promptAt(0).primary, evidence } } }).output)
    .toContain('most likely ID 1 ("a"): 82.7%');
});

it("shows the calculated numbers once they exist, and before that the action that fills them in", () => {
  expect(flow({ ...lesson, stage: 6 }).output).toContain("Calculate this prediction or capture an update to read it.");
  expect(flow({ ...lesson, stage: 6, prompt: promptAt(0) }).output).toContain("8 numbers: 0.125, -0.75, 0, …");
  expect(flow({ ...lesson, stage: 7, prompt: promptAt(0) }).output).toContain("Sum: 0.375, 0.5, 0, …");
  // The calculated prediction names its top candidates, so the likeliest is named even outside the window.
  expect(flow({ ...lesson, stage: 11, prompt: promptAt(0) }).output).toContain('Expected ID 2 (space): 4.0%; most likely ID 4 ("z"): 82.7%');
  expect(flow({ ...lesson, stage: 10, prompt: promptAt(0) }).output).toContain('highest ID 4 ("z") at 2');
  expect(flow({ ...lesson, stage: 14 }).output).toContain("Capture one isolated update to record it.");
  // The recorded loss at the followed position and the batch mean, from the capture.
  const capture = lastPositionCapture(2, true);
  expect(flow({ ...lesson, stage: 12, position: 1, capture }).output).toContain("4.2 nats here; batch mean 3.71 nats");
  expect(flow({ ...lesson, stage: 14, position: 1, capture }).output).toContain("The same weight: 0.098");
  expect(flow({ ...lesson, stage: 16, position: 1, capture }).output).toContain("Batch loss 3.71 → 3.65 nats");
});

it("never asks for a capture that the selected save cannot make", () => {
  // A final step, a weights-only file or a model over the debugger's limits offers no capture button,
  // so the strip names only what the learner can do here.
  const blocked = "This is the final scheduled step: it has no next training update.";
  for (const stage of [8, 9, 13, 14, 15, 16]) {
    const { input, output } = flow({ ...lesson, stage }, blocked);
    expect(input + output).not.toMatch(/Capture one isolated update/);
    expect(output).toContain("Needs a captured update, which this save cannot make: see the note below.");
  }
  expect(flow({ ...lesson, stage: 6 }, blocked).output).toContain("Calculate this prediction to read it.");
  expect(flow({ ...lesson, stage: 6 }, blocked).output).not.toMatch(/capture/i);
});
