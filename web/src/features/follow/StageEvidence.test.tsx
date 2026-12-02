import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import { ArithmeticReadout } from "./ArithmeticReadout";
import { PredictionChange } from "./PredictionReadout";
import { StageEvidence } from "./StageEvidence";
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

function evidence(value: Lesson) {
  return <MemoryRouter><StageEvidence lesson={value} /></MemoryRouter>;
}

it("shows a repeated token once in the dictionary and twice in the sequence", () => {
  const { rerender } = render(evidence({ ...lesson, stage: 2 }));
  expect(within(screen.getByRole("list", { name: "Saved example pieces" })).getAllByRole("listitem")).toHaveLength(3);
  const dictionary = screen.getByRole("table", { name: "Dictionary entries used here" });
  expect(within(dictionary).getAllByRole("row")).toHaveLength(3);
  expect(within(dictionary).getByRole("row", { name: "1 a 2" })).toBeInTheDocument();
  rerender(evidence({ ...lesson, stage: 3 }));
  const sequence = screen.getByRole("table", { name: "Stored piece sequence" });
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

it("labels the real next-piece target and pairs raw scores with measured chances", () => {
  const prompt: Lesson["prompt"] = { version: 1, mode: "cpu_eval_uncached", dtype: "float32", comparison: null, candidates: null,
    input: { kind: "ids", ids: [1, 2], pieces: [pieces[1], pieces[2]], first: 0, total: 2, position: 0, absolute_position: 0, inspector_crop: 0 },
    primary: { source: { ...source, architecture, tokeniser }, embedding: { token: [], position: null, combined: [] },
      evidence: { kind: "prediction", logits: [-3, -2, -1, 0, 2], probabilities: [0.006, 0.015, 0.04, 0.112, 0.827], top: [...pieces] } },
  };
  render(evidence({ ...lesson, stage: 11, prompt }));
  const table = screen.getByRole("table", { name: "Next-token probabilities" });
  const target = within(table).getByRole("row", { name: /ID 2.*Target.*-1.*4\.0%/ });
  expect(within(target).getByText("␣")).toBeInTheDocument();
  expect(screen.getByText(/compare all 5 scores/i)).toBeInTheDocument();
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
  await user.click(screen.getByText("Exact attention arithmetic"));
  expect(within(screen.getByRole("table", { name: "Query-key products" })).getByRole("row", { name: "1 -3 2 -6" })).toBeInTheDocument();
  expect(screen.getByText("Excluded by the mask")).toBeInTheDocument();
  expect(screen.getByText("−∞")).toBeInTheDocument();
  rerender(<ArithmeticReadout record={{ ...record, probe: { ...record.probe, position: 1 },
    arithmetic: { ...record.arithmetic, excluded: [false, false], probabilities: [0.9999, 0.0001] } }} />);
  expect(screen.queryByText("Masked position")).not.toBeInTheDocument();
});

it("puts both captures on one chance scale and names the change in calculation mode", () => {
  render(<PredictionChange dropout={0.1} pieces={windowPieces}
    before={{ target: 2, target_probability: 0.1, probabilities: [0.6, 0.3, 0.1], logits: [1, 0, -1] }}
    after={{ target: 2, target_probability: 0.4, probabilities: [0.4, 0.2, 0.4], logits: [1, 0, 1] }} />);
  const table = screen.getByRole("table", { name: "Chances for the same input before and after the update" });
  const target = within(table).getByRole("row", { name: /ID 2.*Target.*10\.0%.*40\.0%/ });
  expect(target).toBeInTheDocument();
  expect(screen.getByText(/dropout also changed/i)).toBeInTheDocument();
});
