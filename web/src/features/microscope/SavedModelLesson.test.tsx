import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import type { ModelManifest } from "./modelState";
import type { PromptObservation } from "./prompt/promptApi";
import { SavedModelLesson } from "./SavedModelLesson";

const manifest: ModelManifest = {
  run_id: "0123456789ab", step: 120, revision: "a".repeat(64), kind: "gpt", format: "checkpoint", file_bytes: 1000,
  architecture: { vocab_size: 30, n_layer: 2, n_head: 2, n_embd: 32, block_size: 64, head_size: 16, dropout: 0,
    use_position: true, use_causal_mask: true, use_residual: true, use_layer_norm: true, use_mlp: true,
    tie_weights: true, parameter_count: 28_480, parameter_bytes: 113_920 },
  settings: { seed: 1, batch_size: 4, steps: 120, learning_rate: 0.0003, weight_decay: 0.1, warmup_steps: 0,
    grad_clip: 1, sampling: "random" },
  tokeniser: { id: "abcdef012345", type: "char", sha256: "b".repeat(64) },
  capabilities: [],
};

const piece = (id: number, text: string) => ({ id, text, kind: "piece" as const, bytes_hex: null });
/** "hen" with "e" selected; the prediction scores two of the 30 IDs and leaves the rest at 0. */
export function observation(): PromptObservation {
  const probabilities = Array.from({ length: 30 }, () => 0);
  probabilities[14] = 0.6;
  probabilities[3] = 0.25;
  const logits = probabilities.map(chance => (chance ? Math.log(chance) : -20));
  const source = { run_id: manifest.run_id, step: 120, revision: manifest.revision, format: "checkpoint" as const,
    architecture: manifest.architecture, tokeniser: manifest.tokeniser };
  return {
    version: 1, mode: "cpu_eval_uncached", dtype: "float32",
    input: { kind: "text", ids: [8, 5, 14], pieces: [piece(8, "h"), piece(5, "e"), piece(14, "n")], first: 0, total: 3,
      position: 1, absolute_position: 1, inspector_crop: 0 },
    primary: { source, embedding: { token: [0.5, -0.25], position: [0.125, 0], combined: [0.625, -0.25] },
      evidence: { kind: "prediction", logits, probabilities, top: [piece(14, "n"), piece(3, "a")] } },
    comparison: null, candidates: null,
  };
}

function view(prompt?: PromptObservation, stage: Parameters<typeof SavedModelLesson>[0]["stage"] = "text") {
  return render(<MemoryRouter><SavedModelLesson manifest={manifest} mode="Learn" stage={stage} prompt={prompt} /></MemoryRouter>);
}

describe("Learn mode of a saved model", () => {
  it("counts the selected position from 0, like the rest of the microscope", () => {
    view(observation(), "embeddings");
    expect(screen.getByText(/^Position 1 of positions 0–2:/)).toHaveTextContent(/Position 1 of positions 0–2: "e" \(ID 5\)\./);
    expect(screen.getByText(/at position 1, ID 5 selects row 5/)).toBeVisible();
  });

  const example = (title: string) => screen.getByRole("region", { name: `${title} in this save` });
  const chips = (title: string) => within(example(title)).getAllByRole("listitem").map(item => item.textContent);

  it("ties each stage to the selected token's own numbers", () => {
    const { rerender } = view(observation(), "tokeniser");
    const again = (stage: Parameters<typeof SavedModelLesson>[0]["stage"]) => rerender(<MemoryRouter>
      <SavedModelLesson manifest={manifest} mode="Learn" stage={stage} prompt={observation()} /></MemoryRouter>);
    expect(chips("Tokeniser")).toEqual(["hposition 0", "eposition 1", "nposition 2"]);
    expect(within(example("Tokeniser")).getByText("e").closest("li")).toHaveAttribute("aria-current", "true");
    again("ids");
    expect(chips("Token IDs")).toEqual(["8“h”", "5“e”", "14“n”"]);
    again("embeddings");
    expect(chips("Embeddings")).toEqual(["ID 5“e”", "row 5of the 30 × 32 token table", "0.5, −0.25its token row",
      "0.125, 0plus the row for position 1", "0.625, −0.25what enters the first block"]);
    again("predictions");
    expect(chips("Predictions")).toEqual(["n60% chance", "a25% chance"]);
    again("loss");
    expect(chips("Loss")).toEqual(["“n”the real next token", "0.6the chance it got", "0.51083 nats−ln(0.6), its loss"]);
    again("gradients");
    expect(within(example("Gradients")).getByText(/Your text only reads the weights, so it makes no gradients/)).toBeVisible();
  });

  it("uses the save's own settings when no token is selected, and offers the prompt inspector", () => {
    view(undefined, "embeddings");
    expect(chips("Embeddings")).toEqual(["30 × 32token table: one row of 32 numbers per ID", "64 × 32position table: one row per position"]);
    expect(screen.getByRole("link", { name: "Follow your own text through every stage" }))
      .toHaveAttribute("href", "/microscope?run=0123456789ab&step=120&format=checkpoint&view=prompt");
  });

  it("shows the save's training plan and update for the later stages", () => {
    const { rerender } = view(undefined, "text");
    expect(chips("Saved text")).toEqual(["4windows of training text per update", "64tokens per window", "120updates in the run's plan"]);
    rerender(<MemoryRouter><SavedModelLesson manifest={manifest} mode="Learn" stage="update" /></MemoryRouter>);
    expect(chips("Weight update")).toEqual(["0.0003base learning rate", "AdamWthe optimiser", "120 of 120updates done at this save"]);
  });

  it("says when a long input kept only its last tokens", () => {
    const cropped = observation();
    cropped.input = { ...cropped.input, first: 5, total: 8, inspector_crop: 5 };
    const { rerender } = view(cropped, "text");
    expect(chips("Saved text")).toEqual(["hen" + "the last 3 of your text's 8 tokens"]);
    rerender(<MemoryRouter><SavedModelLesson manifest={manifest} mode="Learn" stage="tokeniser" prompt={cropped} /></MemoryRouter>);
    expect(within(example("Tokeniser")).getByText(
      "The character tokeniser cut your text into 8 tokens. The model reads the last 3, numbered from 0.")).toBeVisible();
  });

  it("says when the selected token has no real next token to score", () => {
    const last = observation();
    last.input = { ...last.input, position: 2 };
    view(last, "loss");
    expect(within(example("Loss")).getByText(/Position 2 is the last token of your text/)).toBeVisible();
  });
});

describe("Explore mode of a saved model", () => {
  it("counts one block and one head in the singular", () => {
    const one = { ...manifest, architecture: { ...manifest.architecture, n_layer: 1, n_head: 1 } };
    render(<MemoryRouter><SavedModelLesson manifest={one} mode="Explore" stage="text" /></MemoryRouter>);
    expect(screen.getByText(/Read from the input at the top through 1 block, each with 1 attention head\. What enters/)).toBeVisible();
  });

  it("counts several blocks and heads in the plural", () => {
    render(<MemoryRouter><SavedModelLesson manifest={manifest} mode="Explore" stage="text" /></MemoryRouter>);
    expect(screen.getByText(/through 2 blocks, each with 2 attention heads\. What enters/)).toBeVisible();
  });
});
