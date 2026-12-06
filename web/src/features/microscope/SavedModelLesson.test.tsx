import { render, screen } from "@testing-library/react";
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
});
