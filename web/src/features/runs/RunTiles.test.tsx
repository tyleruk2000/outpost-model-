import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { RunEvalRow, RunInfo, RunStepRow } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { RunTiles } from "./RunTiles";

const RUN: RunInfo = {
  id: "aaaaaaaaaaaa", kind: "gpt", status: "finished", step: 2, total_steps: 2, error: null, created_at: "2026-12-06T12:00:00+00:00",
  checkpoints: [2], last_train_loss: 3, last_val_loss: 3.1, config: { record_layer_gradients: true },
  hardware_summary: { peak_rss_bytes: 434_000_000, peak_gpu_bytes: null, mean_tokens_per_s: 1000, duration_s: 4, device: "cpu" },
};
const steps: RunStepRow[] = [
  { type: "run.step", run_id: RUN.id, step: 1, loss: 3.415, lr: 0.003, grad_norm: 2.5, tokens_per_s: 120_000, layer_grad_norms: { embeddings: 0.6, "block 1": 0.7 } },
  { type: "run.step", run_id: RUN.id, step: 2, loss: 3.2, lr: 0.0003, grad_norm: 1.53, tokens_per_s: 127_840, layer_grad_norms: { embeddings: 0.64, "block 1": 0.721 } },
];
const evals: RunEvalRow[] = [{ type: "run.eval", run_id: RUN.id, step: 2, train_loss: 3, val_loss: 3.1, sample: "the hen", layers: [] }];

function tile(name: string) {
  return within(screen.getByRole("region", { name })).getByRole("button", { expanded: false });
}

describe("RunTiles", () => {
  it("shows each measure closed, with its key number from the run's own records", () => {
    renderWithApp(<RunTiles run={RUN} steps={steps} evals={evals} vocabSize={30} vocabLoading={false} gradClip={1}
      selection={{ step: 2, select: () => undefined }} />);
    expect(tile("What the loss measures")).toHaveTextContent("Uniform guess 3.401 · first batch 3.415");
    expect(tile("Gradients by layer")).toHaveTextContent("Largest at step 2: block 1, 0.721");
    expect(tile("Learning rate")).toHaveTextContent("0.0003 at step 2 · peak 0.003");
    expect(tile("Speed")).toHaveTextContent("127,840 tokens per second at step 2");
    expect(tile("Gradient norm")).toHaveTextContent("1.53 at step 2 · clipping limit 1");
    expect(tile("Samples")).toHaveTextContent("Step 2 · 1 sample");
    expect(tile("Hardware")).toHaveTextContent("Trained on the CPU · peak memory 434 MB");
    expect(tile("Where the time goes")).toHaveTextContent("Not measured for this run");
    expect(screen.getByRole("img", { name: "Learning rate: 0.003 at step 1, 0.0003 at step 2" })).toBeInTheDocument();
  });
});
