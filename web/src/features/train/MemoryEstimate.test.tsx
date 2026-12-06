import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { Estimate, type EstimateProps } from "./Estimate";
import { MemoryEstimate } from "./MemoryEstimate";

const estimate = {
  parameters: 250,
  device: "mps" as const,
  disk: { checkpoints: 1, checkpoint_bytes: 3400, snapshots: 0, snapshot_bytes: 0, total_bytes: 3400 },
  memory: {
    weights: { dtype: "float32" as const, bytes: 1000 },
    training: {
      device: "mps" as const, gradient_bytes: 1000, adamw_moment_bytes: 2000, core_tensor_bytes: 4000,
      batch_ids_bytes: 384, notes: ["activations_and_workspace_excluded" as const],
    },
    inference: {
      device: "cpu" as const, weight_bytes: 1000,
      kv_cache: { bytes_per_context_token: 128, max_context_tokens: 12, max_payload_bytes_per_sequence: 1536 },
    },
  },
};

const props: EstimateProps = {
  shape: { n_layer: 1, n_embd: 16, block_size: 12, batch_size: 2, steps: 10, eval_interval: 10 },
  vocabSize: 16, estimate, device: "mps", error: null,
};

describe("Train memory estimate", () => {
  it("shows the training subtotal, CPU runtime and separate disk, with expandable details", async () => {
    const user = userEvent.setup();
    renderWithApp(<Estimate {...props} />);
    // The breakdown is one action away under the estimate (changed on purpose).
    await user.click(screen.getByText("Memory and saved files", { selector: "summary" }));
    const memory = screen.getByRole("region", { name: "Memory and saved files" });
    expect(within(memory).getByText("Training on MPS")).toBeVisible();
    expect(within(memory).getByText("4.0 kB")).toBeVisible();
    expect(within(memory).getByText("384 bytes")).toBeVisible();
    expect(within(memory).getByText(/MPS and the CPU draw from the same system memory/)).toBeVisible();
    expect(within(memory).getByText("Runtime on CPU")).toBeVisible();
    expect(within(memory).getByText("1.5 kB")).toBeVisible();
    expect(within(memory).getByText(/nominal array payload for one sequence at full context \(12 tokens\)/)).toBeVisible();
    expect(within(memory).getByText("3.4 kB")).toBeVisible();
    expect(within(memory).getByText(/A full checkpoint also keeps optimiser state/)).toBeVisible();
    expect(within(memory).getByText(/A snapshot keeps weights and metadata/)).toBeVisible();
    const disclosure = within(memory).getByText("Why working memory is needed");
    expect(disclosure.closest("details")).not.toHaveAttribute("open");
    await user.click(disclosure);
    expect(disclosure.closest("details")).toHaveAttribute("open");
    expect(within(memory).getByText("250 × 4 = 1,000 bytes")).toBeVisible();
    expect(within(memory).getByText(/step counters/)).toBeVisible();
    expect(within(memory).getByText(/can share a larger block of memory/)).toBeVisible();
    expect(within(memory).getByText(/cache estimate excludes that extra storage and temporary arrays/)).toBeVisible();
    expect(within(memory).getByText(/recomputes the whole latest window for each new token/)).toBeVisible();
  });

  it("handles an old response and keeps previous disk bytes labelled while fetching", () => {
    const { memory: _memory, ...old } = estimate;
    const { rerender } = renderWithApp(<Estimate {...props} estimate={old} />);
    expect(screen.getByText(/memory breakdown is unavailable/i)).toBeVisible();
    expect(screen.getByTestId("estimate-disk")).toHaveTextContent("3.4 kB");
    rerender(<Estimate {...props} updating />);
    expect(screen.getByText("Previous estimate")).toBeVisible();
    expect(screen.queryByText("Training on MPS")).not.toBeInTheDocument();
    expect(screen.getByTestId("estimate-disk")).toHaveTextContent("3.4 kB");
  });

  it("adds the exact retained and scratch arrays for the optional weight measurement", () => {
    const memory = { ...estimate.memory, training: { ...estimate.memory.training, device: "cpu" as const,
      weight_update_measurement: { before_copy_bytes: 1000, scratch_bytes: 65536 } } };
    renderWithApp(<MemoryEstimate memory={memory} disk={estimate.disk} kind="gpt" />);
    expect(screen.getByText("Weight update measurement")).toBeVisible();
    expect(screen.getByText(/holds 1,000 bytes of starting values and uses 65,536 bytes of working arrays/)).toBeVisible();
    expect(screen.getByText("71 kB")).toBeVisible();
  });

  it("does not display a cache amount for noncausal GPT", async () => {
    const memory = { ...estimate.memory, inference: { device: "cpu" as const, weight_bytes: 1000 } };
    renderWithApp(<Estimate {...props} estimate={{ ...estimate, memory }} />);
    await userEvent.click(screen.getByText("Memory and saved files", { selector: "summary" }));
    expect(screen.getByText(/No key-value cache payload is included in this estimate/)).toBeVisible();
    expect(screen.getByText(/When the model runs without a cache, it recomputes the whole context/)).toBeVisible();
    expect(screen.queryByText("1.5 kB")).not.toBeInTheDocument();
  });

  it("shows exact scratch encoder weight bytes and its extra copies without GPT batch and cache rows", async () => {
    const user = userEvent.setup();
    const memory = {
      ...estimate.memory,
      training: { ...estimate.memory.training, device: "cpu" as const, batch_ids_bytes: null,
        notes: ["rollback_working_copies_excluded" as const] },
      inference: { device: "cpu" as const, weight_bytes: 1000 },
    };
    renderWithApp(<MemoryEstimate memory={memory} disk={estimate.disk} kind="embedding" />);
    expect(screen.getByText("Training on CPU")).toBeVisible();
    expect(screen.getByText(/undo a failed update/)).toBeVisible();
    const runtime = within(screen.getByRole("region", { name: "Memory to run after training" }));
    expect(runtime.getByText(/FP32 weights for the embedding model trained from scratch/)).toBeVisible();
    expect(runtime.getByText(/temporary arrays that depend on the input/)).toBeVisible();
    expect(screen.getByTestId("estimate-disk")).toHaveTextContent("including update 0");
    expect(screen.queryByText(/key-value cache/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/target IDs/)).not.toBeInTheDocument();
    await user.click(screen.getByText("Why working memory is needed"));
    expect(screen.getByText("250 × 4 = 1,000 bytes")).toBeVisible();
  });
});
