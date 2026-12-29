import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { Estimate, type EstimateProps } from "./Estimate";
import { MemoryEstimate } from "./MemoryEstimate";
import type { TrainingPeak } from "../../api/types";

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

  it("shows the MPS measurement's allocator allowance as its own part, labelled as an allowance (lab-7va)", () => {
    const memory = { ...estimate.memory, training: { ...estimate.memory.training, device: "mps" as const,
      weight_update_measurement: { before_copy_bytes: 4096, scratch_bytes: 4, host_scratch_bytes: 36,
        allocator_allowance_bytes: 40 * 2 ** 20 } } };
    renderWithApp(<MemoryEstimate memory={memory} disk={estimate.disk} kind="gpt" />);
    expect(screen.getByText("Weight update measurement")).toBeVisible();
    expect(screen.getByText("Measurement allocator allowance")).toBeVisible();
    expect(screen.getByText(/holds 4,096 bytes of starting values on MPS, padded to whole groups of 1,024, uses 4 bytes there for the group sums, and 36 bytes on the CPU while they are added/)).toBeVisible();
    expect(screen.getByText(/allowance of 41,943,040 bytes is memory PyTorch's MPS memory allocator may set aside/)).toHaveTextContent(/not an array/);
  });

  it("has no allowance part on the CPU", () => {
    const memory = { ...estimate.memory, training: { ...estimate.memory.training, device: "cpu" as const,
      weight_update_measurement: { before_copy_bytes: 1000, scratch_bytes: 65536 } } };
    renderWithApp(<MemoryEstimate memory={memory} disk={estimate.disk} kind="gpt" />);
    expect(screen.queryByText("Measurement allocator allowance")).not.toBeInTheDocument();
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

const peak: TrainingPeak = {
  device: "mps", arrays: 4000, batch_ids: 384, attention: 3.8e9, streams: 5.9e9, logits: 1e8, extra: 0,
  counted: 9.8e9, counted_with_margin: 12.25e9, working_space: 1.1e9, mps_blocks: 2 ** 30, total: 14.4e9,
  machine_memory_bytes: 32e9,
};

describe("Train estimated peak while training", () => {
  const stage = () => screen.getByRole("region", { name: "Training on MPS" });

  it("shows the peak beside the accounted subtotal and says what each figure is", async () => {
    const user = userEvent.setup();
    renderWithApp(<Estimate {...props} estimate={{ ...estimate, training_peak: peak }} />);
    await user.click(screen.getByText("Memory and saved files", { selector: "summary" }));
    const training = within(stage());
    expect(training.getByText(/each is as large as the weights, whatever the batch/)).toBeVisible();
    const figure = training.getByTestId("estimate-training-peak");
    expect(figure).toHaveTextContent("Estimated peak while training 14.4 GB");
    expect(figure).toHaveTextContent(/activations each layer keeps for the backward pass/);
    expect(figure).toHaveTextContent(/1 GiB that PyTorch's MPS allocator can reserve/);
    expect(figure).toHaveTextContent(/same estimate a machine checks a run sent from a control lab against/);
    expect(figure).toHaveTextContent(/measured on one Mac, on its CPU and MPS/);
    expect(figure).toHaveTextContent(/Not measured on Linux, on NVIDIA cards or with other PyTorch versions/);
    expect(figure).not.toHaveTextContent(/more than the/);
    expect(figure).not.toHaveTextContent(/NVIDIA card the run/);
    // The old sentence is replaced by the peak, which counts what it named.
    expect(training.queryByText("Activations and working space add to this subtotal.")).not.toBeInTheDocument();
  });

  it("says in words when the estimate is more than this computer's memory, without stopping the run", () => {
    renderWithApp(<MemoryEstimate memory={estimate.memory} disk={estimate.disk} kind="gpt"
      peak={{ ...peak, machine_memory_bytes: 8e9 }} />);
    const figure = screen.getByTestId("estimate-training-peak");
    expect(figure).toHaveTextContent(/more than the 8.0 GB of memory this computer has/);
    expect(figure).toHaveTextContent(/The lab does not stop you starting it/);
    expect(within(figure).queryByRole("button")).not.toBeInTheDocument();
  });

  it("leaves out the MPS block on the CPU and says the card's memory is not counted on CUDA", () => {
    const cpuMemory = { ...estimate.memory, training: { ...estimate.memory.training, device: "cpu" as const } };
    const { rerender } = renderWithApp(<MemoryEstimate memory={cpuMemory} disk={estimate.disk} kind="gpt"
      peak={{ ...peak, device: "cpu", mps_blocks: 0 }} />);
    expect(screen.getByTestId("estimate-training-peak")).not.toHaveTextContent(/GiB/);
    expect(screen.getByTestId("estimate-training-peak")).toHaveTextContent(/on the CPU/);
    const cudaMemory = { ...estimate.memory, training: { ...estimate.memory.training, device: "cuda" as const } };
    rerender(<MemoryEstimate memory={cudaMemory} disk={estimate.disk} kind="gpt" peak={{ ...peak, device: "cuda", mps_blocks: 0 }} />);
    const figure = screen.getByTestId("estimate-training-peak");
    expect(figure).toHaveTextContent(/On an NVIDIA card the run's arrays are in the card's own memory/);
    expect(figure).toHaveTextContent(/compared with this computer's system memory, not the card's/);
  });

  it("names the measurement's allowance in the peak, and says that peak has not been checked against runs (lab-7va)", () => {
    renderWithApp(<MemoryEstimate memory={estimate.memory} disk={estimate.disk} kind="gpt" peak={{ ...peak, extra_allowance: 40 * 2 ** 20 }} />);
    const figure = screen.getByTestId("estimate-training-peak");
    expect(figure).toHaveTextContent(/42 MB set aside for the weight measurement's blocks of MPS memory/);
    expect(figure).toHaveTextContent(/With Measure weight updates on MPS, this estimate has not yet been checked against measured runs/);
    renderWithApp(<MemoryEstimate memory={estimate.memory} disk={estimate.disk} kind="gpt" peak={peak} />);
    expect(screen.getAllByTestId("estimate-training-peak")[1]).not.toHaveTextContent(/weight measurement/);
  });

  it("says the peak is unavailable for an answer without one and keeps the activations sentence", async () => {
    const user = userEvent.setup();
    renderWithApp(<Estimate {...props} estimate={{ ...estimate, training_peak: null }} />);
    await user.click(screen.getByText("Memory and saved files", { selector: "summary" }));
    const training = within(stage());
    expect(training.getByText("An estimate of the peak while training is unavailable for these settings.")).toBeVisible();
    expect(training.getByText("Activations and working space add to this subtotal.")).toBeVisible();
    expect(training.queryByTestId("estimate-training-peak")).not.toBeInTheDocument();
  });

  it("leaves the peak out of the embedding model's estimate", () => {
    renderWithApp(<MemoryEstimate memory={estimate.memory} disk={estimate.disk} kind="embedding" />);
    expect(screen.queryByText(/peak while training/)).not.toBeInTheDocument();
  });
});
