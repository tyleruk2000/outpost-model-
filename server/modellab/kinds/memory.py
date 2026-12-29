"""Array payloads for the lab's FP32 GPT and scratch encoder training paths."""

from modellab.model.gpt import GPTConfig

FLOAT32_BYTES = 4
INT64_BYTES = 8


def _fp32_memory(parameters: int, device: str, *, batch_ids_bytes: int | None = None) -> dict:
    # The kind counts unique trainable scalars, including biases and normalisation
    # parameters. AdamW keeps two FP32 moments for every scalar after an update.
    weights = parameters * FLOAT32_BYTES
    return {
        "weights": {"dtype": "float32", "bytes": weights},
        "training": {
            "device": device,
            "gradient_bytes": weights,
            "adamw_moment_bytes": 2 * weights,
            "core_tensor_bytes": 4 * weights,
            "batch_ids_bytes": batch_ids_bytes,
            "notes": ["activations_and_workspace_excluded"],
        },
        "inference": {"device": "cpu", "weight_bytes": weights},
    }


def gpt_memory(architecture: GPTConfig, parameters: int, batch_size: int, device: str,
               *, weight_update_measurement: dict[str, int] | None = None) -> dict:
    """The named training arrays and nominal cache payload for a proposed GPT."""
    context = architecture.block_size
    # A batch holds two (B, T) int64 matrices: input IDs and next-token target IDs.
    result = _fp32_memory(parameters, device, batch_ids_bytes=2 * batch_size * context * INT64_BYTES)
    if weight_update_measurement is not None:
        result["training"]["weight_update_measurement"] = weight_update_measurement
    if architecture.use_causal_mask:
        # One sequence in each layer retains keys and values, each with width
        # n_embd across all heads. Actual backing storage and temporaries can differ.
        per_token = 2 * architecture.n_layer * architecture.n_embd * FLOAT32_BYTES
        result["inference"]["kv_cache"] = {
            "bytes_per_context_token": per_token,
            "max_context_tokens": context,
            "max_payload_bytes_per_sequence": context * per_token,
        }
    return result


PEAK_MARGIN = (5, 4)
"""The counted arrays of `gpt_training_peak` are multiplied by 5/4: a quarter more for
what PyTorch's allocators hold beyond the live arrays (blocks kept for reuse, rounding)."""
WORKING_SPACE_STREAMS = 48
"""Stream-sized arrays (batch × context × width) added for working space: the training
process's footprint on MPS grew by about 37 of them more than the counted arrays on 25
December 2026 (one layer of width 1,024, batch 512, context 16), the most of any run
measured; 48, with the margin, puts the estimate at or above every measurement."""
WORKING_SPACE_BYTES = 256 * 2**20
"""What a training process grows by whatever the model: 108 MB of resident memory, and
88 MB of physical footprint, for a model of 3,000 parameters on the CPU (PyTorch's
thread pools, kernels and libraries), and 112 MB of footprint on MPS."""
MPS_BLOCK_BYTES = 2**30
"""Added for a run trained on MPS. PyTorch's MPS allocator (PyTorch 2.15,
`ATen/mps/MPSAllocator.h`) places every array of 10 MiB to 512 MiB in a 1 GiB block of
memory it reserves whole and keeps, so up to 1 GiB can be reserved and empty. Measured on
25 December 2026: one layer of width 128, batch 32, context 128 and a vocabulary of
8,192 grew the footprint by 1.25 GB on MPS, above the 1.16 GB estimated without this."""


def gpt_training_peak(architecture: GPTConfig, parameters: int, batch_size: int, *, extra_bytes: int = 0,
                      extra_allowance_bytes: int = 0, mps: bool = False) -> dict:
    """An upper-leaning estimate of the most memory one training step of a proposed GPT
    takes, for the fleet's check of a run sent to a machine (`fleet/run_limits.py`).

    Unlike `gpt_memory`, which names the arrays the Train screen shows, it counts what
    autograd keeps for the backward pass, as `model/gpt.py` computes it (attention is
    written out, not PyTorch's fused attention, so every layer's scores are kept), for a
    batch of B sequences of T tokens, width C, H heads, L layers and V tokens, in bytes:

    - arrays: the weights, gradients and AdamW's two moments, 16 a parameter;
    - batch_ids: the input and target ids, two (B, T) int64 matrices;
    - attention: per layer the softmax output (B, H, T, T) at 4 bytes, plus two more
      while one layer's backward pass runs; with dropout, each layer also keeps the
      dropout's noise and output (two more), and the backward pass one more;
    - streams: per layer 16 arrays of (B, T, C) (the input and output of both layer
      norms, copies of the queries, keys and values, the heads joined, the residual
      stream after attention, and the MLP's two (B, T, 4C) arrays), plus 8 while one
      layer's backward pass runs; with dropout, two noise arrays a layer and one for
      the embeddings;
    - logits: four (B, T, V) arrays: the logits, their log-softmax, and the two
      gradients on the way back.

    A part switched off by a break-it switch is counted as if it were on. `extra_bytes`
    (the weight update measurement's arrays) is counted with them. The counted total is
    multiplied by `PEAK_MARGIN`, and the working space (`WORKING_SPACE_STREAMS` stream
    arrays and `WORKING_SPACE_BYTES`) added, and `MPS_BLOCK_BYTES` when `mps` (the run
    trains on MPS), and `extra_allowance_bytes` after the margin (on MPS, the weight
    update measurement's allocator allowance: one heap of `kLargeHeap` per segment and one
    of `kSmallHeap` for its group sums, read from PyTorch 2.15's `MPSAllocator.h`, an
    upper bound rather than a fit; reported as `extra_allowance`). Fitted on 25 December 2026 to the measured
    peaks of 15 runs on a Mac's CPU and MPS (`tests/training_peak_memory.py`): the counted
    arrays alone were 4 to 22% above PyTorch's own count of its live CPU arrays in every
    run, and the total 8% to 2.4 times the largest of each run's measurements (resident
    memory and physical footprint on the CPU, the MPS driver's memory and footprint on MPS),
    the most for the smallest runs. A review's 44 further runs that day (six steps each)
    found the footprint on MPS up to 9% above the estimate without `MPS_BLOCK_BYTES`
    (small runs, and runs of few layers with a large vocabulary); with it the estimate was
    at least 1.23 times the footprint or MPS driver memory of every run on MPS, and at
    least 1.28 times the footprint of every CPU run. Resident memory on macOS is no bound:
    it counts memory freed for reuse, and over 200 steps of two small CPU runs it grew past
    the estimate while their footprint stayed level. Not measured: Linux, CUDA, other
    PyTorch versions.
    """
    B, T = batch_size, architecture.block_size
    C, H, L, V = architecture.n_embd, architecture.n_head, architecture.n_layer, architecture.vocab_size
    dropout = 1 if architecture.dropout > 0 else 0
    scores, stream = FLOAT32_BYTES * B * H * T * T, FLOAT32_BYTES * B * T * C
    parts = {
        "arrays": 4 * parameters * FLOAT32_BYTES,
        "batch_ids": 2 * B * T * INT64_BYTES,
        "attention": scores * (L * (1 + 2 * dropout) + 2 + dropout),
        "streams": stream * (16 * L + 8 + dropout * (2 * L + 1)),
        "logits": 4 * FLOAT32_BYTES * B * T * V,
    }
    counted = sum(parts.values()) + extra_bytes
    numerator, denominator = PEAK_MARGIN
    with_margin = -(-counted * numerator // denominator)  # rounded up, in whole numbers
    working = WORKING_SPACE_STREAMS * stream + WORKING_SPACE_BYTES
    blocks = MPS_BLOCK_BYTES if mps else 0
    return {**parts, "extra": extra_bytes, "counted": counted, "counted_with_margin": with_margin,
            "working_space": working, "mps_blocks": blocks, "extra_allowance": extra_allowance_bytes,
            "total": with_margin + working + blocks + extra_allowance_bytes}


def scratch_memory(parameters: int) -> dict:
    """The named arrays for the CPU scratch encoder, excluding its rollback copies."""
    result = _fp32_memory(parameters, "cpu")
    result["training"]["notes"].append("rollback_working_copies_excluded")
    return result
