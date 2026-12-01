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


def scratch_memory(parameters: int) -> dict:
    """The named arrays for the CPU scratch encoder, excluding its rollback copies."""
    result = _fp32_memory(parameters, "cpu")
    result["training"]["notes"].append("rollback_working_copies_excluded")
    return result
