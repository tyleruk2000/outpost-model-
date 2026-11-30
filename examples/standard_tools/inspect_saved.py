"""Reload a local saved GPT-2 (and optionally its adapter), then inspect and generate."""

import argparse
import json
from pathlib import Path

from train import base_identity, configure_cpu, json_text, load_base, positive_int

from peft import PeftConfig, PeftType, TaskType, get_peft_model
import torch
from transformers import GenerationConfig


def attach_adapter(model, tokeniser, base: Path, adapter: Path):
    """Check a saved adapter's base fingerprint before PEFT loads its local weights."""
    if not all(
        (adapter / name).is_file()
        for name in ("metrics.json", "adapter_config.json", "adapter_model.safetensors")
    ):
        raise ValueError("Use the local output folder from adapt.py for --adapter.")
    metrics = json.loads((adapter / "metrics.json").read_text(encoding="utf-8"))
    if not isinstance(metrics, dict) or metrics.get("base_identity") != base_identity(base, tokeniser):
        raise ValueError("This adapter needs its matching base model and tokeniser. Choose that folder for --model.")
    config = PeftConfig.from_pretrained(adapter, local_files_only=True)
    if config.peft_type != PeftType.LORA or config.task_type != TaskType.CAUSAL_LM:
        raise ValueError("Use a saved causal language model LoRA adapter from adapt.py.")
    config.inference_mode = True
    adapted = get_peft_model(model, config)
    # Unlike from_pretrained, load_adapter returns diagnostics about the new
    # adapter only. Check them before exposing any predictions.
    info = adapted.load_adapter(adapter, "default", torch_device="cpu", local_files_only=True)
    if info.missing_keys:
        missing = ", ".join(info.missing_keys)
        raise ValueError(f"The adapter is missing required LoRA tensors: {missing}. Use a complete adapter folder.")
    if info.unexpected_keys:
        raise ValueError("The adapter tensors do not match its LoRA configuration. Use a complete adapter folder.")
    return adapted


@torch.inference_mode()
def inspect(model, tokeniser, prompt: str, new_tokens: int) -> dict:
    """Read real next-token probabilities and use greedy generation within the context."""
    # The fast tokeniser can return segment IDs. Training used only token and
    # position embeddings, so ask GPT-2 for that same forward calculation.
    encoded = tokeniser(
        prompt, add_special_tokens=False, return_tensors="pt",
        return_token_type_ids=False, verbose=False,
    )
    ids = encoded["input_ids"][0].tolist()
    if not ids:
        raise ValueError("Enter a prompt that encodes to at least one token.")
    context = model.config.max_position_embeddings
    if len(ids) + new_tokens > context:
        raise ValueError(
            f"The prompt has {len(ids)} tokens and the context holds {context}. "
            "Shorten the prompt or ask for fewer --new-tokens."
        )
    model.eval()
    scores = model(**encoded, use_cache=False).logits[0, -1]
    probabilities = scores.softmax(dim=-1)
    top = probabilities.argsort(descending=True, stable=True)[:5].tolist()
    eos = tokeniser.eos_token_id
    pad = tokeniser.pad_token_id
    generated = model.generate(
        **encoded,
        use_model_defaults=False,
        generation_config=GenerationConfig(
            max_new_tokens=new_tokens,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=eos if pad is None else pad,
            bos_token_id=model.config.bos_token_id,
        ),
    )
    new_ids = generated[0, len(ids):].tolist()
    return {
        "prompt_tokens": [
            {"id": token_id, "piece": tokeniser.convert_ids_to_tokens(token_id)} for token_id in ids
        ],
        "next_token_candidates": [
            {
                "id": token_id,
                "piece": tokeniser.convert_ids_to_tokens(token_id),
                "logit": scores[token_id].item(),
                "probability": probabilities[token_id].item(),
            }
            for token_id in top
        ],
        "context_tokens": context,
        "requested_new_tokens": new_tokens,
        "generated_ids": new_ids,
        "generated_text": tokeniser.decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        ),
        "stop_reason": "end_token" if new_ids[-1] == eos else "length",
    }


def main() -> None:
    """Print one JSON inspection of a saved model using local files only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="local GPT-2 and matching tokeniser")
    parser.add_argument("--adapter", type=Path, help="local output from adapt.py")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=positive_int, default=8, help="reply token budget (default: 8)")
    args = parser.parse_args()
    try:
        configure_cpu()
        model, tokeniser = load_base(args.model)
        if args.adapter is not None:
            model = attach_adapter(model, tokeniser, args.model, args.adapter)
        print(json_text(inspect(model, tokeniser, args.prompt, args.new_tokens)))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
