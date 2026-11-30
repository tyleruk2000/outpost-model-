"""Train a local GPT-2 LoRA adapter while keeping its base weights and tokeniser."""

import hashlib
import json
from pathlib import Path
import re

from train import (
    BLOCK_SIZE,
    Document,
    base_identity,
    check_output,
    configure_cpu,
    fit,
    json_text,
    load_base,
    read_split,
    save_records,
    staged_output,
    training_parser,
)

from peft import LoraConfig, TaskType, get_peft_model
import torch


def weights_digest(model, *, trainable: bool) -> str:
    """Hash actual parameter bytes so the run checks what did and did not change."""
    digest = hashlib.sha256()
    for name, weight in model.named_parameters():
        if weight.requires_grad == trainable:
            digest.update(name.encode("utf-8"))
            digest.update(weight.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validation_scope(base: Path, held_out: list[Document]) -> str:
    """Reject exact overlap with a recorded base split, or report unknown provenance."""
    unknown = "adapter_updates_only_base_training_unknown"
    split = base / "split.json"
    if not split.is_file():
        return unknown
    try:
        records = json.loads(split.read_text(encoding="utf-8"))
        if not isinstance(records["seed"], int) or not records["train"] or not records["validation"]:
            return unknown
        hashes = {record["sha256"] for record in records["train"]}
        if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes):
            return unknown
    except (KeyError, TypeError, ValueError):
        return unknown

    overlap = [doc.path for doc in held_out if doc.sha256 in hashes]
    if overlap:
        examples = ", ".join(overlap[:3])
        raise ValueError(f"Validation includes recorded base training text ({examples}). "
                         "Choose adaptation texts with separate validation documents.")
    return "adapter_updates_and_recorded_base_training_no_exact_overlap"


def main() -> None:
    """Attach LoRA to GPT-2's packed query/key/value projections and train just LoRA."""
    parser = training_parser(__doc__, learning_rate=0.005)
    parser.add_argument("--model", type=Path, required=True, help="local GPT-2 and matching tokeniser")
    args = parser.parse_args()
    try:
        check_output(args.output)
        train, held_out = read_split(args.texts)
        configure_cpu()
        base, tokeniser = load_base(args.model)
        scope = validation_scope(args.model, held_out)
        identity = base_identity(args.model, tokeniser)
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["c_attn"],
            r=4,
            lora_alpha=8,
            fan_in_fan_out=True,  # GPT-2's Conv1D stores projection weights input by output.
            bias="none",
        )
        model = get_peft_model(base, config)
        trainable = [name for name, weight in model.named_parameters() if weight.requires_grad]
        if not trainable or any(".lora_" not in name for name in trainable):
            raise RuntimeError("Expected only LoRA matrices to be trainable.")
        frozen_before = weights_digest(model, trainable=False)
        trainable_before = weights_digest(model, trainable=True)
        metrics = fit(
            model, tokeniser, train, held_out, steps=args.steps,
            block_size=min(BLOCK_SIZE, base.config.max_position_embeddings), learning_rate=args.learning_rate,
        )
        metrics.update(
            base_identity=identity,
            validation_scope=scope,
            frozen_weights_unchanged=frozen_before == weights_digest(model, trainable=False),
            trainable_weights_changed=trainable_before != weights_digest(model, trainable=True),
            trainable_weight_names=trainable,
        )
        if not metrics["frozen_weights_unchanged"]:
            raise RuntimeError("Base weights changed. Adapter results were not saved.")
        with staged_output(args.output) as result:
            model.save_pretrained(result, safe_serialization=True, save_embedding_layers=False)
            tokeniser.save_pretrained(result)
            save_records(result, train, held_out, metrics)
        print(json_text(metrics))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
