"""Train a local byte-level BPE tokeniser and a tiny GPT-2 from scratch."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

# Set these before importing libraries that can access the Hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GPT2Config
from transformers import PreTrainedTokenizerFast


SEED = 42
BLOCK_SIZE = 64
BATCH_SIZE = 4
EOS = "<|endoftext|>"
PAD = "<|pad|>"


@dataclass(frozen=True)
class Document:
    """One distinct UTF-8 document and its provenance relative to the input folder."""

    path: str
    text: str
    sha256: str


def positive_int(value: str) -> int:
    """Read an argument that must be a positive whole number."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("choose a whole number of at least one")
    return number


def positive_rate(value: str) -> float:
    """Read a finite learning rate greater than zero."""
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("choose a learning rate greater than zero and finite")
    return rate


def training_parser(description: str, learning_rate: float) -> argparse.ArgumentParser:
    """Give the scratch and adapter scripts the same corpus, step and output options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--texts", required=True, type=Path, help="folder of UTF-8 .txt or .md files")
    parser.add_argument("--output", required=True, type=Path, help="a new directory for saved files")
    parser.add_argument("--steps", required=True, type=positive_int, help="number of optimiser updates")
    parser.add_argument("--learning-rate", type=positive_rate, default=learning_rate,
                        help=f"AdamW learning rate (default: {learning_rate})")
    return parser


def configure_cpu() -> None:
    """Use one CPU thread and a fixed PyTorch seed for the small examples."""
    torch.set_num_threads(1)
    torch.manual_seed(SEED)


def read_split(root: Path) -> tuple[list[Document], list[Document]]:
    """Hold out whole documents before tokenisation, keeping one copy of exact repeats."""
    if not root.is_dir():
        raise ValueError(f"Choose a local text folder for --texts. No folder at {root}.")
    documents = []
    seen = set()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"} or path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as error:
            raise ValueError(f"Save {path} as UTF-8 text and try again.") from error
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text and digest not in seen:
            seen.add(digest)
            documents.append(Document(path.relative_to(root).as_posix(), text, digest))
    if len(documents) < 2:
        raise ValueError("Add at least two distinct non-empty UTF-8 .txt or .md files to --texts.")
    random.Random(SEED).shuffle(documents)
    held_out = max(1, len(documents) // 5)
    return documents[held_out:], documents[:held_out]


def train_tokeniser(documents: list[Document]) -> PreTrainedTokenizerFast:
    """Learn merges from training texts and begin with an alphabet covering every byte."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=384,
        min_frequency=2,
        special_tokens=[PAD, EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    backend.train_from_iterator((doc.text for doc in documents), trainer=trainer, length=len(documents))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=PAD,
        eos_token=EOS,
        model_max_length=BLOCK_SIZE,
    )


def windows(tokeniser, documents: list[Document], block_size: int) -> list[list[int]]:
    """Make separate document windows with a one-token overlap so each target is counted once."""
    result = []
    for doc in documents:
        ids = tokeniser.encode(doc.text, add_special_tokens=False, verbose=False)
        # The end marker is itself a next-token target. Every document starts afresh.
        ids.append(tokeniser.eos_token_id)
        result.extend(ids[start : start + block_size] for start in range(0, len(ids) - 1, block_size - 1))
    if not result:
        raise ValueError("Add documents with enough text for the model's tokeniser to encode.")
    return result


def batches_loss(model, rows: list[list[int]], pad_id: int) -> torch.Tensor:
    """Right-pad a batch and let GPT-2 shift the labels once to learn the following token."""
    length = max(map(len, rows))
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    for index, row in enumerate(rows):
        ids[index, : len(row)] = torch.tensor(row)
        attention[index, : len(row)] = 1
    # -100 removes artificial padding from the loss, even when EOS also serves as pad_id.
    labels = ids.masked_fill(attention == 0, -100)
    return model(input_ids=ids, attention_mask=attention, labels=labels, use_cache=False).loss


@torch.no_grad()
def held_out_loss(model, held_out: list[list[int]], pad_id: int) -> tuple[float, int]:
    """Measure mean next-token loss over the held-out targets, weighted by their count."""
    model.eval()
    total_loss = 0.0
    total_targets = 0
    for start in range(0, len(held_out), BATCH_SIZE):
        batch = held_out[start : start + BATCH_SIZE]
        targets = sum(len(row) - 1 for row in batch)
        total_loss += batches_loss(model, batch, pad_id).item() * targets
        total_targets += targets
    return total_loss / total_targets, total_targets


def fit(model, tokeniser, train: list[Document], held_out: list[Document], *,
        steps: int, block_size: int, learning_rate: float) -> dict:
    """Measure validation, update trainable weights on training windows, then measure again."""
    training_windows = windows(tokeniser, train, block_size)
    validation_windows = windows(tokeniser, held_out, block_size)
    pad_id = tokeniser.pad_token_id
    if pad_id is None:
        pad_id = tokeniser.eos_token_id
    # GPT-2 in this Transformers release falls back to this loss. Name it explicitly.
    model_to_configure = model.get_base_model() if hasattr(model, "get_base_model") else model
    model_to_configure.loss_type = "ForCausalLM"
    before, targets = held_out_loss(model, validation_windows, pad_id)
    if not math.isfinite(before):
        raise ValueError("Initial validation loss is non-finite. Check the model weights and matching tokeniser.")
    trainable = [weight for weight in model.parameters() if weight.requires_grad]
    optimiser = torch.optim.AdamW(trainable, lr=learning_rate)
    sample = random.Random(SEED)
    model.train()
    for _ in range(steps):
        batch = sample.choices(training_windows, k=BATCH_SIZE)
        optimiser.zero_grad(set_to_none=True)
        loss = batches_loss(model, batch, pad_id)
        if not torch.isfinite(loss):
            raise ValueError("Training loss became non-finite. Rerun with a smaller --learning-rate.")
        loss.backward()
        optimiser.step()
    after, _ = held_out_loss(model, validation_windows, pad_id)
    if not math.isfinite(after):
        raise ValueError("Validation loss became non-finite after training. Rerun with a smaller --learning-rate.")
    return {
        "device": "cpu",
        "seed": SEED,
        "steps": steps,
        "block_size": block_size,
        "batch_size": BATCH_SIZE,
        "learning_rate": learning_rate,
        "training_windows": len(training_windows),
        "validation_windows": len(validation_windows),
        "validation_target_tokens": targets,
        "last_batch_loss": loss.item(),
        "validation_loss_before": before,
        "validation_loss_after": after,
        "vocabulary_size": len(tokeniser),
        "model_parameters": sum(weight.numel() for weight in model.parameters()),
        "trainable_parameters": sum(weight.numel() for weight in trainable),
        "versions": {
            "python": sys.version.split()[0],
            **{name: version(name) for name in
               ("torch", "tokenizers", "transformers", "peft", "accelerate", "safetensors")},
        },
    }


def check_output(path: Path) -> None:
    """Refuse to overwrite an earlier result or write through a symbolic link."""
    if path.exists() or path.is_symlink():
        raise ValueError(f"Choose a new output folder for --output. {path} already exists.")


def _publish_directory(source: Path, output: Path) -> None:
    """Move a complete result into a free destination without replacing any folder."""
    # Ordinary POSIX rename can replace an existing empty directory. Both platforms
    # in this project provide an exclusive rename which leaves that directory intact.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4  # RENAME_EXCL
    else:
        rename, flag = getattr(libc, "renameat2", None), 1  # RENAME_NOREPLACE on Linux
    if rename is None:
        raise OSError(errno.ENOTSUP, "Choose an output filesystem that supports exclusive directory moves.")
    source_parent = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        output_parent = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if rename(source_parent, os.fsencode(source.name), output_parent, os.fsencode(output.name), flag):
                number = ctypes.get_errno()
                if number in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise ValueError(f"Choose a new output folder for --output. {output} already exists.")
                if number in {errno.ENOSYS, errno.ENOTSUP, errno.EINVAL}:
                    raise OSError(number, "Choose an output filesystem that supports exclusive directory moves.")
                raise OSError(number, os.strerror(number), output)
        finally:
            os.close(output_parent)
    finally:
        os.close(source_parent)


@contextmanager
def staged_output(output: Path) -> Iterator[Path]:
    """Write under a private sibling and publish only after saving every file succeeds."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".standard-tools-", dir=output.parent) as private:
        result = Path(private) / "result"
        result.mkdir()
        yield result
        _publish_directory(result, output)


def json_text(data: dict) -> str:
    """Keep metrics and inspection results readable and reject non-finite JSON numbers."""
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)


def save_records(output: Path, train: list[Document], held_out: list[Document], metrics: dict) -> None:
    """Save per-file provenance and measured metrics, without copying the source text."""
    split = {
        "seed": SEED,
        "train": [{"path": doc.path, "sha256": doc.sha256} for doc in train],
        "validation": [{"path": doc.path, "sha256": doc.sha256} for doc in held_out],
    }
    (output / "split.json").write_text(json_text(split) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(json_text(metrics) + "\n", encoding="utf-8")


def load_base(path: Path):
    """Load one local, standard, unquantised GPT-2 and its exact fast tokeniser."""
    if not path.is_dir():
        raise ValueError(f"Choose a local model folder for --model. No folder at {path}.")
    if not all((path / name).is_file() for name in ("config.json", "model.safetensors", "tokenizer_config.json")):
        raise ValueError("Use a saved GPT-2 folder with config.json, model.safetensors and its original tokeniser.")
    if (path / "adapter_config.json").exists():
        raise ValueError("Point --model at the complete base GPT-2 folder, not an adapter.")
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if config.model_type != "gpt2" or getattr(config, "quantization_config", None) is not None:
        raise ValueError("Use an unquantised GPT-2 causal language model for this CPU example.")
    tokeniser = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    if (
        not tokeniser.is_fast
        or tokeniser.eos_token_id is None
        or set(tokeniser.get_vocab().values()) != set(range(config.vocab_size))
    ):
        raise ValueError("Use the model's matching fast tokeniser with its original IDs and an EOS token.")
    expected_tokeniser = getattr(config, "standard_tools_tokeniser_sha256", None)
    if expected_tokeniser is not None and expected_tokeniser != tokeniser_identity(tokeniser):
        raise ValueError("Restore the original scratch tokeniser saved alongside these weights.")
    if config.max_position_embeddings < 2:
        raise ValueError("Use a model whose context fits at least two tokens.")
    model, info = AutoModelForCausalLM.from_pretrained(
        path, config=config, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, output_loading_info=True,
    )
    # Transformers already accounts for GPT-2's tied embedding/readout alias. A
    # missing key here is a required tensor that would otherwise be initialised.
    if info["missing_keys"]:
        missing = ", ".join(info["missing_keys"])
        raise ValueError(f"The checkpoint is missing required base tensors: {missing}. Use a complete model folder.")
    if info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("The checkpoint tensors do not match its GPT-2 configuration. Use a complete model folder.")
    return model, tokeniser


def tokeniser_identity(tokeniser) -> str:
    """Fingerprint the token IDs, encoding rules and special tokens."""
    token_rules = {
        "backend": tokeniser.backend_tokenizer.to_str(),
        "special_tokens": tokeniser.special_tokens_map,
        "pad_token_id": tokeniser.pad_token_id,
        "bos_token_id": tokeniser.bos_token_id,
        "eos_token_id": tokeniser.eos_token_id,
    }
    return hashlib.sha256(json_text(token_rules).encode("utf-8")).hexdigest()


def base_identity(path: Path, tokeniser) -> dict:
    """Fingerprint the base files and the tokeniser rules so a moved copy still matches."""
    digests = {}
    for name in ("config.json", "model.safetensors"):
        with (path / name).open("rb") as file:
            digests[name] = hashlib.file_digest(file, "sha256").hexdigest()
    digests["tokeniser"] = tokeniser_identity(tokeniser)
    return digests


def main() -> None:
    """Train and save a small GPT-2, its tokeniser and its two split records."""
    parser = training_parser(__doc__, learning_rate=0.003)
    args = parser.parse_args()
    try:
        check_output(args.output)
        train, held_out = read_split(args.texts)
        configure_cpu()
        tokeniser = train_tokeniser(train)
        fingerprint = tokeniser_identity(tokeniser)
        config = GPT2Config(
            vocab_size=len(tokeniser), n_positions=BLOCK_SIZE, n_embd=32, n_layer=2, n_head=4,
            pad_token_id=tokeniser.pad_token_id, bos_token_id=tokeniser.eos_token_id,
            eos_token_id=tokeniser.eos_token_id,
            standard_tools_tokeniser_sha256=fingerprint,
        )
        model = AutoModelForCausalLM.from_config(config)
        metrics = fit(
            model, tokeniser, train, held_out,
            steps=args.steps, block_size=BLOCK_SIZE, learning_rate=args.learning_rate,
        )
        metrics["tokeniser_sha256"] = fingerprint
        with staged_output(args.output) as result:
            model.save_pretrained(result, safe_serialization=True)
            tokeniser.save_pretrained(result)
            save_records(result, train, held_out, metrics)
        print(json_text(metrics))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
