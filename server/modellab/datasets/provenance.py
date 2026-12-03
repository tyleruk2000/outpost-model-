"""What a run trained on, exactly, and whether that is still so.

A new run's config carries `trained_on` (`trained_on`): the dataset's fingerprint,
privacy mark, the hash of each split's text, the cleaning steps it was made with,
the tokeniser's hash and how windows are sampled, so a result can be traced to the exact data.
`check_trained_on` compares that record with the dataset and tokeniser as they are now.
"""

from modellab.errors import LabError


def _text_hashes(directory, info) -> tuple[str, dict]:
    """A dataset's fingerprint and the SHA-256 of each split's text. A dataset kept as
    text files has no fingerprint in its manifest: its text files are hashed now (kept
    while their size and time stay the same), and its fingerprint made from those hashes
    as a converted dataset's would be, with no cleaning."""
    from modellab.datasets import records
    from modellab.datasets.store import text_file_sha256

    if info.format_version >= 2:
        return info.fingerprint, {name: split["text_sha256"] for name, split in info.splits.items()}
    hashes = {name: text_file_sha256(directory / f"{split}.txt") for split, name in records.FILE_SPLITS.items()}
    return records.fingerprint(hashes, [], records.SPLIT_RULE), hashes


def trained_on(data_dir, config: dict, train_tokens: int | None = None, *, max_tokeniser_bytes: int | None = None) -> dict:
    """What a run with `config` trains on, exactly, for its config: the dataset (its
    fingerprint, privacy mark, split text hashes and cleaning steps),
    the tokeniser (the hash of its `tokeniser.json`) and how windows are sampled, with
    what its steps come to against `train_tokens` (`shards.sampling_plan`)."""
    import hashlib
    from datetime import UTC, datetime
    from pathlib import Path

    from modellab.datasets.shards import check_sampling, sampling_plan
    from modellab.datasets.store import dataset_dir, get_dataset
    from modellab.tokenisers.store import tokeniser_sha256

    info = get_dataset(data_dir, config["dataset_id"])
    fingerprint, texts = _text_hashes(dataset_dir(data_dir, info.id), info)
    if max_tokeniser_bytes is None:
        path = Path(data_dir) / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
        tokeniser_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        tokeniser_digest = tokeniser_sha256(data_dir, config["tokeniser_id"], max_bytes=max_tokeniser_bytes)
    return {
        "dataset_id": info.id,
        "dataset_name": info.name,
        "dataset_private": info.private,
        "format_version": info.format_version,
        "dataset_fingerprint": fingerprint,
        "text_sha256": texts,
        "cleaning": [{"name": step["name"], "options": step["options"]} for step in (info.cleaning or {}).get("steps", [])],
        "tokeniser_id": config["tokeniser_id"],
        "tokeniser_sha256": tokeniser_digest,
        "sampling": check_sampling(config),
        "sampling_plan": (
            sampling_plan(config, train_tokens) if all(key in config for key in ("batch_size", "block_size", "steps")) else None
        ),
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def private_training_warning(config: dict) -> dict[str, str] | None:
    """The warning for sharing or serving a run with private training input.

    The saved provenance supplies the name and privacy mark even if the dataset's
    files have since been moved or lost.
    """
    recorded = config.get("trained_on")
    if not isinstance(recorded, dict) or recorded.get("dataset_private") is not True:
        return None
    from modellab.fine_tuning import NATIVE_MARKER

    lineage = config.get(NATIVE_MARKER)
    privacy = lineage.get("privacy") if isinstance(lineage, dict) else None
    source = lineage.get("source") if isinstance(lineage, dict) else None
    if (isinstance(privacy, dict) and privacy.get("parent_private") is True and privacy.get("dataset_private") is False
            and isinstance(source, dict) and isinstance(source.get("run_id"), str) and type(source.get("step")) is int):
        return {
            "code": "private_training_data",
            "dataset_id": recorded.get("dataset_id", ""),
            "dataset_name": recorded.get("dataset_name", ""),
            "message": (f"This model started from the private saved model {source['run_id']!r}, step {source['step']}. "
                        "It may repeat parts of private training text."),
        }
    dataset_id = recorded.get("dataset_id", "")
    dataset_name = recorded.get("dataset_name") or dataset_id or "Unknown dataset"
    return {
        "code": "private_training_data",
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "message": (
            f"The training input is the private dataset {dataset_name!r}. "
            "A model trained on it may repeat parts of its writing word for word."
        ),
    }


def require_private_training_confirmation(config: dict) -> None:
    """Refuse unconfirmed use of a model with private training input."""
    if warning := private_training_warning(config):
        error = LabError(
            warning["code"],
            warning["message"],
            "Set confirm_private to true to continue with this model.",
            status=403,
        )
        error.param = "confirm_private"  # the OpenAI-compatible error also names the field
        raise error


def check_trained_on(data_dir, config: dict, step: int = 0) -> dict:
    """Whether a run's data is still what it trained on: `{"state", "message",
    "recorded", "now", "epochs_done"}`, the state one of "same", "same_text" (the text
    of every split is the same but the record of how it was made differs), "changed",
    "gone" and "not_recorded" (a run made before runs recorded it). `epochs_done` is
    what the run's `step` steps come to in passes over the text (`shards.sampling_plan`),
    None when that is not known."""
    recorded = config.get("trained_on")
    if not isinstance(recorded, dict):
        return {"state": "not_recorded", "recorded": None, "now": None, "epochs_done": None,
                "message": "This run was made before runs recorded exactly what they trained on."}  # fmt: skip
    plan = recorded.get("sampling_plan") or {}
    epochs_done = None
    if plan.get("mode") == "epochs" and plan.get("steps_per_epoch"):
        epochs_done = step / plan["steps_per_epoch"]
    elif plan.get("train_tokens"):
        # Random windows: the input tokens so far over the tokens of the training split.
        epochs_done = step * plan["tokens_per_step"] / plan["train_tokens"]
    try:
        now = trained_on(data_dir, {**config, "sampling": recorded.get("sampling", "random")})
    except (LabError, OSError) as error:
        why = error.message if isinstance(error, LabError) else f"a file cannot be read ({error.strerror})"
        return {"state": "gone", "recorded": recorded, "now": None, "epochs_done": epochs_done,
                "message": f"The dataset or tokeniser this run trained on is no longer usable: {why.rstrip('.')}."}  # fmt: skip
    same_tokeniser = now["tokeniser_sha256"] == recorded.get("tokeniser_sha256")
    if same_tokeniser and now["dataset_fingerprint"] == recorded.get("dataset_fingerprint"):
        state, message = "same", "The dataset and tokeniser are exactly as they were when this run was made."
    elif same_tokeniser and now["text_sha256"] == recorded.get("text_sha256"):
        state, message = "same_text", "The text of every split is the same, but the record of how the dataset was made has changed."
    else:
        state, message = "changed", "The dataset or tokeniser has changed since this run was made, so its results may not be reproduced from them."
    return {"state": state, "message": message, "recorded": recorded, "now": now, "epochs_done": epochs_done}


