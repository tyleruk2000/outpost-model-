"""The guided training lesson's run marker and measured loss recipe."""

LESSON_MARKER = "training_lesson"
LESSON_VERSION = 1
OBSERVATION_VERSION = 1
# Twenty draws give a steadier estimate of loss than one batch.
EVAL_BATCHES = 20
EVAL_SEED_OFFSET = 1


def has_training_lesson_marker(config: dict) -> bool:
    """Whether this record carries the current lesson version."""
    marker = config.get(LESSON_MARKER)
    return type(marker) is int and marker == LESSON_VERSION


def is_training_lesson(config: dict) -> bool:
    """Whether the server admitted this run as the current version of the lesson."""
    provenance = config.get("trained_on")
    # Earlier runs could store arbitrary top-level settings. The worker writes
    # the provenance itself when admitting a new run.
    return (has_training_lesson_marker(config) and isinstance(provenance, dict)
            and has_training_lesson_marker(provenance))


def lesson_evaluation_recipe(config: dict) -> dict:
    """Describe the loss calculation and the exact encoded splits it measures.

    The evaluator resets a CPU generator to this seed separately for each split.
    The same recipe and split IDs give the same sequence of windows for that split.
    """
    splits = config["input_evidence"]["splits"]
    return {
        "evaluator_version": 1,
        "window_selection": "uniform_random_windows_with_replacement",
        "split_ids_sha256": {name: splits[name]["ids_sha256"] for name in ("train", "val")},
        "seed": config["seed"] + EVAL_SEED_OFFSET,
        "batches": EVAL_BATCHES,
        "batch_size": config["batch_size"],
        "block_size": config["block_size"],
        "units": "nats_per_token",
    }
