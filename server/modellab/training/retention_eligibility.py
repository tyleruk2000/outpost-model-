"""Every rule that decides whether a run may have a retention policy or lose a full checkpoint.

Each refusal is a structured `LabError` code that the Storage screen can explain.
The owner's decisions of 6 December 2026 set two of them: a finished run keeps
all of its full checkpoints (D3), and so does a run that needs MPS or CUDA,
because the continued-training check runs on the CPU only (D5).
"""
from modellab.errors import LabError
from modellab.training.lesson import is_training_lesson

# code: (message, hint)
REFUSALS = {
    "retention_not_enrolled": (
        "Saved-file limits are not switched on for this lab's data folder.",
        "The owner of this lab can switch them on by hand; see the checkpoint retention plan.",
    ),
    "retention_unsupported_kind": (
        "This kind of run cannot have a saved-file limit.",
        "Only ordinary GPT runs can have one.",
    ),
    "retention_training_lesson": (
        "The training lesson's run keeps every saved file.",
        "Start your own run to try a saved-file limit.",
    ),
    "retention_tiny_laboratory": (
        "A tiny laboratory run keeps every saved file.",
        "Start an ordinary run to try a saved-file limit.",
    ),
    "retention_run_archived": (
        "This run's saved files are in an archive.",
        "Restore the run before changing its saved files.",
    ),
    "retention_run_moving": (
        "This run's saved files are being moved or written.",
        "Wait for the move or save to finish, then preview again.",
    ),
    "retention_run_active": (
        "This run is training, paused or waiting to train.",
        "Stop it and wait for its work to finish, then check again.",
    ),
    "retention_run_finished": (
        "A finished run keeps all of its full checkpoints.",
        "Only its snapshots can be removed. A full checkpoint can only be removed from a run that can still continue.",
    ),
    "retention_needs_accelerator": (
        "This run trains on MPS or CUDA, so its full checkpoints are all kept.",
        "The continued-training check runs on the CPU only. Only snapshots can be removed from this run.",
    ),
    "retention_no_full_checkpoint": (
        "This run has no full checkpoint to check.",
        "Only snapshots can be removed until the run has saved a full checkpoint.",
    ),
}


def refused(code: str) -> LabError:
    """The one public refusal for a rule in this module."""
    message, hint = REFUSALS[code]
    return LabError(code, message, hint, status=409)


def policy_refusal(stored: dict, archive: dict | None, placed: dict | None, live: bool) -> str | None:
    """Why a run may not have a retention policy written, or None when it may.

    `stored` is the run's config.json record, `archive` its archive state, `placed`
    its named-weights record and `live` whether a transfer holds the run right now.
    """
    config = stored.get("config")
    if stored.get("kind") != "gpt" or not isinstance(config, dict):
        return "retention_unsupported_kind"
    if is_training_lesson(config):
        return "retention_training_lesson"
    if "tiny_laboratory" in config:
        return "retention_tiny_laboratory"
    if archive and archive.get("archived"):
        return "retention_run_archived"
    if live or (archive and archive.get("action")) or (placed is not None and (placed.get("pending") or placed.get("staging"))):
        return "retention_run_moving"
    return None


def full_refusal(status: str, device: str | None) -> str | None:
    """Why a run's older full checkpoints must all be kept, or None when a check may authorise one.

    `status` is the run's recorded status and `device` the device the run trains on
    (None when it cannot be resolved here, which counts as needing an accelerator).
    """
    if status in ("running", "paused", "queued"):
        return "retention_run_active"
    if status == "finished":
        return "retention_run_finished"
    if device != "cpu":
        return "retention_needs_accelerator"
    return None
