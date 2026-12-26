"""The private pipe protocol between the capture host and its fixed CPU child."""

import struct

from modellab.errors import LabError

LENGTHS = struct.Struct("!II")
# What the capture child writes once it has started, before it reads its input.
READY = b"R"
ERRORS = {
    "checkpoint_unreadable": ("The saved CPU checkpoint is unreadable.", 409),
    "checkpoint_too_large": ("The saved checkpoint exceeds the capture limit.", 413),
    "debugger_budget": ("The saved model or batch exceeds the capture limit.", 413),
    "debugger_source_mismatch": ("The capture input does not match the selected saved state.", 409),
    "debugger_unsupported_device": ("This experiment requires a saved CPU model.", 409),
    "debugger_weights_only": ("A weights-only snapshot has no saved training state.", 409),
    "debugger_no_scheduled_update": ("This saved step has no next scheduled update.", 409),
    "debugger_batch_state_unavailable": ("The saved batch generator state is unavailable.", 409),
    "debugger_dropout_state_unavailable": ("This save does not contain usable CPU dropout state.", 409),
    "debugger_batch_mismatch": ("The provided batch does not match the saved training settings.", 409),
    "debugger_probe_unavailable": ("The selected position or array is outside this saved model.", 409),
    "debugger_optimiser_state_unavailable": ("The saved AdamW state cannot support an exact update.", 409),
    "debugger_nonfinite": ("The isolated update has a non-finite value.", 409),
    "debugger_timeout": ("The isolated update exceeded its time limit.", 503),
    "debugger_failed": ("The isolated update did not return a complete capture.", 503),
    # The 120 seconds are `model_debugger_process.STARTUP_SECONDS` (a test keeps them equal).
    "debugger_not_started": ("The process that runs the update did not start: it could not be launched, ended "
                             "before it was ready, or was not ready within 120 seconds. No update was run.", 503),
}
HINT = "Choose a supported full CPU checkpoint and try the capture again."
# Nothing about the checkpoint is known when the process did not start, so its hint differs.
HINTS = {"debugger_not_started": "Close other programs, then try the capture again. If it still does not start, "
                                 "restart the lab."}


def failure(code: str) -> LabError:
    if code not in ERRORS:
        code = "debugger_failed"
    message, status = ERRORS[code]
    return LabError(code, message, HINTS.get(code, HINT), status=status)


def exchange_failure(kind: str) -> LabError:
    """Name a failure of the shared child exchange with this protocol's codes."""
    return failure({"timeout": "debugger_timeout", "budget": "debugger_budget"}.get(kind, "debugger_failed"))
