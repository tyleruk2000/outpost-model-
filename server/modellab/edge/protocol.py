"""The private pipe protocol between the edge bench and its child (`edge/worker.py`).

The child writes `READY` once Python, PyTorch and the lab's model code have imported.
Only then does the parent send, in one go: `LENGTHS` (four unsigned 32-bit counts), the
request as JSON, the 32-bit reference file (empty when the variant is the 32-bit model
itself, and in timing mode), the variant's file, and the held-back windows as
little-endian 32-bit token ids (empty in timing mode).
The child answers with one JSON object: the measurements, or `{"error": code}` with a
code from `ERRORS`.
"""

import struct

from modellab.errors import LabError

READY = b"E"
LENGTHS = struct.Struct("!IIII")
MAX_REQUEST_BYTES = 64 * 1024
# The bench takes models whose 32-bit weights fit in the Model tree's 32 MiB limit; a
# file adds its header (a few kilobytes for these models) and PyTorch's own file more.
MAX_WEIGHT_BYTES = 32 * 1024**2
MAX_FILE_BYTES = MAX_WEIGHT_BYTES + 4 * 1024**2
# Twenty windows at a run's batch and context, plus the shared windows, as 32-bit ids:
# Medium at batch 32 is 20 x 32 x 257 x 4 = 657,920 bytes; the bound allows a batch of
# 512 at a context of 1,024 (42 MB).
MAX_WINDOW_BYTES = 48 * 1024**2
MAX_INPUT_BYTES = LENGTHS.size + MAX_REQUEST_BYTES + 2 * MAX_FILE_BYTES + MAX_WINDOW_BYTES
MAX_REPLY_BYTES = 256 * 1024

ERRORS = {
    "edge_request": ("The bench sent its child a request it could not read.", 503),
    "edge_variant_unreadable": ("The variant's file does not hold this model in its number format.", 409),
    "edge_no_engine": ("PyTorch here has no engine for 8-bit matrix products, so this variant cannot run.", 409),
    "edge_no_device": ("This variant cannot run on the chosen device here: MPS is not available, or PyTorch's "
                       "dynamic 8-bit layers run on the CPU only.", 409),
    "edge_nonfinite":("The variant gave a score that is not a finite number.", 409),
    "edge_failed": ("The child that measures the variant did not return a complete result.", 503),
    "edge_timeout": ("Measuring the variant took longer than its time limit, so it was stopped.", 503),
    "edge_budget": ("The variant's file or held-back windows are larger than the bench allows.", 413),
    # The 120 seconds are `host.STARTUP_SECONDS` (a test keeps them equal).
    "edge_not_started": ("The process that measures the variant did not start: it could not be launched, ended "
                         "before it was ready, or was not ready within 120 seconds. Nothing was measured.", 503),
}
HINT = "Try the bench again. If it fails again, choose a smaller model or another saved step."
HINTS = {"edge_not_started": "Close other programs, then try the bench again. If it still does not start, "
                             "restart the lab.",
         "edge_timeout": "Choose a smaller model, or try again when the computer is less busy."}


def failure(code: str) -> LabError:
    """The lab's error for one of the child's fixed codes (an unknown code is `edge_failed`)."""
    if code not in ERRORS:
        code = "edge_failed"
    message, status = ERRORS[code]
    return LabError(code, message, HINTS.get(code, HINT), status=status)
