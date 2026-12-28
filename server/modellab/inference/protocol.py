"""The private pipe protocol between a section job and its child (`inference/worker.py`).

The child writes `READY` once Python, PyTorch and the lab's model code have imported.
Only then does the parent send, in one go: `LENGTHS` (two unsigned 32-bit counts), the
request as JSON, and the model's 32-bit weights as a safetensors file (made by the edge
bench's `variants.make_file`, read back by its `variants.build_model`). The child never
opens the data folder: every byte it uses arrives on the pipe. It answers with one JSON
object: the section's result, or `{"error": code}` with a code from `ERRORS`.
"""

import struct

from modellab.edge.protocol import MAX_FILE_BYTES, MAX_WEIGHT_BYTES
from modellab.errors import LabError

READY = b"I"
LENGTHS = struct.Struct("!II")
# The largest request is section 9's: up to 32 prompts and the vocabulary's token texts
# (the lab's largest vocabulary is 8,192 tokens; a byte-pair token of 12 characters is
# about 20 bytes as JSON), well under a megabyte.
MAX_REQUEST_BYTES = 4 * 1024**2
# The model as 32-bit weights: the edge bench's bound, which every section shares.
MAX_MODEL_BYTES = MAX_FILE_BYTES
MAX_INPUT_BYTES = LENGTHS.size + MAX_REQUEST_BYTES + MAX_MODEL_BYTES
# A section's result is its record's body; the store's limit on a record bounds it too
# (`store.MAX_RECORD_BYTES`, set from measured records).
MAX_REPLY_BYTES = 4 * 1024**2

ERRORS = {
    "inference_request": ("The section's job sent its child a request it could not read.", 503),
    "inference_unreadable": ("The child could not rebuild the model from the bytes it was sent.", 503),
    "inference_no_device": ("MPS is not available here, so the section cannot run on it.", 409),
    "inference_refused": ("The section cannot run with these settings on this model.", 409),
    "inference_nonfinite": ("The model gave a score that is not a finite number.", 409),
    "inference_failed": ("The child that measures the section did not return a complete result.", 503),
    # The words of a stop at the limit are made by the job, with the limit and the load
    # it read (`jobs.timeout_error`); this one is for a caller that has no job.
    "inference_timeout": ("Measuring the section took longer than its time limit, so it was stopped and nothing "
                          "was kept.", 503),
    "inference_budget": ("The model or the section's inputs are larger than a section's child accepts.", 413),
    # The 120 seconds are `edge.host.STARTUP_SECONDS` (a test keeps them equal).
    "inference_not_started": ("The process that measures the section did not start: it could not be launched, "
                              "ended before it was ready, or was not ready within 120 seconds. Nothing was "
                              "measured.", 503),
}
HINT = "Try the section again. If it fails again, choose another saved step."
HINTS = {"inference_not_started": "Close other programs, then try again. If it still does not start, restart the lab.",
         "inference_timeout": "Choose smaller settings, or try again when the computer is less busy.",
         "inference_no_device": "Choose the CPU."}


def failure(code: str, message: str | None = None) -> LabError:
    """The lab's error for one of the child's fixed codes (an unknown code is `inference_failed`).

    `message` replaces the fixed words, for a refusal the child explained (a section's
    own words, such as a prompt longer than the context)."""
    if code not in ERRORS:
        code = "inference_failed"
    fixed, status = ERRORS[code]
    return LabError(code, message or fixed, HINTS.get(code, HINT), status=status)
