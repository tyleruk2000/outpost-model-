"""Write one run's retention policy, only while a confirmed proposal is being applied.

The policy is a record of what the person chose. Writing it removes nothing: only
`retention_apply`, after a fresh check of each file, removes what the person confirmed.
Writing Keep all turns the policy off. Nothing writes a policy at start-up or after a save.
"""
import hashlib
import os
import secrets

from modellab import storage
from modellab.errors import LabError
from modellab.catalogue.runtime import read_bytes
from modellab.training import placed_weights
from modellab.training.retention import confirmation as retention_confirmation, eligibility as retention_eligibility
from modellab.training.retention.plan import Policy, read_policy
from modellab.training.retention.publication import read_unchanged

POLICY = "checkpoint-retention.json"
_MAX_RECORD = 2 * 1024**2


def changed():
    """The policy on disk is not the one the person previewed."""
    return LabError("retention_policy_changed", "The run's saved-file policy changed after the preview.",
                    "Check the current saved files and confirm a fresh preview.", status=409)


def unclaimed():
    """No confirmation for this run is being applied in this context."""
    return LabError("retention_policy_unclaimed", "A saved-file policy can only be written for a confirmed preview.",
                    "Preview the saved files and confirm the preview.", status=409)


def failed():
    """The storage refused the write (for example, it is full)."""
    return LabError("retention_policy_write_failed", "The saved-file policy could not be written.",
                    "Check that the run's storage has free space and is writable, then try again.", status=507)


def current_sha256(local) -> str | None:
    """The SHA-256 of the policy file's bytes, or None when there is no policy file."""
    try:
        return hashlib.sha256(read_bytes(local, POLICY, 4096)).hexdigest()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise changed() from error


def check_run(local):
    """Refuse a run that may not have a policy, with the structured reason."""
    try:
        stored = read_unchanged(local, "config.json", 4 * 1024**2)[0]
        archive = storage._state(local, limit=_MAX_RECORD)
        placed = placed_weights.load(local.path, opened=local, limit=_MAX_RECORD)
    except (LabError, OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise changed() from error
    if not isinstance(stored, dict) or stored.get("id") != local.path.name:
        raise changed()
    reason = retention_eligibility.policy_refusal(stored, archive, placed, local.path in storage._live)
    if reason is not None:
        raise retention_eligibility.refused(reason)


def write(local, policy: Policy, expected_sha256: str | None) -> str:
    """Replace `checkpoint-retention.json` in the open run folder `local` with `policy`, atomically.

    Only under a held confirmation claim for this run (which holds the managed
    exclusive admission and the transfer lock), and only if the file on disk is
    still the one previewed: its SHA-256 equals `expected_sha256` (None: absent).
    Returns the SHA-256 of the bytes written. On any failure the earlier policy
    file is unchanged and no temporary file is left.
    """
    if retention_confirmation.claimed_run() != local.path.name:
        raise unclaimed()
    check_run(local)
    if current_sha256(local) != expected_sha256:
        raise changed()
    raw = policy.model_dump_json().encode()
    if read_policy(raw) != policy:
        raise changed()
    temporary = f".{POLICY}.{secrets.token_hex(8)}.tmp"
    try:
        with local.open(temporary, "xb", permissions=0o600) as record:
            record.write(raw)
            record.flush()
            os.fsync(record.fileno())
        if current_sha256(local) != expected_sha256:
            raise changed()
        local.rename(temporary, POLICY)
        local.fsync()
    except LabError:
        local.unlink(temporary)
        raise
    except OSError as error:
        local.unlink(temporary)
        raise failed() from error
    written = current_sha256(local)
    if written != hashlib.sha256(raw).hexdigest():
        raise changed()
    return written
