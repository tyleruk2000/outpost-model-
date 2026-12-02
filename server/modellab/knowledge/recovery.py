"""Durable pre-generation intent, without restarting work or inventing lost tokens."""
import logging
import re
from contextlib import contextmanager

from modellab.errors import LabError

from .limits import MAX_COMPARISON_BYTES
from .store import _read, _write
from .types import canonical_bytes

logger = logging.getLogger(__name__)
_PENDING = re.compile(r"\.pending-([0-9a-f]{32})")


@contextmanager
def pending_attempt(store, interrupted):
    """The job retains this context until its terminal receipt has been published."""
    raw = canonical_bytes(interrupted)
    if len(raw) > MAX_COMPARISON_BYTES:
        raise LabError("knowledge_comparison_limit", "The comparison input exceeds its storage limit.",
                       "Choose fewer passages.", 413)
    with store._folder("comparisons", create=True) as entries:
        name = f".pending-{interrupted.id}"
        entries.mkdir(name)
        with entries.folder(name) as pending:
            _write(pending, "evidence.json", raw)
            pending.fsync(strict=True)
        entries.fsync(strict=True)
        try:
            yield
        except BaseException:
            # A later startup publishes the interrupted receipt unless the terminal
            # receipt already exists. No model or original dataset is needed.
            raise
        else:
            entries.remove_folder(name)
            entries.fsync(strict=True)


def recover_attempts(store):
    try:
        with store._folder("comparisons") as entries, entries.scan() as rows:
            for row in rows:
                match = _PENDING.fullmatch(row.name)
                if match is None:
                    continue
                identifier = match[1]
                try:
                    with entries.folder(row.name) as pending:
                        interrupted = store._decode("comparisons", identifier,
                                                    _read(pending, "evidence.json", MAX_COMPARISON_BYTES))
                    try:
                        store.load("comparisons", identifier)
                    except LabError as error:
                        if error.code != "knowledge_evidence_missing":
                            raise
                        store.save("comparisons", interrupted)
                    entries.remove_folder(row.name)
                    entries.fsync(strict=True)
                except (LabError, OSError):
                    logger.warning("A knowledge comparison recovery record could not be read; it was retained.")
    except (FileNotFoundError, LabError):
        return
