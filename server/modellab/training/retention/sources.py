"""Track exact in-process uses of saved files in a managed catalogue."""
import threading
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from modellab import storage
from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.errors import LabError
from modellab.training.retention.plan import SaveIdentity

_MAX_USES = 128
_MAX_GROUP = 4
_catalogues = WeakKeyDictionary()
_recording = threading.local()


@dataclass(frozen=True, eq=False)
class OwnGenerations:
    """The exact generation values that one bounded operation's own uses produced."""

    host: object
    values: frozenset[int]


class _Recorder:
    def __init__(self, host):
        self.host = host
        self.values = set()

    def note(self, host, catalogue):
        # Called under transfer_lock immediately after this use moved the counter.
        if host is self.host:
            self.values.add(catalogue.generation)


class _CatalogueUses:
    def __init__(self):
        self.sources = Counter()
        self.uses = 0
        self.generation = 0


class SourceUse:
    """Keep the selected versions in use until the actual operation settles."""

    def __init__(self, catalogue, sources, host=None, recorder=None):
        self._catalogue = catalogue
        self._sources = sources
        self._host = host
        self._recorder = recorder

    def close(self):
        """Release this operation's saved versions once, after its work has ended."""
        with storage.transfer_lock:
            catalogue = self._catalogue
            if catalogue is None:
                return
            self._catalogue = None
            catalogue.uses -= 1
            changed = False
            for source in self._sources:
                catalogue.sources[source] -= 1
                if not catalogue.sources[source]:
                    del catalogue.sources[source]
                    changed = True
            if changed:
                catalogue.generation += 1
                if self._recorder is not None:
                    self._recorder.note(self._host, catalogue)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def protect(data_dir, sources):
    """Register all real versions selected within the storage critical section."""
    # Independent Lab readers already hold shared admission. They do not borrow
    # the host's exact in-process protections, even inside a host operation.
    if catalogue_runtime.reading(data_dir) or (host := catalogue_owner.current(data_dir)) is None:
        return nullcontext()
    versions = frozenset(sources)
    if not 1 <= len(versions) <= _MAX_GROUP or any(source.version is None for source in versions):
        raise ValueError("Protection needs a bounded group of exact saved versions.")
    with storage.transfer_lock:
        host.verify()
        # A verified Owner is unique for its physical catalogue during its lifetime.
        catalogue = _catalogues.get(host)
        if catalogue is None:
            catalogue = _CatalogueUses()
            _catalogues[host] = catalogue
        if catalogue.uses >= _MAX_USES:
            raise LabError("checkpoint_in_use", "The lab is already reading too many saved steps.",
                           "Wait for a saved model operation to finish and try again.", status=409)
        catalogue.uses += 1
        recorder = getattr(_recording, "current", None)
        if versions.difference(catalogue.sources):
            catalogue.generation += 1
            if recorder is not None:
                recorder.note(host, catalogue)
        catalogue.sources.update(versions)
        return SourceUse(catalogue, versions, host, recorder)


def keep_for_work(data_dir, sources):
    """Extend an exact use into the remaining actual request, stream or worker."""
    host = catalogue_owner.current(data_dir)
    if host is None:
        return
    use = protect(data_dir, sources)
    if isinstance(use, SourceUse):
        try:
            catalogue_owner.keep_for_work(host, use.close)
        except BaseException:
            use.close()
            raise


@contextmanager
def recording(data_dir):
    """Attribute exactly the generation changes made by this thread's own new uses.

    Only uses opened by the calling thread inside this scope are recorded, with
    their later release. A use by any other thread or outside the scope is not,
    so its generation change still counts as foreign activity.
    """
    host = catalogue_owner.current(data_dir)
    recorder = _Recorder(host)
    previous = getattr(_recording, "current", None)
    _recording.current = recorder if host is not None else None
    try:
        yield lambda: OwnGenerations(host, frozenset(recorder.values))
    finally:
        _recording.current = previous


def protected(data_dir, run_id) -> tuple[int, frozenset[SaveIdentity]]:
    """Return the current generation and live exact versions for one run."""
    with storage.transfer_lock:
        host = catalogue_owner.current(data_dir)
        catalogue = _catalogues.get(host) if host is not None else None
        if catalogue is None:
            return 0, frozenset()
        return catalogue.generation, frozenset(source for source in catalogue.sources if source.run_id == run_id)


def require_clear(data_dir, run_id, *, format=None, after=None, step=None, include_browser=False):
    """Refuse retirement of a selected portion that actual managed work still uses."""
    _, sources = protected(data_dir, run_id)
    if include_browser:
        from modellab.training.retention import browser as retention_browser

        _, references = retention_browser.protected(data_dir, run_id)
        sources |= references
    if any((format is None or source.format == format) and (after is None or source.step > after)
           and (step is None or source.step == step) for source in sources):
        raise LabError("checkpoint_in_use", "A saved step is still in use.",
                       "Wait for the operation using that step to finish and try again.", status=409)


@contextmanager
def exclusive(data_dir):
    """Exclude independent readers for the actual duration of managed retirement."""
    host = catalogue_owner.current(data_dir)
    if host is not None:
        with host.exclusive():
            yield
    elif catalogue_runtime.enrolled(catalogue_runtime.root_name(data_dir)):
        raise catalogue_runtime.unavailable()
    else:
        yield
