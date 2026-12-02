"""Read immutable projection inputs through the exact saved checkpoint observer."""

from collections.abc import Callable
from pathlib import Path
from threading import Lock
from weakref import WeakSet

from modellab import storage
from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.model_projections_jobs import ProjectionJobs
from modellab.inspect.model_projections_math import EmbeddingTable, ProjectionBudget, check_table_shape
from modellab.inspect.model_projections_records import ExactSource, ObservedEmbedding, SavedSource, TokeniserIdentity, TokenPiece
from modellab.kinds import registry
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.bpe import BPETokeniser


def _check_shape(vocabulary: int, width: int) -> None:
    try:
        check_table_shape(vocabulary, width)
    except ProjectionBudget as error:
        raise LabError("projection_budget", "The saved embedding table exceeds the map limits.",
                       "Choose a saved model with a smaller vocabulary or embedding width.", status=413) from error


def _piece(tokeniser: Tokeniser, token_id: int) -> TokenPiece:
    if isinstance(tokeniser, BPETokeniser):
        raw = tokeniser._token_bytes(token_id)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return TokenPiece(id=token_id, text=raw.decode("utf-8", errors="replace"), kind="partial_utf8", bytes_hex=raw.hex(" "))
        return TokenPiece(id=token_id, text=text, kind="piece", bytes_hex=raw.hex(" "))
    return TokenPiece(id=token_id, text=tokeniser.token_text(token_id),
                      kind="unknown" if token_id == tokeniser.unknown_id else "piece")


class CheckedEmbeddingProvider:
    def __init__(self, data_dir: Path):
        self._data_dir = data_dir

    @staticmethod
    def _request(source: ExactSource) -> checkpoint.Source:
        return checkpoint.Source(source.run_id, checkpoint.StateRequest(
            step=source.step, expected_revision=source.expected_revision, confirm_private=source.confirm_private,
            format=source.format,
        ))

    def protect(self, sources: tuple[ExactSource, ...]):
        return checkpoint.protect_sources(self._data_dir, tuple(self._request(source) for source in sources))

    def read(self, source: ExactSource, *, include_pieces: bool, check_stop: Callable[[], None]) -> ObservedEmbedding:
        pin = self._request(source)

        def measure(manifest, frozen, raw_table, recheck):
            vocabulary = manifest.architecture.vocab_size
            table = EmbeddingTable(vocabulary, manifest.architecture.n_embd, raw_table)
            pieces = None
            if include_pieces:
                labels = []
                for token_id in range(vocabulary):
                    check_stop()
                    labels.append(_piece(frozen.tokeniser, token_id))
                pieces = tuple(labels)
            return ObservedEmbedding(
                source=SavedSource(run_id=manifest.run_id, step=manifest.step, revision=manifest.revision, format=manifest.format),
                tokeniser=TokeniserIdentity(id=frozen.id, type=manifest.tokeniser.type, sha256=frozen.sha256),
                table=table, pieces=pieces, recheck=recheck,
            )

        return checkpoint.observe_embedding(
            self._data_dir, pin, check_shape=_check_shape, measure=measure, check_stop=check_stop,
        )

    def verify(self, observed: tuple[ObservedEmbedding, ...], *, confirm_private: bool) -> None:
        """Check all the original exact descriptors together under the storage policy."""
        with storage.transfer_lock:
            for item in observed:
                try:
                    item.recheck(confirm_private)
                except LabError as error:
                    error.step = item.source.step
                    raise


_jobs_lock = Lock()
_jobs: WeakSet[ProjectionJobs] = WeakSet()


def _forget_run(run_id: str) -> None:
    with _jobs_lock:
        services = tuple(_jobs)
    for jobs in services:
        jobs.revoke_run(run_id)


registry.on_forget(_forget_run)


def make_projection_jobs(data_dir: Path) -> ProjectionJobs:
    jobs = ProjectionJobs(CheckedEmbeddingProvider(data_dir))
    with _jobs_lock:
        _jobs.add(jobs)
    return jobs
