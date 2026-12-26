"""Search one trusted snapshot and seal the full bounded result."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter_ns

from modellab.errors import LabError
from modellab.model.encoder import CONTEXT, WIDTH
from modellab.training.embedding_saved import (
    VerifiedEmbedding, capture_versions, checkpoint_changed, embedding_revision, read_embedding_step,
    recheck_versions, require_embedding_kind, require_privacy,
)
from modellab.training.runs import RunStore

from . import minilm_process
from .dense import rank_dense
from .lexical import B, K1, rank_bm25
from .limits import MAX_SEARCH_BYTES
from .minilm_types import SearchTimings
from .projection import project_spaces
from .retrieval_types import BM25Identity, Candidate, EncoderIdentity, SearchInput, SearchReceipt
from .source import private_confirmation
from .types import Snapshot, canonical_bytes


def encoder_source(data_dir: Path, run_id: str, step: int, confirm_private: bool):
    """The run store, the run and the saved version of a scratch encoder's step, checked to be
    an embedding run whose privacy the request confirms."""
    store = RunStore(data_dir)
    run = store.get(run_id, measure=False, recover_placed=False)
    require_embedding_kind(run)
    require_privacy(run, confirm_private)
    version, = capture_versions(store, run, (step,))
    return store, run, version


def _encoder_identity(saved: VerifiedEmbedding, run_id: str, step: int) -> EncoderIdentity:
    bundle = saved.inputs.bundle
    return EncoderIdentity(
        kind="scratch_encoder", run_id=run_id, step=step, revision=saved.revision,
        tokeniser_sha256=saved.inputs.data.tokeniser.sha256, bundle_id=bundle.bundle_id,
        context=CONTEXT, dimensions=WIDTH, private=bundle.header.private,
    )


def pin_encoder(data_dir: Path, run_id: str, step: int, confirm_private: bool) -> EncoderIdentity:
    """Read the checked checkpoint identity before the learner requests a search."""
    store, run, version = encoder_source(data_dir, run_id, step, confirm_private)
    saved = read_embedding_step(store, run, step, expected_version=version)
    recheck_versions(store, run, (step,), (version,))
    return _encoder_identity(saved, run_id, step)


def _elapsed(started):
    return (perf_counter_ns() - started) / 1_000_000


def _minilm_candidates(result, check_stop):
    ranked, omitted = [], []
    for row in result.passages:
        check_stop()
        score, evidence = minilm_process.cosine(result.query, row.encoding)
        if score is None:
            reason = "invalid_query" if result.query.invalid_reason else "invalid_chunk"
            omitted.append(Candidate(chunk_id=row.chunk_id, rank=None, score=None, reason=reason, minilm=evidence))
        else:
            ranked.append((score, row.chunk_id, evidence))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return tuple(Candidate(chunk_id=chunk_id, rank=rank, score=score, reason=None, minilm=evidence)
                 for rank, (score, chunk_id, evidence) in enumerate(ranked, 1)) + tuple(
                     sorted(omitted, key=lambda row: row.chunk_id))


def _unranked_query(query):
    if query.invalid_reason == "empty":
        return "empty_query"
    if query.invalid_reason is not None:
        return "invalid_query"
    return "no_valid_chunks"


def search_snapshot(
    data_dir: Path,
    snapshot: Snapshot,
    body: SearchInput,
    check_stop: Callable[[], None],
    progress: Callable[[str, int, int], None],
    *, source_load_ms: float | None = None,
) -> SearchReceipt:
    """Score the selected immutable chunks, and check cancellation before handing off."""
    check_stop()
    if body.snapshot_id != snapshot.id:
        raise LabError("knowledge_snapshot_changed", "The selected snapshot differs from the supplied search snapshot.",
                       "Select the snapshot again and repeat the search.", status=409)
    if snapshot.private and not body.confirm_private:
        raise private_confirmation()

    started = perf_counter_ns()
    selection = body.retrieval
    private = snapshot.private
    terms = ()
    encoded_query = None
    projection = projection_space = minilm_query = None
    timings = {"source_load_ms": source_load_ms}
    if selection.kind == "bm25":
        corpus = snapshot.lexical
        terms, lexical_rows = rank_bm25(corpus, snapshot.chunks, body.question, check_stop, progress)
        identity = BM25Identity(kind="bm25", normalisation_version=corpus.normalisation_version,
                                k1=K1, b=B, average_chunk_length=corpus.average_chunk_length)
        candidates = tuple(Candidate(chunk_id=row.chunk_id, rank=row.rank, score=row.score, reason=row.reason,
                                     bm25=row.bm25) for row in lexical_rows)
        timings["scoring_ms"] = _elapsed(started)
        absent = "no_matching_terms" if terms else "empty_query"
    elif selection.kind == "base_minilm":
        progress("running_minilm", 0, 1)
        result = minilm_process.encode(data_dir, body.question, snapshot.chunks, check_stop)
        progress("running_minilm", 1, 1)
        identity, minilm_query = result.identity, result.query
        timings.update(result.timings.model_dump(exclude_none=True))
        scoring = perf_counter_ns()
        candidates = _minilm_candidates(result, check_stop)
        timings["scoring_ms"] = _elapsed(scoring)
        absent = _unranked_query(minilm_query)
    else:
        store, run, version = encoder_source(data_dir, selection.run_id, selection.step, body.confirm_private)
        if embedding_revision(version) != selection.expected_revision:
            raise checkpoint_changed(selection.step)
        check_stop()
        model_load = perf_counter_ns()
        saved = read_embedding_step(store, run, selection.step, expected_version=version)
        timings["model_load_ms"] = _elapsed(model_load)
        identity = _encoder_identity(saved, selection.run_id, selection.step)
        private = private or identity.private
        encoded_query, dense_rows = rank_dense(saved.state.model, saved.inputs.data.tokeniser, snapshot.chunks,
                                               body.question, check_stop, progress, timings=timings)
        candidates = tuple(Candidate(chunk_id=row.chunk_id, rank=row.rank, score=row.score, reason=row.reason,
                                     dense=row.dense) for row in dense_rows)
        absent = _unranked_query(encoded_query)

    if encoded_query is not None or minilm_query is not None:
        progress("projecting_vectors", 0, 1)
        projecting = perf_counter_ns()
        if minilm_query is not None:
            vectors = tuple((row.chunk_id, row.minilm.encoding) for row in candidates)
            projection, projection_space = project_spaces(vectors, minilm_query, 384, check_stop)
        else:
            vectors = tuple((row.chunk_id, row.dense.encoding) for row in candidates)
            projection, projection_space = project_spaces(vectors, encoded_query, 32, check_stop)
        timings["projection_ms"] = _elapsed(projecting)
        progress("projecting_vectors", 1, 1)
    if selection.kind == "scratch_encoder":
        recheck_versions(store, run, (selection.step,), (version,))

    selected = tuple(row.chunk_id for row in candidates if row.rank is not None)[:body.top_k]
    check_stop()
    receipt = SearchReceipt.seal(
        snapshot_id=snapshot.id, snapshot_digest=snapshot.digest, private=private, question=body.question,
        retrieval=identity, top_k=body.top_k, candidate_count=len(candidates), candidates=candidates,
        selected_chunk_ids=selected, query_terms=terms, encoded_query=encoded_query, projection=projection,
        minilm_query=minilm_query, projection_space=projection_space, timings=SearchTimings(**timings),
        no_match_reason=None if selected else absent, elapsed_ms=_elapsed(started),
    )
    if len(canonical_bytes(receipt)) > MAX_SEARCH_BYTES:
        raise LabError("knowledge_search_limit", "This search produces more than 32 MiB of evidence.",
                       "Use fewer distinct words, or search a snapshot with fewer chunks.", status=413)
    check_stop()
    return receipt
