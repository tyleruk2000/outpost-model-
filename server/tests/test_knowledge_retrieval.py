"""Actual scores and the evidence a knowledge-base search saves."""

from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TextChunk:
    id: str
    text: str


def test_bm25_displays_real_lengths_frequencies_and_term_sums():
    from modellab.knowledge.lexical import index, rank_bm25

    chunks = (TextChunk("a", "fox fox cat"), TextChunk("b", "dog fox"), TextChunk("c", "yak"))
    corpus = index(chunks)
    assert corpus.chunk_lengths == (3, 2, 1)
    assert corpus.average_chunk_length == 2
    assert corpus.total_terms == 6
    assert dict(corpus.document_frequencies) == {"cat": 1, "dog": 1, "fox": 2, "yak": 1}

    terms, rows = rank_bm25(corpus, chunks, "ＦＯＸ fox dog elk", lambda: None, lambda *_: None)
    assert [(term.term, term.query_count, term.document_frequency) for term in terms] == [
        ("fox", 2, 2), ("dog", 1, 1), ("elk", 1, 0),
    ]
    assert [term.idf for term in terms] == pytest.approx([0.4700036292, 0.9808292530, 2.0794415417])
    assert [(row.chunk_id, row.rank) for row in rows] == [("b", 1), ("a", 2), ("c", None)]
    first, second, unmatched = rows
    assert first.bm25.term_counts == ((0, 1), (1, 1))
    assert first.bm25.term_scores == pytest.approx((0.4700036292, 0.9808292530))
    assert first.score == pytest.approx(1.4508328823)
    assert first.bm25.length_correction == pytest.approx(1.2)
    assert second.bm25.length_correction == pytest.approx(1.65)
    assert second.bm25.term_counts == ((0, 2),)
    assert second.bm25.term_scores == pytest.approx((0.5665797174,))
    assert second.score == pytest.approx(0.5665797174)
    assert unmatched.score == 0
    assert unmatched.reason == "no_matching_terms"
    assert unmatched.bm25.term_counts == unmatched.bm25.term_scores == ()


def test_bm25_normalises_unicode_and_breaks_exact_ties_by_chunk_id():
    from modellab.knowledge.lexical import index, rank_bm25

    chunks = (TextChunk("z", "Straße e\u0301 क़"), TextChunk("a", "STRASSE É क़"), TextChunk("c", ""))
    corpus = index(chunks)
    terms, rows = rank_bm25(corpus, chunks, "strasse É क़", lambda: None, lambda *_: None)
    assert [term.term for term in terms] == ["strasse", "é", "क़"]
    assert [(row.chunk_id, row.rank) for row in rows] == [("a", 1), ("z", 2), ("c", None)]
    assert rows[0].score == rows[1].score > 0


def test_bm25_empty_or_unseen_words_leave_all_chunks_unranked():
    from modellab.knowledge.lexical import index, rank_bm25

    chunks = (TextChunk("z", ""), TextChunk("a", "…"))
    corpus = index(chunks)
    for question in ("", " … _", "unseen"):
        terms, rows = rank_bm25(corpus, chunks, question, lambda: None, lambda *_: None)
        assert [term.term for term in terms] == (["unseen"] if question == "unseen" else [])
        assert [(row.chunk_id, row.rank, row.score) for row in rows] == [("a", None, 0), ("z", None, 0)]
        assert all(row.bm25.length_correction is None for row in rows)


def test_dense_records_native_vectors_prefix_unknowns_and_cosine():
    import torch

    from modellab.knowledge.dense import rank_dense
    from modellab.model.encoder import EncoderConfig, EncoderTokeniser, ScratchEncoder, compare_vectors, encode_rows

    tokeniser = EncoderTokeniser.fit("abc ")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id, dropout=0.15))
    long_chunk = "a🦉" + "b" * 62 + "after the context"
    chunks = (TextChunk("z", long_chunk), TextChunk("a", long_chunk), TextChunk("b", "cba"), TextChunk("no", ""))
    query, rows = rank_dense(model, tokeniser, chunks, "ab🦉", lambda: None, lambda *_: None)
    assert not model.training
    assert query.encoded_prefix == "ab🦉"
    assert query.unknown_positions == (2,)
    assert query.token_ids == (2, 3, tokeniser.unknown_id)
    assert len(query.coordinates) == 32
    by_id = {row.chunk_id: row for row in rows}
    assert by_id["a"].rank < by_id["z"].rank
    assert by_id["a"].score == by_id["z"].score
    row = by_id["a"]
    encoding = row.dense.encoding
    assert encoding.encoded_prefix == long_chunk[:64]
    assert encoding.original_count == len(long_chunk)
    assert encoding.omitted_count == 17
    assert encoding.unknown_positions == (1,)
    assert encoding.token_ids[1] == tokeniser.unknown_id

    with torch.no_grad():
        native_query = encode_rows(model, [tokeniser.encode("ab🦉")])
        native_chunk = encode_rows(model, [tokeniser.encode(long_chunk)])
        comparison = compare_vectors(native_query.vectors[0], native_chunk.vectors[0], coordinate=7)
    assert query.coordinates == pytest.approx(native_query.vectors[0].tolist(), abs=1e-6)
    assert encoding.coordinates == pytest.approx(native_chunk.vectors[0].tolist(), abs=1e-6)
    assert query.pooled_norm == pytest.approx(float(native_query.norm[0]))
    assert row.score == pytest.approx(comparison.cosine, abs=1e-6)
    assert row.dense.dot_product == row.score
    assert row.dense.coordinate_products[7] == pytest.approx(comparison.contribution, abs=1e-7)
    assert sum(row.dense.coordinate_products) == pytest.approx(row.score, abs=1e-6)
    assert row.dense.query_norm == pytest.approx(1.0, abs=1e-7)
    assert row.dense.chunk_norm == pytest.approx(1.0, abs=1e-7)
    invalid = rows[-1]
    assert invalid.chunk_id == "no"
    assert invalid.rank is invalid.score is invalid.dense.dot_product is None
    assert invalid.dense.encoding.invalid_reason == "empty"


def test_dense_empty_or_zero_norm_queries_keep_actual_vectors_but_no_score():
    import torch

    from modellab.knowledge.dense import rank_dense
    from modellab.model.encoder import EncoderConfig, EncoderTokeniser, ScratchEncoder

    tokeniser = EncoderTokeniser.fit("ab")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id))
    chunks = (TextChunk("a", "ab"),)
    query, rows = rank_dense(model, tokeniser, chunks, "", lambda: None, lambda *_: None)
    assert query.invalid_reason == "empty"
    assert rows[0].dense.encoding.invalid_reason is None
    assert rows[0].reason == "invalid_query"
    assert rows[0].rank is rows[0].score is None

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    query, rows = rank_dense(model, tokeniser, chunks, "ab", lambda: None, lambda *_: None)
    assert query.invalid_reason == "near_zero_norm"
    assert query.coordinates == (0.0,) * 32
    assert query.pooled_norm == 0
    assert rows[0].dense.encoding.invalid_reason == "near_zero_norm"
    assert rows[0].dense.coordinate_products is None


def test_dense_runs_at_most_32_rows_in_eval_no_grad_and_stops_between_batches():
    import torch

    from modellab.knowledge.dense import rank_dense
    from modellab.model.encoder import EncoderConfig, EncoderTokeniser, ScratchEncoder

    tokeniser = EncoderTokeniser.fit("abc")
    model = ScratchEncoder(EncoderConfig(tokeniser.vocab_size, tokeniser.pad_id, dropout=0.2))
    chunks = tuple(TextChunk(f"{n:02}", "ab") for n in range(40))
    forwards = []

    def observe(module, inputs):
        forwards.append((len(inputs[0]), module.training, torch.is_grad_enabled()))

    model.register_forward_pre_hook(observe)
    stop = False

    def report(stage, done, total):
        nonlocal stop
        if stage == "encoding_chunks" and done == 32:
            assert total == 40
            stop = True

    def check_stop():
        if stop:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        rank_dense(model, tokeniser, chunks, "a", check_stop, report)
    assert forwards == [(1, False, False), (32, False, False)]

    forwards.clear()
    _, rows = rank_dense(model, tokeniser, chunks, "a", lambda: None, lambda *_: None)
    assert forwards == [(1, False, False), (32, False, False), (8, False, False)]
    assert len(rows) == 40


def _snapshot(data_dir, *, private=False):
    from modellab.knowledge.source import read_snapshot
    from modellab.knowledge.types import PreviewRequest
    from test_knowledge_sources import DATASET_ID, saved_dataset

    saved_dataset(data_dir, "The falcon has three servers. " * 4, "A whale swims.", private=private, legacy=True)
    return read_snapshot(data_dir, PreviewRequest(dataset_id=DATASET_ID, confirm_private=private),
                         check_stop=lambda: None)


def _search_input(snapshot, *, question="Where is the falcon?", retrieval=None, **options):
    from modellab.knowledge.retrieval_types import SearchInput

    return SearchInput.model_validate({
        "snapshot_id": snapshot.id, "question": question, "retrieval": retrieval or {"kind": "bm25"}, **options,
    })


def _search(data_dir, snapshot, request, *, check_stop=lambda: None, progress=lambda *_: None):
    from modellab.knowledge.retrieval import search_snapshot

    return search_snapshot(data_dir, snapshot, request, check_stop, progress)


def _saved_encoder(lab, *, private=False):
    from test_embedding_training import _private_authored, authored, settled, start

    bundle = _private_authored(lab) if private else authored(lab)
    run_id = start(lab, bundle, steps=1, checkpoint_interval=1)["id"]
    settled(lab, run_id)
    return run_id


def test_request_bounds_are_strict_and_question_is_not_rewritten():
    from pydantic import ValidationError

    from modellab.knowledge.retrieval_types import SearchInput

    fields = {"snapshot_id": "a" * 32, "question": "🦉" * 2048, "retrieval": {"kind": "bm25"}}
    request = SearchInput.model_validate(fields)
    assert request.question == fields["question"]
    assert request.top_k == 3
    for delta in (
        {"snapshot_id": "../a"}, {"question": "a" * 2049}, {"question": "\ud800"}, {"question": "a\0b"},
        {"top_k": "3"}, {"top_k": 0}, {"top_k": 11}, {"confirm_private": 1}, {"candidate_text": "invented"},
        {"retrieval": {"kind": "bm25", "k1": 9}},
        {"retrieval": {"kind": "scratch_encoder", "run_id": "b" * 12, "step": 0}},
        {"retrieval": {"kind": "scratch_encoder", "run_id": "b" * 12, "step": "0", "expected_revision": "f" * 64}},
    ):
        with pytest.raises(ValidationError):
            SearchInput.model_validate(fields | delta)


def test_snapshot_receipt_preserves_full_candidates_but_never_selects_zero_scores(tmp_path):
    from modellab.knowledge.retrieval_types import SearchReceipt
    from modellab.knowledge.store import KnowledgeStore
    from modellab.knowledge.types import canonical_bytes

    snapshot = _snapshot(tmp_path)
    receipt = _search(tmp_path, snapshot, _search_input(snapshot, question="falcon"))
    assert receipt.snapshot_id == snapshot.id
    assert receipt.snapshot_digest == snapshot.digest
    assert receipt.candidate_count == 2
    assert {row.chunk_id for row in receipt.candidates} == {chunk.id for chunk in snapshot.chunks}
    assert receipt.selected_chunk_ids == (receipt.candidates[0].chunk_id,)
    assert receipt.candidates[1].rank is None and receipt.candidates[1].score == 0
    assert receipt.no_match_reason is None
    assert receipt.retrieval.k1 == 1.2
    assert receipt.retrieval.b == 0.75
    assert receipt.retrieval.normalisation_version == snapshot.lexical.normalisation_version
    assert SearchReceipt.model_validate_json(canonical_bytes(receipt)) == receipt
    assert receipt.verify_identity()
    assert receipt.elapsed_ms >= 0
    assert "question" not in receipt.summary_fields()

    store = KnowledgeStore(tmp_path)
    store.register("searches", SearchReceipt)
    store.save("searches", receipt)
    assert store.load("searches", receipt.id) == receipt
    summary, = store.catalogue("searches", None, 20)["items"]
    assert summary["snapshot_id"] == snapshot.id and "question" not in summary

    for question, cause in ((" • ", "empty_query"), ("astronomy", "no_matching_terms")):
        no_matches = _search(tmp_path, snapshot, _search_input(snapshot, question=question))
        assert no_matches.question == question
        assert no_matches.no_match_reason == cause
        assert no_matches.selected_chunk_ids == ()


def test_private_snapshot_refuses_search_and_explicit_stop_leaves_no_receipt(tmp_path):
    from modellab.errors import LabError

    snapshot = _snapshot(tmp_path, private=True)
    with pytest.raises(LabError) as refused:
        _search(tmp_path, snapshot, _search_input(snapshot))
    assert refused.value.code == "knowledge_private_confirmation"

    visited = []

    def check_stop():
        if visited:
            raise InterruptedError

    request = _search_input(snapshot, confirm_private=True)
    with pytest.raises(InterruptedError):
        _search(tmp_path, snapshot, request, check_stop=check_stop, progress=lambda *progress: visited.append(progress))
    assert visited == [("scoring_words", 1, 2)]
    assert _search(tmp_path, snapshot, request).private is True


def test_saved_encoder_pin_and_search_use_same_exact_revision(lab):
    import torch

    from modellab.knowledge.retrieval import pin_encoder
    from modellab.model.encoder import compare_vectors, encode_rows
    from modellab.training.embedding_saved import capture_versions, read_embedding_step

    snapshot = _snapshot(lab.data_dir)
    run_id = _saved_encoder(lab)
    identity = pin_encoder(lab.data_dir, run_id, 1, False)
    assert (identity.kind, identity.run_id, identity.step, identity.context, identity.dimensions, identity.private) == (
        "scratch_encoder", run_id, 1, 64, 32, False,
    )
    request = _search_input(snapshot, question="falcon🦉" + "a" * 65, top_k=1, retrieval={
        "kind": "scratch_encoder", "run_id": run_id, "step": 1, "expected_revision": identity.revision,
    })
    receipt = _search(lab.data_dir, snapshot, request)
    assert receipt.retrieval == identity
    assert receipt.encoded_query.unknown_positions == (6,)
    assert receipt.encoded_query.encoded_prefix == request.question[:64]
    assert receipt.encoded_query.omitted_count == 8
    assert receipt.query_terms == ()
    assert len(receipt.candidates) == 2
    assert receipt.selected_chunk_ids == (receipt.candidates[0].chunk_id,)

    store = lab.app.state.worker.store
    run = store.get(run_id)
    version, = capture_versions(store, run, (1,))
    verified = read_embedding_step(store, run, 1, expected_version=version)
    assert verified.revision == receipt.retrieval.revision
    assert verified.inputs.bundle.bundle_id == identity.bundle_id
    tokeniser = verified.inputs.data.tokeniser
    assert tokeniser.sha256 == identity.tokeniser_sha256
    model = verified.state.model.eval()
    texts = {chunk.id: chunk.text for chunk in snapshot.chunks}
    with torch.no_grad():
        query = encode_rows(model, [tokeniser.encode(request.question)]).vectors[0]
        for candidate in receipt.candidates:
            source = texts[candidate.chunk_id]
            actual = encode_rows(model, [tokeniser.encode(source)]).vectors[0]
            assert candidate.dense.encoding.encoded_prefix == source[:64]
            assert candidate.score == pytest.approx(compare_vectors(query, actual).cosine, abs=1e-6)


def test_replaced_or_corrupt_saved_encoder_is_refused(lab):
    from modellab.errors import LabError
    from modellab.knowledge.retrieval import pin_encoder
    from test_embedding_training import _checkpoint

    snapshot = _snapshot(lab.data_dir)
    run_id = _saved_encoder(lab)
    identity = pin_encoder(lab.data_dir, run_id, 0, False)
    request = _search_input(snapshot, retrieval={
        "kind": "scratch_encoder", "run_id": run_id, "step": 0, "expected_revision": identity.revision,
    })
    path = _checkpoint(lab, run_id, 0)
    new_path = path.with_suffix(".copy")

    def replace_saved_step(stage, *_):
        if stage == "encoding_question":
            new_path.write_bytes(path.read_bytes())
            new_path.replace(path)

    with pytest.raises(LabError) as changed_mid_search:
        _search(lab.data_dir, snapshot, request, progress=replace_saved_step)
    assert changed_mid_search.value.code == "checkpoint_changed"

    path.write_bytes(b"broken weights")
    with pytest.raises(LabError) as stale_at_start:
        _search(lab.data_dir, snapshot, request)
    assert stale_at_start.value.code == "checkpoint_changed"
    with pytest.raises(LabError) as damaged:
        pin_encoder(lab.data_dir, run_id, 0, False)
    assert damaged.value.code == "embedding_unreadable"


def test_private_encoder_requires_confirming_before_read_and_marks_receipt_private(lab):
    from modellab.errors import LabError
    from modellab.knowledge.retrieval import pin_encoder
    from test_embedding_training import _checkpoint

    snapshot = _snapshot(lab.data_dir)
    run_id = _saved_encoder(lab, private=True)
    identity = pin_encoder(lab.data_dir, run_id, 0, True)
    assert identity.private and not snapshot.private
    retrieval = {"kind": "scratch_encoder", "run_id": run_id, "step": 0, "expected_revision": identity.revision}
    receipt = _search(lab.data_dir, snapshot, _search_input(snapshot, retrieval=retrieval, confirm_private=True))
    assert receipt.private and receipt.retrieval.private

    _checkpoint(lab, run_id, 0).write_bytes(b"broken weights")
    with pytest.raises(LabError) as refused:
        _search(lab.data_dir, snapshot, _search_input(snapshot, retrieval=retrieval))
    assert refused.value.code == "embedding_private_confirmation"
    with pytest.raises(LabError) as refused:
        pin_encoder(lab.data_dir, run_id, 0, False)
    assert refused.value.code == "embedding_private_confirmation"
