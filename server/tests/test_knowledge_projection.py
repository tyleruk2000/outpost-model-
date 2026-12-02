"""The saved map shows measured passage vectors in a shared two-axis basis."""

import hashlib

import pytest

from modellab.knowledge.dense import DenseEvidence, DenseScore, Encoding
from modellab.knowledge.retrieval_types import SearchReceipt
from modellab.knowledge.store import KnowledgeStore
from modellab.knowledge.types import PreviewRequest, canonical_bytes
from test_knowledge_jobs import finish
from test_knowledge_retrieval import _saved_encoder
from test_knowledge_sources import DATASET_ID, saved_dataset


def _encoding(*components, invalid_reason=None):
    return Encoding(encoded_prefix="", token_ids=(), unknown_positions=(), original_count=0, omitted_count=0,
                    pooled_norm=0 if invalid_reason else 1, coordinates=(*components, *((0.0,) * (32 - len(components)))),
                    invalid_reason=invalid_reason)


def _row(index, *components, invalid_reason=None):
    encoding = _encoding(*components, invalid_reason=invalid_reason)
    return DenseScore(f"{index:032x}", None, None, None, DenseEvidence(
        encoding=encoding, dot_product=None, coordinate_products=None, query_norm=1, chunk_norm=encoding.pooled_norm,
    ))


def test_pca_fits_passages_only_and_projects_query_in_the_same_centred_basis():
    from modellab.knowledge.projection import project_vectors

    # Corpus mean is (0.2, 0). Centred sums of squares are 2.8 and 2.
    rows = (_row(4, 1.0), _row(2, 1.0), _row(3, -1.0), _row(1, 0.0, 1.0), _row(5, 0.0, -1.0))
    query = _encoding(0.0, 0.0, 1.0)
    result = project_vectors(rows, query, lambda: None)
    assert (result.method, result.dimensions, result.source_dimensions, result.fit) == ("pca", 2, 32, "valid_passages")
    assert result.valid_passage_count == 5
    assert result.unavailable_reason is result.query_unavailable_reason is None
    assert result.explained_variance_ratio == pytest.approx((7 / 12, 5 / 12))
    assert [point.x for point in result.points] == pytest.approx([-0.2, 0.8, -1.2, 0.8, -0.2])
    assert [point.y for point in result.points] == pytest.approx([1.0, 0.0, 0.0, 0.0, -1.0])
    assert [p.chunk_id for p in result.points] == [f"{i:032x}" for i in range(1, 6)]
    assert (result.query.x, result.query.y) == pytest.approx((-0.2, 0.0))
    assert result == project_vectors(tuple(reversed(rows)), query, lambda: None)


def test_projection_accounts_for_discarded_spread_and_keeps_map_for_an_invalid_query():
    from modellab.knowledge.projection import project_vectors

    # The three axes have sums of squares 6, 4, 2 and zero means.
    axes = [(1.0,), (-1.0,)] * 3 + [(0.0, 1.0), (0.0, -1.0)] * 2 + [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    rows = tuple(_row(i, *coords) for i, coords in enumerate(axes)) + (_row(20, invalid_reason="near_zero_norm"),)
    result = project_vectors(rows, _encoding(invalid_reason="empty"), lambda: None)
    assert result.valid_passage_count == len(result.points) == 12
    assert result.explained_variance_ratio == pytest.approx((0.5, 1 / 3))
    assert (result.points[-2].x, result.points[-2].y) == pytest.approx((0.0, 0.0))
    assert (result.points[-1].x, result.points[-1].y) == pytest.approx((0.0, 0.0))
    assert result.unavailable_reason is result.query is None
    assert result.query_unavailable_reason == "invalid_query"


@pytest.mark.parametrize(("passages", "reason"), [
    ([1.0], "too_few_valid_passages"),
    ([1.0, 1.0, 1.0], "zero_variance"),
    ([1.0, -1.0, 1.0], "rank_deficient"),
])
def test_degenerate_projection_reports_the_reason_without_fake_coordinates(passages, reason):
    from modellab.knowledge.projection import project_vectors

    rows = tuple(_row(i, value) for i, value in enumerate(passages))
    result = project_vectors(rows, _encoding(1.0), lambda: None)
    assert result.valid_passage_count == len(passages)
    assert result.unavailable_reason == reason
    assert result.explained_variance_ratio is result.query is None
    assert result.points == ()


def test_cancel_after_the_linear_algebra_discards_the_projection(monkeypatch):
    import numpy as np

    from modellab.knowledge.projection import project_vectors

    rows = (_row(0, 1.0), _row(1, -1.0), _row(2, 0.0, 1.0))
    actual_svd = np.linalg.svd
    stopped = False

    def stop_after_svd(*args, **options):
        nonlocal stopped
        result = actual_svd(*args, **options)
        stopped = True
        return result

    def check_stop():
        if stopped:
            raise InterruptedError

    monkeypatch.setattr(np.linalg, "svd", stop_after_svd)
    with pytest.raises(InterruptedError):
        project_vectors(rows, _encoding(1.0), check_stop)


def test_old_dense_receipt_remains_canonical_without_a_projection(tmp_path):
    old = {
        "schema_version": 1, "snapshot_id": "a" * 32, "snapshot_digest": "a" * 64, "private": False,
        "question": "", "retrieval": {"kind": "scratch_encoder", "run_id": "b" * 12, "step": 1,
        "revision": "c" * 64, "tokeniser_sha256": "d" * 64, "bundle_id": "pair_" + "e" * 64,
        "context": 64, "dimensions": 32, "private": False}, "top_k": 3, "candidate_count": 0,
        "candidates": [], "selected_chunk_ids": [], "query_terms": [], "elapsed_ms": 0.25,
        "encoded_query": _encoding(invalid_reason="empty").model_dump(mode="json"), "no_match_reason": "empty_query",
    }
    digest = hashlib.sha256(canonical_bytes(old)).hexdigest()
    raw = canonical_bytes({**old, "digest": digest, "id": "f" * 32})
    store = KnowledgeStore(tmp_path)
    store.register("searches", SearchReceipt)
    receipt = store._decode("searches", "f" * 32, raw)
    assert receipt.projection is None
    assert canonical_bytes(receipt) == raw


def test_real_dense_search_saves_the_map_and_keeps_full_native_ranks(lab):
    import torch

    train = "The falcon has three servers."
    fleet = "Inventory changes after the maintenance visit."
    saved_dataset(lab.data_dir, [("Falcon", 0, train), ("Fleet", 0, fleet)],
                  [("Falcon", len(train), " The rack is yellow."), ("Fleet", len(fleet), " A whale swims at night.")])
    service = lab.app.state.knowledge
    snapshot = service.preview(PreviewRequest(dataset_id=DATASET_ID))
    service.store.save("snapshots", snapshot)
    run_id = _saved_encoder(lab)
    encoder = lab.client.post("/api/knowledge/models/pin", json={"kind": "scratch_encoder", "run_id": run_id, "step": 1})
    assert encoder.status_code == 200, encoder.text
    started = lab.client.post("/api/knowledge/search", json={
        "snapshot_id": snapshot.id, "question": "What is the server inventory?", "top_k": 2,
        "retrieval": {"kind": "scratch_encoder", "run_id": run_id, "step": 1, "expected_revision": encoder.json()["revision"]},
    })
    assert started.status_code == 202, started.text
    job = finish(lab, started.json()["id"])
    assert job["state"] == "complete", job
    receipt = service.store.load("searches", job["result_id"])
    projection = receipt.projection
    assert projection.unavailable_reason is None
    assert len(projection.points) == projection.valid_passage_count == 4
    assert {point.chunk_id for point in projection.points} == {row.chunk_id for row in receipt.candidates}
    assert projection.query is not None
    query = torch.tensor(receipt.encoded_query.coordinates, dtype=torch.float32)
    for position, row in enumerate(receipt.candidates, 1):
        passage = torch.tensor(row.dense.encoding.coordinates, dtype=torch.float32)
        assert row.rank == position
        assert row.score == float(torch.dot(query, passage))
    assert receipt.selected_chunk_ids == tuple(row.chunk_id for row in receipt.candidates[:2])
    reopened = lab.client.get(f"/api/knowledge/searches/{receipt.id}")
    assert reopened.status_code == 200, reopened.text
    assert reopened.json()["projection"] == projection.model_dump(mode="json")


def test_third_pca_axis_uses_the_same_passage_fit_and_labels_degenerate_axis():
    from modellab.knowledge.projection import project_spaces

    # The three axes have sums of squares 6, 4, 2 and zero means.
    axes = [(1.0,), (-1.0,)] * 3 + [(0.0, 1.0), (0.0, -1.0)] * 2 + [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]
    rows = tuple((f"{i:032x}", _encoding(*coords)) for i, coords in enumerate(axes))
    map2d, space = project_spaces(rows, _encoding(0.0, 0.0, 1.0), 32, lambda: None)
    assert space.available_axes == 3
    assert space.explained_variance_ratio == pytest.approx([0.5, 1 / 3, 1 / 6])
    assert space.query.coordinates == pytest.approx([0.0, 0.0, 1.0])
    assert space.points[-1].coordinates == pytest.approx([0.0, 0.0, -1.0])
    assert map2d.query.x == space.query.coordinates[0]
    assert map2d.query.y == space.query.coordinates[1]
    _, space = project_spaces(rows[:-2], _encoding(0.0, 0.0, 1.0), 32, lambda: None)
    assert space.available_axes == 2
    assert len(space.query.coordinates) == 2
