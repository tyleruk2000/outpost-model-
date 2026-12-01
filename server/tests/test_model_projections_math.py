"""Check fixed comparison coordinates against analytic cases and independent native saves."""
from dataclasses import FrozenInstanceError
from hashlib import sha256
from math import sqrt

import numpy as np
import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab.inspect.model_projections_math import (
    EmbeddingTable, ProjectionBudget, ProjectionValues, check_table_shape, project_frames, token_neighbours,
)
from test_training_lesson import fitted_inputs


def table(rows):
    array = np.asarray(rows, dtype="<f4")
    return EmbeddingTable(*array.shape, array.tobytes())


def test_fixed_reference_preserves_translation_and_uses_one_range_per_dimension():
    reference = np.array([[4, 0, 0], [-4, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 1], [0, 0, -1]])
    later = reference * [0.25, 0.5, 2] + [1, 2, 3]
    result = project_frames((table(reference), table(later)), reference_index=0)
    assert result.reference_index == 0 and result.basis.rank == 3
    assert result.basis.mean == (0, 0, 0)
    assert result.basis.axes == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    assert result.basis.tied_blocks == ()
    first, last = result.frames
    assert first.coordinates == tuple(map(tuple, reference.tolist()))
    assert last.coordinates == tuple(map(tuple, later.tolist()))
    assert last.coordinates[4] == (1, 2, 5)
    assert (first.spread_2d.total, first.spread_2d.shown, first.spread_2d.fraction) == (42, 40, 40 / 42)
    assert (last.spread_2d.total, last.spread_2d.shown, last.spread_2d.fraction) == (12, 4, 4 / 12)
    assert first.spread_3d.fraction == last.spread_3d.fraction == 1
    assert result.radius_2d == 4 and result.radius_3d == sqrt(30)
    assert project_frames((table(later),), reference_index=0).basis != result.basis
    assert project_frames((table(reference),), reference_index=0).frames == (first,)
    assert project_frames((table(later), table(reference)), reference_index=1).frames == (last, first)
    with pytest.raises(FrozenInstanceError):
        result.basis.rank = 0
    with pytest.raises(TypeError):
        first.coordinates[0][0] = 7


def test_canonical_tied_subspace_includes_directions_outside_the_first_three():
    # Four equally wide directions in a 5D table. One uses a tilted native plane.
    positive = np.array([[3, 4, 0, 0, 0], [0, 0, 5, 0, 0], [0, 0, 0, 5, 0], [0, 0, 0, 0, 5]])
    reference = np.concatenate((positive, -positive))
    first = project_frames((table(reference),), reference_index=0)
    reversed_rows = project_frames((table(reference[::-1]),), reference_index=0)
    assert first.basis.rank == 4 and first.basis.tied_blocks == ((0, 4),)
    np.testing.assert_allclose(first.basis.axes, [[0.6, 0.8, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]], atol=1e-13)
    np.testing.assert_allclose(first.basis.axes, reversed_rows.basis.axes, atol=1e-13)
    np.testing.assert_allclose(first.frames[0].coordinates, reversed_rows.frames[0].coordinates[::-1], atol=1e-13)
    assert first.frames[0].spread_2d.fraction == pytest.approx(0.5)
    assert first.frames[0].spread_3d.fraction == pytest.approx(0.75)


def test_nearly_tied_axes_use_canonical_order_even_if_the_second_axis_is_wider():
    tiny = 2 ** -24
    points = table([[1, 0], [-1, 0], [0, 1], [0, -1], [0, tiny], [0, -tiny]])
    result = project_frames((points,), reference_index=0)
    assert result.basis.tied_blocks == ((0, 2),)
    assert result.basis.axes == ((1, 0), (0, 1))
    assert result.frames[0].coordinates[0] == (1, 0, 0)


def test_zero_rank_reference_retains_no_directions_even_when_a_later_frame_spreads():
    fixed = table([[2, 3], [2, 3]])
    moving = table([[1, 1], [3, 1]])
    result = project_frames((fixed, moving), reference_index=0)
    assert result.basis.mean == (2, 3)
    assert result.basis.rank == 0 and result.basis.axes == ()
    assert all(frame.coordinates == ((0, 0, 0), (0, 0, 0)) for frame in result.frames)
    assert result.radius_2d == result.radius_3d == 0
    first, last = result.frames
    assert first.spread_2d.fraction is None and first.spread_3d.total == 0
    assert last.spread_2d.fraction == last.spread_3d.fraction == 0
    assert last.spread_3d.total == 2


@pytest.mark.parametrize(("reference", "rank", "coordinates"), [
    ([[9, 2, 7]], 0, ((0, 0, 0),)),
    ([[-4], [4]], 1, ((-4, 0, 0), (4, 0, 0))),
    ([[-4, 0, 0], [4, 0, 0], [0, -1, 0], [0, 1, 0]], 2,
     ((-4, 0, 0), (4, 0, 0), (0, -1, 0), (0, 1, 0))),
])
def test_requested_three_dimensions_with_fewer_available_directions(reference, rank, coordinates):
    result = project_frames((table(reference),), reference_index=0)
    assert result.basis.rank == rank and len(result.basis.axes) == rank
    assert result.frames[0].coordinates == coordinates
    assert result.frames[0].spread_3d.fraction == (1 if rank else None)


def test_off_axis_variation_and_translation_are_measured_separately():
    reference = table([[-1, 0], [1, 0]])
    vertical = table([[10, 0], [10, 2]])
    constant = table([[20, 0], [20, 0]])
    result = project_frames((reference, vertical, constant), reference_index=0)
    assert result.basis.rank == 1
    assert result.frames[1].coordinates == ((10, 0, 0), (10, 0, 0))
    assert result.frames[1].spread_3d.fraction == 0
    assert result.frames[2].coordinates == ((20, 0, 0), (20, 0, 0))
    assert result.frames[2].spread_3d.fraction is None


def test_cosine_uses_full_native_rows_and_leaves_undefined_candidates_out():
    weights = table([[3, 4, 0], [6, 8, 0], [-4, 3, 0], [0, 0, 0], [-3, -4, 0], [3, 4, 0], [3, 4, 12]])
    details = token_neighbours(weights, 0)
    assert details.token_id == 0 and details.row == (3, 4, 0) and details.norm == 5
    assert details.cosine_defined is True
    assert [(n.token_id, n.cosine) for n in details.neighbours] == [(1, 1), (5, 1), (6, 5 / 13), (2, 0), (4, -1)]
    assert (details.vocabulary, details.candidates, details.scored, details.undefined, details.returned) == (7, 6, 5, 1, 5)
    assert token_neighbours(weights, 0, limit=2).neighbours == details.neighbours[:2]
    zero = token_neighbours(weights, 3)
    assert zero.row == (0, 0, 0) and zero.norm == 0 and zero.cosine_defined is False
    assert (zero.candidates, zero.scored, zero.undefined, zero.returned) == (6, 0, 6, 0)
    assert zero.neighbours == ()


def test_cosine_orders_roundoff_endpoint_ties_by_id_before_limiting():
    weights = table([[-60, 24], [-180, 72], [-300, 120]])
    neighbours = token_neighbours(weights, 0).neighbours
    assert [(item.token_id, item.cosine) for item in neighbours] == [(1, 1.0), (2, 1.0)]
    assert token_neighbours(weights, 0, limit=1).neighbours == neighbours[:1]


def test_cosine_orders_close_scores_before_rounding_and_caps_results():
    rows = [[1, 0], [1, 0.01], [1, 0.009999], *([[0, 1]] * 20)]
    result = token_neighbours(table(rows), 0)
    assert [item.token_id for item in result.neighbours] == [2, 1, *range(3, 13)]
    assert result.returned == 12 and result.scored == 22
    assert round(result.neighbours[0].cosine, 7) == round(result.neighbours[1].cosine, 7)


def test_float32_extremes_keep_finite_directions_and_scores():
    smallest = np.nextafter(np.float32(0), np.float32(1))
    largest = np.finfo(np.float32).max
    weights = table([[largest, 0], [-largest, 0], [smallest, 0], [0, smallest]])
    result = project_frames((weights,), reference_index=0)
    assert result.basis.rank == 1
    assert result.frames[0].spread_3d.fraction == pytest.approx(1)
    details = token_neighbours(weights, 2)
    assert details.row == (float(smallest), 0) and details.norm == float(smallest)
    assert [(n.token_id, n.cosine) for n in details.neighbours] == [(0, 1), (3, 0), (1, -1)]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_any_nonfinite_id_is_refused_even_when_the_selected_row_is_finite(bad):
    # This ID can be outside a default 384-point chart sample.
    rows = np.zeros((500, 2), dtype="<f4")
    rows[-2, 0] = bad
    clean = table(np.zeros_like(rows))
    corrupt = table(rows)
    with pytest.raises(ProjectionValues):
        project_frames((clean, corrupt), reference_index=0)
    with pytest.raises(ProjectionValues):
        token_neighbours(corrupt, 0)


@pytest.mark.parametrize(("rows", "width"), [
    (0, 4), (4, 0), (True, 8), (4, 1.5), (4097, 1), (3, 385), (4096, 129), (1024, 384),
])
def test_shape_guards_cover_each_product_before_decoding(rows, width):
    with pytest.raises(ProjectionBudget):
        check_table_shape(rows, width)
    with pytest.raises(ProjectionBudget):
        EmbeddingTable(rows, width, b"")


def test_rejects_wrong_table_bytes_shapes_cohort_and_token_bounds():
    check_table_shape(4096, 128)
    check_table_shape(1024, 352)
    single = table([[1, 2]])
    for data in (bytearray(8), b"short", b"x" * 9):
        with pytest.raises(ProjectionValues):
            EmbeddingTable(1, 2, data)
    for frames in ((), (single,) * 5):
        with pytest.raises(ProjectionBudget):
            project_frames(frames, reference_index=0)
    with pytest.raises(ProjectionValues):
        project_frames((single, table([[1], [2]])), reference_index=0)
    for index in (-1, True, 1):
        with pytest.raises(ProjectionValues):
            project_frames((single,), reference_index=index)
    for index in (-1, True, 1):
        with pytest.raises(ProjectionValues):
            token_neighbours(single, index)
    for limit in (0, True, 13):
        with pytest.raises(ProjectionValues):
            token_neighbours(single, 0, limit=limit)
    assert token_neighbours(single, 0).neighbours == ()


def test_authored_native_cpu_saves_match_independent_svd_and_full_space_cosines(lab):
    run_id = train_to_completion(lab, {
        **TINY_RUN_CONFIG, **fitted_inputs(lab, "Authored projection fixture"), "n_layer": 1,
        "n_embd": 32, "n_head": 2, "block_size": 16, "batch_size": 2, "steps": 3, "seed": 71,
        "warmup_steps": 0, "eval_interval": 3, "checkpoint_interval": 3, "snapshot_interval": 2,
        "save_initial": True,
    })
    root = lab.data_dir / "runs" / run_id
    records = (("checkpoints", 0), ("snapshots", 2), ("checkpoints", 3))
    paths = [root / folder / f"step_{step}.pt" for folder, step in records]
    file_versions = [sha256(path.read_bytes()).digest() for path in paths]
    saved = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    assert [state["step"] for state in saved] == [0, 2, 3]
    assert len({state["tokeniser_bytes"] for state in saved}) == 1
    native = [state["model"]["tok_emb.weight"].numpy() for state in saved]
    assert all(array.dtype == np.float32 for array in native)
    assert all(not np.array_equal(a, b) for a, b in zip(native, native[1:]))
    rng = torch.random.get_rng_state()
    inputs = tuple(map(table, native))
    result = project_frames(inputs, reference_index=0)

    reference = native[0].astype(np.float64)
    centre = reference.mean(axis=0)
    _, singular, vt = np.linalg.svd(reference - centre, full_matrices=False)
    assert all(abs(a-b) > 1e-7 for a, b in zip(singular[:3], singular[1:4]))
    axes = vt[:3].copy()
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    np.testing.assert_allclose(result.basis.axes, axes, atol=1e-12)
    np.testing.assert_array_equal(result.basis.mean, centre)

    token_id = 7
    max_2d = max_3d = 0
    for array, source, frame in zip(native, inputs, result.frames, strict=True):
        values = array.astype(np.float64)
        points = (values - centre) @ axes.T
        np.testing.assert_allclose(frame.coordinates, points, atol=1e-12)
        max_2d = max(max_2d, np.linalg.norm(points[:, :2], axis=1).max())
        max_3d = max(max_3d, np.linalg.norm(points, axis=1).max())
        local_mean_points = points - points.mean(axis=0)
        total = np.var(values, axis=0).sum() * len(values)
        for d, spread in [(2, frame.spread_2d), (3, frame.spread_3d)]:
            shown = np.linalg.norm(local_mean_points[:, :d]) ** 2
            assert spread.total == pytest.approx(total, rel=1e-12)
            assert spread.shown == pytest.approx(shown, rel=1e-12)
            assert spread.fraction == pytest.approx(shown / total, rel=1e-12)
        details = token_neighbours(source, token_id)
        assert details.row == tuple(array[token_id].tolist())
        scores = [(idx, np.dot(row, values[token_id]) / np.linalg.norm(row) / np.linalg.norm(values[token_id]))
                  for idx, row in enumerate(values) if idx != token_id]
        expected = sorted(scores, key=lambda item: (-item[1], item[0]))[:12]
        assert [item.token_id for item in details.neighbours] == [idx for idx, _ in expected]
        np.testing.assert_allclose([item.cosine for item in details.neighbours], [score for _, score in expected], atol=1e-14)
    assert result.radius_2d == pytest.approx(max_2d, rel=1e-12)
    assert result.radius_3d == pytest.approx(max_3d, rel=1e-12)
    assert [sha256(path.read_bytes()).digest() for path in paths] == file_versions
    assert torch.equal(torch.random.get_rng_state(), rng)
