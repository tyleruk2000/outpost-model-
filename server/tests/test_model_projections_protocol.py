"""Exercise the typed evidence and the bounded local numerical worker."""
import json

import numpy as np
import pytest
from pydantic import ValidationError

from modellab.inspect.model_projections_math import EmbeddingTable, project_frames
from modellab.inspect.model_projections_process import project_in_child
from modellab.inspect.model_projections_protocol import INPUT, projection_payload, read_input
from modellab.inspect.model_projections_records import ExactSource, ProjectionReceipt, ProjectionStart, SavedSource, TokenPiece, TokeniserIdentity
from modellab.errors import LabError


def table(values):
    array = np.asarray(values, dtype="<f4")
    return EmbeddingTable(*array.shape, array.tobytes())


def native_pair():
    return table([[3, 4], [-3, -4], [0, 0]]), table([[4, 3], [-2, -5], [1, -1]])


def source(step=0, *, private=False, run="a" * 12):
    return ExactSource(run_id=run, step=step, expected_revision="b" * 64, confirm_private=private)


def test_start_deduplicates_nothing_rejects_mixed_authority_and_sorts_exact_sources():
    request = {"sources": [source(3).model_dump(), source().model_dump()], "reference_step": 3}
    accepted = ProjectionStart.model_validate_json(json.dumps(request))
    assert [item.step for item in accepted.sources] == [0, 3]
    assert accepted.reference_step == 3
    for bad in ([source(), source()], [source(), source(3, private=True)], [source(), source(3, run="b" * 12)]):
        with pytest.raises(ValidationError):
            ProjectionStart(sources=tuple(bad), reference_step=0)
    with pytest.raises(ValidationError):
        ProjectionStart(sources=(source(),), reference_step=3)


def test_receipt_pairs_whole_coordinates_with_exact_source_and_inventory():
    tables = native_pair()
    result = project_frames(tables, reference_index=1)
    source_ids = tuple(SavedSource(run_id=item.run_id, step=item.step, revision=item.expected_revision, format=kind)
                       for item, kind in ((source(), "checkpoint"), (source(2), "snapshot")))
    tokeniser = TokeniserIdentity(id="a" * 12, type="char", sha256="d" * 64)
    pieces = (
        TokenPiece(id=0, kind="unknown", text="�"),
        TokenPiece(id=1, kind="piece", text=" "),
        TokenPiece(id=2, kind="piece", text="a"),
    )
    receipt = ProjectionReceipt.from_projection(result, source_ids, tokeniser, pieces, shape=(3, 2))
    assert receipt.reference == source_ids[1]
    assert receipt.frames[1].coordinates == result.frames[1].coordinates
    assert ProjectionReceipt.model_validate_json(receipt.model_dump_json()) == receipt
    with pytest.raises(ValidationError):
        ProjectionReceipt.from_projection(result, source_ids, tokeniser, pieces[::-1], shape=(3, 2))


def test_child_framing_rejects_over_budget_shape_before_reading_payload_and_refuses_suffix():
    from io import BytesIO
    with pytest.raises(ValueError):
        read_input(BytesIO(INPUT.pack(b"MLP1", 4096, 384, 4, 0)))
    payload = b"".join(projection_payload(native_pair(), 1))
    tables, reference = read_input(BytesIO(payload))
    assert tables == native_pair() and reference == 1
    for invalid in (payload[:-1], payload + b"x"):
        with pytest.raises(ValueError):
            read_input(BytesIO(invalid))


def test_real_child_projects_only_supplied_native_values():
    tables = native_pair()
    assert project_in_child(tables, reference_index=1) == project_frames(tables, reference_index=1)
    corrupted = table([[3, 4], [-3, np.nan], [0, 0]])
    with pytest.raises(LabError) as caught:
        project_in_child((corrupted,), reference_index=0)
    assert caught.value.code == "projection_values"


def test_stop_reaches_live_worker_exchange():
    checks = 0

    def stop():
        nonlocal checks
        checks += 1
        if checks > 3:
            raise LabError("projection_cancelled", "Cancelled in the test.")

    with pytest.raises(LabError) as caught:
        project_in_child(native_pair(), reference_index=0, check_stop=stop)
    assert caught.value.code == "projection_cancelled" and checks == 4


def test_local_worker_deadline_is_reported():
    with pytest.raises(LabError) as caught:
        project_in_child(native_pair(), reference_index=0, timeout=0)
    assert caught.value.code == "projection_timeout"
