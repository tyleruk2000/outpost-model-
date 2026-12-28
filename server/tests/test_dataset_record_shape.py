"""A dataset's `info.json` keeps exactly the shape the lab has always written.

The fixture `fixtures/pre_fleet_dataset/e9e7264b163f/` was made by the lab at commit
658a1609 (21 December 2026, before "A fleet of machines" was merged): the real
`store.create_dataset` of that commit, two pasted texts and the white-space cleaning
step, with its `info.json`, Parquet shards and source copies kept byte for byte. It
stands for every dataset already in a person's lab. Its `data/` folder is kept as
`shards/` (the repository ignores every folder named `data/`) and is put back in place
when the fixture is copied into a test's data folder.

GPT-2 preparation (`fine_tuning/gpt2_preparation.py`, source-locked) admits a dataset
only if its `info.json`, parsed, equals `asdict(DatasetInfo)`: a field added to the
dataclass makes every stored dataset unequal and so refused ("Dataset changed during
admission"). The fleet's merge did exactly that with `received_from`.
"""

import json
import shutil
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from modellab.datasets import store

FIXTURE = Path(__file__).parent / "fixtures" / "pre_fleet_dataset"
FIXTURE_ID = "e9e7264b163f"

# The keys of `DatasetInfo`, in order, as every stored `info.json` holds them.
DATASET_INFO_KEYS = (
    "id", "name", "source_dir", "files", "skipped", "train_chars", "val_chars", "created_at", "preview",
    "sources", "stats", "status", "error", "format_version", "data_files", "splits", "split_rule", "cleaning",
    "fingerprint", "converted", "private", "processor", "processor_receipt", "build_report",
)

WHY = (
    "DatasetInfo is serialised whole into every dataset's info.json, and the source-locked "
    "GPT-2 preparation (fine_tuning/gpt2_preparation.py) admits a dataset only if that file, "
    "parsed, equals asdict(DatasetInfo). Adding, removing or renaming a field makes every "
    "dataset already stored refused by GPT-2 preparation, and no migration may rewrite a "
    "person's data. Keep a new fact about a dataset in its own file beside info.json (as "
    "received.json does for the fleet's 'received from' mark, datasets/received_mark.py), not "
    "in DatasetInfo."
)


def lab_with_pre_fleet_dataset(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    dataset = data / "datasets" / FIXTURE_ID
    shutil.copytree(FIXTURE / FIXTURE_ID, dataset)
    (dataset / "shards").rename(dataset / "data")
    return data


def test_dataset_info_fields_are_pinned():
    assert tuple(field.name for field in fields(store.DatasetInfo)) == DATASET_INFO_KEYS, WHY


def test_the_pre_fleet_fixture_has_exactly_the_pinned_keys():
    raw = json.loads((FIXTURE / FIXTURE_ID / "info.json").read_text(encoding="utf-8"))
    assert tuple(raw) == DATASET_INFO_KEYS, WHY


def test_a_pre_fleet_dataset_reads_back_as_exactly_its_stored_record(tmp_path):
    data = lab_with_pre_fleet_dataset(tmp_path)
    raw = json.loads((data / "datasets" / FIXTURE_ID / "info.json").read_text(encoding="utf-8"))
    assert asdict(store.get_dataset(data, FIXTURE_ID)) == raw, WHY


def test_a_dataset_made_today_is_stored_in_the_pre_fleet_shape(tmp_path):
    from modellab.datasets.sources import TextSource

    info = store.create_dataset(tmp_path, "Made today", sources=[TextSource(type="text", title="One", text="A calm harbour.")])
    raw = json.loads((tmp_path / "datasets" / info.id / "info.json").read_text(encoding="utf-8"))
    assert tuple(raw) == DATASET_INFO_KEYS, WHY


def test_a_pre_fleet_dataset_prepares_for_gpt2_through_the_real_dataset_child(tmp_path):
    """The reproduction: on main after the fleet merge this raised
    `ValueError('Dataset changed during admission')`."""
    from modellab.fine_tuning import gpt2_preparation

    data = lab_with_pre_fleet_dataset(tmp_path)
    info = store.get_dataset(data, FIXTURE_ID)
    before = {str(path): path.read_bytes() for path in (data / "datasets").rglob("*") if path.is_file()}
    with gpt2_preparation.stage_documents(data, FIXTURE_ID, info.fingerprint, False, lambda: None) as receipt:
        payload = receipt.payload()
        assert [document["text"] for document in payload["documents"]] == [
            "Alpha harbour. Café and lanterns by the water.", "Beta boats. Water and sunlight on the quay."]
        assert payload["dataset_revision"] == info.fingerprint
        receipt.recheck()
    assert before == {str(path): path.read_bytes() for path in (data / "datasets").rglob("*") if path.is_file()}


def test_a_pre_fleet_dataset_passes_gpt2_preparation_jobs(tmp_path, monkeypatch, inline, stated_disk_free):
    """Through the preparation service a person's Prepare reaches, with a dataset whose
    `info.json` is in the pre-fleet shape (written without the key, as 658a1609 did).
    The preparation refuses below 6 GiB free, so the free space is stated (lab-trd)."""
    from test_gpt2_prepare_jobs import setup
    from test_gpt2_preparation import ID

    _, service, request, lease, _, workers = setup(tmp_path, monkeypatch)
    path = tmp_path / "datasets" / ID / "info.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw.pop("received_from", None)
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    result = service.execute(request, lease=lease, check_stop=lambda: None)
    assert result.available and result.dataset_revision == request.expected_dataset_revision
    assert len(workers) == 1 and workers[0].operation["mode"] == "prepare"


# ---------------------------------------------------------------- the short-lived key


def _with_key(data: Path, value) -> Path:
    """The fixture's info.json as the short-lived version (21 December 2026, between the
    fleet's merge and the mark's own file) wrote it: the same record plus `received_from`."""
    path = data / "datasets" / FIXTURE_ID / "info.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**raw, "received_from": value}, indent=2), encoding="utf-8")
    return path


def test_the_mark_is_no_attribute_of_a_dataset(tmp_path):
    """So no reader can take a missing mark for "not received" by reading a default."""
    from dataclasses import replace

    info = store.get_dataset(lab_with_pre_fleet_dataset(tmp_path), FIXTURE_ID)
    with pytest.raises(AttributeError):
        info.received_from  # noqa: B018
    assert asdict(replace(info, name="Renamed"))["name"] == "Renamed"


def test_an_info_json_with_the_short_lived_empty_key_reads_as_not_received(tmp_path):
    from modellab.datasets import received_mark

    data = lab_with_pre_fleet_dataset(tmp_path)
    _with_key(data, None)
    info = store.get_dataset(data, FIXTURE_ID)
    assert "received_from" not in asdict(info)
    assert [listed.id for listed in store.list_datasets(data)] == [FIXTURE_ID]
    assert received_mark.state(data, FIXTURE_ID) == (False, None)


def test_gpt2_preparation_still_refuses_an_info_json_with_the_short_lived_key(tmp_path):
    """The source-locked comparison cannot be changed here, and nothing rewrites a
    person's files: a dataset written by the short-lived version keeps its extra key
    and is refused as before this fix. Such datasets exist only where that version ran
    (the fleet is off unless MODELLAB_FLEET_PEER=1, but any dataset it made or rewrote
    has the key, as null); delete and make them again, or remove the key by hand."""
    from modellab.fine_tuning import gpt2_preparation

    data = lab_with_pre_fleet_dataset(tmp_path)
    _with_key(data, None)
    info = store.get_dataset(data, FIXTURE_ID)
    with pytest.raises(ValueError, match="changed during admission"):
        gpt2_preparation.stage_documents(data, FIXTURE_ID, info.fingerprint, False, lambda: None)


def test_a_mark_in_info_json_is_ignored(tmp_path):
    """Only `received.json`, which only the fleet's own build writes into a folder it has
    just made, marks a dataset as received. A `received_from` key in `info.json` (the
    short-lived format of 21 December 2026, never deployed) is ignored entirely: anything
    that could put a file in a dataset folder could otherwise name a control lab of its
    choosing as the sender, giving it that dataset's status and, with hashes that differ
    from the text, its deletion by the hash check."""
    from modellab.datasets import builds, received_mark
    from modellab.errors import LabError

    data = lab_with_pre_fleet_dataset(tmp_path)
    mark = {"controller": "c1" * 16, "controller_name": "Laptop", "at": "2026-12-21T10:00:00+00:00",
            "train": "a" * 64, "validation": "b" * 64}
    path = _with_key(data, mark)
    assert received_mark.state(data, FIXTURE_ID) == (False, None)
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**raw, "status": "failed"}, indent=2), encoding="utf-8")
    with pytest.raises(LabError) as refused:  # the fixture, made in the request, keeps no request record
        builds.retry_dataset(data, FIXTURE_ID)
    assert "control lab" not in refused.value.message and "was not kept" in refused.value.message
    assert not (data / "datasets" / FIXTURE_ID / received_mark.MARK_FILE).exists()  # nothing written


def test_a_dataset_folder_that_is_a_link_is_not_taken_for_a_received_one(tmp_path):
    """The lab reads a dataset whose folder a person replaced with a link, but never made
    one (the deletion refuses it as not ours) and the fleet's build writes its mark only
    into a folder it has just made: so it was not received, and its retry is not refused
    as sent by a control lab."""
    from modellab.datasets import received_mark

    data = lab_with_pre_fleet_dataset(tmp_path)
    folder = data / "datasets" / FIXTURE_ID
    elsewhere = tmp_path / "elsewhere"
    folder.rename(elsewhere)
    folder.symlink_to(elsewhere, target_is_directory=True)
    assert store.get_dataset(data, FIXTURE_ID).status == "ready"
    assert received_mark.state(data, FIXTURE_ID) == (False, None)


def test_a_mark_file_is_preferred_and_must_be_whole(tmp_path):
    from modellab.datasets import received_mark

    data = lab_with_pre_fleet_dataset(tmp_path)
    mark = {"controller": "c1" * 16, "controller_name": "Laptop", "at": "2026-12-21T10:00:00+00:00",
            "train": "a" * 64, "validation": "b" * 64}
    received_mark.write_mark(data / "datasets" / FIXTURE_ID, mark)
    assert received_mark.state(data, FIXTURE_ID) == (True, mark)
    for bad in ({**mark, "extra": 1}, {**mark, "controller": "not an identity"}, {**mark, "train": None}, [mark]):
        with pytest.raises(ValueError):
            received_mark.write_mark(data / "datasets" / FIXTURE_ID, bad)
        (data / "datasets" / FIXTURE_ID / received_mark.MARK_FILE).write_text(json.dumps(bad), encoding="utf-8")
        assert received_mark.state(data, FIXTURE_ID) == (True, None)
    (data / "datasets" / FIXTURE_ID / received_mark.MARK_FILE).write_bytes(b" " * (received_mark.MARK_LIMIT + 1))
    assert received_mark.state(data, FIXTURE_ID) == (True, None)
    # The pre-fleet record itself is untouched by any of this.
    assert tuple(json.loads((data / "datasets" / FIXTURE_ID / "info.json").read_text(encoding="utf-8"))) == DATASET_INFO_KEYS


from test_gpt2_preparation import inline  # noqa: E402,F401  (the fixture, by name)
