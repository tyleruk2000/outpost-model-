"""Datasets a control lab sends to a machine are counted, as its tokenisers are.

A received dataset is at most 50,000,000 bytes and needs 1 GiB plus twice its size free,
and two at most are received at once; without a count, a key holder could send dataset
after dataset until the machine's disk was down to that floor, each one a build and a
row on the person's Datasets screen. The machine keeps at most
`peer_receive.MAX_RECEIVED_DATASETS_PER_LAB` from one control lab and
`MAX_RECEIVED_DATASETS` in all, counting uploads still to arrive, and refuses one more
announcement with `fleet_datasets_full` before anything is written. A dataset counts as
received by its `received.json` (`datasets/received_mark.py`), readable or not.

The labs and signed requests are those of `test_fleet_receive.py`.
"""

from shared_deletion import delete_item
from test_fleet_receive import (  # noqa: F401  (fixtures, by name)
    OTHER_CONTROLLER, announce, code, fleet_env, machine, notes, staged,
)
from fleet_signing import CONTROLLER
from modellab.datasets import received_mark
from modellab.fleet import peer_receive

THIRD = "e2" * 16


def _planted(machine, controller: str, n: int) -> str:
    """A dataset of the machine's, marked as if `controller` had sent it."""
    dataset_id = notes(machine, texts=[("Note", f"Note {n}. " * 40)])["id"]
    received_mark.write_mark(machine.data_dir / "datasets" / dataset_id, {
        "controller": controller, "controller_name": "Laptop", "at": "2026-12-24T10:00:00+00:00",
        "train": f"{n:064x}", "validation": f"{n + 1:064x}"})
    return dataset_id


def _new(machine, n: int, controller: str = CONTROLLER):
    return announce(machine, "a" * 64, f"{n:064x}", 100, controller=controller)


def test_one_control_lab_stops_at_its_limit_and_another_still_has_room(machine, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_DATASETS_PER_LAB", 2)
    for n in (1, 3):
        _planted(machine, CONTROLLER, n)
    assert received_mark.counts(machine.data_dir) == ({CONTROLLER: 2}, 2)
    refused = _new(machine, 10)
    assert (refused.status_code, code(refused)) == (409, "fleet_datasets_full")
    words = refused.json()["error"]
    assert "2 datasets received from your control lab" in words["message"]
    assert "Datasets screen or in Storage" in words["hint"]
    assert staged(machine) == []
    assert "upload" in _new(machine, 11, OTHER_CONTROLLER).json()


def test_every_control_lab_together_stops_at_the_total_counting_uploads_still_to_arrive(machine, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_DATASETS", 2)
    _planted(machine, CONTROLLER, 1)
    first = _new(machine, 20, OTHER_CONTROLLER)
    assert "upload" in first.json()
    # The same announcement again is the same upload, not one more.
    assert _new(machine, 20, OTHER_CONTROLLER).json() == first.json()
    refused = _new(machine, 21, THIRD)
    assert (refused.status_code, code(refused)) == (409, "fleet_datasets_full")
    assert "all control labs together (2)" in refused.json()["error"]["message"]


def test_a_mark_that_cannot_be_read_still_counts_in_all(machine, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_DATASETS", 1)
    dataset_id = _planted(machine, CONTROLLER, 1)
    (machine.data_dir / "datasets" / dataset_id / "received.json").write_text("not json")
    assert received_mark.counts(machine.data_dir) == ({}, 1)
    assert code(_new(machine, 30, THIRD)) == "fleet_datasets_full"


def test_the_person_s_own_datasets_do_not_count_and_deleting_a_received_one_frees_its_place(machine, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_DATASETS", 1)
    notes(machine)
    assert received_mark.counts(machine.data_dir) == ({}, 0)
    dataset_id = _planted(machine, CONTROLLER, 1)
    assert code(_new(machine, 40)) == "fleet_datasets_full"
    assert delete_item(machine.client, "dataset", dataset_id).status_code == 200
    assert "upload" in _new(machine, 41).json()


def test_the_limits_are_named_and_consistent():
    assert peer_receive.MAX_RECEIVED_DATASETS_PER_LAB <= peer_receive.MAX_RECEIVED_DATASETS
    assert peer_receive.MAX_RECEIVING <= peer_receive.MAX_RECEIVED_DATASETS_PER_LAB
