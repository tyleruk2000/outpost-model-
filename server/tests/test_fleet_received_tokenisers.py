"""Tokenisers a control lab sends to a machine are marked as received and counted.

Closes the fleet security review's finding that a key holder could send any number of
tokenisers, each up to 8 MiB, and that they carried no mark (lab-cuo). A received
tokeniser has `received.json` beside its `info.json` (`tokenisers/received_mark.py`),
shown as "Received from …" on the Tokenisers screen and in Storage; the machine keeps at
most `peer_receive.MAX_RECEIVED_TOKENISERS_PER_LAB` from one control lab and
`MAX_RECEIVED_TOKENISERS` in all, and refuses one more with `fleet_tokenisers_full`; a
tokeniser the machine already holds is given back unchanged and unmarked.

The labs and signed requests are those of `test_fleet_receive.py`.
"""

import hashlib
import json
import os
import threading

import pytest

from fleet_signing import CONTROLLER
from shared_deletion import delete_item
from test_fleet_receive import (  # noqa: F401  (fixtures, by name)
    OTHER_CONTROLLER, char_tokeniser, code, exported, fleet_env, hashes, held, machine, notes, send, settled, source,
    tokeniser_put,
)
from test_tokeniser_record_shape import TOKENISER_INFO_KEYS
from modellab.fleet import peer_receive
from modellab.tokenisers import received_mark, store as tokeniser_store


def _chars(n: int) -> bytes:
    """A distinct, valid character tokeniser for each `n`."""
    return json.dumps({"type": "char", "chars": [chr(0x4E00 + i) for i in range(n + 1)]}).encode()


def put(machine, raw, train, validation, *, controller=CONTROLLER):
    return tokeniser_put(machine, raw, hashlib.sha256(raw).hexdigest(), train, validation, controller=controller)


def kept(machine) -> list[str]:
    return sorted(info.id for info in tokeniser_store.list_tokenisers(machine.data_dir))


# ---------------------------------------------------------------- the mark


def test_a_received_tokeniser_is_marked_beside_an_ordinary_record(machine, held):
    train, validation, raw = held
    response = put(machine, raw, train, validation)
    assert response.status_code == 200, response.text
    tokeniser_id = response.json()["tokeniser_id"]
    folder = machine.data_dir / "tokenisers" / tokeniser_id
    stored = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    assert tuple(stored) == tuple(key for key in TOKENISER_INFO_KEYS if key != "fitting_input")
    mark = json.loads((folder / "received.json").read_text(encoding="utf-8"))
    assert tuple(mark) == received_mark.KEYS
    assert (mark["controller"], mark["controller_name"]) == (CONTROLLER, "Laptop")  # named as on the dataset it sent
    assert (mark["tokeniser"], mark["train"], mark["validation"]) == (hashlib.sha256(raw).hexdigest(), train, validation)
    assert received_mark.state(machine.data_dir, tokeniser_id) == (True, mark)
    assert sorted(path.name for path in folder.iterdir()) == ["info.json", "received.json", "tokeniser.json"]


def test_the_tokenisers_screen_and_storage_say_who_sent_it(machine, held):
    train, validation, raw = held
    tokeniser_id = put(machine, raw, train, validation).json()["tokeniser_id"]
    shown = machine.client.get(f"/api/tokenisers/{tokeniser_id}").json()
    assert shown["received_from"]["controller_name"] == "Laptop"
    listed = {item["id"]: item for item in machine.client.get("/api/tokenisers").json()}
    assert listed[tokeniser_id]["received_from"]["controller_name"] == "Laptop"
    items = {(item["type"], item["id"]): item for item in machine.client.get("/api/storage").json()["items"]}
    assert items[("tokeniser", tokeniser_id)]["received_from"] == "Laptop"
    (dataset_id,) = [item_id for kind, item_id in items if kind == "dataset"]
    assert items[("dataset", dataset_id)]["received_from"] == "Laptop"


def test_the_person_s_own_tokenisers_are_not_marked(machine):
    own_dataset = notes(machine)["id"]
    own, _ = char_tokeniser(machine, own_dataset)
    assert machine.client.get(f"/api/tokenisers/{own}").json()["received_from"] is None
    items = {(item["type"], item["id"]): item for item in machine.client.get("/api/storage").json()["items"]}
    assert items[("tokeniser", own)]["received_from"] is None
    assert items[("dataset", own_dataset)]["received_from"] is None
    assert received_mark.counts(machine.data_dir) == ({}, 0)


def test_a_tokeniser_from_a_lab_that_sent_no_dataset_has_no_name_but_its_identity(machine, held):
    train, validation, _ = held
    response = put(machine, _chars(3), train, validation, controller=OTHER_CONTROLLER)
    assert response.status_code == 200, response.text
    mark = received_mark.mark(machine.data_dir, response.json()["tokeniser_id"])
    assert (mark["controller"], mark["controller_name"]) == (OTHER_CONTROLLER, "")


@pytest.mark.parametrize("planted", ["link", "fifo", "folder", "oversized", "not_json", "deep", "not_whole", "extra_key"])
def test_a_mark_that_cannot_be_read_still_counts_and_names_nobody(machine, held, tmp_path, planted):
    train, validation, raw = held
    tokeniser_id = put(machine, raw, train, validation).json()["tokeniser_id"]
    path = machine.data_dir / "tokenisers" / tokeniser_id / "received.json"
    path.unlink()
    if planted == "link":
        target = tmp_path / "elsewhere.json"
        target.write_text(json.dumps(json.loads("{}")))
        path.symlink_to(target)
    elif planted == "fifo":
        os.mkfifo(path)
    elif planted == "oversized":
        path.write_bytes(b" " * (received_mark.MARK_LIMIT + 1))
    elif planted == "folder":
        path.mkdir()
    elif planted == "not_json":
        path.write_text("not json")
    elif planted == "deep":
        path.write_text("[" * 2000 + "]" * 2000)  # within the size limit, past the reader's nesting
    elif planted == "extra_key":
        mark = {"controller": CONTROLLER, "controller_name": "Laptop", "at": "2026-12-24T10:00:00+00:00",
                "tokeniser": hashlib.sha256(raw).hexdigest(), "train": train, "validation": validation,
                "received_from": {"controller": CONTROLLER}}
        path.write_text(json.dumps(mark))
    else:
        path.write_text(json.dumps({"controller": CONTROLLER}))
    assert received_mark.state(machine.data_dir, tokeniser_id) == (True, None)  # returns, even for a FIFO
    assert received_mark.counts(machine.data_dir) == ({}, 1)
    shown = machine.client.get(f"/api/tokenisers/{tokeniser_id}").json()
    assert shown["received_from"] is None and shown["status"] == "ready"
    items = {(item["type"], item["id"]): item for item in machine.client.get("/api/storage").json()["items"]}
    assert items[("tokeniser", tokeniser_id)]["received_from"] is None


def test_a_tokeniser_folder_that_is_a_link_is_not_taken_as_received(machine, held, tmp_path):
    """A folder this lab did not make (a link) is not one the fleet received, whatever it holds."""
    train, validation, raw = held
    tokeniser_id = put(machine, raw, train, validation).json()["tokeniser_id"]
    folder = machine.data_dir / "tokenisers" / tokeniser_id
    elsewhere = tmp_path / "elsewhere"
    folder.rename(elsewhere)
    folder.symlink_to(elsewhere, target_is_directory=True)
    assert received_mark.state(machine.data_dir, tokeniser_id) == (False, None)
    assert received_mark.counts(machine.data_dir) == ({}, 0)


def test_a_mark_put_beside_the_person_s_own_tokeniser_gives_no_control_lab_anything(machine, held):
    """Only the receiving path writes a mark; one put there by hand counts against the
    total (so it can never lower the count) and names its lab, which still cannot
    delete, replace or reach the tokeniser through the machine API."""
    from modellab.datasets.store import list_datasets

    train, validation, _ = held
    (dataset,) = list_datasets(machine.data_dir)
    own, own_raw = char_tokeniser(machine, dataset.id)
    folder = machine.data_dir / "tokenisers" / own
    (folder / "received.json").write_bytes(received_mark.encoded({
        "controller": CONTROLLER, "controller_name": "Planted", "at": "2026-12-24T10:00:00+00:00",
        "tokeniser": hashlib.sha256(own_raw).hexdigest(), "train": train, "validation": validation}))
    assert received_mark.counts(machine.data_dir) == ({CONTROLLER: 1}, 1)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    response = put(machine, own_raw, train, validation)
    assert response.status_code == 200 and response.json()["tokeniser_id"] == own
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


# ---------------------------------------------------------------- reuse, never replace


def test_a_tokeniser_the_person_already_holds_is_reused_unmarked(source, machine):
    """The person at the machine made the same dataset and the same tokeniser themselves:
    the control lab is given theirs, and nothing of it changes."""
    sent = notes(source)["id"]
    _, raw = char_tokeniser(source, sent)
    own_dataset = notes(machine)["id"]
    own, own_raw = char_tokeniser(machine, own_dataset)
    assert own_raw == raw
    train, validation = hashes(source, sent)
    folder = machine.data_dir / "tokenisers" / own
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    response = put(machine, raw, train, validation)
    assert response.status_code == 200 and response.json()["tokeniser_id"] == own
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert received_mark.state(machine.data_dir, own) == (False, None)
    assert kept(machine) == [own]
    assert received_mark.counts(machine.data_dir) == ({}, 0)


def test_a_second_control_lab_sending_the_same_tokeniser_is_given_the_first_one(machine, held):
    train, validation, raw = held
    first = put(machine, raw, train, validation).json()["tokeniser_id"]
    second = put(machine, raw, train, validation, controller=OTHER_CONTROLLER)
    assert second.status_code == 200 and second.json()["tokeniser_id"] == first
    assert received_mark.mark(machine.data_dir, first)["controller"] == CONTROLLER
    assert received_mark.counts(machine.data_dir) == ({CONTROLLER: 1}, 1)


def test_the_person_can_delete_a_received_tokeniser_and_that_frees_its_place(machine, held, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_TOKENISERS_PER_LAB", 1)
    train, validation, raw = held
    first = put(machine, raw, train, validation).json()["tokeniser_id"]
    refused = put(machine, _chars(1), train, validation)
    assert (refused.status_code, code(refused)) == (409, "fleet_tokenisers_full")
    assert delete_item(machine.client, "tokeniser", first).status_code == 200
    assert not (machine.data_dir / "tokenisers" / first).exists()
    again = put(machine, _chars(1), train, validation)
    assert again.status_code == 200, again.text


# ---------------------------------------------------------------- the count


def test_many_small_tokenisers_from_one_lab_stop_at_its_limit(machine, held, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_TOKENISERS_PER_LAB", 3)
    train, validation, _ = held
    answers = [put(machine, _chars(n), train, validation) for n in range(6)]
    assert [response.status_code for response in answers] == [200, 200, 200, 409, 409, 409]
    refusal = answers[3].json()["error"]
    assert refusal["code"] == "fleet_tokenisers_full"
    assert "3" in refusal["message"] and "your control lab" in refusal["message"]
    assert len(kept(machine)) == 3
    assert list(machine.data_dir.glob("tokenisers/.receiving-*")) == []
    # A tokeniser it already holds is still given back: reuse takes no place.
    assert put(machine, _chars(0), train, validation).status_code == 200
    # Another control lab has places of its own.
    assert put(machine, _chars(10), train, validation, controller=OTHER_CONTROLLER).status_code == 200


def test_every_control_lab_together_stops_at_the_total(machine, held, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_TOKENISERS", 4)
    train, validation, _ = held
    labs = [f"{n:02x}" * 16 for n in range(1, 7)]
    answers = [put(machine, _chars(n), train, validation, controller=lab) for n, lab in enumerate(labs)]
    assert [response.status_code for response in answers] == [200, 200, 200, 200, 409, 409]
    assert code(answers[4]) == "fleet_tokenisers_full" and "all control labs" in answers[4].json()["error"]["message"]
    assert received_mark.counts(machine.data_dir)[1] == 4


def test_uploads_at_once_cannot_pass_the_count_together(machine, held, monkeypatch):
    monkeypatch.setattr(peer_receive, "MAX_RECEIVED_TOKENISERS_PER_LAB", 3)
    train, validation, _ = held
    statuses = []
    start = threading.Barrier(8)

    def upload(n):
        start.wait()
        statuses.append(put(machine, _chars(n), train, validation).status_code)

    threads = [threading.Thread(target=upload, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [200] * 3 + [409] * 5
    assert len(kept(machine)) == 3
    assert received_mark.counts(machine.data_dir) == ({CONTROLLER: 3}, 3)


def test_the_limits_are_named_and_bound_the_disk():
    assert peer_receive.MAX_RECEIVED_TOKENISERS_PER_LAB <= peer_receive.MAX_RECEIVED_TOKENISERS
    assert peer_receive.MAX_RECEIVED_TOKENISERS * peer_receive.MAX_TOKENISER_BYTES <= 512 * 1024**2


def test_a_write_cut_short_leaves_no_mark_and_no_tokeniser(machine, held, monkeypatch):
    train, validation, raw = held
    real = os.rename

    def cut(source_path, target, *args, **kwargs):
        if ".receiving-" in str(source_path):
            raise OSError("the disk went away")
        return real(source_path, target, *args, **kwargs)

    monkeypatch.setattr(tokeniser_store.os, "rename", cut)
    response = put(machine, raw, train, validation)
    assert response.status_code == 500
    assert list((machine.data_dir / "tokenisers").iterdir()) == []
    assert received_mark.counts(machine.data_dir) == ({}, 0)
