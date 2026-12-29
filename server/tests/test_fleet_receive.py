"""A machine receiving a dataset export and a tokeniser from a control lab (task 5 of
`docs/superpowers/plans/2026-12-20-fleet-of-machines.md`).

Two labs per test, each with its own temporary data folder and nothing listening on a
port: lab A (a control lab's data, exported through the ordinary export route) and the
machine B (fleet access on). Requests to B are signed with `fleet_signing.py`; one test
drives B with the real `FleetClient` instead.
"""

import hashlib
import io
import json
import os
import threading
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from fleet_signing import CONTROLLER, answer_is_signed, sign_request
from modellab import access
from modellab.app import create_app
from modellab.datasets import builds, formats, received_mark
from modellab.datasets.store import list_datasets, read_dataset, split_text_sha256
from modellab.fleet import peer_receive
from modellab.tokenisers import store as tokeniser_store

OTHER_CONTROLLER = "d1" * 16
GIB = 1024**3
TEXTS = [("Snow", "Cold snow.\r\n\r\nBlue skies. 雪 " * 40), ("Rain", "Wet days and long walks. " * 30)]

_ENV = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
        "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN")


@dataclass
class Lab:
    app: object
    client: TestClient
    data_dir: Path
    key: str | None = None
    machine: str | None = None


@pytest.fixture
def fleet_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    return monkeypatch


def _data(tmp_path, name) -> Path:
    folder = tmp_path / name
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture
def source(fleet_env, tmp_path):
    """Lab A, whose datasets are exported: an ordinary lab."""
    app = create_app(_data(tmp_path, "a"), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        yield Lab(app, client, app.state.data_dir)


def _machine_lab(fleet_env, tmp_path, name="b"):
    fleet_env.setenv("MODELLAB_FLEET_PEER", "1")
    app = create_app(_data(tmp_path, name), allowed_hosts=TEST_HOSTS)
    fleet_env.delenv("MODELLAB_FLEET_PEER")
    return app


@pytest.fixture
def machine(fleet_env, tmp_path):
    """The machine B, with fleet access on."""
    app = _machine_lab(fleet_env, tmp_path)
    with TestClient(app) as client:
        yield Lab(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine)


# ---------------------------------------------------------------- helpers


def signed(machine, method, op, body=b"", *, query="", controller=CONTROLLER, signed_body=None):
    request = sign_request(machine.key, target=machine.machine, method=method, op=op, body=body, query=query, controller=controller,
                           signed_body=signed_body)
    response = request.send(machine.client)
    assert answer_is_signed(response, key=machine.key, machine=machine.machine, request=request), response.text
    return response


def code(response) -> str:
    return response.json()["error"]["code"]


def notes(lab, *, private=False, texts=TEXTS, **extra) -> dict:
    response = lab.client.post("/api/datasets", json={
        "name": "April notes", "private": private,
        "sources": [{"type": "text", "title": title, "text": text} for title, text in texts], **extra})
    assert response.status_code == 200, response.text
    return wait_built(lab, response.json()["id"])


def wait_built(lab, dataset_id, timeout=60.0) -> dict:
    deadline = time.monotonic() + timeout
    while (info := read_dataset(lab.data_dir, dataset_id)).status == "building":
        assert time.monotonic() < deadline, "the dataset did not finish building"
        time.sleep(0.02)
    assert info.status == "ready", info.error
    return {"id": info.id, "private": info.private}


def exported(lab, dataset_id, *, private=False) -> bytes:
    response = lab.client.post(f"/api/datasets/{dataset_id}/export", json={"confirm_private": True} if private else {})
    assert response.status_code == 200, response.text
    return response.content


def hashes(lab, dataset_id) -> tuple[str, str]:
    info = read_dataset(lab.data_dir, dataset_id)
    return split_text_sha256(lab.data_dir, info, "train"), split_text_sha256(lab.data_dir, info, "val")


def announce(machine, train, validation, size, *, private=False, name="April notes", controller=CONTROLLER,
             controller_name="Laptop"):
    body = json.dumps({"train": train, "validation": validation, "name": name, "private": private, "bytes": size,
                       "controller_name": controller_name}).encode()
    return signed(machine, "POST", "datasets", body, controller=controller)


def upload(machine, upload_id, data, *, controller=CONTROLLER, signed_body=None):
    return signed(machine, "PUT", f"datasets/{upload_id}", data, controller=controller, signed_body=signed_body)


def status(machine, dataset_id, *, controller=CONTROLLER):
    return signed(machine, "GET", f"datasets/{dataset_id}", controller=controller)


def settled(machine, dataset_id, *, controller=CONTROLLER, timeout=60.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        response = status(machine, dataset_id, controller=controller)
        assert response.status_code == 200, response.text
        answer = response.json()
        if answer["status"] != "building":
            wait_for(lambda: not staged(machine))  # the build's own thread clears its staging
            return answer
        assert time.monotonic() < deadline, "the received dataset did not finish building"
        time.sleep(0.05)


def wait_for(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true"
        time.sleep(0.02)


def send(machine, data, train, validation, *, private=False, controller=CONTROLLER):
    """Announce and upload `data`; the dataset id the machine gives."""
    announced = announce(machine, train, validation, len(data), private=private, controller=controller)
    assert announced.status_code == 200, announced.text
    sent = upload(machine, announced.json()["upload"], data, controller=controller)
    assert sent.status_code == 202, sent.text
    assert set(sent.json()) == {"dataset_id", "status"} and sent.json()["status"] == "building"
    return sent.json()["dataset_id"]


def staged(machine) -> list[str]:
    """Everything left under the machine's incoming folder."""
    incoming = machine.data_dir / "fleet" / "incoming"
    return sorted(str(path.relative_to(incoming)) for path in incoming.rglob("*")) if incoming.exists() else []


def tokeniser_put(machine, raw, tokeniser, train, validation, *, controller=CONTROLLER):
    return signed(machine, "PUT", "tokenisers", raw, query=f"tokeniser={tokeniser}&train={train}&validation={validation}",
                  controller=controller)


def char_tokeniser(lab, dataset_id) -> tuple[str, bytes]:
    response = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char"})
    assert response.status_code == 200, response.text
    raw = (lab.data_dir / "tokenisers" / response.json()["id"] / "tokeniser.json").read_bytes()
    return response.json()["id"], raw


def received(machine) -> list:
    """Every dataset on the machine (each test's machine starts with none)."""
    return list_datasets(machine.data_dir)


# ---------------------------------------------------------------- the round trip, per layout


def _records(lab, tmp_path):
    return notes(lab)["id"]


def _text_files(lab, tmp_path):
    from test_records import make_old_form

    made = notes(lab)["id"]
    make_old_form(lab, made)
    return made


def _converted(lab, tmp_path):
    made = _text_files(lab, tmp_path)
    assert lab.client.post(f"/api/datasets/{made}/convert").is_success
    wait_for(lambda: read_dataset(lab.data_dir, made).format_version >= 2, timeout=30)
    return made


def _stored_split_rows(lab, tmp_path):
    from test_records import make_old_form

    made = notes(lab, texts=[("Snow", "Cold snow.\r\n\r\nBlue skies. 雪 " * 40), ("Rain", "Wet.")])["id"]
    make_old_form(lab, made)
    train = lab.data_dir / "datasets" / made / "train.txt"
    before = train.read_bytes()
    assert b"\n\nWet." in before
    train.write_bytes(before.replace(b"\n\nWet.", b"xyWet."))  # the joins no longer match the old manifest
    assert lab.client.post(f"/api/datasets/{made}/convert").is_success
    wait_for(lambda: read_dataset(lab.data_dir, made).format_version >= 2, timeout=30)
    return made


def _linked_folder(lab, tmp_path):
    from test_data_locations import dataset, location

    drive = tmp_path / "drive"
    location_id = location(lab, drive)
    (drive / "books").mkdir()
    (drive / "books" / "story.txt").write_text("A great big training passage. " * 200 + "Held back. " * 70)
    made = dataset(lab, location_id, "in_place")
    return wait_built(lab, made["id"])["id"]


def _cleaned(lab, tmp_path):
    return notes(lab, cleaning=[{"name": "whitespace"}])["id"]


LAYOUTS = {"records": _records, "text_files": _text_files, "converted": _converted,
           "stored_split_rows": _stored_split_rows, "linked_folder": _linked_folder, "cleaned": _cleaned}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_export_then_receive_keeps_split_hashes(source, machine, tmp_path, layout):
    dataset_id = LAYOUTS[layout](source, tmp_path)
    data = exported(source, dataset_id)
    if layout == "stored_split_rows":  # the export keeps the split's rows as they were stored
        assert json.loads(_members(data)["model-lab-export.json"])["stored_split_rows"] is True
    train, validation = hashes(source, dataset_id)
    received_id = send(machine, data, train, validation)
    answer = settled(machine, received_id)
    assert answer == {"status": "ready", "error": None, "train": train, "validation": validation}
    assert hashes(machine, received_id) == (train, validation)
    info = read_dataset(machine.data_dir, received_id)
    assert info.private is False and info.name == "April notes"
    mark = received_mark.mark(machine.data_dir, received_id)
    assert mark["controller"] == CONTROLLER and mark["controller_name"] == "Laptop"
    # The staging folder it was unpacked into is named nowhere in the dataset.
    assert str(machine.data_dir) not in json.dumps(info.sources)
    assert all(source_["imported_from"] == "An export received from Laptop" for source_ in info.sources
               if "imported_from" in source_)
    assert staged(machine) == []


def test_received_dataset_is_shown_as_received_and_the_person_can_delete_it(source, machine):
    dataset_id = notes(source)["id"]
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    settled(machine, received_id)
    shown = machine.client.get(f"/api/datasets/{received_id}").json()
    assert shown["received_from"]["controller_name"] == "Laptop"
    listed = {item["id"]: item for item in machine.client.get("/api/datasets").json()}
    assert listed[received_id]["received_from"]["controller_name"] == "Laptop"
    from shared_deletion import delete_item

    assert delete_item(machine.client, "dataset", received_id).status_code == 200
    assert not (machine.data_dir / "datasets" / received_id).exists()


def test_mismatched_text_is_refused_and_removed(source, machine):
    sent_id = notes(source)["id"]
    other_id = notes(source, texts=[("Fox", "The quick brown fox jumps over the lazy dog. " * 40)])["id"]
    # The export of one dataset, announced with another's hashes: as if its text changed.
    received_id = send(machine, exported(source, sent_id), *hashes(source, other_id))
    answer = settled(machine, received_id)
    assert answer["status"] == "refused" and answer["error"]["code"] == "fleet_data_mismatch"
    assert answer["train"] is None and answer["validation"] is None
    assert received(machine) == []
    assert staged(machine) == []
    assert settled(machine, received_id)["status"] == "refused"  # asked again, the same
    assert status(machine, received_id, controller=OTHER_CONTROLLER).status_code == 404


def _member_zip(members: dict[str, bytes], *, directories=(), duplicate=None, link=None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in directories:
            archive.writestr(zipfile.ZipInfo(name), b"")
        for name, data in members.items():
            archive.writestr(name, data, compress_type=zipfile.ZIP_STORED if name.endswith(".parquet") else
                             zipfile.ZIP_DEFLATED)
        if duplicate is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # zipfile's own note that the name repeats
                archive.writestr(duplicate, members[duplicate])
        if link is not None:
            info = zipfile.ZipInfo(link)
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, b"../../outside")
    return buffer.getvalue()


def _members(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _bad_archives(good: bytes) -> dict[str, tuple[bytes, str]]:
    members = _members(good)
    marker = json.loads(members["model-lab-export.json"])
    two_shards = {**members, "model-lab-export.json": json.dumps({**marker, "shards": {"train": 2, "validation": 1}})
                  .encode()}
    return {
        "parent_name": (_member_zip({**members, "../escape.txt": b"x"}), "invalid_archive"),
        "absolute_name": (_member_zip({**members, "/etc/escape.txt": b"x"}), "invalid_archive"),
        "symlink_entry": (_member_zip(members, link="data/link.parquet"), "invalid_archive"),
        "duplicate_name": (_member_zip(members, duplicate="README.md"), "invalid_archive"),
        "unexpected_file": (_member_zip({**members, "run.sh": b"echo hello"}), "fleet_export_names"),
        "unexpected_folder": (_member_zip(members, directories=("other/",)), "fleet_export_names"),
        "shard_out_of_set": (_member_zip({**members, "data/train-00007-of-00001.parquet": b"x"}), "fleet_export_names"),
        "missing_shard": (_member_zip(two_shards), "fleet_export_names"),
        "no_manifest": (_member_zip({k: v for k, v in members.items() if k != "model-lab-export.json"}),
                        "fleet_export_names"),
        "not_a_zip": (b"this is not a zip", "invalid_archive"),
    }


@pytest.mark.parametrize("case", ["parent_name", "absolute_name", "symlink_entry", "duplicate_name", "unexpected_file",
                                  "unexpected_folder", "shard_out_of_set", "missing_shard", "no_manifest", "not_a_zip"])
def test_archive_names_apply(source, machine, case):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data, expected = _bad_archives(exported(source, dataset_id))[case]
    announced = announce(machine, train, validation, len(data)).json()["upload"]
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (400, expected), response.text
    assert received(machine) == [] and staged(machine) == []
    # A refusal ends the upload: sending the good export to it now is refused too.
    again = upload(machine, announced, exported(source, dataset_id))
    assert (again.status_code, code(again)) == (404, "fleet_upload_unknown")


@pytest.mark.parametrize("bound", ["MAX_EXPANDED", "MAX_MEMBER", "MAX_RATIO"])
def test_archive_bounds_apply(source, machine, monkeypatch, bound):
    # The document import's own bounds, reused unchanged: made small here so a real export breaks them.
    dataset_id = notes(source, texts=[("Same", "abcd" * 20_000)])["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    monkeypatch.setattr(formats, bound, {"MAX_EXPANDED": 10_000, "MAX_MEMBER": 10_000, "MAX_RATIO": 5}[bound])
    announced = announce(machine, train, validation, len(data)).json()["upload"]
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (400, "invalid_archive"), response.text
    assert received(machine) == [] and staged(machine) == []


def test_received_private_dataset_stays_private(source, machine):
    dataset_id = notes(source, private=True)["id"]
    received_id = send(machine, exported(source, dataset_id, private=True), *hashes(source, dataset_id), private=True)
    assert settled(machine, received_id)["status"] == "ready"
    assert read_dataset(machine.data_dir, received_id).private is True


@pytest.mark.parametrize("private", [True, False])
def test_private_flag_must_match_the_announcement(source, machine, private):
    dataset_id = notes(source, private=private)["id"]
    data = exported(source, dataset_id, private=private)
    announced = announce(machine, *hashes(source, dataset_id), len(data), private=not private).json()["upload"]
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (409, "fleet_private_differs")
    assert received(machine) == [] and staged(machine) == []


def test_announcing_a_held_identity_uploads_nothing(source, machine):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    received_id = send(machine, exported(source, dataset_id), train, validation)
    settled(machine, received_id)
    response = announce(machine, train, validation, 1000)
    assert response.json() == {"dataset_id": received_id, "status": "ready"}
    # The same text made by the machine's own person is held too.
    own = notes(machine)["id"]
    assert hashes(machine, own) == (train, validation)
    response = status(machine, own)  # the machine's own dataset is not a control lab's to ask about
    assert (response.status_code, code(response)) == (404, "fleet_dataset_unknown")
    assert announce(machine, train, validation, 1000).json()["status"] == "ready"
    assert len(received(machine)) == 2 and staged(machine) == []


def test_upload_is_only_for_its_controller_and_expires(source, machine, monkeypatch):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    announced = announce(machine, train, validation, len(data)).json()["upload"]
    response = upload(machine, announced, data, controller=OTHER_CONTROLLER)
    assert (response.status_code, code(response)) == (404, "fleet_upload_unknown")
    now = time.monotonic()
    monkeypatch.setattr(peer_receive, "_clock", lambda: now + peer_receive.UPLOAD_SECONDS + 1)
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (404, "fleet_upload_unknown")
    assert received(machine) == [] and staged(machine) == []
    # Expired uploads no longer count against the machine's limit.
    for _ in range(peer_receive.MAX_RECEIVING):
        assert "upload" in announce(machine, "1" * 64, os.urandom(32).hex(), 100).json()


def test_an_abandoned_stream_is_dropped_with_its_folder(machine, monkeypatch):
    for index in range(peer_receive.MAX_RECEIVING):
        announced = announce(machine, "1" * 64, f"{index:064x}", 100).json()["upload"]
    # As a request cancelled by the server leaves it: marked streaming, its folder made, never released.
    peer_receive.claim_upload(machine.data_dir, CONTROLLER, announced, 100)
    assert staged(machine) == [announced]
    now = time.monotonic()
    monkeypatch.setattr(peer_receive, "_clock", lambda: now + peer_receive.STREAM_SECONDS + 1)
    assert "upload" in announce(machine, "1" * 64, "e" * 64, 100).json()
    assert staged(machine) == []


def test_unknown_upload_ids_and_too_large_announcements(machine):
    response = upload(machine, "ab" * 16, b"PK")
    assert (response.status_code, code(response)) == (404, "fleet_upload_unknown")
    response = announce(machine, "1" * 64, "2" * 64, formats.MAX_INPUT + 1)
    assert (response.status_code, code(response)) == (413, "fleet_data_too_large")
    assert f"{formats.MAX_INPUT + 1:,}" in response.json()["error"]["message"]
    assert f"{formats.MAX_INPUT:,}" in response.json()["error"]["message"]


def test_one_received_zip_is_unpacked_at_a_time(source, machine, monkeypatch):
    # Reading a ZIP's manifest parses up to 16 MiB of JSON in the lab's own process (about
    # 480 MB at most, measured); two uploads arriving together must not double that.
    from contextlib import contextmanager

    dataset_id = notes(source)["id"]
    data = exported(source, dataset_id)
    uploads = []
    for index in range(2):
        upload_ = peer_receive._Upload(id=f"{index:032x}", controller=CONTROLLER, controller_name="Laptop", name="n",
                                       train="1" * 64, validation="2" * 64, private=False, size=len(data),
                                       expires=float("inf"))
        (peer_receive._upload_folder(machine.data_dir, upload_.id) / peer_receive.ZIP_NAME).write_bytes(data)
        uploads.append(upload_)
    opened, most = [0], [0]
    lock = threading.Lock()
    checked = peer_receive.checked_archive

    @contextmanager
    def counted(raw):
        with lock:
            opened[0] += 1
            most[0] = max(most[0], opened[0])
        try:
            time.sleep(0.2)
            with checked(raw) as archive:
                yield archive
        finally:
            with lock:
                opened[0] -= 1

    monkeypatch.setattr(peer_receive, "checked_archive", counted)
    threads = [threading.Thread(target=peer_receive.unpack, args=(machine.data_dir, upload_)) for upload_ in uploads]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most[0] == 1
    for upload_ in uploads:
        assert (machine.data_dir / "fleet" / "incoming" / upload_.id / "export" / "model-lab-export.json").exists()


@pytest.mark.parametrize("body", [
    {},
    {"train": "1" * 64, "validation": "2" * 64, "name": "n", "private": False, "bytes": 10},
    {"train": "1" * 64, "validation": "2" * 64, "name": "n", "private": False, "bytes": 10, "controller_name": "c",
     "extra": 1},
    {"train": "1" * 64, "validation": "2" * 64, "name": "n", "private": "no", "bytes": 10, "controller_name": "c"},
    {"train": "1" * 64, "validation": "2" * 64, "name": "n", "private": False, "bytes": True, "controller_name": "c"},
    {"train": "1" * 64, "validation": "2" * 64, "name": "n", "private": False, "bytes": 0, "controller_name": "c"},
    {"train": "A" * 64, "validation": "2" * 64, "name": "n", "private": False, "bytes": 10, "controller_name": "c"},
    {"train": "1" * 64, "validation": "2" * 64, "name": "‮\u0000", "private": False, "bytes": 10,
     "controller_name": "c"},
])
def test_announcement_body_is_strict(machine, body):
    response = signed(machine, "POST", "datasets", json.dumps(body).encode())
    assert (response.status_code, code(response)) == (422, "invalid_request")


def test_names_are_cleaned(source, machine):
    dataset_id = notes(source)["id"]
    data = exported(source, dataset_id)
    body = json.dumps({"train": hashes(source, dataset_id)[0], "validation": hashes(source, dataset_id)[1],
                       "name": "Notes‮\u0007" + "x" * 200, "private": False, "bytes": len(data),
                       "controller_name": "Lap⁦top\n"}).encode()
    announced = signed(machine, "POST", "datasets", body).json()["upload"]
    received_id = upload(machine, announced, data).json()["dataset_id"]
    settled(machine, received_id)
    info = read_dataset(machine.data_dir, received_id)
    assert info.name == "Notes" + "x" * 75 and received_mark.mark(machine.data_dir, received_id)["controller_name"] == "Laptop"


def test_receiving_is_limited_in_number_at_once(machine):
    for index in range(peer_receive.MAX_RECEIVING):
        assert "upload" in announce(machine, "1" * 64, f"{index:064x}", 100).json()
    response = announce(machine, "1" * 64, "f" * 64, 100)
    assert (response.status_code, code(response)) == (409, "fleet_receive_busy")
    assert staged(machine) == []  # an announcement writes nothing


def test_disk_room_is_checked_before_writing(source, machine, monkeypatch):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    free = {"bytes": GIB + 2 * len(data) - 1}
    monkeypatch.setattr(peer_receive, "_free_bytes", lambda data_dir: free["bytes"])
    response = announce(machine, train, validation, len(data))
    assert (response.status_code, code(response)) == (507, "disk_low")
    free["bytes"] += 1
    announced = announce(machine, train, validation, len(data)).json()["upload"]
    free["bytes"] -= 1  # the disk filled after the announcement: checked again before any byte is written
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (507, "disk_low")
    assert staged(machine) == [] and received(machine) == []
    # Uploads still to arrive (the one announced above) count against the room a new one needs.
    free["bytes"] = GIB + 4 * len(data) + 1
    response = announce(machine, "1" * 64, "2" * 64, len(data) + 1)
    assert (response.status_code, code(response)) == (507, "disk_low")
    assert "upload" in announce(machine, "1" * 64, "2" * 64, len(data)).json()


def test_a_body_that_does_not_verify_leaves_nothing_and_may_be_sent_again(source, machine):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    announced = announce(machine, train, validation, len(data)).json()["upload"]
    response = upload(machine, announced, data, signed_body=data[:-1] + b"!")
    assert (response.status_code, code(response)) == (400, "fleet_body_mismatch")
    assert staged(machine) == [] and received(machine) == []
    response = upload(machine, announced, data)
    assert response.status_code == 202
    assert settled(machine, response.json()["dataset_id"])["status"] == "ready"


def test_receiving_twice_is_idempotent(source, machine):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    first = announce(machine, train, validation, len(data)).json()
    assert announce(machine, train, validation, len(data)).json() == first
    sent = upload(machine, first["upload"], data)
    again = upload(machine, first["upload"], data)  # its answer was lost: sent again
    assert again.status_code == 202 and again.json() == sent.json()
    received_id = sent.json()["dataset_id"]
    settled(machine, received_id)
    tokeniser_id, raw = char_tokeniser(source, dataset_id)
    digest = hashlib.sha256(raw).hexdigest()
    one = tokeniser_put(machine, raw, digest, train, validation)
    two = tokeniser_put(machine, raw, digest, train, validation)
    assert one.status_code == 200 and one.json() == two.json() and set(one.json()) == {"tokeniser_id"}
    assert len(received(machine)) == 1 and len(tokeniser_store.list_tokenisers(machine.data_dir)) == 1


def test_announcing_while_the_same_dataset_builds_waits(source, machine, monkeypatch):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    gate = threading.Event()
    room = builds._check_room

    def held_build(*args, **kwargs):
        if kwargs.get("when", args[4] if len(args) > 4 else "") == "now its sources are in":
            gate.wait(30)
        return room(*args, **kwargs)

    monkeypatch.setattr(builds, "_check_room", held_build)
    received_id = send(machine, data, train, validation)
    try:
        response = announce(machine, train, validation, len(data))
        assert (response.status_code, code(response)) == (409, "fleet_dataset_building")
        # The machine's own lab counts the build as work under way.
        system = machine.client.get("/api/system").json()
        assert system["activity"]["busy"] is True and system["activity"]["tasks"] >= 1
        assert status(machine, received_id).json()["status"] == "building"
        assert machine.client.post(f"/api/datasets/{received_id}/retry").status_code == 409
    finally:
        gate.set()
    assert settled(machine, received_id)["status"] == "ready"


def test_a_failed_received_dataset_reports_its_error_and_cannot_be_retried(source, machine, monkeypatch):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    data = exported(source, dataset_id)
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "10")  # the ordinary byte cap, as for a dataset added by hand
    received_id = send(machine, data, train, validation)
    answer = settled(machine, received_id)
    assert answer["status"] == "failed" and answer["error"]["code"] == "dataset_too_large", answer
    assert set(answer["error"]) == {"code", "message", "hint"}
    assert str(machine.data_dir) not in json.dumps(answer)
    response = machine.client.post(f"/api/datasets/{received_id}/retry")
    assert (response.status_code, response.json()["error"]["code"]) == (409, "dataset_not_retryable")


# ---------------------------------------------------------------- the tokeniser


@pytest.fixture
def held(source, machine):
    """A dataset received on the machine, with lab A's character tokeniser fitted on it."""
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    settled(machine, send(machine, exported(source, dataset_id), train, validation))
    _, raw = char_tokeniser(source, dataset_id)
    return train, validation, raw


def test_tokeniser_bytes_must_hash_as_stated(machine, held):
    train, validation, raw = held
    response = tokeniser_put(machine, raw, "0" * 64, train, validation)
    assert (response.status_code, code(response)) == (400, "fleet_tokeniser_mismatch")
    assert tokeniser_store.list_tokenisers(machine.data_dir) == []


def test_tokeniser_needs_its_dataset_first(source, machine):
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    _, raw = char_tokeniser(source, dataset_id)
    response = tokeniser_put(machine, raw, hashlib.sha256(raw).hexdigest(), train, validation)
    assert (response.status_code, code(response)) == (409, "fleet_dataset_missing")


def _bpe(merges) -> bytes:
    return json.dumps({"type": "bpe", "merges": merges}).encode()


@pytest.mark.parametrize("raw", [
    b"not json",
    b'{"type": "char", "chars": ["a", "a"]}',
    b'{"type": "char", "chars": ["ab"]}',
    b'{"type": "char", "chars": []}',
    b'{"type": "char", "chars": ["a"], "extra": 1}',
    b'{"type": "char", "chars": ["a"], "chars": ["b"]}',
    b'{"type": "char", "chars": ["\\ud800"]}',
    b'{"type": "bpe", "merges": [{"left": 256, "right": 1, "count": 2}]}',
    b'{"type": "bpe", "merges": [{"left": -1, "right": 1, "count": 2}]}',
    b'{"type": "bpe", "merges": [{"left": 1, "right": 1, "count": NaN}]}',
    b'{"type": "bpe", "merges": [{"left": true, "right": 1, "count": 2}]}',
    _bpe([{"left": 97, "right": 97, "count": 2}] + [{"left": 256 + i, "right": 256 + i, "count": 2} for i in range(40)]),
    # The same pair merged twice: this lab's training never learns a pair again once merged.
    _bpe([{"left": 97, "right": 98, "count": 2}, {"left": 97, "right": 98, "count": 1}]),
    b'{"type": "char", "chars": ' + b"[" * 100_000 + b"]" * 100_000 + b"}",
    b'{"type": "word", "pieces": [1]}',
    b'{"type": "pickle", "data": "x"}',
    b"[]",
])
def test_tokeniser_that_does_not_load_is_refused(machine, held, raw):
    train, validation, _ = held
    response = tokeniser_put(machine, raw, hashlib.sha256(raw).hexdigest(), train, validation)
    assert (response.status_code, code(response)) == (422, "fleet_tokeniser_invalid")
    assert tokeniser_store.list_tokenisers(machine.data_dir) == []
    assert list(machine.data_dir.glob("tokenisers/.receiving-*")) == []


def test_tokeniser_type_and_size_come_from_the_file(source, machine, held):
    train, validation, raw = held
    response = tokeniser_put(machine, raw, hashlib.sha256(raw).hexdigest(), train, validation)
    assert response.status_code == 200, response.text
    info = tokeniser_store.get_tokeniser(machine.data_dir, response.json()["tokeniser_id"])
    loaded = tokeniser_store.tokeniser_from_bytes(raw)
    assert (info.type, info.vocab_size, info.status) == ("char", loaded.vocab_size, "ready")
    assert tokeniser_store.tokeniser_sha256(machine.data_dir, info.id) == hashlib.sha256(raw).hexdigest()
    (dataset,) = received(machine)
    assert info.dataset_id == dataset.id
    # A byte-pair and a whole-word tokeniser of this lab load too.
    (original,) = list_datasets(source.data_dir)
    for kind, size in (("bpe", 260), ("word", 20)):
        made = source.client.post("/api/tokenisers", json={"dataset_id": original.id, "type": kind,
                                                           "vocab_size": size}).json()["id"]
        wait_for(lambda made=made: tokeniser_store.get_tokeniser(source.data_dir, made).status == "ready", 30)
        other = (source.data_dir / "tokenisers" / made / "tokeniser.json").read_bytes()
        reply = tokeniser_put(machine, other, hashlib.sha256(other).hexdigest(), train, validation)
        assert reply.status_code == 200, reply.text
        assert tokeniser_store.get_tokeniser(machine.data_dir, reply.json()["tokeniser_id"]).type == kind
    # And `have` now says both are held.
    body = json.dumps({"pairs": [{"train": train, "validation": validation,
                                  "tokeniser": hashlib.sha256(raw).hexdigest()}]}).encode()
    assert signed(machine, "POST", "have", body).json() == {"pairs": [{"dataset": True, "tokeniser": True}]}


@pytest.mark.parametrize("query", ["train={h}&validation={h}&tokeniser={h}", "tokeniser={h}&train={h}",
                                   "tokeniser={h}&train={h}&validation={h}&after=1", "tokeniser=ab&train={h}&validation={h}"])
def test_tokeniser_query_is_strict(machine, query):
    response = signed(machine, "PUT", "tokenisers", b"{}", query=query.format(h="1" * 64))
    assert (response.status_code, code(response)) == (422, "invalid_request")


# ---------------------------------------------------------------- the real client


def test_the_real_client_sends_a_dataset_and_its_tokeniser(source, machine, tmp_path):
    from modellab.fleet.addresses import Address
    from modellab.fleet.client import FleetClient

    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    zipped = tmp_path / "export.zip"
    zipped.write_bytes(exported(source, dataset_id))
    _, raw = char_tokeniser(source, dataset_id)
    with TestClient(machine.app, base_url="http://127.0.0.1:18370") as transport_client:
        fleet = FleetClient(Address("127.0.0.1", 18370), machine.key, CONTROLLER, machine=machine.machine,
                            own_port=18371, transport=transport_client._transport)
        tokeniser = hashlib.sha256(raw).hexdigest()
        assert fleet.have([{"train": train, "validation": validation, "tokeniser": tokeniser}])[0].dataset is False
        announced = fleet.announce_dataset(train=train, validation=validation, name="April notes", private=False,
                                           size=zipped.stat().st_size, controller_name="Laptop")
        assert announced.dataset_id is None and announced.upload is not None
        received_id = fleet.upload_dataset(announced.upload, zipped)
        deadline = time.monotonic() + 60
        while (state := fleet.dataset_status(received_id)).status == "building":
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert (state.status, state.train, state.validation, state.error) == ("ready", train, validation, None)
        tokeniser_id = fleet.put_tokeniser(tokeniser, train, validation, raw)
        assert tokeniser_store.get_tokeniser(machine.data_dir, tokeniser_id).status == "ready"
        assert fleet.have([{"train": train, "validation": validation, "tokeniser": tokeniser}])[0].tokeniser is True
        again = fleet.announce_dataset(train=train, validation=validation, name="April notes", private=False,
                                       size=zipped.stat().st_size, controller_name="Laptop")
        assert (again.dataset_id, again.upload) == (received_id, None)


# ---------------------------------------------------------------- have, cached


def test_have_reads_no_file_body_the_second_time(machine, monkeypatch):
    from test_records import make_old_form

    from modellab.datasets import store as dataset_store

    dataset_id = notes(machine)["id"]
    make_old_form(machine, dataset_id)
    _, raw = char_tokeniser(machine, dataset_id)
    train, validation = hashes(machine, dataset_id)
    pair = {"train": train, "validation": validation, "tokeniser": hashlib.sha256(raw).hexdigest()}
    body = json.dumps({"pairs": [pair]}).encode()
    assert signed(machine, "POST", "have", body).json() == {"pairs": [{"dataset": True, "tokeniser": True}]}
    reads = []
    digest = hashlib.file_digest
    raw_tokeniser = tokeniser_store._raw_tokeniser
    text_hash = dataset_store.text_file_sha256
    monkeypatch.setattr(hashlib, "file_digest", lambda *a, **k: reads.append("file") or digest(*a, **k))
    monkeypatch.setattr(tokeniser_store, "_raw_tokeniser", lambda *a, **k: reads.append("tok") or raw_tokeniser(*a, **k))
    monkeypatch.setattr(dataset_store, "text_file_sha256", lambda *a, **k: reads.append("text") or text_hash(*a, **k))
    assert signed(machine, "POST", "have", body).json() == {"pairs": [{"dataset": True, "tokeniser": True}]}
    assert reads == []
    # A changed file is read again, never answered from the remembered hash.
    train_file = machine.data_dir / "datasets" / dataset_id / "train.txt"
    train_file.write_bytes(train_file.read_bytes().replace(b"C", b"K", 1))
    assert signed(machine, "POST", "have", body).json() == {"pairs": [{"dataset": False, "tokeniser": False}]}
    assert reads


# ---------------------------------------------------------------- what stays where


def test_the_browser_dataset_form_still_refuses_folders_in_the_data_folder(machine):
    inside = machine.data_dir / "fleet" / "incoming" / ("ab" * 16) / "export"
    inside.mkdir(parents=True)
    (inside / "model-lab-export.json").write_text("{}")
    for source_ in ({"type": "folder", "path": str(inside)}, {"type": "export", "path": str(inside)}):
        response = machine.client.post("/api/datasets", json={"name": "x", "sources": [source_]})
        assert response.status_code in (400, 422), response.text
        assert response.json()["error"]["code"] in ("source_contains_data", "invalid_request")
    assert list_datasets(machine.data_dir) == []
    with pytest.raises(ValueError):
        builds.build_received_export(machine.data_dir, machine.data_dir / "datasets", name="x", private=False,
                                     received_from={})


def test_only_the_lab_s_own_incoming_folder_is_exempt_from_chosen_folders(tmp_path):
    """In network mode the build child reads only chosen folders (`MODELLAB_ROOTS`); the one
    exception is an export under this data folder's own `fleet/incoming/`, judged on the
    path's parts, never on its spelling as text."""
    from modellab.datasets.build_process import _received_export
    from modellab.path_policy import Binding

    data = _data(tmp_path, "data").resolve()
    snapshot = Binding(data, ((tmp_path / "allowed",),), (0, 0), data)
    inside = data / "fleet" / "incoming" / ("ab" * 16) / "export"
    assert _received_export(snapshot, {"type": "export", "path": str(inside)})
    for entry in (
        {"type": "outpost", "path": str(inside)},
        {"type": "zim", "path": str(inside)},
        {"type": "export", "path": str(data / "fleet" / "incoming")},
        {"type": "export", "path": str(data / "fleet" / "incoming-evil" / "export")},
        {"type": "export", "path": str(data / "fleet" / "incomingx")},
        {"type": "export", "path": str(data / "fleet" / "incoming" / ".." / ".." / "datasets")},
        {"type": "export", "path": "fleet/incoming/" + "ab" * 16},
        {"type": "export", "path": str(data / "Fleet" / "Incoming" / "export")},
        {"type": "export", "path": str(tmp_path / "other" / "fleet" / "incoming" / "export")},
        {"type": "export", "path": str(data.parent / (data.name + "x") / "fleet" / "incoming" / "export")},
    ):
        assert not _received_export(snapshot, entry), entry


def test_staging_is_cleared_when_the_lab_starts(fleet_env, tmp_path):
    data = _data(tmp_path, "b")
    leftover = data / "fleet" / "incoming" / ("ab" * 16)
    (leftover / "export" / "data").mkdir(parents=True)
    (leftover / "upload.zip").write_bytes(b"PK")
    half = data / "tokenisers" / ".receiving-0123456789ab"
    half.mkdir(parents=True)
    (half / "tokeniser.json").write_text("{}")
    fleet_env.setenv("MODELLAB_FLEET_PEER", "1")
    app = create_app(data, allowed_hosts=TEST_HOSTS)
    with TestClient(app):
        assert not (data / "fleet" / "incoming").exists()
        assert not half.exists()


def test_a_linked_fleet_folder_is_never_followed(fleet_env, tmp_path, source):
    outside = tmp_path / "outside"
    (outside / "incoming" / ("ab" * 16)).mkdir(parents=True)
    (outside / "incoming" / ("ab" * 16) / "keep.txt").write_text("keep")
    data = _data(tmp_path, "b")
    (data / "fleet").symlink_to(outside, target_is_directory=True)
    fleet_env.setenv("MODELLAB_FLEET_PEER", "1")
    app = create_app(data, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        assert (outside / "incoming" / ("ab" * 16) / "keep.txt").exists()  # not cleared at start
        linked = Lab(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine)
        dataset_id = notes(source)["id"]
        data_bytes = exported(source, dataset_id)
        announced = announce(linked, *hashes(source, dataset_id), len(data_bytes)).json()["upload"]
        response = upload(linked, announced, data_bytes)
        assert (response.status_code, code(response)) == (500, "fleet_storage_unsafe")
    assert sorted(path.name for path in outside.rglob("*")) == ["abababababababababababababababab", "incoming",
                                                               "keep.txt"]


def test_a_fleet_folder_others_can_open_is_made_private(source, machine, monkeypatch):
    # Made by another task (the control lab's machines) or by hand with a wider mode. The
    # mode is set through the opened folder, not by path: some systems have no `lchmod`
    # (`os.chmod(..., follow_symlinks=False)` raises NotImplementedError there).
    (machine.data_dir / "fleet").mkdir(mode=0o755)
    os.chmod(machine.data_dir / "fleet", 0o755)
    chmod = os.chmod

    def no_lchmod(path, mode, *, dir_fd=None, follow_symlinks=True):
        if not follow_symlinks:
            raise NotImplementedError("chmod: follow_symlinks unavailable on this platform")
        return chmod(path, mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "chmod", no_lchmod)
    dataset_id = notes(source)["id"]
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    assert settled(machine, received_id)["status"] == "ready"
    for folder in (machine.data_dir / "fleet", machine.data_dir / "fleet" / "incoming"):
        assert (folder.stat().st_mode & 0o777) == 0o700


def test_delete_lab_data_and_storage_cover_the_fleet_folder(source, machine):
    from modellab.reset_data import COLLECTIONS

    assert "fleet" in COLLECTIONS
    dataset_id = notes(source)["id"]
    train, validation = hashes(source, dataset_id)
    received_id = send(machine, exported(source, dataset_id), train, validation)
    settled(machine, received_id)
    staging = peer_receive._upload_folder(machine.data_dir, "cd" * 16)  # as a stream cut off by a crash leaves it
    (staging / peer_receive.ZIP_NAME).write_bytes(b"PK" * 100)
    rest = machine.client.get("/api/storage").json()["rest"]
    assert any(item["id"] == "fleet" and item["name"] == COLLECTIONS["fleet"] for item in rest)
    # The reset answers this computer only (test_gateway_local_only.py): the same running lab, from loopback.
    local = TestClient(machine.app, client=("127.0.0.1", 50000))
    preview = local.get("/api/settings/reset-preview")
    assert preview.status_code == 200, preview.text
    assert {"fleet", "datasets"} <= {entry["path"] for entry in preview.json()["entries"]}
    reset = local.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA",
                                                    "token": preview.json()["token"]})
    assert reset.status_code == 200, reset.text
    assert not (machine.data_dir / "fleet").exists() and list_datasets(machine.data_dir) == []
    assert (machine.data_dir / "fleet-key").exists()  # the machine's key is kept, as the access token is


def test_received_in_network_mode_with_chosen_folders(fleet_env, tmp_path, source):
    """A machine on the network reads only chosen folders; its own staging is still read."""
    root = tmp_path / "allowed"
    root.mkdir()
    fleet_env.setenv("MODELLAB_NETWORK", "1")
    fleet_env.setenv("MODELLAB_ROOTS", str(root))
    fleet_env.setenv("MODELLAB_FLEET_PEER", "1")
    fleet_env.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(_data(tmp_path, "networked"), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        networked = Lab(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine)
        dataset_id = notes(source)["id"]
        train, validation = hashes(source, dataset_id)
        received_id = send(networked, exported(source, dataset_id), train, validation)
        assert settled(networked, received_id)["status"] == "ready"
        assert hashes(networked, received_id) == (train, validation)


# ---------------------------------------------------------------- text the export can hold


def _dictionary_bomb(rows: int) -> bytes:
    """An export whose Parquet holds `rows` passages of 100,000 identical characters:
    the dictionary encoding stores the passage once, so the ZIP is a few kilobytes
    while the text it builds is `rows` times 100,000 characters."""
    import pyarrow
    import pyarrow.parquet as pq

    from modellab.datasets import records

    passage = "a" * records.PASSAGE_CHARS

    def shard(count: int, start: int) -> bytes:
        buffer = io.BytesIO()
        table = pyarrow.table({
            "text": [passage] * count, "source": pyarrow.array([0] * count, pyarrow.int32()),
            "doc": ["bomb.txt"] * count, "doc_index": pyarrow.array([0] * count, pyarrow.int32()),
            "position": pyarrow.array([start + i * len(passage) for i in range(count)], pyarrow.int64()),
            "chars": pyarrow.array([len(passage)] * count, pyarrow.int64())}, schema=records.record_schema())
        pq.write_table(table, buffer, compression="zstd", use_dictionary=True)
        return buffer.getvalue()

    train = rows - rows // 10
    chars = rows * len(passage)
    marker = {"version": 1, "private": False, "files": [{"path": "bomb.txt", "chars": chars, "source": 0, "format": "text"}],
              "sources": [{"type": "text", "label": "x", "files": 1, "chars": chars}],
              "shards": {"train": 1, "validation": 1}}
    return _member_zip({"README.md": b"x", "model-lab-export.json": json.dumps(marker).encode(),
                        "data/train-00000-of-00001.parquet": shard(train, 0),
                        "data/validation-00000-of-00001.parquet": shard(rows - train, train * len(passage))},
                       directories=("data/",))


def test_an_export_cannot_hold_more_text_than_its_text_members_could(machine):
    # Each split's plain text is one member of at most `formats.MAX_MEMBER` bytes in a
    # real export, so an export's text is at most twice that. Measured on 21 December
    # 2026 without this bound: a 55 KB ZIP built a dataset of 1,000,000,000 characters
    # (about 1 GB on disk while building, 6 minutes, 75 MB kept).
    data = _dictionary_bomb(400)  # 40,000,000 characters: just over 2 * 16 MiB
    assert len(data) < 100_000
    announced = announce(machine, "aa" * 32, "bb" * 32, len(data)).json()["upload"]
    response = upload(machine, announced, data)
    assert (response.status_code, code(response)) == (413, "fleet_data_too_large"), response.text
    assert received(machine) == [] and staged(machine) == []


# ---------------------------------------------------------------- the mark beside info.json


def test_a_received_dataset_is_stored_in_the_ordinary_shape_with_its_mark_beside_it(source, machine):
    """The mark is `received.json` in the dataset's folder, never a key of `info.json`, so
    the source-locked GPT-2 preparation's comparison of `info.json` with `asdict(info)`
    holds for a received dataset as for any other."""
    from dataclasses import asdict

    from test_dataset_record_shape import DATASET_INFO_KEYS

    dataset_id = notes(source)["id"]
    assert source.client.get(f"/api/datasets/{dataset_id}").json()["received_from"] is None
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    assert settled(machine, received_id)["status"] == "ready"
    folder = machine.data_dir / "datasets" / received_id
    stored = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    assert tuple(stored) == DATASET_INFO_KEYS
    assert asdict(read_dataset(machine.data_dir, received_id)) == stored
    mark = json.loads((folder / "received.json").read_text(encoding="utf-8"))
    assert set(mark) == {"controller", "controller_name", "at", "train", "validation"}
    assert mark["controller"] == CONTROLLER and (mark["train"], mark["validation"]) == hashes(source, dataset_id)
    assert not (source.data_dir / "datasets" / dataset_id / "received.json").exists()


def test_a_received_dataset_is_admitted_by_gpt2_preparation(source, machine):
    """Admission (the source-locked check that refused every stored dataset while the mark
    was a field of `DatasetInfo`) passes; what the preparation then does with an export's
    documents is its own rule, the same for a dataset imported by hand."""
    from modellab.fine_tuning import gpt2_preparation

    dataset_id = notes(source)["id"]
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    assert settled(machine, received_id)["status"] == "ready"
    info = read_dataset(machine.data_dir, received_id)
    try:
        with gpt2_preparation.stage_documents(machine.data_dir, received_id, info.fingerprint, False,
                                              lambda: None) as receipt:
            assert len(receipt.payload()["documents"]) == len(TEXTS)
    except ValueError as error:
        assert "changed during admission" not in str(error)
        raise


def test_an_export_of_a_received_dataset_does_not_carry_its_mark(source, machine):
    """So a dataset imported from it, here or in another lab, is never marked as received."""
    dataset_id = notes(source)["id"]
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    assert settled(machine, received_id)["status"] == "ready"
    members = _members(exported(machine, received_id))
    assert not any("received" in name for name in members)
    # Its sources still say where its text came from ("An export received from Laptop"), as
    # any import's provenance does; the control lab's identity, which the rules use, is not there.
    assert not any(CONTROLLER.encode() in content for content in members.values())


def test_a_received_mark_that_cannot_be_read_still_counts_as_received(source, machine):
    """Fail closed: no control lab is taken for its sender and it cannot be retried; and
    nothing a control lab asks deletes it on the strength of a mark that cannot be read."""
    dataset_id = notes(source)["id"]
    received_id = send(machine, exported(source, dataset_id), *hashes(source, dataset_id))
    assert settled(machine, received_id)["status"] == "ready"
    (machine.data_dir / "datasets" / received_id / "received.json").write_text("not json")
    assert received_mark.state(machine.data_dir, received_id) == (True, None)
    assert machine.client.get(f"/api/datasets/{received_id}").json()["received_from"] is None
    assert status(machine, received_id).status_code == 404
    assert read_dataset(machine.data_dir, received_id).status == "ready"
    info = json.loads((machine.data_dir / "datasets" / received_id / "info.json").read_text(encoding="utf-8"))
    info["status"] = "failed"
    (machine.data_dir / "datasets" / received_id / "info.json").write_text(json.dumps(info), encoding="utf-8")
    response = machine.client.post(f"/api/datasets/{received_id}/retry")
    assert (response.status_code, code(response)) == (409, "dataset_not_retryable")
    assert "control lab" in response.json()["error"]["message"]


def test_a_received_from_key_in_info_json_gives_no_control_lab_any_right(source, machine):
    """The person's own dataset with a `received_from` key put into its `info.json` (the
    short-lived format, never deployed) is still the person's: the control lab it names
    gets the same answer as for a dataset that does not exist, and asking deletes nothing
    even though the hashes it names differ from the dataset's text."""
    own = notes(machine)["id"]
    path = machine.data_dir / "datasets" / own / "info.json"
    planted = {"controller": CONTROLLER, "controller_name": "Planted", "at": "2026-12-21T10:00:00+00:00",
               "train": "a" * 64, "validation": "b" * 64}
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "received_from": planted}),
                    encoding="utf-8")
    asked, missing = status(machine, own), status(machine, "0123456789ab")
    assert (asked.status_code, asked.content) == (missing.status_code, missing.content) == (404, missing.content)
    assert code(asked) == "fleet_dataset_unknown"
    assert read_dataset(machine.data_dir, own).status == "ready"
    assert machine.client.get(f"/api/datasets/{own}").json()["received_from"] is None
