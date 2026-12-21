"""Task 9 review (21 December 2026): what a send may do after the person confirmed it,
where the bytes go, what the preview names, and the copy read back from disk.

Uses the two joined apps and the fake machine of `test_fleet_send.py`.
"""

import dataclasses
import json

import pytest

from conftest import TINY_RUN_CONFIG
from fleet_fake_peer import MACHINE
from modellab.fleet import addresses, remote_runs, send
from test_fleet_send import (  # noqa: F401  (fixtures)
    PAGE, _machine_data, _progress, advance, code, confirm, fake_pair, make_run, pair, preview, send_run,
)


def _dataset_info(pair, run_id):
    dataset_id = pair.client.get(f"/api/runs/{run_id}").json()["config"]["dataset_id"]
    path = pair.control.data_dir / "datasets" / dataset_id / "info.json"
    return path, json.loads(path.read_text())


@pytest.mark.parametrize("change", [{"private": True}, {"name": "Letters to my sister"}])
def test_a_dataset_changed_after_confirming_stops_before_its_data_leaves(pair, change):
    """The person confirmed what was shown; marking the dataset private (or renaming it,
    which the export carries) afterwards ends the send before any of it leaves."""
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    assert confirm(pair, shown).status_code == 200
    path, info = _dataset_info(pair, run_id)
    path.write_text(json.dumps({**info, **change}))
    asked = len(pair.exchanges())
    ended = advance(pair, shown["request_id"])
    assert ended["state"] == "refused" and ended["error"]["code"] == "fleet_send_changed", ended
    assert len(pair.exchanges()) == asked
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()


def test_a_dataset_made_private_between_announce_and_upload_is_not_uploaded(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    assert advance(pair, shown["request_id"])["step"] == "upload"
    path, info = _dataset_info(pair, run_id)
    path.write_text(json.dumps({**info, "private": True}))
    ended = advance(pair, shown["request_id"])
    assert ended["state"] == "refused" and ended["error"]["code"] == "fleet_send_changed"
    assert not any(entry.startswith("PUT datasets/") for entry in pair.exchanges())


def test_the_address_kind_is_checked_where_the_bytes_go(pair, monkeypatch):
    """A name may resolve to another kind of address between a check and the connection:
    the kind confirmed is checked on the address each exchange actually connects to."""
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    real = addresses.resolve
    monkeypatch.setattr(addresses, "resolve",
                        lambda *a, **k: dataclasses.replace(real(*a, **k), kind="other"))
    if hasattr(send, "_same_address_kind"):  # the earlier, separate check passes, as in a race
        monkeypatch.setattr(send, "_same_address_kind", lambda record, own_port: None)
    asked = len(pair.exchanges())
    held = advance(pair, shown["request_id"])
    assert held["state"] == "confirmed" and held["error"]["code"] == "fleet_address_changed", held
    assert held["error"]["message"] == ("The machine's address now leads to an address on neither this computer "
                                        "nor a private network, not to this computer (a loopback address) as when "
                                        "you confirmed.")
    assert len(pair.exchanges()) == asked


def test_the_preview_names_the_documents_the_export_carries(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    dataset = next(item for item in shown["leaving"] if item["what"] == "dataset")
    _, info = _dataset_info(pair, run_id)
    names = [entry["path"] for entry in info["files"]]
    assert dataset["document_names"] == names[: send.SOURCE_LABELS] and dataset["documents"] == len(names)


def test_a_tampered_status_file_gives_the_page_only_checked_values(fake_pair):
    lab, fake, run_id = fake_pair
    _progress(lab, run_id)
    path = lab.data_dir / "fleet" / "runs" / MACHINE / run_id / "status.json"
    status = json.loads(path.read_text())
    status["report"]["hardware_summary"] = {"device": "<img src=x>", "extra": [1, 2]}
    status["report"]["environment"] = {"lab_version": {"nested": True}}
    status["report"]["status"] = "finished"
    status["last_error"] = {"code": "Not A Code", "message": {"x": 1}}
    status["stop_error"] = {"code": "fleet_unreachable", "message": "m‮" * 400, "hint": None,
                            "extra": {"deep": [1]}}
    path.write_text(json.dumps(status))
    view = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}").json()
    assert view["summary"] is None and view["environment"] is None and view["lab_version"] is None
    assert view["last_error"] is None
    assert "‮" not in view["stop_error"]["message"] and len(view["stop_error"]["message"]) <= 300
    assert "extra" not in view["stop_error"]
    assert view["status"] == "finished"  # a status alone is still read, as a stop leaves it


def test_a_copy_line_is_read_no_further_than_the_bytes_counted(fake_pair, monkeypatch):
    lab, fake, run_id = fake_pair
    _progress(lab, run_id)
    folder = lab.data_dir / "fleet" / "runs" / MACHINE / run_id
    status = json.loads((folder / "status.json").read_text())
    counted = status["metrics"]["bytes"]
    # One line, without an end, as long as the whole counted copy.
    (folder / "metrics.jsonl").write_bytes(b"[" * counted)
    read = []
    real_open = remote_runs.Folder.open

    def watched(self, name, mode="r", *args, **kwargs):
        file = real_open(self, name, mode, *args, **kwargs)
        if name == "metrics.jsonl":
            original = file.readline
            file.readline = lambda size=-1: read.append(size) or original(size)
        return file

    monkeypatch.setattr(remote_runs.Folder, "open", watched)
    copy = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/copy").json()
    assert copy["rows"] == [] and copy["damaged"] is True
    assert read and all(0 < size <= counted + 1 for size in read)


def test_the_export_goes_as_soon_as_the_machine_accepted_the_upload(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    outbox = pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]
    assert advance(pair, shown["request_id"])["step"] == "upload" and outbox.exists()
    assert advance(pair, shown["request_id"])["step"] == "preparing"
    assert not outbox.exists()


def test_stop_reaches_only_a_run_this_lab_sent_to_that_machine(pair):
    """The machine's own run, or a run sent to it asked under another identity, is not a
    run this lab may stop: 404, and nothing is asked of any machine."""
    own = pair.machine_client.post("/api/runs", json={"kind": "gpt", "config": {
        **TINY_RUN_CONFIG, **_machine_data(pair), "steps": 4}})
    assert own.status_code == 200, own.text
    run_id = make_run(pair.control)
    remote = send_run(pair, run_id)["remote_run"]["run_id"]
    pair.seen.clear()
    for machine, run in ((pair.machine, own.json()["id"]), ("ab" * 16, remote)):
        refused = pair.client.post(f"/api/fleet/runs/{machine}/{run}/stop", headers=PAGE)
        assert (refused.status_code, code(refused)) == (404, "fleet_remote_run_unknown")
    assert pair.exchanges() == []


@pytest.mark.parametrize("step", ["announce", "upload"])
def test_an_export_changed_in_the_outbox_after_confirming_never_leaves(pair, step):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    if step == "upload":
        assert advance(pair, shown["request_id"])["step"] == "upload"
    zipped = pair.control.data_dir / "fleet" / "outbox" / shown["request_id"] / "dataset.zip"
    original = zipped.read_bytes()
    zipped.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    asked = len(pair.exchanges())
    ended = advance(pair, shown["request_id"])
    assert ended["state"] == "refused" and ended["error"]["code"] == "fleet_send_changed", ended["error"]
    assert len(pair.exchanges()) == asked


def test_the_client_sends_only_the_export_it_was_told_to(tmp_path):
    from fleet_fake_peer import KEY, FakeMachine
    from modellab.fleet.client import FleetClient

    export = tmp_path / "e.zip"
    export.write_bytes(b"PK" + b"\0" * 100)
    with FakeMachine() as fake:
        fleet = FleetClient(fake.address, KEY, "c0" * 16, machine=MACHINE, own_port=1)
        with pytest.raises(Exception) as raised:
            fleet.upload_dataset("0" * 32, export, sha256="0" * 64)
        assert getattr(raised.value, "code", None) == "fleet_export_changed"
        assert not any(request["path"].endswith("/datasets/" + "0" * 32) for request in fake.requests)
