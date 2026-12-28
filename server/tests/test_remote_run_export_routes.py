"""The export routes of Train → Run elsewhere (lab-4gh.10, phase 2): local only. Every
adapter the lab trains today is refused for its base before any file is opened; a
Mistral-named fixture kind stands in for an eligible one."""
from dataclasses import replace
import json
import os
from pathlib import Path
import socket

import pytest

from modellab.remote_run import export, lab_adapters, peft_format, routes, rules
from test_remote_run_export import NOW, adapter

PATH = "/api/remote-run/exports"


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def files_under(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


@pytest.fixture
def eligible(monkeypatch):
    """A kind whose recipe is the design's Mistral path, read from a fixture adapter."""
    kind = dict(id="fixture_mistral", name="Fixture Mistral adapter", made_in="tests", link=None,
                facts=lab_adapters.MISTRAL_PATH)
    monkeypatch.setattr(routes, "_kinds", lambda: lab_adapters.lab_kinds() + [kind])
    read = []

    def reader(state, item_id, step):
        read.append((item_id, step))
        return replace(adapter(), source=dict(kind="fixture_mistral", id=item_id, step=step, sha256="0" * 64))
    monkeypatch.setitem(routes.SOURCES, "fixture_mistral", reader)
    return read


def test_a_fresh_lab_has_no_exports_and_says_what_an_export_writes(lab):
    body = lab.client.get(PATH).json()
    assert body["exports"] == []
    assert body["usage"] == dict(count=0, bytes=0, max_count=20, max_bytes=1_000_000_000)
    assert body["format"] == dict(file_names=["adapter_config.json", "adapter_model.safetensors"], number_type="F16",
                                  naming=peft_format.NAMING_RULE, unverified=peft_format.UNVERIFIED,
                                  folder="remote-run/exports/<id>/files")
    assert body["writing"] is False


@pytest.mark.parametrize("source", ["chat_lesson", "own_qwen", "gpt2", "model_tree"])
def test_every_kind_the_lab_trains_is_refused_for_its_base_before_any_file_is_opened(lab, monkeypatch, source):
    def must_not_read(*args):
        raise AssertionError("a refused adapter's file was read")
    monkeypatch.setitem(routes.SOURCES, source, must_not_read)
    before = files_under(lab.data_dir)
    reply = lab.client.post(PATH, json={"source": source, "id": "aaaaaaaaaaaa", "step": 12})
    assert reply.status_code == 409
    error = reply.json()["error"]
    assert error["code"] == "remote_run_export_refused"
    assert ": wrong base." in error["message"] and "Workers AI does not offer" in error["message"]
    assert error["hint"].startswith("Nothing was read or written.")
    assert files_under(lab.data_dir) == before


def test_the_chat_lesson_refusal_says_why_in_words(lab):
    reply = lab.client.post(PATH, json={"source": "chat_lesson", "id": "aaaaaaaaaaaa", "step": 12})
    assert reply.json()["error"]["message"] == (
        "The chat lesson adapter cannot be exported for Workers AI: wrong base. Workers AI does not offer Qwen3-0.6B, "
        "so it cannot apply an adapter trained on it. An adapter only works on the exact model it was trained on.")


@pytest.mark.parametrize("body", [
    {"source": "no_such_kind", "id": "a", "step": 1},
    {"source": "chat_lesson", "id": "../x", "step": 1},
    {"source": "chat_lesson", "id": "a", "step": -1},
    {"source": "chat_lesson", "id": "a", "step": 1, "extra": True},
])
def test_a_malformed_request_is_refused(lab, body):
    assert lab.client.post(PATH, json=body).status_code in (404, 422)


def test_an_eligible_adapter_is_exported_listed_and_read_back_intact(lab, eligible):
    reply = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12})
    assert reply.status_code == 200, reply.json()
    report = reply.json()
    assert eligible == [("ffffffffffff", 12)]
    assert report["source"]["id"] == "ffffffffffff" and report["sent_anywhere"] is False
    listed = lab.client.get(PATH).json()
    assert [item["id"] for item in listed["exports"]] == [report["id"]]
    assert listed["usage"]["count"] == 1 and listed["usage"]["bytes"] > 0
    one = lab.client.get(f"{PATH}/{report['id']}").json()
    assert one["intact"] is True and one["changed"] == [] and one["extra"] == []
    assert sorted(files_under(lab.data_dir / "remote-run" / "exports" / report["id"])) == [
        "export.json", "files", "files/adapter_config.json", "files/adapter_model.safetensors"]


def test_a_refused_export_reply_carries_every_check(lab, eligible, monkeypatch):
    monkeypatch.setitem(routes.SOURCES, "fixture_mistral", lambda state, item_id, step: adapter(rank=4))
    reply = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12})
    assert reply.status_code == 409
    error = reply.json()["error"]
    assert error["code"] == "remote_run_export_refused"
    assert [check["id"] for check in error["checks"] if check["outcome"] == "fail"] == ["tensors"]
    assert lab.client.get(PATH).json()["exports"] == []


def test_an_unknown_export_is_not_found(lab):
    assert lab.client.get(f"{PATH}/{'0' * 32}").status_code == 404
    assert lab.client.get(f"{PATH}/not-an-id").status_code == 404


def test_an_export_cannot_be_started_from_another_site(lab, eligible):
    reply = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12},
                            headers={"Origin": "http://evil.test"})
    assert reply.status_code == 403
    assert eligible == []


def test_an_export_is_deleted_through_the_shared_preview_and_storage_lists_it(lab, eligible):
    report = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12}).json()
    rows = lab.client.get("/api/deletions/remote-run-export").json()
    assert [row["id"] for row in rows] == [report["id"]]
    assert rows[0]["name"] == "Export for Workers AI: Fixture Mistral adapter ffffffffffff, step 12"
    assert rows[0]["bytes"] > 6000
    preview = lab.client.get(f"/api/deletions/remote-run-export/{report['id']}").json()
    assert preview["items"][0]["path"] == f"remote-run/exports/{report['id']}"
    done = lab.client.post(f"/api/deletions/remote-run-export/{report['id']}", json={"token": preview["token"]})
    assert done.status_code == 200, done.json()
    assert lab.client.get(PATH).json()["exports"] == []
    assert lab.client.get("/api/deletions/remote-run-export").json() == []
    assert lab.client.get(f"/api/deletions/remote-run-export/{report['id']}").status_code == 404


def test_a_damaged_export_that_counts_against_room_can_be_deleted_in_storage(lab, eligible):
    """Phase 2 left this: a folder whose report cannot be read still counted against the
    exports' room, but Storage did not list it, so it could not be deleted."""
    report = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12}).json()
    (lab.data_dir / "remote-run" / "exports" / report["id"] / "export.json").write_text("{damaged", encoding="utf-8")
    assert lab.client.get(PATH).json()["exports"] == [] and lab.client.get(PATH).json()["usage"]["count"] == 1
    rows = lab.client.get("/api/deletions/remote-run-export").json()
    assert [row["id"] for row in rows] == [report["id"]]
    assert rows[0]["name"] == f"Export for Workers AI {report['id']} (its report cannot be read)"
    preview = lab.client.get(f"/api/deletions/remote-run-export/{report['id']}").json()
    done = lab.client.post(f"/api/deletions/remote-run-export/{report['id']}", json={"token": preview["token"]})
    assert done.status_code == 200, done.json()
    assert lab.client.get(PATH).json()["usage"]["count"] == 0


DAMAGED_FIELDS = {
    "its source is a word": lambda report: {**report, "source": "x"},
    "its source is a list": lambda report: {**report, "source": [1]},
    "it has no creation time": lambda report: {key: value for key, value in report.items() if key != "created_at"},
    "its creation time is a number": lambda report: {**report, "created_at": 5},
    "its files are not a list": lambda report: {**report, "files": "adapter_model.safetensors"},
}


@pytest.mark.parametrize("damage", list(DAMAGED_FIELDS))
def test_an_export_whose_report_parses_but_is_damaged_can_be_deleted_and_hides_no_other(lab, eligible, damage):
    """Phase 5 found this: a report that is valid JSON with the right version and id, but a
    damaged field, made the exports' list and Storage's list fail (a 500), so it could not
    be deleted and the page's other exports could not be read. It is now read as damaged."""
    kept = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "eeeeeeeeeeee", "step": 8}).json()
    report = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12}).json()
    path = lab.data_dir / "remote-run" / "exports" / report["id"] / "export.json"
    path.write_text(json.dumps(DAMAGED_FIELDS[damage](json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8")
    listed = lab.client.get(PATH)
    assert listed.status_code == 200, listed.json()
    assert [item["id"] for item in listed.json()["exports"]] == [kept["id"]]
    assert listed.json()["usage"]["count"] == 2
    assert lab.client.get(f"{PATH}/{report['id']}").status_code == 404
    rows = lab.client.get("/api/deletions/remote-run-export")
    assert rows.status_code == 200, rows.json()
    assert {row["id"]: row["name"] for row in rows.json()}[report["id"]] == \
        f"Export for Workers AI {report['id']} (its report cannot be read)"
    preview = lab.client.get(f"/api/deletions/remote-run-export/{report['id']}").json()
    assert [item["path"] for item in preview["items"]] == [f"remote-run/exports/{report['id']}"]
    done = lab.client.post(f"/api/deletions/remote-run-export/{report['id']}", json={"token": preview["token"]})
    assert done.status_code == 200, done.json()
    assert [item["id"] for item in lab.client.get(PATH).json()["exports"]] == [kept["id"]]
    assert (lab.data_dir / "remote-run" / "exports" / kept["id"] / "export.json").is_file()


def test_no_export_is_deleted_while_one_is_being_written(lab, eligible):
    report = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "ffffffffffff", "step": 12}).json()
    preview = lab.client.get(f"/api/deletions/remote-run-export/{report['id']}").json()
    with export.holding():
        reply = lab.client.post(f"/api/deletions/remote-run-export/{report['id']}", json={"token": preview["token"]})
    assert reply.status_code == 409
    assert lab.client.get(PATH).json()["exports"] != []


FIXTURES = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures"


def test_the_web_fixture_of_no_exports_is_the_route_s_whole_reply_on_a_fresh_lab(lab):
    assert lab.client.get(PATH).json() == json.loads((FIXTURES / "exports-empty.json").read_text(encoding="utf-8"))


def test_the_web_fixture_of_an_export_is_what_the_export_reports(tmp_path):
    """The screen's tests draw this report; it must not drift from what an export writes.
    The round trip's measured numbers are compared to one part in a hundred: they differ
    between machines. GitHub's Linux runner measured 0.0001341798 where the Mac that made
    the fixture measured 0.0001341604, about 1.4 parts in 10,000 (27 December 2026). The
    test adapter's numbers differ in the same way, so the weights file's SHA-256 is that
    of the machine that wrote it: its name and byte count are compared, not its hash."""
    made = replace(adapter(), source={**adapter().source, "name": "Fixture Mistral adapter"})
    report = export.export(tmp_path, made, rules.load(), now=NOW, new_id="a" * 32)
    fixture = json.loads((FIXTURES / "export-report.json").read_text(encoding="utf-8"))
    numbers = ("largest_difference", "largest_bound", "largest_change")
    assert {key: value for key, value in report["round_trip"].items() if key not in numbers} == \
        {key: value for key, value in fixture["round_trip"].items() if key not in numbers}
    for key in numbers:
        assert report["round_trip"][key] == pytest.approx(fixture["round_trip"][key], rel=1e-2)
    def rest(whole):
        files = [{**entry, "sha256": None} if entry["name"].endswith(".safetensors") else entry for entry in whole["files"]]
        return {**whole, "round_trip": None, "checks_after": None, "files": files}
    assert rest(report) == rest(fixture)
    assert [check for check in report["checks_after"] if check["id"] != "round_trip"] == \
        [check for check in fixture["checks_after"] if check["id"] != "round_trip"]


def test_the_reset_lists_the_exports_folder():
    from modellab.reset_data import COLLECTIONS
    assert "Workers AI exports" in COLLECTIONS["remote-run"]


def test_a_link_under_an_export_s_name_hides_no_export_and_deleting_it_follows_nothing(lab, eligible, tmp_path):
    """Review of phase 5: a link named like an export (to another export, or outside the
    lab) made the exports' list fail (a 500) as it counted their bytes."""
    kept = lab.client.post(PATH, json={"source": "fixture_mistral", "id": "eeeeeeeeeeee", "step": 8}).json()
    root = lab.data_dir / "remote-run" / "exports"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_text("kept", encoding="utf-8")
    os.symlink(root / kept["id"], root / ("1" * 32))
    os.symlink(outside, root / ("2" * 32))
    listed = lab.client.get(PATH)
    assert listed.status_code == 200, listed.text[:300]
    assert [item["id"] for item in listed.json()["exports"]] == [kept["id"]]
    assert lab.client.get("/api/remote-run/journey").status_code == 200
    rows = lab.client.get("/api/deletions/remote-run-export")
    assert rows.status_code == 200, rows.text[:300]
    for link in ("1" * 32, "2" * 32):
        preview = lab.client.get(f"/api/deletions/remote-run-export/{link}")
        if preview.status_code == 200:
            lab.client.post(f"/api/deletions/remote-run-export/{link}", json={"token": preview.json()["token"]})
    assert (outside / "precious").read_text(encoding="utf-8") == "kept"
    assert (root / kept["id"] / "export.json").is_file()
    assert [item["id"] for item in lab.client.get(PATH).json()["exports"]] == [kept["id"]]
