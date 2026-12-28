"""GET /api/remote-run/adapters: the lab's adapters against Workers AI's rules, local only
(lab-4gh.10, phase 1)."""
from datetime import date
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from modellab.remote_run import routes, saved


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    """Phase 1 never connects out; the test client talks to the app in-process."""
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def _run(run_id, kind, checkpoints, archived=False):
    return SimpleNamespace(id=run_id, kind=kind, checkpoints=checkpoints, archived=archived)


def test_a_fresh_lab_says_first_that_only_its_mistral_adapter_can_run_there(lab):
    reply = lab.client.get("/api/remote-run/adapters")
    assert reply.status_code == 200
    body = reply.json()
    assert body["can_any_run"] is True
    assert body["answer"] == "Some adapters this lab trains could be exported for Workers AI."
    assert [kind["id"] for kind in body["lab_kinds"]] == ["chat_lesson", "own_qwen", "gpt2", "model_tree", "mistral"]
    others = [kind for kind in body["lab_kinds"] if kind["id"] != "mistral"]
    assert all(kind["assessment"]["verdict"] == "cannot_run" for kind in others)
    assert all(kind["assessment"]["reason"] == "wrong_base" for kind in others)
    assert body["lab_kinds"][-1]["assessment"]["verdict"] == "can_export"
    assert body["smallest_path"]["assessment"]["verdict"] == "can_export"
    assert body["rules"]["read"] == "2026-12-26"
    assert len(body["rules"]["accepted_bases"]) == 4
    assert {source["id"] for source in body["saved"]} == {"chat_lesson", "own_qwen", "gpt2", "model_tree", "mistral"}
    assert all(source["adapters"] == [] and source["error"] is None for source in body["saved"])


def test_the_reply_says_when_the_rules_record_is_due_for_a_fresh_check(lab, monkeypatch):
    monkeypatch.setattr(routes, "_today", lambda: date(2027, 4, 1))
    assert lab.client.get("/api/remote-run/adapters").json()["rules"]["overdue"] is True
    monkeypatch.setattr(routes, "_today", lambda: date(2026, 12, 26))
    assert lab.client.get("/api/remote-run/adapters").json()["rules"]["overdue"] is False


def test_saved_adapters_are_listed_by_the_kind_of_run_that_made_them(tmp_path):
    runs = [_run("aaaaaaaaaaaa", "chat_tuning", [0, 1, 4, 8, 12]),
            _run("bbbbbbbbbbbb", "chat_tuning", []),
            _run("cccccccccccc", "chat_tuning", [12], archived=True),
            _run("dddddddddddd", "gpt2_lora", [5]),
            _run("eeeeeeeeeeee", "gpt", [100])]
    tree = tmp_path / "model_tree" / ("f" * 32)
    tree.mkdir(parents=True)
    (tree / "tree.json").write_text(json.dumps({"id": "f" * 32, "made_at": "2026-12-26T10:00:00Z",
        "fine_tune_run": "eeeeeeeeeeee", "private": False, "dataset": "x", "recipe": {"rank": 2}}))
    found = {source["id"]: source for source in saved.saved_adapters(lambda: runs, tmp_path, qwen=lambda: [])}
    chat = found["chat_lesson"]["adapters"]
    assert [(item["id"], item["steps"]) for item in chat] == [("aaaaaaaaaaaa", [0, 1, 4, 8, 12])]
    assert chat[0]["assessment"]["verdict"] == "cannot_run"
    assert chat[0]["link"] == "/runs/aaaaaaaaaaaa"
    assert [item["id"] for item in found["gpt2"]["adapters"]] == ["dddddddddddd"]
    trees = found["model_tree"]["adapters"]
    assert [(item["id"], item["rank"]) for item in trees] == [("f" * 32, 2)]
    rank = next(c for c in trees[0]["assessment"]["checks"] if c["id"] == "rank")
    assert rank["value"] == "2"


def test_own_qwen_runs_list_their_saved_steps():
    qwen = [dict(operation_id="11111111-1111-4111-8111-111111111111", state="completed", saves=["0", "12"]),
            dict(operation_id="22222222-2222-4222-8222-222222222222", state="interrupted", saves=[])]
    found = {source["id"]: source for source in saved.saved_adapters(lambda: [], "/nonexistent", qwen=lambda: qwen)}
    own = found["own_qwen"]["adapters"]
    assert [(item["id"], item["steps"]) for item in own] == [("11111111-1111-4111-8111-111111111111", [0, 12])]


def test_a_store_that_cannot_be_read_is_said_so_without_hiding_the_others(tmp_path):
    def broken():
        raise OSError("damaged")
    found = {source["id"]: source for source in saved.saved_adapters(broken, tmp_path, qwen=lambda: [])}
    assert found["chat_lesson"]["error"] == "The saved runs could not be read."
    assert found["gpt2"]["error"] == "The saved runs could not be read."
    assert found["model_tree"]["error"] is None and found["own_qwen"]["error"] is None


def test_the_route_reads_nothing_from_the_network_and_writes_nothing(lab):
    before = sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*"))
    lab.client.get("/api/remote-run/adapters")
    after = sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*"))
    assert after == before


def _tree(root, tree_id, rank, made_at="2026-12-26T10:00:00Z"):
    folder = root / "model_tree" / tree_id
    folder.mkdir(parents=True)
    (folder / "tree.json").write_text(json.dumps({"id": tree_id, "made_at": made_at, "fine_tune_run": "e" * 12,
                                                  "private": False, "dataset": "x", "recipe": {"rank": rank}}))


def test_a_damaged_tree_is_left_out_as_the_model_tree_list_leaves_it_and_hides_no_other(tmp_path):
    _tree(tmp_path, "a" * 32, 4)
    _tree(tmp_path, "b" * 32, "2")
    _tree(tmp_path, "c" * 32, True)
    (tmp_path / "model_tree" / ("d" * 32)).mkdir()
    (tmp_path / "model_tree" / ("d" * 32) / "tree.json").write_text("{not json")
    found = {source["id"]: source for source in saved.saved_adapters(lambda: [], tmp_path, qwen=lambda: [])}
    assert found["model_tree"]["error"] is None
    assert [(item["id"], item["rank"]) for item in found["model_tree"]["adapters"]] == [("a" * 32, 4)]


def test_many_saved_adapters_are_listed_up_to_a_bound_with_the_count_left_out(tmp_path):
    runs = [_run(f"{index:012x}", "chat_tuning", [0, 12]) for index in range(500)]
    found = {source["id"]: source for source in saved.saved_adapters(lambda: runs, tmp_path, qwen=lambda: [])}
    chat = found["chat_lesson"]
    assert saved.MAX_LISTED == 50
    # The store lists runs newest first; the first 50 it gives are the ones shown.
    assert [item["id"] for item in chat["adapters"]] == [run.id for run in runs[:50]]
    assert (chat["total"], chat["left_out"]) == (500, 450)
    assert (found["gpt2"]["total"], found["gpt2"]["left_out"]) == (0, 0)


def test_a_source_at_the_bound_leaves_nothing_out(tmp_path):
    runs = [_run(f"{index:012x}", "chat_tuning", [12]) for index in range(saved.MAX_LISTED)]
    chat = next(s for s in saved.saved_adapters(lambda: runs, tmp_path, qwen=lambda: []) if s["id"] == "chat_lesson")
    assert (len(chat["adapters"]), chat["total"], chat["left_out"]) == (50, 50, 0)


def test_a_store_that_cannot_be_read_counts_nothing(tmp_path):
    def broken():
        raise OSError("damaged")
    chat = next(s for s in saved.saved_adapters(broken, tmp_path, qwen=lambda: []) if s["id"] == "chat_lesson")
    assert (chat["adapters"], chat["total"], chat["left_out"]) == ([], None, None)


FIXTURE = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures" / "fresh.json"


def test_the_web_fixture_is_the_route_s_whole_reply_on_a_fresh_lab(lab, monkeypatch):
    """The screen's tests use this reply; it must not drift from what the route sends."""
    monkeypatch.setattr(routes, "_today", lambda: date(2026, 12, 26))
    assert lab.client.get("/api/remote-run/adapters").json() == json.loads(FIXTURE.read_text(encoding="utf-8"))
