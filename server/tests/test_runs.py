import json
import re

import pytest

from modellab.errors import LabError
from modellab.training.runs import RunStore

CONFIG = {"dataset_id": "abc", "steps": 120, "learning_rate": 3e-3}


def test_run_store_round_trip(tmp_path):
    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)

    assert re.fullmatch(r"[0-9a-f]{12}", run.id)
    assert (run.kind, run.config, run.status) == ("gpt", CONFIG, "queued")
    assert (run.step, run.total_steps, run.error, run.checkpoints) == (0, 120, None, [])
    assert store.get(run.id) == run

    store.set_status(run.id, "running")
    store.append_metric(run.id, {"type": "run.step", "step": 1, "loss": 4.5})
    store.append_metric(run.id, {"type": "run.step", "step": 2, "loss": 4.25})
    for step in (20, 3):
        store.checkpoint_path(run.id, step).write_bytes(b"x")

    again = store.get(run.id)
    assert (again.status, again.step, again.checkpoints) == ("running", 2, [3, 20])
    assert store.read_metrics(run.id) == [
        {"type": "run.step", "step": 1, "loss": 4.5},
        {"type": "run.step", "step": 2, "loss": 4.25},
    ]
    assert store.checkpoint_path(run.id, 20).name == "step_20.pt"

    error = {"code": "oops", "message": "It broke.", "hint": "Try again."}
    store.set_status(run.id, "failed", error)
    assert (store.get(run.id).status, store.get(run.id).error) == ("failed", error)
    store.set_status(run.id, "interrupted")
    assert store.get(run.id).error is None


def test_metrics_file_is_one_json_object_per_line(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", CONFIG)
    store.append_metric(run.id, {"type": "run.step", "step": 1})
    store.append_metric(run.id, {"type": "run.eval", "step": 1, "sample": "a\nb"})
    lines = (tmp_path / "runs" / run.id / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["type"] for line in lines] == ["run.step", "run.eval"]


def test_list_is_newest_first_and_skips_unreadable_runs(tmp_path):
    store = RunStore(tmp_path)
    first = store.create("gpt", CONFIG)
    second = store.create("gpt", CONFIG)
    # Both were created within the same second; backdate the first so the order is certain.
    first_dir = tmp_path / "runs" / first.id
    config = json.loads((first_dir / "config.json").read_text())
    config["created_at"] = "2000-01-01T00:00:00+00:00"
    (first_dir / "config.json").write_text(json.dumps(config))
    broken = store.create("gpt", CONFIG)
    (tmp_path / "runs" / broken.id / "config.json").write_text("{not json")
    (tmp_path / "runs" / "not-a-run").mkdir()

    assert [run.id for run in store.list()] == [second.id, first.id]


def test_list_is_empty_before_any_run(tmp_path):
    assert RunStore(tmp_path).list() == []


@pytest.mark.parametrize("run_id", ["0123456789ab", "../../etc", "ABCDEF012345", ""])
def test_missing_or_malformed_run_id_is_not_found(tmp_path, run_id):
    store = RunStore(tmp_path)
    for call in (
        lambda: store.get(run_id),
        lambda: store.set_status(run_id, "running"),
        lambda: store.append_metric(run_id, {"step": 1}),
        lambda: store.read_metrics(run_id),
        lambda: store.checkpoint_path(run_id, 1),
    ):
        with pytest.raises(LabError) as caught:
            call()
        assert (caught.value.code, caught.value.status) == ("run_not_found", 404)
    assert not (tmp_path / "runs").exists() or list((tmp_path / "runs").iterdir()) == []


def test_unknown_status_is_refused(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", CONFIG)
    with pytest.raises(ValueError):
        store.set_status(run.id, "exploded")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_metric_row_holding_nan_or_infinity_is_refused(tmp_path, value):
    store = RunStore(tmp_path)
    run = store.create("gpt", CONFIG)
    with pytest.raises(ValueError):
        store.append_metric(run.id, {"type": "run.step", "step": 1, "loss": value})
    assert store.read_metrics(run.id) == []
    assert store.get(run.id).step == 0


def test_rewind_drops_rows_after_the_step_and_sets_it_as_latest(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 10})
    for step in (1, 2, 3, 4):
        store.append_metric(run.id, {"type": "run.step", "step": step})
    store.append_metric(run.id, {"type": "note"})

    store.rewind(run.id, 2)
    assert store.read_metrics(run.id) == [{"type": "run.step", "step": 1}, {"type": "run.step", "step": 2}, {"type": "note"}]
    assert store.get(run.id).step == 2

    store.rewind(run.id, 0)
    assert store.read_metrics(run.id) == [{"type": "note"}]
    assert store.get(run.id).step == 0


def test_a_run_keeps_its_latest_evaluation_losses(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 10})
    assert (run.last_train_loss, run.last_val_loss) == (None, None)

    store.append_metric(run.id, {"type": "run.step", "step": 1, "loss": 4.5})
    assert (store.get(run.id).last_train_loss, store.get(run.id).last_val_loss) == (None, None)
    store.append_metric(run.id, {"type": "run.eval", "step": 2, "train_loss": 3.5, "val_loss": 3.75})
    store.append_metric(run.id, {"type": "run.step", "step": 3, "loss": 3.0})
    store.append_metric(run.id, {"type": "run.eval", "step": 4, "train_loss": 2.5, "val_loss": 2.75})

    again = store.get(run.id)
    assert (again.last_train_loss, again.last_val_loss, again.step) == (2.5, 2.75, 4)
    # A change of status keeps them.
    store.set_status(run.id, "finished")
    assert store.get(run.id).last_val_loss == 2.75


def test_rewind_resets_the_latest_losses_to_the_last_kept_evaluation(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 10})
    store.append_metric(run.id, {"type": "run.eval", "step": 2, "train_loss": 3.5, "val_loss": 3.75})
    store.append_metric(run.id, {"type": "run.eval", "step": 4, "train_loss": 2.5, "val_loss": 2.75})

    store.rewind(run.id, 3)
    assert (store.get(run.id).last_train_loss, store.get(run.id).last_val_loss) == (3.5, 3.75)
    store.rewind(run.id, 0)
    assert (store.get(run.id).last_train_loss, store.get(run.id).last_val_loss) == (None, None)


def test_a_run_stored_before_the_latest_losses_were_kept_reads_them_as_none(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 10})
    path = tmp_path / "runs" / run.id / "status.json"
    path.write_text(json.dumps({"status": "finished", "step": 10, "error": None}))
    assert (store.get(run.id).last_train_loss, store.get(run.id).last_val_loss) == (None, None)


def torn_run(tmp_path):
    """A run whose metrics.jsonl ends in half a row, as a kill mid-write leaves it."""
    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)
    store.append_metric(run.id, {"type": "run.step", "step": 1, "loss": 4.5})
    store.append_metric(run.id, {"type": "run.eval", "step": 2, "train_loss": 4.0, "val_loss": 4.1})
    with open(tmp_path / "data" / "runs" / run.id / "metrics.jsonl", "a", encoding="utf-8") as file:
        file.write('{"type": "run.eval", "step": 3, "histograms": [1, 2, ')
    return store, run


def test_a_torn_last_metrics_line_is_left_out(tmp_path):
    store, run = torn_run(tmp_path)
    assert [row["step"] for row in store.read_metrics(run.id)] == [1, 2]


def test_rewind_drops_a_torn_last_line_from_the_file(tmp_path):
    store, run = torn_run(tmp_path)
    store.rewind(run.id, 2)
    path = tmp_path / "data" / "runs" / run.id / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2]
    # Carrying on appends whole rows after it again.
    store.append_metric(run.id, {"type": "run.step", "step": 3, "loss": 3.9})
    assert [row["step"] for row in store.read_metrics(run.id)] == [1, 2, 3]
    assert store.get(run.id).last_val_loss == 4.1


def test_a_bad_line_in_the_middle_is_an_error_naming_it(tmp_path):
    store, run = torn_run(tmp_path)
    store.rewind(run.id, 2)
    path = tmp_path / "data" / "runs" / run.id / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(f"{lines[0]}\nnot json\n{lines[1]}\n", encoding="utf-8")
    for read in (lambda: store.read_metrics(run.id), lambda: store.rewind(run.id, 2)):
        with pytest.raises(LabError) as caught:
            read()
        assert caught.value.code == "metrics_unreadable"
        assert "Line 2" in caught.value.message


@pytest.mark.parametrize("name", ["config.json", "status.json"])
def test_a_damaged_run_file_is_an_error_naming_the_run(tmp_path, name):
    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)
    (tmp_path / "data" / "runs" / run.id / name).write_text('{"id": ', encoding="utf-8")
    with pytest.raises(LabError) as caught:
        store.get(run.id)
    assert caught.value.code == "run_unreadable"
    assert run.id in caught.value.message and "Delete" in caught.value.hint
    assert store.list() == []


def test_temporary_files_a_cut_short_save_left_are_cleared_at_start(tmp_path):
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS
    from modellab.app import create_app

    store = RunStore(tmp_path / "data")
    run = store.create("gpt", CONFIG)
    directory = tmp_path / "data" / "runs" / run.id
    left = [directory / "checkpoints" / ".step_5.pt.tmp", directory / ".metrics.jsonl.tmp", directory / ".status.json.tmp"]
    for path in left:
        path.write_bytes(b"half")
    store.checkpoint_path(run.id, 4).write_bytes(b"x")
    store.set_status(run.id, "running")  # as a save cut short by a crash would leave it
    with TestClient(create_app(tmp_path / "data", web_dist=tmp_path / "nowhere", allowed_hosts=TEST_HOSTS)):
        pass
    assert not any(path.exists() for path in left)
    assert store.checkpoint_path(run.id, 4).exists() and store.get(run.id).status == "interrupted"
