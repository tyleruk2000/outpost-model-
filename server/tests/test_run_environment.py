"""The environment record a new GPT run gets when it is queued (`runs/<id>/environment.json`).

Only ordinary GPT runs get one, from every path that admits them; nothing else about
the run changes; a run without the file (older, or of another kind) reads as None.
"""

import getpass
import json
import logging
import os
import re
import socket
import uuid
from pathlib import Path

from modellab.fleet import protocol
from modellab.training import environment
from modellab.training.environment import FIELDS, read_environment, record_environment
from modellab.training.runs import RunStore
from modellab.version import software_version
from shared_deletion import delete_item
from test_experiments import start_experiment
from test_native_fine_tuning import admit, authored_inputs, prepared, selection
from test_runs_api import get_run, sample_config, start, wait_for_status
from test_training_lesson import fitted_inputs, launch

SETTLED = ("finished", "stopped", "failed")


def record_file(lab, run_id: str) -> Path:
    return lab.data_dir / "runs" / run_id / "environment.json"


def assert_recorded(lab, run_id: str) -> dict:
    path = record_file(lab, run_id)
    assert path.is_file(), f"run {run_id} has no environment record"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert tuple(record) == FIELDS
    assert record["version"] == 1 and record["when"] == "admitted"
    assert record["lab_version"] == software_version()
    assert record["fleet_protocol"] == 1 == protocol.FLEET_PROTOCOL
    assert get_run(lab.client, run_id)["environment"] == record
    return record


def test_new_gpt_run_has_environment_when_admitted(lab):
    run = start(lab, sample_config(lab, steps=2))
    record = assert_recorded(lab, run["id"])
    import platform

    import torch

    assert record["torch_version"] == str(torch.__version__)
    assert record["python_version"] == platform.python_version()
    assert record["operating_system"] == platform.system()
    assert record["machine"] == platform.machine()
    assert record["devices"][-1] == "cpu"
    assert record["threads"] == lab.app.state.threads
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", record["recorded_at"])
    wait_for_status(lab.client, run["id"], *SETTLED)
    # Training does not touch it, and the list of runs is as it was.
    assert get_run(lab.client, run["id"])["environment"] == record
    assert all("environment" not in listed for listed in lab.client.get("/api/runs").json())


def test_experiment_lesson_and_tiny_runs_have_environment(lab):
    response = start_experiment(lab, "no_mlp", overrides={"steps": 2})
    assert response.status_code == 200, response.json()
    pair = [run["id"] for run in response.json()["runs"]]
    assert len(pair) == 2
    for run_id in pair:
        assert_recorded(lab, run_id)
    lesson = launch(lab, fitted_inputs(lab))
    assert_recorded(lab, lesson["id"])
    tiny = lab.client.post("/api/tiny-laboratory/runs", json={"request_id": uuid.uuid4().hex, "horizon": 1})
    assert tiny.status_code == 200, tiny.json()
    record = assert_recorded(lab, tiny.json()["id"])
    for run_id in [*pair, lesson["id"], tiny.json()["id"]]:
        wait_for_status(lab.client, run_id, *SETTLED)
    # Asking again for the same tiny run returns it and leaves its record alone.
    assert get_run(lab.client, tiny.json()["id"])["environment"] == record


def test_native_fine_tuning_run_has_environment(lab, tmp_path):
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    child = admit(lab, request, prepared(lab, request))
    assert_recorded(lab, child)
    wait_for_status(lab.client, child, *SETTLED)
    # The parent's record is its own and was not rewritten by the child's admission.
    assert record_file(lab, parent["id"]).is_file()


def test_other_kinds_get_no_environment_file(lab):
    bundle = lab.client.post("/api/embeddings/bundles/authored")
    assert bundle.status_code == 200, bundle.json()
    response = lab.client.post("/api/runs", json={
        "kind": "embedding", "config": {"pair_bundle_id": bundle.json()["bundle_id"]},
    })
    assert response.status_code == 200, response.json()
    run_id = response.json()["id"]
    wait_for_status(lab.client, run_id, *SETTLED)
    assert not record_file(lab, run_id).exists()
    assert "environment.json" not in os.listdir(lab.data_dir / "runs" / run_id)
    assert get_run(lab.client, run_id)["environment"] is None


def _settled_files(lab, run_id: str) -> dict[str, bytes]:
    wait_for_status(lab.client, run_id, *SETTLED)
    root = lab.data_dir / "runs" / run_id
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_config_and_status_are_unchanged_by_the_record(lab, monkeypatch):
    config = sample_config(lab, steps=4, eval_interval=2, checkpoint_interval=2)
    recorded = start(lab, config)["id"]
    with_record = _settled_files(lab, recorded)
    monkeypatch.setattr(environment, "_write", lambda *args: None)
    plain = start(lab, config)["id"]
    without = _settled_files(lab, plain)
    assert not record_file(lab, plain).exists()
    # The one new file, and nothing else: the same files, apart from it.
    assert set(with_record) - set(without) == {"environment.json"}
    assert set(without) <= set(with_record)

    def settings(files, run_id):
        stored = json.loads(files["config.json"])
        assert stored.pop("id") == run_id
        stored.pop("created_at")
        return stored

    # The times are when each run was made, and `trained_on` records its own.
    left, right = settings(with_record, recorded), settings(without, plain)
    for stored in (left, right):
        stored["config"]["trained_on"].pop("recorded_at")
    assert left == right
    assert left["config"]["trained_on"] == right["config"]["trained_on"]

    # config.json's bytes are those of a run admitted without the record, apart from id and times.
    def normalised(raw: bytes, run_id: str) -> bytes:
        stored = json.loads(raw)
        for time in (stored["created_at"], stored["config"]["trained_on"]["recorded_at"]):
            raw = raw.replace(time.encode(), b"<time>")
        return raw.replace(run_id.encode(), b"<id>")

    assert normalised(with_record["config.json"], recorded) == normalised(without["config.json"], plain)
    status = [json.loads(files["status.json"]) for files in (with_record, without)]
    assert [sorted(each) for each in status] == [sorted(status[1])] * 2
    assert [(each["status"], each["step"]) for each in status] == [("finished", 4)] * 2
    assert "environment" not in status[0]
    # Everything else the run's folder is read for is as it was.
    for path in ("trained-on", "metrics", "losses"):
        first = lab.client.get(f"/api/runs/{recorded}/{path}")
        second = lab.client.get(f"/api/runs/{plain}/{path}")
        assert first.status_code == second.status_code == 200, (path, first.text)
        assert sorted(first.json()) == sorted(second.json())
    def trained_on(run_id):
        answer = lab.client.get(f"/api/runs/{run_id}/trained-on").json()
        assert answer.pop("run_id") == run_id
        answer["recorded"].pop("recorded_at")
        return answer

    assert trained_on(recorded) == trained_on(plain)
    runs = {run["id"]: run for run in lab.client.get("/api/runs").json()}
    assert runs[recorded]["checkpoints"] == runs[plain]["checkpoints"]
    # Storage counts every file of the run's folder, the record's few bytes included.
    assert RunStore(lab.data_dir).get(recorded).disk_bytes == sum(map(len, with_record.values()))


def test_old_run_without_file_reports_null(lab):
    run_id = start(lab, sample_config(lab, steps=2))["id"]
    wait_for_status(lab.client, run_id, *SETTLED)
    path = record_file(lab, run_id)
    original = path.read_bytes()
    path.unlink()
    assert get_run(lab.client, run_id)["environment"] is None
    assert read_environment(lab.data_dir, run_id) is None
    # Anything that cannot be read as a record is "not recorded", never a guess.
    for damaged in (b"{", b"[]", b'{"version": 2}', b" " * (17 * 1024) + original, b"\xff\xfe"):
        path.write_bytes(damaged)
        assert read_environment(lab.data_dir, run_id) is None, damaged[:20]
    path.unlink()
    elsewhere = lab.data_dir.parent / "elsewhere.json"
    elsewhere.write_bytes(original)
    path.symlink_to(elsewhere)
    assert read_environment(lab.data_dir, run_id) is None
    path.unlink()
    path.write_bytes(original)
    assert read_environment(lab.data_dir, run_id) == json.loads(original)
    assert read_environment(lab.data_dir, "0" * 12) is None


def test_environment_write_failure_does_not_lose_the_run(lab, monkeypatch, caplog):
    def refuse(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(environment, "_write", refuse)
    with caplog.at_level(logging.WARNING, logger="modellab.training.environment"):
        run = start(lab, sample_config(lab, steps=2))
    assert run["status"] in {"queued", "running"}
    assert not record_file(lab, run["id"]).exists()
    assert get_run(lab.client, run["id"])["environment"] is None
    assert any(run["id"] in message and "environment" in message for message in caplog.messages)
    assert wait_for_status(lab.client, run["id"], *SETTLED)["status"] == "finished"


def test_a_write_cut_short_leaves_only_a_temporary_file_cleared_at_start(lab):
    run_id = start(lab, sample_config(lab, steps=2))["id"]
    wait_for_status(lab.client, run_id, *SETTLED)
    left = lab.data_dir / "runs" / run_id / ".environment.json.tmp"
    left.write_text("{", encoding="utf-8")
    assert left in RunStore(lab.data_dir).clear_temporary_files()
    assert record_file(lab, run_id).is_file()


def test_record_for_a_missing_run_is_not_written(tmp_path, caplog):
    (tmp_path / "runs" / "0123456789ab").mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger="modellab.training.environment"):
        assert record_environment(tmp_path, "0123456789ab", threads=2) is None
        assert record_environment(tmp_path, "ba9876543210", threads=2) is None
    assert os.listdir(tmp_path / "runs" / "0123456789ab") == []
    assert len(caplog.messages) == 2


def test_record_holds_nothing_personal(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "0123456789ab"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")
    record = record_environment(tmp_path, "0123456789ab", threads=3)
    assert record is not None and tuple(record) == FIELDS and record["threads"] == 3
    text = (run / "environment.json").read_text(encoding="utf-8")
    assert json.loads(text) == record
    personal = {socket.gethostname(), socket.getfqdn(), str(Path.home()), str(tmp_path), os.getcwd()}
    try:
        personal.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    for value in personal:
        # Very short names could occur by chance inside a version string ("3.13.1").
        if value and len(value) >= 3:
            assert value not in text, f"{value!r} is in the environment record"
    assert "/" not in "".join(str(value) for key, value in record.items() if key != "lab_version")
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", text), "an IPv4 address is in the record"
    assert not re.search(r"\b[0-9a-f]{0,4}(:[0-9a-f]{0,4}){3,7}\b", text.replace(record["recorded_at"], "")), \
        "an IPv6 address is in the record"


def test_deleting_a_run_removes_its_record_with_it(lab):
    run_id = start(lab, sample_config(lab, steps=2))["id"]
    wait_for_status(lab.client, run_id, *SETTLED)
    assert record_file(lab, run_id).is_file()
    response = delete_item(lab.client, "run", run_id)
    assert response.status_code == 200, response.json()
    assert not (lab.data_dir / "runs" / run_id).exists()


def test_record_is_written_only_by_gpt_admission():
    """Static guard: the record is written only where ordinary GPT runs are admitted (the
    fleet's admission of a sent run among them), so no
    GPT-2, chat tuning, Qwen, embedding or MiniLM run folder ever gets the file."""
    import modellab

    root = Path(modellab.__file__).parent
    callers = sorted(str(path.relative_to(root)) for path in root.rglob("*.py")
                     if "record_environment(" in path.read_text(encoding="utf-8")
                     and path.name != "environment.py")
    assert callers == ["fine_tuning/native.py", "fleet/received.py", "tiny/service.py", "training/routes.py"]


def test_record_is_written_under_the_workers_lock(lab, tmp_path, monkeypatch):
    """No Stop then Delete can remove or stage the run's folder while its record is being
    written into it: deletion takes the same lock (`deletion_run_kinds._lock`)."""
    worker = lab.app.state.worker
    held = []
    real = environment._write

    def write(*args):
        held.append(worker._changed._is_owned())
        real(*args)

    monkeypatch.setattr(environment, "_write", write)
    run_id = start(lab, sample_config(lab, steps=2))["id"]
    tiny = lab.client.post("/api/tiny-laboratory/runs", json={"request_id": uuid.uuid4().hex, "horizon": 1})
    assert tiny.status_code == 200, tiny.json()
    parent, _, new_data = authored_inputs(lab, tmp_path)
    request = selection(lab, parent, new_data)
    child = admit(lab, request, prepared(lab, request))
    for each in (run_id, tiny.json()["id"], child):
        assert_recorded(lab, each)
        wait_for_status(lab.client, each, *SETTLED)
    assert held and all(held), held


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "0123456789ab"
    run.mkdir(parents=True)
    (run / "config.json").write_text("{}", encoding="utf-8")

    def refuse(descriptor):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", refuse)
    assert record_environment(tmp_path, "0123456789ab", threads=2) is None
    assert sorted(os.listdir(run)) == ["config.json"]


def test_lab_version_names_only_the_labs_own_checkout(tmp_path, monkeypatch):
    """A copy without its own `.git` (made with `git archive`, or in a container) inside
    another repository reports the package version alone, never the other one's commit."""
    import shutil
    import subprocess
    from importlib import metadata

    import pytest

    from modellab import version

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    outer = tmp_path / "outer"
    copy = outer / "copy"
    copy.mkdir(parents=True)
    git = ["git", "-c", "user.name=lab", "-c", "user.email=lab@example.invalid", "-C", str(outer)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "outer"], check=True)
    monkeypatch.setattr(version, "REPO_ROOT", copy)
    assert version.software_version.__wrapped__() == metadata.version("modellab")
    # In its own checkout it adds the commit, and nothing but hexadecimal digits.
    monkeypatch.setattr(version, "REPO_ROOT", outer)
    own = version.software_version.__wrapped__()
    assert re.fullmatch(re.escape(metadata.version("modellab")) + r"\+[0-9a-f]{7,40}", own), own
