"""Model copies and the work made from them, deleted one at a time through the shared
preview-then-confirm helper (modellab/deletion_model_kinds.py). Seeded records only: no
model file, child process or network."""
import json
import uuid
from pathlib import Path

import pytest

from modellab.tuning.chat_lesson_contract import ASSET_REVISION

ASSET = "asset_" + "a" * 32
PREPARATION = "b" * 32


def write(path: Path, value, size: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(json.dumps(value))


def gpt2_copy(data_dir: Path, asset_id: str = ASSET, source: str = "local-gpt2", made_by: str = "0" * 64) -> None:
    write(data_dir / "gpt2-assets" / asset_id / "receipt.json",
          {"info": {"asset_id": asset_id, "source_id": source}, "execution": {"worker_source_revision": made_by}})
    write(data_dir / "gpt2-assets" / asset_id / "base" / "model.safetensors", b"w" * 500)


def gpt2_preparation(data_dir: Path, preparation_id: str = PREPARATION, asset_id: str = ASSET, revision: str = "c" * 64) -> None:
    write(data_dir / "gpt2-preparations" / preparation_id / "info.json",
          {"preparation_id": preparation_id, "revision": revision, "asset": {"asset_id": asset_id}, "dataset_id": "d" * 12})
    write(data_dir / "gpt2-preparations" / preparation_id / "prepared.json", b"p" * 200)


def run(data_dir: Path, run_id: str, config: dict) -> None:
    write(data_dir / "runs" / run_id / "config.json", {"id": run_id, "kind": "gpt2_lora", "config": config})


def own(data_dir: Path, root: str, ledger: str, record: dict) -> str:
    operation_id = str(uuid.uuid4())
    write(data_dir / root / operation_id / "preparation.json", record)
    write(data_dir / root / operation_id / "staged.json", {"operation_id": operation_id})
    write(data_dir / ledger / operation_id / "qwen-worker-x" / "output" / "step-12.safetensors", b"s" * 700)
    return operation_id


def delete(lab, kind: str, item_id: str):
    preview = lab.client.get(f"/api/deletions/{kind}/{item_id}")
    assert preview.status_code == 200, preview.text
    preview = preview.json()
    return preview, lab.client.post(f"/api/deletions/{kind}/{item_id}", json={"token": preview["token"]})


def test_a_gpt2_copy_is_listed_with_its_size_and_deleted_after_a_preview(lab):
    gpt2_copy(lab.data_dir)
    rows = lab.client.get("/api/deletions/gpt2-copy").json()
    assert [(row["id"], row["bytes"], row["used_by"]) for row in rows] == [
        (ASSET, (lab.data_dir / "gpt2-assets" / ASSET / "receipt.json").stat().st_size + 500, [])]
    preview, done = delete(lab, "gpt2-copy", ASSET)
    assert [item["path"] for item in preview["items"]] == [f"gpt2-assets/{ASSET}"] and preview["files"] == 2
    assert done.status_code == 200, done.text
    assert not (lab.data_dir / "gpt2-assets" / ASSET).exists()
    assert lab.client.get("/api/deletions/gpt2-copy").json() == []


def test_a_copy_made_by_earlier_gpt2_code_says_so_and_can_be_removed(lab):
    from modellab.deletion_model_kinds import OLDER_COPY, current_gpt2_source_revision

    gpt2_copy(lab.data_dir, made_by="0" * 64)
    gpt2_copy(lab.data_dir, "asset_" + "e" * 32, made_by=current_gpt2_source_revision())
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/gpt2-copy").json()}
    assert rows[ASSET]["note"] == OLDER_COPY and "(made by earlier code)" in rows[ASSET]["name"]
    assert "note" not in rows["asset_" + "e" * 32]
    assert "can no longer be opened" in OLDER_COPY and "delete it here" in OLDER_COPY
    # The code only compares the copy's recorded GPT-2 code identity with the lab's
    # current one: the reason names no date or recipe it cannot know.
    assert "December" not in OLDER_COPY and "recipe" not in OLDER_COPY and "clipping" not in OLDER_COPY
    assert delete(lab, "gpt2-copy", ASSET)[1].status_code == 200


def test_a_gpt2_copy_a_preparation_or_run_names_is_refused_with_each_named(lab):
    gpt2_copy(lab.data_dir)
    gpt2_preparation(lab.data_dir)
    run(lab.data_dir, "0123456789ab", {"gpt2_product": {"identity": {"asset_id": ASSET, "preparation_revision": "c" * 64}}})
    preview, refused = delete(lab, "gpt2-copy", ASSET)
    assert preview["blocked"] and preview["used_by"] == [f"GPT-2 preparation {PREPARATION[:12]}", "run 0123456789ab"]
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert (lab.data_dir / "gpt2-assets" / ASSET).is_dir()


def test_a_gpt2_preparation_a_run_names_is_refused_and_an_unnamed_one_is_deleted(lab):
    gpt2_preparation(lab.data_dir)
    other = "f" * 32
    gpt2_preparation(lab.data_dir, other, revision="9" * 64)
    run(lab.data_dir, "0123456789ab", {"gpt2_product": {"identity": {"asset_id": ASSET, "preparation_revision": "c" * 64}}})
    assert {row["id"]: row["used_by"] for row in lab.client.get("/api/deletions/gpt2-preparation").json()} == {
        PREPARATION: ["run 0123456789ab"], other: []}
    assert delete(lab, "gpt2-preparation", PREPARATION)[1].status_code == 409
    assert delete(lab, "gpt2-preparation", other)[1].status_code == 200
    assert not (lab.data_dir / "gpt2-preparations" / other).exists()
    assert (lab.data_dir / "gpt2-preparations" / PREPARATION).is_dir()


def test_a_preparation_whose_record_cannot_be_read_is_kept(lab):
    gpt2_preparation(lab.data_dir)
    (lab.data_dir / "gpt2-preparations" / PREPARATION / "info.json").write_text("{")
    preview, refused = delete(lab, "gpt2-preparation", PREPARATION)
    assert preview["blocked"] and refused.status_code == 409


def test_the_qwen_copy_is_refused_while_a_chat_lesson_run_or_own_example_record_names_it(lab):
    folder = lab.data_dir / "chat-tuning-assets" / ASSET_REVISION
    write(folder / "model.safetensors", b"q" * 900)
    write(lab.data_dir / "chat-tuning-assets" / "preparations" / ("1" * 64 + ".json"), {})
    run(lab.data_dir, "aaaaaaaaaaaa", {"chat_tuning_inputs": {"identity": {"asset_revision": ASSET_REVISION}}})
    preparation = own(lab.data_dir, "qwen-preparations", "qwen-prepare-archive", {"identity": {"asset_revision": ASSET_REVISION}})
    rows = lab.client.get("/api/deletions/qwen-copy").json()
    assert [(row["id"], row["bytes"]) for row in rows] == [(ASSET_REVISION, 900)]
    assert rows[0]["used_by"] == ["run aaaaaaaaaaaa", f"own-examples preparation {preparation[:8]}"]
    assert delete(lab, "qwen-copy", ASSET_REVISION)[1].status_code == 409
    import shutil
    for path in (lab.data_dir / "runs" / "aaaaaaaaaaaa", lab.data_dir / "qwen-preparations" / preparation):
        shutil.rmtree(path)
    _, done = delete(lab, "qwen-copy", ASSET_REVISION)
    assert done.status_code == 200, done.text
    assert not folder.exists()
    # The chat lesson's prepared inputs beside the copy stay.
    assert (lab.data_dir / "chat-tuning-assets" / "preparations").is_dir()


def test_an_own_example_preparation_goes_with_its_job_folder_unless_a_training_run_names_it(lab):
    preparation = own(lab.data_dir, "qwen-preparations", "qwen-prepare-archive", {"revision": "r" * 64})
    run_id = own(lab.data_dir, "qwen-training-runs", "qwen-train-archive", {"preparation_id": preparation})
    preview, refused = delete(lab, "qwen-preparation", preparation)
    assert preview["used_by"] == [f"own-examples training run {run_id[:8]}"] and refused.status_code == 409
    rows = lab.client.get("/api/deletions/qwen-training-run").json()
    assert [(row["id"], row["bytes"]) for row in rows] == [(run_id, _bytes(lab.data_dir / "qwen-training-runs" / run_id) + _bytes(lab.data_dir / "qwen-train-archive" / run_id))]
    preview, done = delete(lab, "qwen-training-run", run_id)
    assert [item["path"] for item in preview["items"]] == [f"qwen-training-runs/{run_id}", f"qwen-train-archive/{run_id}"]
    assert preview["bytes"] >= 700 and done.status_code == 200, done.text
    assert not (lab.data_dir / "qwen-train-archive" / run_id).exists()
    _, done = delete(lab, "qwen-preparation", preparation)
    assert done.status_code == 200, done.text
    assert not (lab.data_dir / "qwen-preparations" / preparation).exists()
    assert not (lab.data_dir / "qwen-prepare-archive" / preparation).exists()


def _bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


@pytest.mark.parametrize("kind,seed", [
    ("gpt2-copy", lambda data: (gpt2_copy(data), ASSET)[1]),
    ("gpt2-preparation", lambda data: (gpt2_preparation(data), PREPARATION)[1]),
    ("qwen-training-run", lambda data: own(data, "qwen-training-runs", "qwen-train-archive", {})),
])
def test_nothing_is_deleted_while_a_model_job_holds_the_slot(lab, kind, seed):
    from modellab.training.auxiliary import operation

    item_id = seed(lab.data_dir)
    preview = lab.client.get(f"/api/deletions/{kind}/{item_id}").json()
    with operation(lab.app.state.worker, "test-job", lambda: False, heavy=True) as lease:
        shown = lab.client.get(f"/api/deletions/{kind}/{item_id}").json()
        assert shown["blocked"] and shown["working"] == "A training run or another model job is using the lab's model slot"
        refused = lab.client.post(f"/api/deletions/{kind}/{item_id}", json={"token": preview["token"]})
        assert refused.status_code == 409, refused.text
        lease.confirm_teardown()
    assert lab.client.get(f"/api/deletions/{kind}").json()[0]["id"] == item_id
    # The slot is free again after the deletion's own reservation.
    assert delete(lab, kind, item_id)[1].status_code == 200
    with operation(lab.app.state.worker, "after", lambda: False, heavy=True) as lease:
        lease.confirm_teardown()


def test_nothing_is_deleted_while_a_gpt2_job_or_the_chat_lesson_is_working(lab, monkeypatch):
    gpt2_copy(lab.data_dir)
    state = lab.app.state
    monkeypatch.setattr(state.gpt2_jobs, "active", lambda: [{"job": "x"}])
    assert lab.client.get(f"/api/deletions/gpt2-copy/{ASSET}").json()["working"] == "A GPT-2 job is running"
    monkeypatch.setattr(state.gpt2_jobs, "active", lambda: [])
    monkeypatch.setattr(state.chat_assets, "busy", lambda: True)
    assert lab.client.get(f"/api/deletions/gpt2-copy/{ASSET}").json()["working"].startswith("The chat lesson is working")
    monkeypatch.undo()  # the lab's shutdown waits for a busy chat service


def test_a_deleted_gpt2_copy_is_forgotten_by_the_gpt2_service(lab):
    gpt2_copy(lab.data_dir)
    service = lab.app.state.gpt2_assets
    sentinel = type("Info", (), {"asset_id": ASSET})()
    service._owned[ASSET] = (sentinel, {})
    service._assets["local-gpt2"] = (sentinel, {})
    assert delete(lab, "gpt2-copy", ASSET)[1].status_code == 200
    assert ASSET not in service._owned and "local-gpt2" not in service._assets


def test_ids_that_are_not_these_records_or_are_links_are_refused(lab, tmp_path):
    for kind, item_id in (("gpt2-copy", "asset_x"), ("gpt2-preparation", "../x"), ("qwen-copy", "0" * 64),
                          ("qwen-preparation", "not-a-uuid"), ("qwen-training-run", str(uuid.uuid4()))):
        assert lab.client.get(f"/api/deletions/{kind}/{item_id}").status_code == 404, kind
    (lab.data_dir / "gpt2-assets").mkdir(parents=True)
    (lab.data_dir / "gpt2-assets" / ASSET).symlink_to(tmp_path, target_is_directory=True)
    assert lab.client.get(f"/api/deletions/gpt2-copy/{ASSET}").status_code == 404
    assert tmp_path.is_dir()


def test_each_kind_names_the_folders_a_cut_short_removal_is_finished_in():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["gpt2-copy"].staging == (("gpt2-assets",),)
    assert deletion.KINDS["qwen-preparation"].staging == (("qwen-preparations",), ("qwen-prepare-archive",), ("qwen-prepare-work",))
    assert deletion.KINDS["qwen-training-run"].staging == (("qwen-training-runs",), ("qwen-train-archive",), ("qwen-train-work",))


def test_a_cut_short_deletion_does_not_hide_the_other_own_example_records(tmp_path):
    from modellab.fine_tuning import qwen_store

    root = tmp_path / "qwen-preparations"
    (root / (".deleting-confirmed-" + "0" * 32)).mkdir(parents=True, mode=0o700)
    root.chmod(0o700)
    assert qwen_store.list_staged(tmp_path) == []
