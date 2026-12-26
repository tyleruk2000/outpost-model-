"""Deleting one own Qwen example set through the shared helper (kind `qwen-example-set`,
modellab/deletion_model_kinds.py). Real imports through the lab's ExamplesService; seeded
preparation, training and comparison records only: no model file, child process or network.

The concurrency this relies on (qwen_data.py): a read of the examples registers its scan
lease on the training worker, then opens the files under `qwen_data.DATA_LOCK` and counts the
set as read (`qwen_data.reading`) until it ends; the deletion holds that lock (inside the
heavy model slot) while it checks that count and removes. So a read of the set that started
first makes the deletion refuse, a read of another set does not, and a read that starts
during the removal waits for it and then finds the set gone."""
import json
import threading
import time
import uuid

from test_deletion_model_kinds import write
from test_qwen_examples_contract import encode, rows

from modellab import deletion
from modellab.fine_tuning import qwen_data

KIND = "/api/deletions/qwen-example-set"


def imported(lab, name="My examples"):
    from modellab.fine_tuning.qwen_contracts import ImportRequest

    request = ImportRequest(display_name=name, reviewed=True, private=False, operation_id=str(uuid.uuid4()))
    return lab.app.state.qwen_examples.import_bytes(encode(rows()), request)


def record(data_dir, root, revision, field="identity"):
    operation_id = str(uuid.uuid4())
    write(data_dir / root / operation_id / "preparation.json", {field: {"examples_revision": revision}})
    return operation_id


def confirm(lab, examples_id, preview):
    return lab.client.post(f"{KIND}/{examples_id}", json={"token": preview["token"]})


def test_an_example_set_is_listed_previewed_and_deleted(lab):
    info = imported(lab)
    kept = imported(lab, "Other examples")
    folder = lab.data_dir / "qwen-examples" / info.examples_id
    rows_ = lab.client.get(KIND).json()
    assert sorted(row["id"] for row in rows_) == sorted([info.examples_id, kept.examples_id])
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    [item] = preview["items"]
    assert item["path"] == f"qwen-examples/{info.examples_id}" and item["files"] == 4
    assert item["name"] == "Own example set “My examples” (3 rows)"
    assert preview["blocked"] is False and preview["used_by"] == []
    assert preview["bytes"] == sum(path.stat().st_size for path in folder.iterdir())
    assert confirm(lab, info.examples_id, preview).status_code == 200
    assert not folder.exists()
    assert [listed.examples_id for listed in lab.app.state.qwen_examples.list_examples()] == [kept.examples_id]


def test_a_set_that_a_preparation_training_run_or_comparison_names_is_refused(lab):
    info = imported(lab)
    other = imported(lab, "Other examples")
    preparation = record(lab.data_dir, "qwen-preparations", info.revision)
    training = record(lab.data_dir, "qwen-training-runs", info.revision)
    evaluation = record(lab.data_dir, "qwen-evaluations", info.revision)
    record(lab.data_dir, "qwen-preparations", other.revision)
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    assert preview["blocked"] is True and preview["used_by"] == sorted([
        f"own-examples preparation {preparation[:8]}", f"own-examples training run {training[:8]}",
        f"own-examples comparison {evaluation[:8]}"])
    refused = confirm(lab, info.examples_id, preview)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert (lab.data_dir / "qwen-examples" / info.examples_id).is_dir()
    # Each user deleted first, the set can go.
    for kind, operation_id in (("qwen-evaluation", evaluation), ("qwen-training-run", training), ("qwen-preparation", preparation)):
        shown = lab.client.get(f"/api/deletions/{kind}/{operation_id}").json()
        assert lab.client.post(f"/api/deletions/{kind}/{operation_id}", json={"token": shown["token"]}).status_code == 200, kind
    assert confirm(lab, info.examples_id, lab.client.get(f"{KIND}/{info.examples_id}").json()).status_code == 200


def test_an_unreadable_record_counts_as_a_user(lab):
    info = imported(lab)
    broken = str(uuid.uuid4())
    write(lab.data_dir / "qwen-training-runs" / broken / "preparation.json", b"{")
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    assert preview["used_by"] == [f"own-examples training run {broken[:8]} (its record could not be read)"]


def test_a_new_record_naming_the_set_after_the_preview_refuses_it(lab):
    info = imported(lab)
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    record(lab.data_dir, "qwen-preparations", info.revision)
    refused = confirm(lab, info.examples_id, preview)
    assert refused.status_code == 409 and refused.json()["error"]["code"] in ("deletion_preview_stale", "deletion_in_use")
    assert (lab.data_dir / "qwen-examples" / info.examples_id).is_dir()


def test_a_removal_during_a_read_is_refused_and_the_read_finishes(lab):
    info = imported(lab)
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    service = lab.app.state.qwen_examples
    with service.read(info.examples_id, info.revision, confirm_private=False, operation_id=str(uuid.uuid4())) as owned:
        shown = lab.client.get(f"{KIND}/{info.examples_id}").json()
        assert shown["blocked"] is True and shown["working"] == "This set's examples are being read"
        refused = confirm(lab, info.examples_id, preview)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
        assert len(owned.document.rows) == 3  # the open read still checks out
    assert confirm(lab, info.examples_id, lab.client.get(f"{KIND}/{info.examples_id}").json()).status_code == 200


def test_a_read_of_another_set_does_not_refuse_the_removal(lab):
    """Only a read of this set holds it; a read of another set, or one that has ended, does not (lab-cr4)."""
    info, other = imported(lab), imported(lab, "Other examples")
    service = lab.app.state.qwen_examples
    with service.read(info.examples_id, info.revision, confirm_private=False, operation_id=str(uuid.uuid4())):
        pass
    with service.read(other.examples_id, other.revision, confirm_private=False, operation_id=str(uuid.uuid4())) as owned:
        shown = lab.client.get(f"{KIND}/{info.examples_id}").json()
        assert shown["blocked"] is False and shown["working"] is None
        assert confirm(lab, info.examples_id, shown).status_code == 200
        assert len(owned.document.rows) == 3
        busy = lab.client.get(f"{KIND}/{other.examples_id}").json()
        assert busy["blocked"] is True and busy["working"] == "This set's examples are being read"
    assert not (lab.data_dir / "qwen-examples" / info.examples_id).exists()
    assert lab.client.get(f"{KIND}/{other.examples_id}").json()["working"] is None


def test_a_read_that_fails_leaves_the_set_free(lab):
    info = imported(lab)
    service = lab.app.state.qwen_examples
    try:
        with service.read(info.examples_id, "0" * 64, confirm_private=False, operation_id=str(uuid.uuid4())):
            raise AssertionError("a stale revision must not be read")
    except AssertionError:
        raise
    except Exception:  # noqa: BLE001 - whatever the service refuses a stale revision with
        pass
    assert lab.client.get(f"{KIND}/{info.examples_id}").json()["working"] is None


def test_a_read_counts_its_set_before_it_lets_go_of_the_lock(lab, monkeypatch):
    """The count is the deletion's only sign of a read, so it must be set before the read's
    files are opened and while `DATA_LOCK` is still held: otherwise a deletion could take the lock
    between the opening and the counting and remove the set under the open read (lab-cr4 review)."""
    info = imported(lab)
    service = lab.app.state.qwen_examples
    real_read = qwen_data.read_examples
    seen = []

    def opening(*args, **options):
        seen.append(("before", qwen_data.reading(info.examples_id), qwen_data.DATA_LOCK._is_owned()))
        owned = real_read(*args, **options)
        seen.append(("after", qwen_data.reading(info.examples_id), qwen_data.DATA_LOCK._is_owned()))
        return owned

    monkeypatch.setattr(qwen_data, "read_examples", opening)
    with service.read(info.examples_id, info.revision, confirm_private=False, operation_id=str(uuid.uuid4())):
        assert qwen_data.reading(info.examples_id)
    assert seen == [("before", True, True), ("after", True, True)]
    assert not qwen_data.reading(info.examples_id)


def test_a_read_that_starts_during_a_removal_waits_and_then_finds_the_set_gone(lab, monkeypatch):
    info = imported(lab)
    service = lab.app.state.qwen_examples
    started, outcome = threading.Event(), {}

    def read():
        started.set()
        try:
            with service.read(info.examples_id, info.revision, confirm_private=False, operation_id=str(uuid.uuid4())) as owned:
                outcome["rows"] = len(owned.document.rows)
        except Exception as error:  # noqa: BLE001 - the test records whatever the read raised
            outcome["error"] = error

    real_remove = deletion.remove

    def remove_while_a_read_starts(data_dir, items):
        reader = threading.Thread(target=read)
        reader.start()
        started.wait(5)
        time.sleep(0.3)
        # The reader registered its scan lease after the deletion's check and now waits
        # for the lock the deletion holds: it has opened nothing.
        assert reader.is_alive() and "rows" not in outcome and "error" not in outcome
        outcome["reader"] = reader
        real_remove(data_dir, items)
        assert reader.is_alive()  # still waiting while the removal finishes

    monkeypatch.setattr(deletion, "remove", remove_while_a_read_starts)
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    assert confirm(lab, info.examples_id, preview).status_code == 200
    outcome["reader"].join(10)
    assert not outcome["reader"].is_alive()
    assert "rows" not in outcome and outcome["error"] is not None
    assert not (lab.data_dir / "qwen-examples" / info.examples_id).exists()


def test_listing_the_sets_waits_for_a_removal_and_skips_a_cut_short_one(lab):
    info = imported(lab)
    staged = lab.data_dir / "qwen-examples" / (".deleting-confirmed-" + "0" * 32)
    staged.mkdir(mode=0o700)
    assert [listed.examples_id for listed in lab.app.state.qwen_examples.list_examples()] == [info.examples_id]
    acquired = qwen_data.DATA_LOCK.acquire(timeout=1)
    assert acquired
    try:
        listing, found = threading.Thread(target=lambda: found.update(sets=lab.app.state.qwen_examples.list_examples())), {}
        listing.start()
        time.sleep(0.2)
        assert listing.is_alive()  # waiting for the lock a removal holds
    finally:
        qwen_data.DATA_LOCK.release()
    listing.join(5)
    assert [listed.examples_id for listed in found["sets"]] == [info.examples_id]


def test_storage_counts_each_set_once(lab):
    info = imported(lab)
    rows_ = lab.client.get(KIND).json()
    assert [row["id"] for row in rows_] == [info.examples_id]
    rest = {row["id"]: row["bytes"] for row in lab.client.get("/api/storage").json()["rest"]}
    assert rest["qwen-examples"] == rows_[0]["bytes"]


def test_ids_that_are_not_example_sets_are_not_found(lab):
    for item_id in ("examples_x", "x" * 41, "examples_" + "0" * 32):
        response = lab.client.get(f"{KIND}/{item_id}")
        assert response.status_code == 404 and response.json()["error"]["code"] == "deletion_not_found", item_id


def test_a_set_whose_manifest_cannot_be_read_counts_every_own_record_as_a_user(lab):
    info = imported(lab)
    manifest = lab.data_dir / "qwen-examples" / info.examples_id / "manifest.json"
    manifest.chmod(0o600)
    manifest.write_text("{")
    preview = lab.client.get(f"{KIND}/{info.examples_id}").json()
    assert preview["items"][0]["name"] == f"Own example set {info.examples_id[9:21]} (its manifest could not be read)"
    assert preview["used_by"] == []
    preparation = record(lab.data_dir, "qwen-preparations", "f" * 64)
    assert lab.client.get(f"{KIND}/{info.examples_id}").json()["used_by"] == [
        f"own-examples preparation {preparation[:8]} (this set's manifest could not be read, so it cannot be ruled out)"]


def test_the_kind_finishes_a_cut_short_removal_in_the_example_sets_folder():
    from modellab import deletion_kinds  # noqa: F401

    assert deletion.KINDS["qwen-example-set"].staging == (("qwen-examples",),)
    assert json.dumps(deletion.KINDS["qwen-example-set"].noun) == '"own example set"'
