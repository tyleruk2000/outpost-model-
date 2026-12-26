"""What the MCP server's four tools may return: the practice records, and the lab's own
runs and datasets projected through an allow-list (`mcp_server/records.py`).

The marker tests build a run and datasets through the lab's own stores (`RunStore`, as
`test_openai_api.py` and `test_runs.py` do, and `create_dataset` from a source folder, as
`test_datasets.py` does), put a marker string in every field that holds text, a path, an
address, a prompt or a generated sample, and check that no answer of any tool, and no
error a tool gives, holds a marker.
"""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from modellab.datasets.store import DatasetInfo, create_dataset, datasets_dir
from modellab.mcp_server import protocol
from modellab.mcp_server.records import (
    DATASET_DETAIL_FIELDS,
    DATASET_FIELDS,
    MAX_EVALUATIONS,
    MAX_LISTED,
    RUN_DETAIL_FIELDS,
    RUN_FIELDS,
    SETTING_KEYS,
    LabRecords,
    PracticeRecords,
)
from modellab.training.runs import RunStore

MARK = "MARKER-"


def test_practice_records_answer_the_three_tasks():
    r = PracticeRecords()
    assert [d["id"] for d in r.datasets()] == ["ds-diary", "ds-recipes", "ds-garden"]  # newest first
    assert next(d for d in r.datasets() if d["id"] == "ds-diary")["name"] is None
    assert next(d for d in r.datasets() if d["id"] == "ds-diary")["private"] is True
    recipes = next(d for d in r.datasets() if d["name"] == "Recipe cards")
    assert recipes["train_chars"] == 30900 and r.dataset("ds-recipes")["train_chars"] == 30900
    assert "val_loss" not in json.dumps(r.runs())  # list_runs carries no losses (spec D9)
    assert r.run("run-a")["evaluations"][-1]["val_loss"] == 2.31
    garden = [run["id"] for run in r.runs() if run["dataset_id"] == "ds-garden"]
    finals = {i: r.run(i)["evaluations"][-1]["val_loss"] for i in garden}
    assert min(finals, key=finals.get) == "run-a" and finals["run-a"] == 2.31
    evaluations = r.run("run-b")["evaluations"]
    assert round(evaluations[0]["val_loss"] - evaluations[-1]["val_loss"], 2) == 0.4
    assert r.run("run-e")["trained_on_private"] is True
    assert r.run("run-z") is None and r.dataset("ds-z") is None


def test_practice_records_have_exactly_the_allowed_fields():
    r = PracticeRecords()
    assert all(set(run) == RUN_FIELDS for run in r.runs())
    assert all(set(d) == DATASET_FIELDS for d in r.datasets())
    assert all(set(r.run(run["id"])) == RUN_DETAIL_FIELDS for run in r.runs())
    assert all(set(r.dataset(d["id"])) == DATASET_DETAIL_FIELDS for d in r.datasets())
    assert all(set(r.run(run["id"])["settings"]) <= SETTING_KEYS for run in r.runs())


# The lab's own records, every private field set to a marker.


def _marked_lab(tmp_path: Path) -> tuple[Path, list[str], list[str]]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # A private dataset built by the lab from a folder: its name, folder, file names and
    # text are all marked; the cleaning step keeps marked examples of what it dropped.
    source = tmp_path / f"{MARK}folder"
    source.mkdir()
    (source / f"{MARK}diary.txt").write_text(f"{MARK}text one\n\n{MARK}text one\n\n{MARK}text two " * 20,
                                              encoding="utf-8")
    private = create_dataset(data_dir, f"{MARK}private name", str(source),
                             cleaning=[{"name": "exact_duplicates"}], private=True)
    assert private.status == "ready" and private.private and MARK in private.preview
    # A public dataset written as a manifest, with every source kind's addresses and
    # labels, a failure message, skipped files and record files, all marked.
    public = asdict(private)
    public.update(
        id="0123456789ab", name="Public notes", private=False, status="failed",
        source_dir=f"/{MARK}dir", preview=f"{MARK}preview",
        files=[{"path": f"{MARK}a.txt", "chars": 5, "source": 0}],
        skipped=[{"path": f"{MARK}b.bin", "reason": f"{MARK}reason", "source": 0}],
        sources=[
            {"type": "url", "label": f"{MARK}label", "url": f"https://{MARK}.example/x",
             "final_url": f"https://{MARK}.example/y", "files": 1, "chars": 5},
            {"type": "hub", "label": f"{MARK}hub", "hub_id": f"{MARK}org/set", "revision": f"{MARK}rev",
             "columns": [f"{MARK}col"], "files": 1, "chars": 5},
            {"type": f"{MARK}type", "label": "x", "files": 1, "chars": 5},
        ],
        error={"code": "fetch_failed", "message": f"{MARK}/path/in/message", "hint": f"{MARK}hint"},
        data_files=[{"path": f"{MARK}part.parquet", "split": "train", "rows": 1, "bytes": 1, "sha256": "0" * 64}],
        converted={"at": "2026-12-01", "old_files": [f"{MARK}old.txt"], "old_files_kept": True},
        created_at="2026-12-26T10:00:00+00:00",
    )
    public["cleaning"] = {"steps": [{"name": "min_length", "label": f"{MARK}label", "options": {"note": MARK},
                                     "passages_in": 3, "passages_out": 2, "chars_in": 9, "chars_out": 6,
                                     "changed": 0, "dropped": 1, "examples": [f"{MARK}dropped text"]},
                                    {"name": f"{MARK}step", "passages_in": 1}],
                          "passages_in": 3, "passages_out": 2}
    public["stats"] = {**(public["stats"] or {}), "top_words": [[f"{MARK}word", 9]], "top_chars": [["M", 9]]}
    folder = datasets_dir(data_dir) / public["id"]
    folder.mkdir()
    (folder / "info.json").write_text(json.dumps(public), encoding="utf-8")
    DatasetInfo(**public)  # still a manifest the lab can read

    store = RunStore(data_dir)
    run = store.create("gpt", {
        "dataset_id": private.id, "tokeniser_id": "abcdefabcdef", "n_layer": 2, "n_head": 2, "n_embd": 64,
        "block_size": 64, "batch_size": 8, "learning_rate": 0.003, "warmup_steps": 1, "steps": 10, "seed": 0,
        "device": f"{MARK}device", "sample_prompt": f"{MARK}prompt", "system_prompt": f"{MARK}system",
        "trained_on": {"dataset_id": private.id, "dataset_name": f"{MARK}private name", "dataset_private": True},
        "token_location_id": "local", "checkpoint_location_id": "local",
    }, experiment={"id": "e", "name": f"{MARK}experiment", "role": "baseline"})
    store.set_status(run.id, "failed", {"code": "loss_not_finite", "message": f"{MARK}/a/path", "hint": f"{MARK}hint"})
    store.append_metric(run.id, {"type": "run.step", "step": 5, "loss": 3.5})
    store.append_metric(run.id, {"type": "run.eval", "step": 5, "train_loss": 3.4, "val_loss": 3.6,
                                 "sample": f"{MARK}sample", "sample_settings": {"prompt": f"{MARK}prompt"}})
    store.update_status(run.id, {"warning": {"code": "disk_low", "message": f"{MARK}warning"}})
    # A second run whose ids were tampered with: they are not the lab's ids, so they go.
    other = store.create("gpt", {"dataset_id": f"{MARK}id", "tokeniser_id": f"{MARK}tok", "steps": 3})
    store.set_status(other.id, "finished")
    return data_dir, [run.id, other.id], [private.id, public["id"]]


def _every_answer(records, run_ids, dataset_ids) -> str:
    answers = [records.runs(), records.datasets(), *map(records.run, run_ids), *map(records.dataset, dataset_ids)]
    for name, arguments in [("list_runs", {}), ("list_datasets", {}),
                            *[("get_run", {"run_id": i}) for i in run_ids],
                            *[("get_dataset", {"dataset_id": i}) for i in dataset_ids],
                            # Errors: an unknown id, wrong arguments, and an id that is a marker.
                            ("get_run", {"run_id": f"{MARK}id"}), ("get_dataset", {"dataset_id": f"{MARK}id"}),
                            ("get_run", {}), ("get_run", {"run_id": 1, "extra": MARK})]:
        answers.append(protocol.call_tool(name, arguments, records))
    return json.dumps(answers, ensure_ascii=False)


def test_no_answer_holds_private_or_text_fields(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    r = LabRecords(data_dir)
    assert {run["id"] for run in r.runs()} == set(run_ids)
    assert {d["id"] for d in r.datasets()} == set(dataset_ids)
    every = _every_answer(r, run_ids, dataset_ids)
    assert MARK not in every and MARK.lower() not in every.lower()
    assert all(set(d) == DATASET_FIELDS for d in r.datasets())
    assert all(set(run) == RUN_FIELDS for run in r.runs())

    run = r.run(run_ids[0])
    assert set(run) == RUN_DETAIL_FIELDS
    assert run["trained_on_private"] is True and run["error_code"] == "loss_not_finite"
    assert run["evaluations"] == [{"step": 5, "train_loss": 3.4, "val_loss": 3.6}]
    assert run["last_step_loss"] == 3.5 and "device" not in run["settings"]
    assert run["settings"]["dataset_id"] == dataset_ids[0] and run["settings"]["n_embd"] == 64
    assert r.run(run_ids[1])["dataset_id"] is None and "tokeniser_id" not in r.run(run_ids[1])["settings"]

    private = r.dataset(dataset_ids[0])
    assert private["name"] is None and private["private"] is True and private["files"] == 1
    assert private["chars"] > 0 and private["source_types"] == ["folder"]
    assert [step["name"] for step in private["cleaning"]] == ["exact_duplicates"]
    public = r.dataset(dataset_ids[1])
    assert public["name"] == "Public notes" and public["source_types"] == ["url", "hub"]
    assert public["status"] == "failed" and [s["name"] for s in public["cleaning"]] == ["min_length"]


def test_a_run_trained_on_a_dataset_now_private_is_marked_private(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    store = RunStore(data_dir)
    # No recorded provenance, but the dataset it names is private.
    bare = store.create("gpt", {"dataset_id": dataset_ids[0], "steps": 1})
    store.set_status(bare.id, "finished")
    assert LabRecords(data_dir).run(bare.id)["trained_on_private"] is True


def _snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Every path under `folder` with its size and modification time (as `test_datasets.py`'s)."""
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.rglob("*"))}


def test_reading_records_writes_nothing(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    before = _snapshot(data_dir)
    _every_answer(LabRecords(data_dir), run_ids, dataset_ids)
    assert _snapshot(data_dir) == before


def test_an_empty_or_missing_data_folder_has_no_records(tmp_path):
    r = LabRecords(tmp_path / "nothing")
    assert r.runs() == [] and r.datasets() == [] and r.run("0123456789ab") is None
    assert r.dataset("0123456789ab") is None
    assert not (tmp_path / "nothing").exists()


def test_ids_that_are_not_the_labs_never_reach_the_filesystem(tmp_path):
    r = LabRecords(tmp_path)
    for bad in ["../x", "", "0123456789ab/../x", "A" * 12, "0123456789abc"]:
        assert r.run(bad) is None and r.dataset(bad) is None


def test_an_unreadable_record_is_skipped_in_lists_and_none_alone(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    (datasets_dir(data_dir) / dataset_ids[1] / "info.json").write_text("{", encoding="utf-8")
    (data_dir / "runs" / run_ids[0] / "metrics.jsonl").write_text("{\n{\n", encoding="utf-8")
    r = LabRecords(data_dir)
    assert [d["id"] for d in r.datasets()] == [dataset_ids[0]] and r.dataset(dataset_ids[1]) is None
    assert r.run(run_ids[0]) is None and run_ids[0] in [run["id"] for run in r.runs()]


def test_lists_hold_the_newest_fifty_and_evaluations_at_most_a_hundred(tmp_path):
    data_dir = tmp_path / "data"
    store = RunStore(data_dir)
    made = []
    for _ in range(MAX_LISTED + 2):
        run = store.create("gpt", {"steps": 1000})
        store.set_status(run.id, "finished")
        made.append(run.id)
    for step in range(250):
        store.append_metric(made[-1], {"type": "run.eval", "step": step, "train_loss": 1.0, "val_loss": float(step)})
    r = LabRecords(data_dir)
    assert [run["id"] for run in r.runs()] == made[::-1][:MAX_LISTED]
    evaluations = r.run(made[-1])["evaluations"]
    assert len(evaluations) == MAX_EVALUATIONS
    assert evaluations[0]["step"] == 0 and evaluations[-1]["step"] == 249  # first and last kept
    steps = [e["step"] for e in evaluations]
    assert steps == sorted(set(steps))


@pytest.mark.parametrize("value", [float("nan"), True, "2", None, [1]])
def test_a_setting_that_is_not_a_plain_number_is_left_out(tmp_path, value):
    from modellab.mcp_server.records import project_run

    projected = project_run({"id": "run-x", "settings": {"n_layer": value, "seed": 3}}, detail=True,
                            ids=PracticeRecords.IDS)
    assert projected["settings"] == {"seed": 3}


# Review (lab-lsz.7 phase 1): "private" decided as the rest of the lab decides it, and
# failing closed when it cannot be told.


def _bare_run(data_dir: Path, kind: str, config: dict) -> str:
    store = RunStore(data_dir)
    run = store.create(kind, config)
    store.set_status(run.id, "finished")
    return run.id


@pytest.mark.parametrize("private, expected", [(True, True), (False, False), ("yes", True), (None, True)])
def test_a_scratch_encoder_run_is_private_as_its_corpus_record_says(tmp_path, private, expected):
    # Encoder runs have no dataset_id and no `trained_on`: their privacy is in the
    # corpus evidence they were admitted with (`training/embedding_input.py`), as
    # Storage reads it (`storage_routes.saved_steps_privacy`).
    from modellab.training.embedding_input import INPUT_EVIDENCE

    run_id = _bare_run(tmp_path, "embedding", {INPUT_EVIDENCE: {"version": 1, "private": private,
                                                                 "corpus_label": f"{MARK}corpus"}})
    r = LabRecords(tmp_path)
    assert r.run(run_id)["trained_on_private"] is expected
    assert [run["trained_on_private"] for run in r.runs()] == [expected]
    assert MARK not in json.dumps([r.runs(), r.run(run_id)])


def test_a_damaged_provenance_record_counts_as_private(tmp_path):
    run_id = _bare_run(tmp_path, "gpt", {"dataset_id": "0123456789ab", "trained_on": {"dataset_private": "no"}})
    assert LabRecords(tmp_path).run(run_id)["trained_on_private"] is True


def test_a_run_whose_dataset_is_gone_and_unrecorded_counts_as_private(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    gone = _bare_run(data_dir, "gpt", {"dataset_id": "fedcba987654", "steps": 1})  # no such dataset, no record
    public_now = _bare_run(data_dir, "gpt", {"dataset_id": dataset_ids[1], "steps": 1})  # public, no record
    recorded_public = _bare_run(data_dir, "gpt", {"dataset_id": "fedcba987654", "steps": 1,
                                                  "trained_on": {"dataset_private": False}})
    r = LabRecords(data_dir)
    assert r.run(gone)["trained_on_private"] is True
    assert r.run(public_now)["trained_on_private"] is False
    assert r.run(recorded_public)["trained_on_private"] is False


def test_a_dataset_made_private_after_training_or_public_after_it_stays_private(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    # Recorded public at training, private now; and recorded private, public now.
    was_public = _bare_run(data_dir, "gpt", {"dataset_id": dataset_ids[0], "trained_on": {"dataset_private": False}})
    was_private = _bare_run(data_dir, "gpt", {"dataset_id": dataset_ids[1],
                                              "trained_on": {"dataset_private": True, "dataset_name": f"{MARK}old"}})
    r = LabRecords(data_dir)
    assert r.run(was_public)["trained_on_private"] is True and r.run(was_private)["trained_on_private"] is True
    assert MARK not in json.dumps([r.run(was_public), r.run(was_private), r.runs()])


def test_a_dataset_manifest_whose_privacy_mark_is_not_a_boolean_is_private(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    path = datasets_dir(data_dir) / dataset_ids[1] / "info.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    for mark in ["false", 0, None]:
        path.write_text(json.dumps({**stored, "private": mark}), encoding="utf-8")
        listed = next(d for d in LabRecords(data_dir).datasets() if d["id"] == dataset_ids[1])
        assert listed["private"] is True and listed["name"] is None


def test_the_labs_answers_conform_to_the_output_schemas(tmp_path):
    from modellab.mcp_server import tools
    from tests.test_mcp_protocol import _conforms

    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    r = LabRecords(data_dir)
    calls = [("list_runs", {}), ("list_datasets", {}), *[("get_run", {"run_id": i}) for i in run_ids],
             *[("get_dataset", {"dataset_id": i}) for i in dataset_ids]]
    for name, arguments in calls:
        result = protocol.call_tool(name, arguments, r)
        schema = next(tool["outputSchema"] for tool in tools.DEFINITIONS if tool["name"] == name)
        assert result["isError"] is False and _conforms(result["structuredContent"], schema) == [], name
