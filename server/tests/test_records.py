"""A dataset's records: Parquet files of passages with fixed splits and a manifest, the
text they give back unchanged, and datasets kept in the older form (text files)."""

import hashlib
import json

import pyarrow
import pyarrow.parquet
import pytest
from test_datasets import make_source
from test_runs_api import sample_config, start, wait_for_status

from modellab.datasets import records
from modellab.datasets.sources import TextSource
from modellab.datasets.store import SAMPLE_PATH, create_dataset, get_dataset, load_split, split_texts
from modellab.errors import LabError
from shared_deletion import delete_item

NEW_KEYS = ["format_version", "data_files", "splits", "split_rule", "cleaning", "fingerprint", "converted"]


def make_old_form(lab, dataset_id: str) -> None:
    """Turn a dataset into one as the lab kept it before records: `train.txt`, `val.txt`
    and an `info.json` without the manifest's keys."""
    folder = lab.data_dir / "datasets" / dataset_id
    for split in ("train", "val"):
        (folder / f"{split}.txt").write_bytes(load_split(lab.data_dir, dataset_id, split).encode("utf-8"))
    for path in (folder / "data").iterdir():
        path.unlink()
    (folder / "data").rmdir()
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    for key in NEW_KEYS:
        del info[key]
    (folder / "info.json").write_text(json.dumps(info), encoding="utf-8")


def pasted(text: str) -> TextSource:
    return TextSource(type="text", title="t", text=text)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the text is what it always was


def test_the_built_in_samples_splits_are_byte_for_byte_what_they_were(lab):
    made = create_dataset(lab.data_dir, "Sample", None)
    train, val = split_texts([SAMPLE_PATH.read_text(encoding="utf-8")])
    assert load_split(lab.data_dir, made.id, "train") == train
    assert load_split(lab.data_dir, made.id, "val") == val
    # The hashes of the text as the lab made it before records (train.txt and val.txt then).
    assert made.splits["train"]["text_sha256"] == sha256(train) == "71b47e5c3bff46049291c8c65ea141d79f4b35b4a72708bb0a72245f323a5a6a"
    assert made.splits["validation"]["text_sha256"] == sha256(val)
    assert made.cleaning["steps"] == []  # no cleaning step is on unless asked for


def test_files_with_empty_parts_line_breaks_of_both_kinds_and_long_passages_come_back_exactly(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 50)
    files = {
        "a.txt": "tiny",  # 4 characters: its validation part is empty
        "b.md": "# B\r\n\r\nline one\r\n\r\n\r\n" + "x" * 140 + "\n\nend",
        "c.txt": "\n\n\nstarts with breaks " * 9,
    }
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, files)))
    texts = [files[name] for name in sorted(files)]
    train, val = split_texts(texts)
    assert (load_split(lab.data_dir, made.id, "train"), load_split(lab.data_dir, made.id, "val")) == (train, val)
    assert val.startswith("\n\n")  # the empty part of a.txt is still joined in
    rows = list(records.iter_rows(sorted((lab.data_dir / "datasets" / made.id / "data").glob("train-*"))))
    assert max(row["chars"] for row in rows) <= 50
    assert {row["doc"] for row in rows} == set(files) and all(row["chars"] == len(row["text"]) for row in rows)


def test_passages_end_after_a_blank_line_and_put_together_give_the_text():
    text = "one\n\ntwo\r\n\r\nthree\nstill three\n\n\n"
    assert list(records.passages(text)) == [(0, "one\n\n"), (5, "two\r\n\r\n"), (12, "three\nstill three\n\n\n")]
    assert list(records.passages("")) == []
    assert "".join(piece for _, piece in records.passages(text * 3, start=7)) == text * 3


# ---------------------------------------------------------------- the files and the manifest


def test_a_build_writes_parquet_files_and_a_manifest_whose_counts_and_hashes_are_right(lab, tmp_path):
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"a.txt": "alpha\n\n" * 50, "b.txt": "beta " * 300})))
    folder = lab.data_dir / "datasets" / made.id
    assert [entry["path"] for entry in made.data_files] == [
        "data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet",
    ]  # fmt: skip
    for entry in made.data_files:
        path = folder / entry["path"]
        assert entry["bytes"] == path.stat().st_size
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry["rows"] == pyarrow.parquet.ParquetFile(path).metadata.num_rows
    table = pyarrow.parquet.read_table(folder / made.data_files[0]["path"])
    assert table.column_names == ["text", "source", "doc", "doc_index", "position", "chars"]
    assert table.slice(0, 1).to_pylist()[0] == {"text": "alpha\n\n", "source": 0, "doc": "a.txt", "doc_index": 0, "position": 0, "chars": 7}
    assert made.splits["train"]["rows"] == table.num_rows
    assert made.splits["train"]["chars"] == made.train_chars and made.splits["validation"]["chars"] == made.val_chars
    assert made.format_version == 2 and made.split_rule["validation_fraction"] == 0.1 and made.split_rule["seed"] is None
    texts = {name: split["text_sha256"] for name, split in made.splits.items()}
    assert made.fingerprint == records.fingerprint(texts, [], records.SPLIT_RULE)
    assert records.check_files(folder, made.data_files) == []
    assert get_dataset(lab.data_dir, made.id).fingerprint == made.fingerprint  # what info.json holds


def test_the_fingerprint_is_the_same_for_the_same_text_and_changes_with_one_character(lab, tmp_path):
    text = "The cat sat on the mat.\n\n" * 40
    first = create_dataset(lab.data_dir, "a", None, [pasted(text)])
    again = create_dataset(lab.data_dir, "b", None, [pasted(text)])
    changed = create_dataset(lab.data_dir, "c", None, [pasted(text.replace("cat", "cot", 1))])
    assert first.fingerprint == again.fingerprint
    assert changed.fingerprint != first.fingerprint


def test_a_large_split_is_written_in_several_files_and_reads_back_whole(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PIECE_BYTES", 3000)
    monkeypatch.setattr(records, "ROW_GROUP_CHARS", 1000)
    text = "".join(f"Paragraph {n} of the long file.\n\n" for n in range(400))
    made = create_dataset(lab.data_dir, "d", None, [pasted(text)])
    train_files = [entry for entry in made.data_files if entry["split"] == "train"]
    assert len(train_files) > 3
    assert [entry["path"] for entry in train_files][:2] == [
        f"data/train-00000-of-{len(train_files):05d}.parquet", f"data/train-00001-of-{len(train_files):05d}.parquet",
    ]  # fmt: skip
    folder = lab.data_dir / "datasets" / made.id
    for entry in made.data_files:
        assert entry["rows"] == pyarrow.parquet.read_metadata(folder / entry["path"]).num_rows
    assert load_split(lab.data_dir, made.id, "train") == split_texts([text])[0]


def test_a_build_in_the_child_process_writes_the_same_records(lab, tmp_path, child_reads, monkeypatch):
    from test_dataset_builds import wait_built

    from modellab.datasets import builds

    monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 10)  # so this small folder is built in the background
    source = make_source(tmp_path, {"a.txt": "one two three\n\n" * 30})
    made = create_dataset(lab.data_dir, "d", str(source))
    info = wait_built(lab, made.id)
    assert info.status == "ready" and info.format_version == 2
    assert load_split(lab.data_dir, made.id, "train") == split_texts(["one two three\n\n" * 30])[0]


# ---------------------------------------------------------------- the older form


def test_an_old_form_dataset_still_loads_trains_and_converts_on_request_keeping_its_files(lab):
    made = create_dataset(lab.data_dir, "Sample", None)
    train, val = load_split(lab.data_dir, made.id, "train"), load_split(lab.data_dir, made.id, "val")
    make_old_form(lab, made.id)
    folder = lab.data_dir / "datasets" / made.id
    old = get_dataset(lab.data_dir, made.id)
    assert old.format_version == 1 and old.data_files == [] and old.fingerprint is None
    assert (load_split(lab.data_dir, made.id, "train"), load_split(lab.data_dir, made.id, "val")) == (train, val)
    assert not (folder / "data").exists()  # nothing was converted by reading it

    run = start(lab, sample_config(lab, dataset_id=made.id, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2))
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    assert not (folder / "data").exists()  # nor by training on it

    before = {name: (folder / name).read_bytes() for name in ("train.txt", "val.txt")}
    r = lab.client.post(f"/api/datasets/{made.id}/convert")
    assert r.status_code == 200, r.json()
    converted = r.json()
    assert converted["format_version"] == 2 and converted["converted"]["old_files_kept"] is True
    assert {name: (folder / name).read_bytes() for name in before} == before  # kept, untouched
    assert (load_split(lab.data_dir, made.id, "train"), load_split(lab.data_dir, made.id, "val")) == (train, val)
    # The documents were found again from the lengths of the files.
    rows = list(records.iter_rows(records.split_files(folder, converted["data_files"], "val")))
    assert {row["doc"] for row in rows} == {"sample.txt"} and rows[0]["position"] == len(train)
    assert lab.client.post(f"/api/datasets/{made.id}/convert").json()["error"]["code"] == "dataset_already_records"

    r = lab.client.delete(f"/api/datasets/{made.id}/old-files")
    assert r.status_code == 200 and r.json()["converted"]["old_files_kept"] is False
    assert not (folder / "train.txt").exists() and not (folder / "val.txt").exists()
    assert load_split(lab.data_dir, made.id, "val") == val
    assert lab.client.delete(f"/api/datasets/{made.id}/old-files").json()["error"]["code"] == "no_old_files"


def test_old_files_are_kept_when_the_records_no_longer_match(lab):
    made = create_dataset(lab.data_dir, "Sample", None)
    make_old_form(lab, made.id)
    converted = lab.client.post(f"/api/datasets/{made.id}/convert").json()
    damaged = lab.data_dir / "datasets" / made.id / converted["data_files"][0]["path"]
    damaged.write_bytes(damaged.read_bytes() + b"x")
    r = lab.client.delete(f"/api/datasets/{made.id}/old-files")
    assert r.status_code == 409 and r.json()["error"]["code"] == "records_damaged"
    assert (lab.data_dir / "datasets" / made.id / "train.txt").is_file()


def test_a_dataset_whose_file_lengths_do_not_add_up_converts_as_one_document_a_split(lab, tmp_path):
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"a.txt": "a" * 500, "b.txt": "b" * 500})))
    make_old_form(lab, made.id)
    folder = lab.data_dir / "datasets" / made.id
    info = json.loads((folder / "info.json").read_text())
    info["files"][0]["chars"] = 400  # as if edited: the lengths no longer cut the text
    (folder / "info.json").write_text(json.dumps(info))
    converted = lab.client.post(f"/api/datasets/{made.id}/convert").json()
    rows = list(records.iter_rows(records.split_files(folder, converted["data_files"], "train")))
    assert {row["doc"] for row in rows} == {"train.txt"}
    assert load_split(lab.data_dir, made.id, "train") == "a" * 450 + "\n\n" + "b" * 450


def test_a_dataset_already_in_records_is_not_converted(lab):
    made = create_dataset(lab.data_dir, "Sample", None)
    with pytest.raises(LabError) as caught:
        from modellab.datasets.store import convert_dataset

        convert_dataset(lab.data_dir, made.id)
    assert caught.value.code == "dataset_already_records"


# ---------------------------------------------------------------- the pipeline view


def test_the_pipeline_shows_each_stage_with_a_parquet_row_and_the_bytes_of_a_shard(lab):
    made = create_dataset(lab.data_dir, "Sample", None)
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": made.id, "type": "char"}).json()
    from modellab.datasets.encoded import token_source
    from modellab.tokenisers.store import load_tokeniser

    ids = token_source(lab.data_dir, made.id, tokeniser["id"], "train")
    r = lab.client.get(f"/api/datasets/{made.id}/pipeline")
    assert r.status_code == 200, r.json()
    stages = {stage["stage"]: stage for stage in r.json()["stages"]}
    assert list(stages) == ["sources", "cleaning", "records", "shards", "loader"]
    assert stages["records"]["format"] == "parquet"
    row = stages["records"]["examples"]["train"]["row"]
    assert row["doc"] == "sample.txt" and row["position"] == 0 and row["text"]
    [encoding] = stages["shards"]["encodings"]
    assert encoding["dtype"] == "uint16" and encoding["splits"]["train"]["tokens"] == len(ids)
    example = encoding["example"]
    assert example["ids"] == ids[0:16].tolist()
    assert example["bytes"][0] == int(ids[0:1][0]).to_bytes(2, "little").hex(" ")
    assert example["texts"] == [load_tokeniser(lab.data_dir, tokeniser["id"]).token_text(i) for i in example["ids"]]

    make_old_form(lab, made.id)
    old = {stage["stage"]: stage for stage in lab.client.get(f"/api/datasets/{made.id}/pipeline").json()["stages"]}
    assert old["records"]["format"] == "text" and old["records"]["convertible"] is True


def test_a_conversion_cut_short_after_its_records_moved_in_can_be_made_again(lab, monkeypatch):
    from modellab.datasets import builds, store

    made = create_dataset(lab.data_dir, "Sample", None)
    make_old_form(lab, made.id)
    folder = lab.data_dir / "datasets" / made.id
    real = store._write_json

    class LabStopped(BaseException):
        """The process ending between moving data/ in and writing the manifest."""

    def lab_stops(path, value):
        if path.name == "info.json":
            raise LabStopped
        real(path, value)

    monkeypatch.setattr(store, "_write_json", lab_stops)
    with pytest.raises(LabStopped):
        store.convert_dataset(lab.data_dir, made.id)
    monkeypatch.setattr(store, "_write_json", real)
    assert (folder / "data").is_dir() and get_dataset(lab.data_dir, made.id).format_version == 1
    assert load_split(lab.data_dir, made.id, "train")  # still usable as it was

    builds.fail_interrupted_builds(lab.data_dir)  # the lab starting again clears it
    assert not (folder / "data").exists()
    (folder / "data").mkdir()  # and so does the next conversion, if it is left again
    (folder / "data" / "train-00000-of-00001.parquet").write_bytes(b"half")
    r = lab.client.post(f"/api/datasets/{made.id}/convert")
    assert r.status_code == 200 and r.json()["format_version"] == 2 and r.json()["converting"] is False


def test_records_that_cannot_be_moved_into_place_are_a_lab_error_and_change_nothing(lab, monkeypatch):
    from modellab.datasets import store

    made = create_dataset(lab.data_dir, "Sample", None)
    make_old_form(lab, made.id)

    def refuse(source, target):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(store.os, "rename", refuse)
    r = lab.client.post(f"/api/datasets/{made.id}/convert")
    assert r.status_code == 500 and r.json()["error"]["code"] == "conversion_failed"
    assert get_dataset(lab.data_dir, made.id).format_version == 1
    assert not list((lab.data_dir / "datasets" / made.id).glob(".data-converting-*"))


def test_a_large_old_dataset_converts_in_the_background_with_progress(lab, tmp_path, monkeypatch):
    import threading

    from test_runs_api import record_events, wait_for

    from modellab.datasets import store

    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"a.txt": "alpha\n\n" * 200, "b.txt": "beta\n\n" * 200})))
    make_old_form(lab, made.id)
    monkeypatch.setattr(store, "CONVERT_IN_REQUEST_BYTES", 100)
    events = record_events(lab.app.state.bus)
    held, release = threading.Event(), threading.Event()
    real = records.SplitWriter.close

    def slow_close(self):
        held.set()
        release.wait(5)
        return real(self)

    monkeypatch.setattr(records.SplitWriter, "close", slow_close)
    r = lab.client.post(f"/api/datasets/{made.id}/convert")
    assert r.status_code == 200 and r.json()["converting"] is True and r.json()["format_version"] == 1
    assert held.wait(5)
    assert lab.client.post(f"/api/datasets/{made.id}/convert").json()["error"]["code"] == "dataset_converting"
    refused = delete_item(lab.client, "dataset", made.id).json()["error"]
    assert refused["code"] == "deletion_busy" and refused["message"].startswith("This dataset is being converted to records")
    stages = {stage["stage"]: stage for stage in lab.client.get(f"/api/datasets/{made.id}/pipeline").json()["stages"]}
    assert stages["records"]["conversion"] == {"state": "converting"}
    release.set()
    assert wait_for(lambda: any(event["type"] == "dataset.converted" for event in events))
    assert get_dataset(lab.data_dir, made.id).format_version == 2
    progress = [event for event in events if event["type"] == "dataset.progress" and event["stage"] == "convert"]
    assert progress and progress[-1]["done"] == progress[-1]["total"] == 4


def test_a_manifest_that_cannot_be_written_is_a_lab_error_and_leaves_no_records(lab, monkeypatch):
    from modellab.datasets import store

    made = create_dataset(lab.data_dir, "Sample", None)
    make_old_form(lab, made.id)
    real = store._write_json

    def disk_full(path, value):
        if path.name == "info.json":
            raise OSError(28, "No space left on device")
        real(path, value)

    monkeypatch.setattr(store, "_write_json", disk_full)
    r = lab.client.post(f"/api/datasets/{made.id}/convert")
    assert r.status_code == 500 and r.json()["error"]["code"] == "conversion_failed"
    assert not (lab.data_dir / "datasets" / made.id / "data").exists()
    assert get_dataset(lab.data_dir, made.id).format_version == 1


def test_conversion_progress_reaches_its_total_when_each_split_is_one_document(lab, tmp_path):
    from modellab.datasets import store

    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"a.txt": "a" * 500, "b.txt": "b" * 500})))
    make_old_form(lab, made.id)
    folder = lab.data_dir / "datasets" / made.id
    info = json.loads((folder / "info.json").read_text())
    info["files"][0]["chars"] = 400  # the lengths no longer cut the text: one document a split
    (folder / "info.json").write_text(json.dumps(info))
    seen = []
    store._convert(lab.data_dir, get_dataset(lab.data_dir, made.id), folder, lambda done, total: seen.append((done, total)))
    assert seen[-1] == (4, 4)
