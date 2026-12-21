"""GPT-2 preparation of a dataset that kept a Hub split a row a document (the row rule).

A Hub split read under the row rule (`records.split_rule(hub_rows=True)`) is one entry in
the manifest's `files`, but many documents in the records: each row is a document, the
first `stored_documents["train"]` rows train and the rest are held back whole, cut where
`records.RowSplit` cuts. Preparation rebuilds the entry as one complete document, its
rows joined by a blank line, and refuses a manifest or records that do not say exactly
that. Every other dataset prepares as before (`test_gpt2_preparation_golden.py`).
"""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pytest

from modellab.datasets import records, store
from modellab.datasets.store import load_split
from modellab.fine_tuning import gpt2_preparation as module
from test_hub import hub_site, make, site, story, wait_built  # noqa: F401

SEP = records.SEPARATOR
FIXTURE = Path(__file__).parent / "fixtures" / "hub_row_groups_dataset"
NOTE = "The mast faces north east.\n\nThe radio sits on the shelf by the door, under the barometer."
VALID = [f"V{i}\nValid {i}." for i in range(20)]
ID = "0123456789ab"


@pytest.fixture
def inline(monkeypatch, tmp_path):
    """The dataset child's reader, run in this process."""
    from modellab.datasets import builds

    def read(fn, options, **kwargs):
        kwargs["check_stop"]()
        out = tmp_path / "reader"
        out.mkdir(exist_ok=True)
        fn([], out, lambda *a, **k: None, **options)
        return json.loads((out / "result.json").read_text())

    monkeypatch.setattr(builds, "read_split_in_child", read)


def documents(data: Path, info) -> list[str]:
    with module.stage_documents(data, info.id, info.fingerprint, False, lambda: None) as receipt:
        return [document["text"] for document in receipt.payload()["documents"]]


def splits_of(info, texts: list[str]) -> dict[str, str]:
    """Each split's text, made again from the prepared documents and the manifest alone."""
    parts = {"train": [], "val": []}
    for entry, text in zip(info.files, texts, strict=True):
        if "stored_documents" in entry:
            rows = text.split(SEP)  # the fixture rows hold no blank line
            train = entry["stored_documents"]["train"]
            parts["train"].append(SEP.join(rows[:train]))
            parts["val"].append(SEP.join(rows[train:]))
        else:
            cut = len(text) - int(len(text) * 0.1)
            parts["train"].append(text[:cut])
            parts["val"].append(text[cut:])
    return {split: SEP.join(found) for split, found in parts.items()}


def copied(data: Path):
    manifest = json.loads((FIXTURE / "info.json").read_text(encoding="utf-8"))
    shutil.copytree(FIXTURE, data / "datasets" / manifest["id"])
    return store.get_dataset(data, manifest["id"])


# ------------------------------------------------------------- datasets made by the lab


def test_the_committed_row_groups_dataset_prepares_to_its_rows_and_its_splits(tmp_path, inline):
    data = tmp_path / "data"
    info = copied(data)
    assert info.split_rule == records.split_rule(hub_rows=True)
    (text,) = documents(data, info)
    assert text == SEP.join(story(i) for i in range(300))
    assert splits_of(info, [text]) == {split: load_split(data, info.id, split) for split in ("train", "val")}


def test_the_committed_row_groups_dataset_prepares_in_the_real_dataset_child(tmp_path):
    data = tmp_path / "data"
    info = copied(data)
    assert documents(data, info) == [SEP.join(story(i) for i in range(300))]


def test_a_hub_split_beside_a_note_prepares_to_both_documents_and_their_splits(lab, site, inline):
    r = lab.client.post("/api/datasets", json={"name": "mixed", "sources": [
        {"type": "text", "title": "Field notes", "text": NOTE},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
        {"type": "text", "title": "Second note", "text": "A gull on the rail.\n\nRain by noon."},
    ]})  # fmt: skip
    info = wait_built(lab, r.json()["id"])
    assert info.status == "ready", info.error
    assert info.split_rule["hub_unit"] == "row" and info.files[1]["stored_documents"] == {"train": 18, "val": 2}
    texts = documents(lab.data_dir, info)
    assert texts == [NOTE, SEP.join(VALID), "A gull on the rail.\n\nRain by noon."]
    assert splits_of(info, texts) == {split: load_split(lab.data_dir, info.id, split) for split in ("train", "val")}


def test_a_hub_split_of_one_row_prepares_with_nothing_held_back(lab, site, inline):
    budget = len(story(0).encode())
    info = wait_built(lab, make(lab, id="lab/stories", split="train", column="text", max_bytes=budget)["id"])
    assert info.status == "ready", info.error
    assert info.files[0]["stored_documents"] == {"train": 1, "val": 1}
    assert documents(lab.data_dir, info) == [story(0)]
    assert load_split(lab.data_dir, info.id, "val") == ""


# ------------------------------------------------------------- datasets written here


def written(data: Path, hub_rows: list[str], *, note: str | None = None, train_rows: int | None = None,
            change=None, rule=None):
    """A row-rule dataset written as the builder writes one: a Hub split of `hub_rows`
    (held back where `records.RowSplit` cuts, or after `train_rows`), then `note`.
    `change(info)` alters the manifest before it is saved."""
    root = data / "datasets" / ID
    (root / "data").mkdir(parents=True)
    held = records.RowSplit(len(hub_rows), sum(map(len, hub_rows)))
    flags = [held.held_back(len(row)) for row in hub_rows]
    if train_rows is not None:
        flags = [index >= train_rows for index in range(len(hub_rows))]
    train, val = records.SplitWriter(root / "data", "train"), records.SplitWriter(root / "data", "val")
    path = "lab/stories (default, train)"
    placed, sides = {"train": 0, "val": 0}, {"train": 0, "val": 0}
    for row, back in zip(hub_rows, flags, strict=True):
        split = "val" if back else "train"
        writer = val if back else train
        writer.add(writer.next_document, 0, path, 0, row)
        sides[split] += (len(SEP) if placed[split] else 0) + len(row)
        placed[split] += 1
    if not placed["val"]:
        val.add(val.next_document, 0, path, sides["train"], "")
        placed["val"] = 1
    chars = sides["train"] + sides["val"]
    files = [{"path": path, "chars": chars, "source": 0, "format": "parquet",
              "stored_documents": dict(placed), "source_chars": {"0": chars}}]
    sources = [{"type": "hub", "label": path}]
    if note is not None:
        cut = len(note) - int(len(note) * 0.1)
        train.add(train.next_document, 1, "Field notes", 0, note[:cut])
        val.add(val.next_document, 1, "Field notes", cut, note[cut:])
        files.append({"path": "Field notes", "chars": len(note), "source": 1, "format": "text"})
        sources.append({"type": "text", "label": "Field notes"})
    results = {"train": train.close(), "val": val.close()}
    info = store.DatasetInfo(ID, "Rows", None, files, [], results["train"]["chars"], results["val"]["chars"], "2026-12-21", "")
    info.sources = sources
    passages = results["train"]["rows"] + results["val"]["rows"]
    info.cleaning = {"steps": [], "passages_in": passages, "passages_out": passages}
    for key, value in records.describe(results["train"], results["val"], [], rule or records.split_rule(hub_rows=True)).items():
        setattr(info, key, value)
    if change:
        change(info)
    (root / "info.json").write_text(json.dumps(asdict(info)))
    return info


ROWS = [f"Row {i}: " + "word " * (i % 7 + 1) for i in range(30)]


def refused(data: Path, info) -> str:
    with pytest.raises(ValueError) as caught:
        module.stage_documents(data, info.id, info.fingerprint, False, lambda: None)
    return str(caught.value)


REFUSAL = "Cannot reconstruct complete documents from this dataset."


def test_a_written_row_dataset_beside_a_note_prepares(tmp_path, inline):
    info = written(tmp_path, ROWS, note=NOTE)
    assert documents(tmp_path, info) == [SEP.join(ROWS), NOTE]


def test_a_row_longer_than_one_passage_or_holding_a_blank_line_is_one_row(tmp_path, inline):
    long = "x" * (records.PASSAGE_CHARS + 5)
    rows = ["First row.\n\nIt has two passages.", long, "Third.", "Fourth row\n\n\nwith a gap.", "Fifth."]
    info = written(tmp_path, rows)
    assert documents(tmp_path, info) == [SEP.join(rows)]


def test_a_one_row_split_written_here_prepares(tmp_path, inline):
    info = written(tmp_path, ["Only row."], note=NOTE)
    assert info.files[0]["stored_documents"] == {"train": 1, "val": 1}
    assert documents(tmp_path, info) == ["Only row.", NOTE]


@pytest.mark.parametrize("counts", [{"train": 26, "val": 5}, {"train": 28, "val": 1}, {"train": 27, "val": 2},
                                    {"train": 0, "val": 30}, {"train": 27}, {"train": 27, "val": 3, "test": 1},
                                    {"train": True, "val": 3}])
def test_a_changed_count_of_stored_documents_is_refused(tmp_path, inline, counts):
    info = written(tmp_path, ROWS, note=NOTE)
    assert info.files[0]["stored_documents"] == {"train": 27, "val": 3}  # what RowSplit gives these rows

    def change(found):
        found.files[0]["stored_documents"] = counts

    shutil.rmtree(tmp_path / "datasets")
    info = written(tmp_path, ROWS, note=NOTE, change=change)
    assert refused(tmp_path, info).startswith(REFUSAL)


@pytest.mark.parametrize("train_rows", [26, 28, 29])
def test_rows_moved_across_the_cut_are_refused_though_the_manifest_agrees(tmp_path, inline, train_rows):
    info = written(tmp_path, ROWS, note=NOTE, train_rows=train_rows)
    assert info.files[0]["stored_documents"] == {"train": train_rows, "val": 30 - train_rows}
    assert refused(tmp_path, info).startswith(REFUSAL)


def test_a_split_that_holds_back_every_row_is_refused(tmp_path, inline):
    info = written(tmp_path, ["Only row.", "Second."], train_rows=0)
    assert refused(tmp_path, info).startswith(REFUSAL)


@pytest.mark.parametrize("field", ["stored_documents", "source_chars"])
def test_a_row_rule_field_on_a_note_is_refused(tmp_path, inline, field):
    def change(info):
        info.files[1][field] = {"train": 1, "val": 1} if field == "stored_documents" else {"1": len(NOTE)}

    info = written(tmp_path, ROWS, note=NOTE, change=change)
    assert refused(tmp_path, info).startswith(REFUSAL)


@pytest.mark.parametrize("damage", ["source_chars", "source_key", "missing_counts", "missing_chars", "stored_rows", "chars"])
def test_a_hub_entry_whose_row_fields_do_not_agree_is_refused(tmp_path, inline, damage):
    def change(info):
        entry = info.files[0]
        if damage == "source_chars":
            entry["source_chars"] = {"0": entry["chars"] + 1}
        elif damage == "source_key":
            entry["source_chars"] = {"1": entry["chars"]}
        elif damage == "missing_counts":
            del entry["stored_documents"]
        elif damage == "missing_chars":
            del entry["source_chars"]
        elif damage == "stored_rows":
            entry["stored_rows"] = {"train": 27, "val": 3}
        else:
            entry["chars"] += 2
            entry["source_chars"] = {"0": entry["chars"]}

    info = written(tmp_path, ROWS, note=NOTE, change=change)
    assert refused(tmp_path, info).startswith(REFUSAL)


def test_row_fields_under_the_ordinary_rule_are_refused_as_before(tmp_path, inline):
    info = written(tmp_path, ROWS, note=NOTE, rule=records.SPLIT_RULE)
    assert refused(tmp_path, info).startswith(REFUSAL)


@pytest.mark.parametrize("rule", [records.split_rule(hub_rows=True, stored=True),
                                  {**records.split_rule(hub_rows=True), "rule": "Rows, held back whole."},
                                  {**records.SPLIT_RULE, "hub_unit": "row"}])
def test_a_rule_other_than_the_one_the_builder_writes_is_refused(tmp_path, inline, rule):
    info = written(tmp_path, ROWS, note=NOTE, rule=rule)
    assert refused(tmp_path, info).startswith(REFUSAL)


def test_a_missing_empty_held_back_record_of_a_one_row_split_is_refused(tmp_path, inline):
    info = written(tmp_path, ["Only row."], note=NOTE)
    # Write the records again without the empty held-back row; the manifest still counts it.
    root = tmp_path / "datasets" / ID
    for path in (root / "data").iterdir():
        path.unlink()
    train, val = records.SplitWriter(root / "data", "train"), records.SplitWriter(root / "data", "val")
    cut = len(NOTE) - int(len(NOTE) * 0.1)
    train.add(0, 0, info.files[0]["path"], 0, "Only row.")
    train.add(1, 1, "Field notes", 0, NOTE[:cut])
    val.add(1, 1, "Field notes", cut, NOTE[cut:])
    results = {"train": train.close(), "val": val.close()}
    stored = records.describe(results["train"], results["val"], [], info.split_rule)
    info.data_files, info.splits, info.fingerprint = stored["data_files"], stored["splits"], stored["fingerprint"]
    (root / "info.json").write_text(json.dumps(asdict(info)))
    assert refused(tmp_path, info).startswith(REFUSAL)
