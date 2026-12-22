"""A Hub dataset made before rows became documents keeps its identity and its split.

`fixtures/hub_one_document_dataset/` is a dataset folder made on `main` at commit
e564d0b1 (20 December 2026), before the row rule existed, by the fixture Hub of
`test_hub.py`: a pasted note and the `lab/stories` validation split (20 rows, columns
`title` and `text`). It was copied as the lab left it: `info.json`, its records under
`data/` and its kept sources. Nothing here rewrites it: the test copies it into a fresh
data folder and reads it back the way the screens, runs and comparisons do.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from modellab.datasets import records
from modellab.datasets.store import dataset_dir, get_dataset, split_texts
from test_hub import hub_site, site, wait_built  # noqa: F401

FIXTURE = Path(__file__).parent / "fixtures" / "hub_one_document_dataset"
# What the fixture's manifest said when it was made; written out here so that a change to
# the fixture, or to how a manifest is read, cannot pass unnoticed.
FINGERPRINT = "af1fd75e473daa3d576f9af9207c79ea874d2c7bf1f58cf94392a6b61ebdad83"
OLD_RULE = {
    "rule": "The last 10% of each document, by characters, is held back for validation.",
    "validation_fraction": 0.1,
    "unit": "document",
    "seed": None,
}


@pytest.fixture
def old(lab):
    manifest = json.loads((FIXTURE / "info.json").read_text(encoding="utf-8"))
    shutil.copytree(FIXTURE, lab.data_dir / "datasets" / manifest["id"])
    return manifest


def test_the_fixture_is_what_main_made(old):
    assert old["fingerprint"] == FINGERPRINT
    assert old["split_rule"] == OLD_RULE
    assert [doc["path"] for doc in old["files"]] == ["Field notes", "lab/stories (default, validation)"]


def test_an_old_hub_dataset_reads_back_with_the_same_identity_and_rule(lab, old):
    info = get_dataset(lab.data_dir, old["id"])
    assert info.fingerprint == FINGERPRINT
    assert info.split_rule == OLD_RULE
    assert info.splits == old["splits"] and info.data_files == old["data_files"] and info.files == old["files"]
    # The fingerprint still comes out of what it covers, as a run's record and the
    # knowledge source check it.
    hashes = {name: split["text_sha256"] for name, split in info.splits.items()}
    assert records.fingerprint(hashes, [], info.split_rule) == FINGERPRINT
    # The API gives the same record to the screens.
    shown = lab.client.get(f"/api/datasets/{old['id']}").json()
    assert shown["fingerprint"] == FINGERPRINT and shown["split_rule"] == OLD_RULE


def test_an_old_hub_dataset_keeps_its_split_the_last_tenth_of_the_whole_split(lab, old):
    folder = dataset_dir(lab.data_dir, old["id"])
    texts = {
        split: records.read_split_text(records.split_files(folder, old["data_files"], split))
        for split in ("train", "val")
    }
    for split, name in records.FILE_SPLITS.items():
        assert hashlib.sha256(texts[split].encode("utf-8")).hexdigest() == old["splits"][name]["text_sha256"]
    # The old rule, worked again from the kept sources: each document (the note, and the
    # Hub split as one text) loses its last tenth to validation, wherever it falls.
    note = (folder / "sources" / "1-Field notes.txt").read_text(encoding="utf-8")
    hub_text = (folder / "sources" / "2-lab-stories-default-validation.txt").read_text(encoding="utf-8")
    assert hub_text == "\n\n".join(f"V{i}\nValid {i}." for i in range(20))
    assert split_texts([note, hub_text]) == (texts["train"], texts["val"])
    # Under that rule a row is cut in two: the held-back text starts inside a row.
    held = hub_text[len(hub_text) - int(len(hub_text) * 0.1):]
    assert texts["val"].endswith(held) and not held.startswith("V")


def test_making_the_same_sources_again_uses_the_row_rule_and_leaves_the_old_dataset_as_it_was(lab, old, site):
    before = (lab.data_dir / "datasets" / old["id"] / "info.json").read_bytes()
    note = (FIXTURE / "sources" / "1-Field notes.txt").read_text(encoding="utf-8")
    r = lab.client.post("/api/datasets", json={"name": "Hub stories, rows", "sources": [
        {"type": "text", "title": "Field notes", "text": note},
        {"type": "hub", "config": "default", "id": "lab/stories", "split": "validation", "columns": ["title", "text"]},
    ]})  # fmt: skip
    new = wait_built(lab, r.json()["id"])
    assert new.status == "ready", new.error
    assert new.split_rule["hub_unit"] == "row" and new.fingerprint != FINGERPRINT
    # The same text, held back differently: the note's validation part is the same, the
    # Hub split's is two whole rows rather than the last tenth of its text.
    assert new.splits["validation"]["text_sha256"] != old["splits"]["validation"]["text_sha256"]
    assert (lab.data_dir / "datasets" / old["id"] / "info.json").read_bytes() == before
    assert get_dataset(lab.data_dir, old["id"]).split_rule == OLD_RULE
