"""Knowledge sources made before row groups read back exactly as they did.

Grouping the rows of a row-rule Hub split into records (`knowledge/source.py`, see
docs/knowledge-base-lab.md, "A Hub split's rows in a knowledge source") must change
nothing for any other dataset. `fixtures/knowledge_sources_before_row_groups.json` was
written by `summaries()` below on branch commit ee7e3f7e, before row groups existed. It
holds, for four kinds of dataset, each record's and chunk's id and a digest of the whole
snapshot (records, chunks, totals, word index and dataset identity; the manifest's own
hash is left out because it covers Parquet files whose bytes name the `pyarrow` version
that wrote them). For the old one-document Hub dataset, whose files are committed, it
also holds the snapshot's full canonical JSON, so a snapshot saved before is checked to
load, verify and serialise byte for byte as it was.

The word index records the Unicode database of the Python that built it
(`lexical.NORMALISATION_VERSION`), and a snapshot's id is a digest of its content, so the
same dataset gets a different snapshot id under another Python (the fixture was written
with Unicode 17.0.0; Python 3.13 has 15.1.0). That stamp is a fact about the
environment, not about the source, so the comparison seals the new snapshot again with
the fixture's stamp; everything else, the word index included, must still match.
"""

import json
import shutil
from pathlib import Path

import pytest

from modellab.knowledge.lexical import NORMALISATION_VERSION
from modellab.knowledge.source import read_snapshot
from modellab.knowledge.types import PreviewRequest, Snapshot, canonical_bytes, content_digest
from test_knowledge_sources import DATASET_ID, saved_dataset

FIXTURES = Path(__file__).parent / "fixtures"
BEFORE = FIXTURES / "knowledge_sources_before_row_groups.json"
OLD_HUB = FIXTURES / "hub_one_document_dataset"


def _prepared(data_dir):
    first, second = "The mast faces north east.\n\nThe radio sits on the shelf.", "Spare fuses are in the red tin."
    saved_dataset(data_dir, [("one.txt", 0, first[:40]), ("two.txt", 0, second[:28])],
                  [("one.txt", 40, first[40:]), ("two.txt", 28, second[28:])])
    return DATASET_ID


def _format_1(data_dir):
    saved_dataset(data_dir, "Old notes kept as text files.\n\nA second paragraph.", "Held back.", legacy=True)
    return DATASET_ID


def _portable_import(data_dir):
    # A kept import: each split keeps its own document boundaries (`stored_documents`).
    root = saved_dataset(data_dir, [("a", 0, "alpha text"), ("b", 0, "beta text")], [("c", 0, "gamma")])
    manifest = json.loads((root / "info.json").read_text(encoding="utf-8"))
    # A kept import's totals count the blank line between its documents, as the builder writes them.
    manifest["files"][0].update(chars=26, source_chars={"0": 26})
    (root / "info.json").write_text(json.dumps(manifest), encoding="utf-8")
    return DATASET_ID


def _old_hub(data_dir):
    manifest = json.loads((OLD_HUB / "info.json").read_text(encoding="utf-8"))
    shutil.copytree(OLD_HUB, data_dir / "datasets" / manifest["id"])
    return manifest["id"]


CASES = {"prepared_documents": _prepared, "format_1": _format_1, "portable_import": _portable_import,
         "hub_one_document": _old_hub}


def _recorded_normalisation() -> str:
    before = json.loads(BEFORE.read_text(encoding="utf-8"))["hub_one_document_snapshot"]
    return json.loads(before)["lexical"]["normalisation_version"]


def _snapshot(data_dir, case):
    """The source's snapshot as the fixture's Python sealed it: only the Unicode stamp differs."""
    dataset_id = CASES[case](data_dir)
    snapshot = read_snapshot(data_dir, PreviewRequest(dataset_id=dataset_id), check_stop=lambda: None)
    recorded = _recorded_normalisation()
    assert snapshot.lexical.normalisation_version == NORMALISATION_VERSION
    assert NORMALISATION_VERSION.split("/unicode-")[0] == recorded.split("/unicode-")[0]
    stamped = snapshot.model_copy(update={
        "lexical": snapshot.lexical.model_copy(update={"normalisation_version": recorded})})
    digest = stamped.payload_digest()
    resealed = stamped.model_copy(update={"digest": digest, "id": Snapshot.make_id(digest)})
    assert resealed.verify_identity() and (recorded != NORMALISATION_VERSION or resealed == snapshot)
    return resealed


def summary(snapshot: Snapshot) -> dict:
    payload = snapshot.model_dump(mode="json", exclude={"id", "digest"})
    payload["dataset"]["metadata_sha256"] = None
    return {
        "records": [[record.id, record.origin, record.document, record.document_index] for record in snapshot.records],
        "chunks": [chunk.id for chunk in snapshot.chunks],
        "totals": snapshot.totals.model_dump(mode="json"),
        "payload_without_manifest_hash": content_digest(payload),
    }


def summaries(tmp_path) -> dict:
    """What the fixture holds; run on the commit before row groups to write it."""
    result = {}
    for case in CASES:
        data_dir = tmp_path / case
        snapshot = _snapshot(data_dir, case)
        result[case] = summary(snapshot)
        if case == "hub_one_document":
            result["hub_one_document_snapshot"] = canonical_bytes(snapshot).decode("utf-8")
    return result


@pytest.mark.parametrize("case", list(CASES))
def test_a_source_of_every_other_kind_reads_exactly_as_before(tmp_path, case):
    before = json.loads(BEFORE.read_text(encoding="utf-8"))
    snapshot = _snapshot(tmp_path, case)
    assert summary(snapshot) == before[case]
    assert all("rows" not in record.model_dump(mode="json") for record in snapshot.records) and snapshot.row_groups is None


def test_the_old_hub_dataset_gives_the_same_snapshot_byte_for_byte(tmp_path):
    before = json.loads(BEFORE.read_text(encoding="utf-8"))["hub_one_document_snapshot"]
    snapshot = _snapshot(tmp_path, "hub_one_document")
    assert canonical_bytes(snapshot).decode("utf-8") == before


def test_a_snapshot_saved_before_loads_verifies_and_serialises_as_it_was():
    before = json.loads(BEFORE.read_text(encoding="utf-8"))["hub_one_document_snapshot"]
    snapshot = Snapshot.model_validate_json(before)
    assert snapshot.verify_identity()
    assert canonical_bytes(snapshot).decode("utf-8") == before
