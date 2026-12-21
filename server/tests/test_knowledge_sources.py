import hashlib
import json
from dataclasses import asdict

import pytest

from modellab.datasets import records
from modellab.datasets.store import DatasetInfo
from shared_deletion import delete_item

DATASET_ID = "abc012345678"


def saved_dataset(data_dir, train, val, *, private=False, source=None, legacy=False):
    """Write genuine saved split files, with split-local document indices."""
    root = data_dir / "datasets" / DATASET_ID
    root.mkdir(parents=True)
    info = DatasetInfo(DATASET_ID, "Prepared notes", None, [], [], 0, 0, "2026-12-01", "", private=private)
    if legacy:
        for key, text in (("train", train), ("val", val)):
            (root / f"{key}.txt").write_bytes(text.encode())
            setattr(info, f"{key}_chars", len(text))
    else:
        data = root / "data"
        data.mkdir()
        results = {}
        info.sources = [source or {"type": "paste", "label": "Notes"}]
        for key, parts in (("train", train), ("val", val)):
            writer = records.SplitWriter(data, key)
            for idx, (label, start, text) in enumerate(parts):
                writer.add(idx, 0, label, start, text)
            results[key] = writer.close()
            setattr(info, f"{key}_chars", results[key]["chars"])
        if [part[0] for part in train] == [part[0] for part in val]:
            info.files = [{"path": a[0], "source": 0, "format": "text", "chars": len(a[2] + b[2])}
                          for a, b in zip(train, val, strict=True)]
        else:
            info.files = [{"path": "Dataset text", "source": 0, "format": "text",
                           "chars": sum(len(p[2]) for p in train + val),
                           "stored_documents": {"train": len(train), "val": len(val)},
                           "source_chars": {"0": sum(len(p[2]) for p in train + val)}}]
        for k, v in records.describe(results["train"], results["val"], []).items():
            setattr(info, k, v)
    (root / "info.json").write_text(json.dumps(asdict(info)), encoding="utf-8")
    return root


def preview(lab, *, size=32, overlap=8, confirm_private=False):
    return lab.client.post("/api/knowledge/preview", json={
        "dataset_id": DATASET_ID, "recipe": {"size": size, "overlap": overlap},
        "confirm_private": confirm_private,
    })


def test_source_spans_cover_each_split_local_record_exactly(lab):
    train = "A 🛰️ café. e\u0301\r\n\r\n" + "α" * 85 + "\n"
    val = "同じ index, different source record"
    saved_dataset(lab.data_dir, [("one.txt", 0, train)], [("two.txt", 7, val)])
    response = preview(lab)
    assert response.status_code == 200, response.text
    evidence = response.json()
    first, second = evidence["records"]
    assert [(r["split"], r["document_index"], r["document_start"], r["text"]) for r in (first, second)] == [
        ("train", 0, 0, train), ("val", 0, 7, val),
    ]
    assert first["id"] != second["id"]
    assert evidence["totals"]["utf8_bytes"] == len((train + val).encode())
    for record in evidence["records"]:
        seen = set()
        chunks = [c for c in evidence["chunks"] if c["record_id"] == record["id"]]
        for chunk in chunks:
            start, end = chunk["start"], chunk["end"]
            assert chunk["text"] == record["text"][start:end]
            assert chunk["digest"] == hashlib.sha256(chunk["text"].encode()).hexdigest()
            assert chunk["characters"] == end - start <= 32
            seen.update(range(start, end))
        assert seen == set(range(len(record["text"])))
        assert all(a["end"] - b["start"] == 8 for a, b in zip(chunks, chunks[1:]))
    assert any(c["boundary"] == "hard_limit" for c in evidence["chunks"])
    assert not (lab.data_dir / "knowledge_bases").exists()


def test_legacy_split_does_not_invent_document_provenance(lab):
    saved_dataset(lab.data_dir, "one\r\n\r\ntwo", "held out", legacy=True)
    response = preview(lab)
    assert response.status_code == 200, response.text
    rows = response.json()["records"]
    assert [(r["split"], r["origin"], r["document_index"], r["source_index"], r["text"]) for r in rows] == [
        ("train", "flattened_split", None, None, "one\r\n\r\ntwo"),
        ("val", "flattened_split", None, None, "held out"),
    ]


def test_archive_provenance_is_display_only_and_private_preview_needs_confirmation(lab, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("must never be read")
    saved_dataset(
        lab.data_dir, [(str(outside), 0, "actual saved copy")], [(str(outside), 17, "")], private=True,
        source={"type": "upload", "label": "Portable notes", "archive_name": "work.zip",
                "archive_path": str(outside), "imported_from": str(outside)},
    )
    assert preview(lab).status_code == 403
    response = preview(lab, confirm_private=True)
    assert response.status_code == 200, response.text
    evidence = response.json()
    assert evidence["private"] is True
    assert evidence["dataset"]["sources"][0]["archive_name"] == "work.zip"
    assert evidence["dataset"]["sources"][0]["archive_path"] == str(outside)
    assert evidence["records"][0]["text"] == "actual saved copy"
    assert "must never be read" not in response.text


@pytest.mark.parametrize("damage", ["shard", "logical_digest", "provenance", "duplicate_metadata_key", "linked_shard", "linked_metadata"])
def test_unsafe_or_damaged_evidence_cannot_be_previewed(lab, tmp_path, damage):
    root = saved_dataset(lab.data_dir, [("one", 0, "saved text")], [("one", 10, "x")])
    shard = next((root / "data").glob("train-*"))
    manifest = root / "info.json"
    if damage == "shard":
        data = bytearray(shard.read_bytes())
        data[10] ^= 1
        shard.write_bytes(data)
    elif damage == "logical_digest":
        metadata = json.loads(manifest.read_text())
        metadata["splits"]["train"]["text_sha256"] = "0" * 64
        metadata["fingerprint"] = records.fingerprint(
            {name: split["text_sha256"] for name, split in metadata["splits"].items()}, [], metadata["split_rule"])
        manifest.write_text(json.dumps(metadata))
    elif damage == "provenance":
        metadata = json.loads(manifest.read_text())
        metadata["sources"][0]["archive_path"] = ["bad"]
        manifest.write_text(json.dumps(metadata))
    elif damage == "duplicate_metadata_key":
        manifest.write_text(manifest.read_text().replace('"private": false', '"private": true, "private": false'))
    else:
        file = shard if damage == "linked_shard" else manifest
        outside = tmp_path / "linked"
        file.rename(outside)
        file.symlink_to(outside)
    response = preview(lab)
    assert response.status_code == 409, response.text
    assert not (lab.data_dir / "knowledge_bases").exists()


@pytest.mark.parametrize(("text", "size", "expected", "code"), [
    ("💡" * 131_072, 2000, 200, None),
    ("💡" * 131_072 + "x", 2000, 413, "knowledge_source_limit"),
    ("x" * 16_384, 32, 200, None),
    ("x" * 16_385, 32, 413, "knowledge_chunk_limit"),
])
def test_actual_utf8_and_chunk_boundaries(lab, text, size, expected, code):
    saved_dataset(lab.data_dir, text, "", legacy=True)
    response = preview(lab, size=size, overlap=0)
    assert response.status_code == expected, response.text[:400]
    if code:
        assert response.json()["error"]["code"] == code


@pytest.mark.parametrize(("count", "expected"), [(64, 200), (65, 413)])
def test_record_limit_counts_split_records_including_empty_ones(lab, count, expected):
    saved_dataset(lab.data_dir, [(str(i), 0, "x") for i in range(count)],
                  [(str(i), 1, "") for i in range(count)])
    response = preview(lab, overlap=0)
    assert response.status_code == expected, response.text[:400]
    if expected == 200:
        assert len(response.json()["records"]) == 128
    else:
        assert response.json()["error"]["code"] == "knowledge_record_limit"


def test_snapshot_wire_limit_counts_json_escaping_and_overlapped_copies(lab):
    saved_dataset(lab.data_dir, "\x01" * 512_000, "", legacy=True)
    response = preview(lab, size=2000, overlap=1000)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "knowledge_snapshot_limit"
    assert not (lab.data_dir / "knowledge_bases").exists()


@pytest.mark.parametrize("damage", ["missing_archive_path", "document_character_count"])
def test_incomplete_provenance_is_not_accepted_with_valid_text_hashes(lab, damage):
    root = saved_dataset(
        lab.data_dir, [("one", 0, "saved text")], [("one", 10, "x")],
        source={"type": "upload", "label": "Notes", "archive_name": "notes.zip", "archive_path": "one"},
    )
    manifest = root / "info.json"
    metadata = json.loads(manifest.read_text())
    if damage == "missing_archive_path":
        del metadata["sources"][0]["archive_path"]
    else:
        metadata["files"][0]["chars"] += 1
    manifest.write_text(json.dumps(metadata))
    response = preview(lab)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "knowledge_source_unavailable"


def test_prepared_split_joins_are_measured_but_do_not_cross_document_chunks(lab):
    saved_dataset(lab.data_dir, [("one", 0, "abc"), ("two", 0, "def")], [("one", 3, ""), ("two", 3, "")])
    response = preview(lab, overlap=0)
    assert response.status_code == 200, response.text
    evidence = response.json()
    assert [chunk["text"] for chunk in evidence["chunks"]] == ["abc", "def"]
    assert evidence["totals"]["separator_characters"] == 4
    assert evidence["totals"]["empty_records"] == 2
    assert [s["text_sha256"] for s in evidence["dataset"]["splits"]] == [
        hashlib.sha256(b"abc\n\ndef").hexdigest(), hashlib.sha256(b"\n\n").hexdigest(),
    ]


def test_actual_zip_member_survives_import_and_reopening_without_original_upload(lab):
    from test_archive_uploads import take, upload, zipped

    label = "Notes/Radio.md"
    document = "A radio sends signals. " * 5
    archive = upload(lab, zipped([(label, document)]))
    selected = take(lab, archive, [label]).json()["uploads"][0]["id"]
    data = lab.client.post("/api/datasets", json={
        "name": "ZIP notes", "sources": [{"type": "upload", "id": selected}], "private": True,
    })
    assert data.is_success, data.text
    assert delete_item(lab.client, "upload", archive).is_success
    response = lab.client.post("/api/knowledge/preview", json={
        "dataset_id": data.json()["id"], "confirm_private": True,
    })
    assert response.is_success, response.text
    evidence = response.json()
    member = evidence["dataset"]["sources"][0]
    assert (member["archive_name"], member["archive_path"]) == ("Notion.zip", label)
    parts = [row for row in evidence["records"] if row["document"] == label]
    assert "".join(row["text"] for row in parts) == document


def test_historical_asymmetric_export_reimport_checks_internal_split_joins(lab, tmp_path):
    from test_dataset_builds import wait_built
    from test_dataset_exports import notes
    from test_records import make_old_form

    created = notes(lab)["id"]
    make_old_form(lab, created)
    source = lab.data_dir / "datasets" / created
    train = source / "train.txt"
    actual = train.read_bytes().replace(b"\n\nWet.", b"xyWet.")
    train.write_bytes(actual)
    converted = lab.client.post(f"/api/datasets/{created}/convert")
    assert converted.is_success, converted.text
    destination = tmp_path / "prepared-export"
    response = lab.client.post(f"/api/datasets/{created}/export", json={"folder": str(destination)})
    assert response.is_success, response.text
    built = lab.client.post("/api/datasets", json={
        "name": "Restored notes", "sources": [{"type": "folder", "path": str(destination)}],
    })
    assert built.is_success, built.text
    ready = wait_built(lab, built.json()["id"])
    assert ready.status == "ready", ready.error
    response = lab.client.post("/api/knowledge/preview", json={"dataset_id": ready.id})
    assert response.is_success, response.text
    evidence = response.json()
    assert evidence["records"][0]["origin"] == "flattened_split"
    assert evidence["records"][0]["text"].encode() == actual
    assert len([row for row in evidence["records"] if row["split"] == "val"]) == 2
    assert evidence["totals"]["separator_characters"] == 2


def test_a_preview_waits_for_a_dataset_reader_while_two_others_are_reading(lab, monkeypatch):
    # The two shared dataset readers can both be busy (a search and a sample): the
    # preview waits briefly for one instead of being refused at once.
    from modellab.datasets import builds
    from modellab.knowledge import source
    saved_dataset(lab.data_dir, [("one.txt", 0, "Plain text.")], [("two.txt", 0, "More text.")])
    monkeypatch.setattr(source, "BUSY_RETRY_SECONDS", (0.01, 0.01, 0.01))
    for _ in range(2):
        assert builds._split_readers.acquire(blocking=False)
    released = []

    def release_one(seconds):
        if not released:
            builds._split_readers.release()
            released.append(True)

    monkeypatch.setattr(source.time, "sleep", release_one)
    try:
        response = preview(lab)
    finally:
        builds._split_readers.release()
    assert response.status_code == 200, response.text
    assert released


def test_a_preview_still_refused_after_its_waits_says_what_is_busy(lab, monkeypatch):
    from modellab.datasets import builds
    from modellab.knowledge import source
    saved_dataset(lab.data_dir, [("one.txt", 0, "Plain text.")], [("two.txt", 0, "More text.")])
    monkeypatch.setattr(source, "BUSY_RETRY_SECONDS", (0.01, 0.01))
    for _ in range(2):
        assert builds._split_readers.acquire(blocking=False)
    try:
        response = preview(lab)
    finally:
        builds._split_readers.release()
        builds._split_readers.release()
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "knowledge_read_busy"
    # Each try found both readers busy; they need not be the same two reads all along,
    # and a save (prepare) meets the same refusal, so the words claim neither.
    assert error["message"] == ("Both of the lab's dataset readers were still busy (with a search or a sample, "
                                "for example) after waiting 0.02 seconds.")
    assert error["hint"] == "Try again when they finish."


@pytest.mark.parametrize(("other", "parts", "expected"), [
    (0, [20, 2], 1), (0, [126, 2], 1), (0, [127, 2], 2), (2, [270, 30], 3),
    (0, [1001, 3], 8),  # 126 + 1 records; the last training record holds one row
    (124, [5, 5], 3), (126, [5, 5], 5), (0, [], 1),
])
def test_rows_per_record_is_the_smallest_that_keeps_the_source_within_its_records(other, parts, expected):
    from modellab.knowledge.source import rows_per_record

    assert rows_per_record(other, parts) == expected
    assert other + sum(-(-n // expected) for n in parts) <= 128
    if expected > 1:
        assert other + sum(-(-n // (expected - 1)) for n in parts) > 128


def test_rows_per_record_refuses_only_when_a_part_a_record_is_already_too_many():
    from modellab.errors import LabError
    from modellab.knowledge.source import rows_per_record

    assert rows_per_record(126, [5000, 300]) == 5000
    with pytest.raises(LabError) as caught:
        rows_per_record(127, [5, 5])
    assert caught.value.code == "knowledge_record_limit"


def _brute_rows_per_record(other, parts):
    """The smallest k for which the records fit, tried one k at a time; None when none does."""
    for k in range(1, max(parts, default=1) + 1):
        if other + sum(-(-n // k) for n in parts) <= 128:
            return k
    return None


def test_rows_per_record_agrees_with_trying_every_number_of_rows():
    import random

    from modellab.errors import LabError
    from modellab.knowledge.source import rows_per_record

    pick = random.Random(20261221)
    cases = [(other, parts) for other in (0, 1, 2, 126, 127, 128) for parts in ([1, 1], [127, 1], [128, 1], [64, 64])]
    for _ in range(1500):
        splits = pick.randint(0, 6)
        sizes = [pick.choice([1, 2, 3, 10, 127, 128, 129, 1000, 5000]) + pick.randint(0, 3) for _ in range(splits)]
        cases.append((pick.choice([0, 0, 2, 4, 60, 120, 124, 126, 128]), [n for size in sizes for n in (size, max(1, size // 9))]))
    for other, parts in cases:
        expected = _brute_rows_per_record(other, parts)
        if expected is None:
            with pytest.raises(LabError) as caught:
                rows_per_record(other, parts)
            assert caught.value.code == "knowledge_record_limit"
            assert other + len(parts) > 128  # refused only when a record for each part is already too many
        else:
            assert rows_per_record(other, parts) == expected, (other, parts)


def test_row_groups_follow_each_part_of_each_hub_split_and_number_its_rows():
    """`_expected_documents` against a plain reference, for Hub splits of very different sizes
    beside ordinary documents: a group never crosses a part or a split, every row is in one
    group, rows are numbered from 1 for each Hub split, the held-back rows after its training rows."""
    import random
    from types import SimpleNamespace

    from modellab.knowledge.source import _expected_documents, _row_plan, _Rows

    pick = random.Random(7)
    for _ in range(400):
        sources, files = [], []
        for position in range(pick.randint(1, 6)):
            if pick.random() < 0.5:
                train = pick.choice([1, 2, 9, 40, 270, 1800, 25000])
                val = 1 if train == 1 else max(1, train // pick.choice([3, 9, 50]))
                sources.append({"type": "hub", "label": f"split {position}"})
                files.append({"path": f"lab/s (default, {position})", "chars": 1, "source": position,
                              "stored_documents": {"train": train, "val": val}})
            else:
                sources.append({"type": "text", "label": f"note {position}"})
                files.append({"path": f"note {position}", "chars": 1, "source": position})
        info = SimpleNamespace(split_rule={"hub_unit": "row"}, files=files, sources=sources)
        other = sum(2 for item in files if "stored_documents" not in item)
        parts = [n for item in files if "stored_documents" in item for n in item["stored_documents"].values()]
        if not parts:
            assert _row_plan(info) is None
            continue
        k = _brute_rows_per_record(other, parts)
        if k is None:
            continue
        plan = _row_plan(info)
        assert plan.per_record == k
        total = 0
        for split in ("train", "val"):
            reference = []
            for item in files:
                if "stored_documents" not in item:
                    reference.append((item["path"], item["source"]))
                    continue
                stored = item["stored_documents"]
                low = 1 + (stored["train"] if split == "val" else 0)
                high = low + stored[split]
                reference.extend(_Rows(item["path"], item["source"], first, min(k, high - first)) for first in range(low, high, k))
            assert _expected_documents(info, split, plan) == reference
            total += len(reference)
        assert total <= 128
