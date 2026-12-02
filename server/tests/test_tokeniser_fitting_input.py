"""Saved fitting evidence comes from the exact input used by each native fitter."""

import hashlib
import json
import shutil
import threading
import time
from dataclasses import asdict, replace

import pytest

from modellab.datasets.sources import TextSource
from modellab.datasets.store import create_dataset, load_split
from modellab.errors import LabError
from modellab.tokenisers import fitting_input, store
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.word import WordTokeniser


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def wait(lab, identifier):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        info = store.get_tokeniser(lab.data_dir, identifier)
        if info.status != "training":
            return info
        time.sleep(0.02)
    pytest.fail("the tokeniser did not settle")


def fit(lab, dataset, kind, size=None):
    request = {"dataset_id": dataset.id, "type": kind}
    if size is not None:
        request["vocab_size"] = size
    reply = lab.client.post("/api/tokenisers", json=request)
    assert reply.status_code == 200, reply.text
    identifier = reply.json()["id"]
    directory = lab.data_dir / "tokenisers" / identifier
    return identifier, directory


def verify(lab, identifier, **extra):
    directory = lab.data_dir / "tokenisers" / identifier
    revision = digest((directory / "tokeniser.json").read_bytes())
    return lab.client.post(f"/api/tokenisers/{identifier}/fitting-input/verify",
                           json={"expected_revision": revision, **extra})


def authored(lab, *, private=False):
    return create_dataset(lab.data_dir, "Fitting notes", sources=[
        TextSource(type="text", title="Private authored document", text="Élan🌙 cat e\N{COMBINING ACUTE ACCENT}.\r\n" * 20),
        TextSource(type="text", title="Second note", text="Another cat. " * 20),
    ], private=private)


def legacy(lab, text):
    current = authored(lab)
    saved = replace(current, format_version=1, data_files=[], splits=None, train_chars=len(text))
    directory = lab.data_dir / "datasets" / saved.id
    (directory / "info.json").write_text(json.dumps(asdict(saved)), encoding="utf-8")
    (directory / "train.txt").write_bytes(text.encode("utf-8"))
    return saved, directory


@pytest.mark.parametrize(("kind", "size", "native"), [
    ("char", None, CharTokeniser.train),
    ("bpe", 270, lambda text: BPETokeniser.train(text, 270)),
    ("word", 20, lambda text: WordTokeniser.train(text, 20)),
])
def test_native_fit_and_reopen_bind_actual_training_text_and_rules(lab, kind, size, native):
    dataset = authored(lab)
    text = load_split(lab.data_dir, dataset.id, "train")
    identifier, directory = fit(lab, dataset, kind, size)
    assert wait(lab, identifier).status == "ready"
    assert store.load_tokeniser(lab.data_dir, identifier).to_json() == native(text).to_json()
    rules = (directory / "tokeniser.json").read_bytes()
    info = json.loads((directory / "info.json").read_bytes())
    receipt = info["fitting_input"]
    assert receipt["version"] == 1 and receipt["split"] == "train"
    assert receipt["algorithm"] == kind and receipt["dataset_id"] == dataset.id
    assert receipt["tokeniser_sha256"] == digest(rules)
    assert receipt["prefix"] == {"start": 0, "end": len(text), "utf8_bytes": len(text.encode()), "sha256": digest(text)}
    assert receipt["coverage"] == "full_split"
    assert receipt["origins"]["source_count"] == receipt["origins"]["document_count"] == 2
    reply = verify(lab, identifier)
    assert reply.status_code == 200, reply.text
    assert reply.json()["status"] == "verified"
    assert reply.json()["origins"]["status"] == "verified"
    assert lab.client.get(f"/api/tokenisers/{identifier}").json()["has_fitting_input"] is True
    assert "fitting_input" not in lab.client.get("/api/tokenisers").json()[0]
    assert (directory / "tokeniser.json").read_bytes() == rules


def test_exact_word_lookahead_and_same_id_changes(lab, monkeypatch):
    monkeypatch.setattr(store, "WORD_TRAIN_CHARS", 7)
    original = "é e\N{COMBINING ACUTE ACCENT}longword🌙 tails"
    dataset, path = legacy(lab, original)
    identifier, directory = fit(lab, dataset, "word", 20)
    receipt = json.loads((directory / "info.json").read_bytes())["fitting_input"]
    assert receipt["prefix"] == {"start": 0, "end": 7, "utf8_bytes": len(original[:7].encode()), "sha256": digest(original[:7])}
    assert receipt["word_boundary"]["last_complete_piece_end"] == 2
    assert receipt["word_boundary"]["scan_end"] == 8
    assert receipt["word_boundary"]["scan_sha256"] == digest(original[:8])
    assert verify(lab, identifier).json()["status"] == "verified"
    (path / "train.txt").write_bytes((original[:8] + "¶" + original[9:]).encode())
    assert verify(lab, identifier).json()["status"] == "verified"
    (path / "train.txt").write_bytes((original[:7] + " " + original[8:]).encode())
    assert verify(lab, identifier).json()["status"] == "changed"
    (path / "train.txt").unlink()
    assert verify(lab, identifier).json()["status"] == "unavailable"


def test_small_bpe_cap_uses_code_points_and_leaves_tail_out(lab, monkeypatch):
    monkeypatch.setattr(store, "BPE_TRAIN_CHARS", 8)
    original = "🌙éé\r\n🌙ééunused"
    dataset, path = legacy(lab, original)
    identifier, directory = fit(lab, dataset, "bpe", 268)
    assert wait(lab, identifier).status == "ready"
    receipt = json.loads((directory / "info.json").read_bytes())["fitting_input"]
    assert receipt["prefix"]["end"] == 8 and receipt["prefix"]["sha256"] == digest(original[:8])
    assert receipt["coverage"] == "capped_prefix"
    assert store.load_tokeniser(lab.data_dir, identifier).to_json() == BPETokeniser.train(original[:8], 268).to_json()
    (path / "train.txt").write_bytes((original[:8] + " entirely different tail").encode())
    assert verify(lab, identifier).json()["status"] == "verified"
    (path / "train.txt").write_bytes(("🌞" + original[1:]).encode())
    assert verify(lab, identifier).json()["status"] == "changed"


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_stopping_at_ready_publication_leaves_no_fit_record(lab, monkeypatch, kind):
    monkeypatch.setattr(store, "CHAR_IN_REQUEST_CHARS", 1)
    dataset = authored(lab)
    entered, release = threading.Event(), threading.Event()
    save = store._save_trained

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        return save(*args, **kwargs)

    monkeypatch.setattr(store, "_save_trained", held)
    identifier, directory = fit(lab, dataset, kind, 270 if kind == "bpe" else None)
    try:
        assert entered.wait(15)
        store.stop_training(lab.data_dir)
    finally:
        release.set()
    assert wait(lab, identifier).status == "failed"
    assert "fitting_input" not in json.loads((directory / "info.json").read_bytes())


def test_private_gate_and_bounded_legacy_metadata(lab):
    identifier, directory = fit(lab, authored(lab, private=True), "char")
    assert verify(lab, identifier).status_code == 403
    response = verify(lab, identifier, confirm_private=True)
    assert response.status_code == 200 and response.json()["status"] == "verified"
    assert "Private authored document" not in response.text and "Élan" not in response.text
    info_path = directory / "info.json"
    original = json.loads(info_path.read_bytes())
    assert "Private authored document" not in str(original["fitting_input"])
    info_path.write_bytes(info_path.read_bytes() + b" " * (64 * 1024))
    assert verify(lab, identifier, confirm_private=True).json()["status"] == "unavailable"
    original.pop("fitting_input")
    info_path.write_text(json.dumps(original), encoding="utf-8")
    assert verify(lab, identifier).json()["status"] == "legacy"


def test_prepared_mapping_and_same_id_text_change_remain_distinct(lab):
    dataset = authored(lab)
    identifier, _ = fit(lab, dataset, "char")
    folder = lab.data_dir / "datasets" / dataset.id
    path = folder / "info.json"
    metadata = json.loads(path.read_bytes())
    metadata["sources"][0]["label"] = "Reassigned source"
    metadata["val_chars"] += 2  # Held-back text is outside the fitting scope.
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert verify(lab, identifier).json()["origins"] == {"status": "changed"}

    replacement = create_dataset(lab.data_dir, "Changed prepared notes", sources=[
        TextSource(type="text", title="Reassigned source", text="Brass plates. " * 20),
        TextSource(type="text", title="Second note", text="Another cat. " * 20),
    ])
    other = lab.data_dir / "datasets" / replacement.id
    train_files = [entry for entry in replacement.data_files if entry["split"] == "train"]
    for entry in train_files:
        shutil.copyfile(other / entry["path"], folder / entry["path"])
    metadata["data_files"] = train_files + [entry for entry in metadata["data_files"] if entry["split"] != "train"]
    metadata["splits"]["train"] = replacement.splits["train"]
    metadata["train_chars"] = replacement.train_chars
    path.write_text(json.dumps(metadata), encoding="utf-8")
    assert verify(lab, identifier).json()["status"] == "changed"


def test_linked_fit_matches_native_text_and_reports_disconnection(lab, tmp_path):
    from test_data_locations import dataset as build_linked, location

    drive = tmp_path / "private_drive"
    registered = location(lab, drive)
    books = drive / "books"
    books.mkdir()
    (books / "first.txt").write_text("An orbital map. " * 30, encoding="utf-8")
    (books / "second.txt").write_text("Lunar map. " * 30, encoding="utf-8")
    linked = build_linked(lab, registered, "in_place")
    dataset = fitting_input.datasets.read_dataset(lab.data_dir, linked["id"])
    identifier, directory = fit(lab, dataset, "char")
    expected = load_split(lab.data_dir, dataset.id, "train")
    assert json.loads((directory / "info.json").read_bytes())["fitting_input"]["prefix"]["sha256"] == digest(expected)
    result = verify(lab, identifier).json()
    assert result["origins"] == {"status": "verified", "source_count": 1, "document_count": 2}
    drive.rename(tmp_path / "offline")
    result = verify(lab, identifier).json()
    assert result["status"] == "unavailable" and result["reason"] == "dataset_offline"


def test_verified_read_rechecks_the_data_file_after_child_returns(lab, monkeypatch):
    dataset, directory = legacy(lab, "Bound text\r\n")
    identifier, _ = fit(lab, dataset, "char")
    run = fitting_input.builds.read_split_in_child

    def replace_after_read(*args, **kwargs):
        result = run(*args, **kwargs)
        path = directory / "train.txt"
        new = directory / ".train-replacement"
        new.write_bytes(path.read_bytes())
        new.replace(path)
        return result

    monkeypatch.setattr(fitting_input.builds, "read_split_in_child", replace_after_read)
    assert verify(lab, identifier).json()["status"] == "unavailable"


def test_physical_budget_is_checked_before_parquet_decode(lab, monkeypatch):
    dataset = authored(lab)
    monkeypatch.setattr(fitting_input, "MAX_PHYSICAL_BYTES", 1)
    monkeypatch.setattr(fitting_input.export_read, "checked_parquet",
                        lambda *args, **kwargs: pytest.fail("an oversized file reached Arrow"))
    with pytest.raises(LabError) as refusal:
        fitting_input.capture(lab.data_dir, dataset, "char", None, bounded=True)
    assert refusal.value.code == "fit_read_limit"


def test_rule_change_is_unavailable_and_reset_removes_record(lab):
    from test_reset_data import reset

    identifier, directory = fit(lab, authored(lab), "char")
    rules = directory / "tokeniser.json"
    rules.write_bytes(rules.read_bytes() + b" ")
    assert verify(lab, identifier).json()["reason"] == "rules_changed"
    assert reset(lab).status_code == 200
    assert not (directory / "info.json").exists()


def test_partial_and_non_integer_record_versions_are_unavailable(lab):
    identifier, directory = fit(lab, authored(lab), "char")
    path = directory / "info.json"
    original = path.read_bytes()
    for field in ("version", "algorithm_version", "split", "prefix.start"):
        for bad in (None, True, 1.0 if field != "prefix.start" else 0.0):
            metadata = json.loads(original)
            record = metadata["fitting_input"]
            target, key = (record["prefix"], "start") if field == "prefix.start" else (record, field)
            if bad is None:
                del target[key]
            else:
                target[key] = bad
            path.write_text(json.dumps(metadata), encoding="utf-8")
            response = verify(lab, identifier)
            assert response.json()["status"] == "unavailable", (field, bad, response.json())
