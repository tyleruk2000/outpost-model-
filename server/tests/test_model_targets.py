"""Real saved GPT inputs, native batch samples and evidence rules."""

import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab.datasets import encoded, store as datasets
from modellab.datasets.shards import EpochOrder
from modellab.tokenisers.store import tokeniser_from_bytes
from modellab.training.loop import get_batch
from modellab.training.runs import RunStore

READ = "/api/model-targets/read"
AUTHORED = ("ab " * 50 + "🌙" * 8, "cab " * 50 + "燕" * 8)


def make_run(lab, *, kind="char", private=False, config=None, texts=AUTHORED, timeout=None):
    data = lab.client.post("/api/datasets", json={
        "name": "Authored stream",
        "private": private,
        "sources": [{"type": "text", "title": f"Field note {index}", "text": text}
                    for index, text in enumerate(texts)],
    })
    assert data.status_code == 200 and data.json()["status"] == "ready", data.text
    dataset = data.json()
    fitted = lab.client.post("/api/tokenisers", json={
        "dataset_id": dataset["id"], "type": kind, **({"vocab_size": 270} if kind == "bpe" else {}),
    })
    assert fitted.status_code == 200, fitted.text
    tokeniser = fitted.json()
    deadline = time.monotonic() + 20
    while tokeniser["status"] == "training" and time.monotonic() < deadline:
        time.sleep(0.02)
        tokeniser = lab.client.get(f"/api/tokenisers/{tokeniser['id']}").json()
    assert tokeniser["status"] == "ready", tokeniser
    run_id = train_to_completion(lab, {
        **TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"],
        "n_layer": 1, "n_embd": 16, "block_size": 32, "batch_size": 6, "steps": 3,
        "seed": 91, "checkpoint_interval": 3, "snapshot_interval": 2, "eval_interval": 3,
        "save_initial": True, **(config or {}),
    }, timeout=timeout)
    return run_id, dataset["id"], tokeniser["id"]


def source(lab, run_id, step=0, *, consent=True):
    manifest = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": step, "confirm_private": consent})
    assert manifest.status_code == 200, manifest.text
    return {"run_id": run_id, "step": step, "expected_revision": manifest.json()["revision"],
            "confirm_private": consent}


def saved(lab, run_id, step):
    path = RunStore(lab.data_dir).checkpoint_path(run_id, step)
    return path, torch.load(path, weights_only=True, map_location="cpu")


def read(lab, pinned, mode, split="train", **options):
    return lab.client.post(READ, json={"source": pinned, "selection": {"mode": mode, "split": split, **options}})


def value(response):
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    assert response.headers["Cache-Control"] == "no-store"


def native_source(lab, run_id, dataset_id, tokeniser_id, split="train"):
    location = RunStore(lab.data_dir).get(run_id, measure=False).config.get("token_location_id", "local")
    native = encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, split, location_id=location)
    try:
        return native.tensor()
    finally:
        native.close()


def test_random_next_batch_is_a_paged_sample_of_the_native_saved_batch(lab, monkeypatch):
    run_id, dataset, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    path, initial = saved(lab, run_id, 0)
    ids = native_source(lab, run_id, dataset, tokeniser)
    generator = torch.Generator().set_state(initial["batch_rng"])
    starts = torch.randint(0, len(ids) - 32, (6,), generator=torch.Generator().set_state(initial["batch_rng"]))
    x, y = get_batch(ids, 6, 32, generator)
    global_rng = torch.get_rng_state().clone()
    file_digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def forbidden(*args, **kwargs):
        pytest.fail("input-only read materialised saved model or optimiser tensors")

    monkeypatch.setattr(torch, "load", forbidden)
    sample = value(read(lab, pinned, "next_batch", row=4, column=24))
    assert sample["source"]["revision"] == pinned["expected_revision"]
    assert sample["saved_shape"] == [6, 32]
    assert sample["shown_shape"] == [2, 8]
    assert sample["next_batch"] == {"status": "reproduced", "update": 1, "sampling": "random", "epoch": None,
                                    "reason": None}
    for row_index, row in enumerate(sample["rows"], 4):
        assert (row["batch_row"], row["stream_start"], row["column"]) == (row_index, starts[row_index].item(), 24)
        assert row["inputs"] == x[row_index, 24:].tolist()
        assert row["targets"] == y[row_index, 24:].tolist()
        assert row["targets"][:-1] == row["inputs"][1:]
        assert row["ids"] == row["inputs"] + [row["targets"][-1]]
        assert row["targets"][-1] == ids[starts[row_index] + 32].item()
    assert sample["mask"]["enabled"] is True
    assert sample["mask"]["input_positions"] == 32
    assert sample["mask"]["visible_counts"] == list(range(25, 33))
    assert sample["mask"]["cells"][0] == [True] + [False] * 7
    assert torch.equal(torch.get_rng_state(), global_rng)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == file_digest
    assert "batch_rng" not in json.dumps(sample)


def test_epoch_rollover_at_a_saved_checkpoint_and_the_disabled_mask(lab):
    run_id, dataset, tokeniser = make_run(lab, config={
        "sampling": "epochs", "checkpoint_interval": 1, "use_causal_mask": False,
    })
    ids = native_source(lab, run_id, dataset, tokeniser)
    epochs = EpochOrder(len(ids), 32, 6, 91)
    assert epochs.steps_per_epoch == 1
    pinned = source(lab, run_id, 1)
    observed = value(read(lab, pinned, "next_batch", row=0, column=0))

    offsets = epochs.starts(2)
    x, y = get_batch(ids, 6, 32, torch.Generator(), offsets)
    assert observed["next_batch"]["epoch"] == 2
    assert observed["next_batch"]["update"] == 2
    assert [row["stream_start"] for row in observed["rows"]] == offsets[:4].tolist()
    assert [row["inputs"] for row in observed["rows"]] == x[:4, :24].tolist()
    assert [row["targets"] for row in observed["rows"]] == y[:4, :24].tolist()
    assert observed["mask"]["enabled"] is False
    assert observed["mask"]["visible_counts"] == [32] * 24
    assert observed["mask"]["cells"][0] == [True] * 24


def test_weights_only_and_final_saves_can_read_verified_windows(lab):
    run_id, dataset, tokeniser = make_run(lab)
    ids = native_source(lab, run_id, dataset, tokeniser)
    for step, reason in [(2, "weights_only"), (3, "no_scheduled_update")]:
        pinned = source(lab, run_id, step)
        unavailable = value(read(lab, pinned, "next_batch"))
        assert unavailable["next_batch"]["status"] == "unavailable"
        assert unavailable["next_batch"]["reason"] == reason
        assert unavailable["rows"] == []

        selected = value(read(lab, pinned, "stream_window", start=len(ids) - 7, width=6))
        assert selected["shown_shape"] == [1, 6]
        assert selected["next_batch"]["status"] == "not_requested"
        row, = selected["rows"]
        assert row["batch_row"] is None
        assert row["stream_start"] == len(ids) - 7
        assert row["inputs"] == ids[-7:-1].tolist()
        assert row["targets"] == ids[-6:].tolist()
        assert selected["excerpt"] is None


def test_excerpt_has_real_text_and_stream_validation_shows_unknowns(lab):
    run_id, dataset, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    prepared = datasets.load_split(lab.data_dir, dataset, "train")
    separator = prepared.index("\n\n")
    excerpt = value(read(lab, pinned, "excerpt", start=separator - 1, count=5, width=4))
    assert excerpt["dataset"]["split_text_match"] is True
    assert excerpt["excerpt"]["text"] == prepared[separator - 1:separator + 4]
    assert excerpt["excerpt"]["start"] == separator - 1
    assert "separator" in [segment["kind"] for segment in excerpt["excerpt"]["origins"]]
    assert excerpt["rows"][0]["stream_start"] is None

    plain = value(read(lab, pinned, "excerpt", start=0, count=10, width=9))
    assert plain["excerpt"]["original"]["text"] == AUTHORED[0][:10]
    held = datasets.load_split(lab.data_dir, dataset, "val")
    offset = held.index("🌙")
    result = value(read(lab, pinned, "stream_window", "val", start=offset, width=4))
    row, = result["rows"]
    assert row["inputs"] == [0] * 4
    assert all(piece["kind"] == "unknown" for piece in row["pieces"])
    assert row["decoded_text"] == "�" * 5
    assert "🌙" not in json.dumps(result, ensure_ascii=False)
    native = native_source(lab, run_id, dataset, tokeniser, "val")
    x, y = get_batch(native, 1, 4, torch.Generator(), torch.tensor([offset]))
    assert row["inputs"] == x[0].tolist() and row["targets"] == y[0].tolist()


def test_chosen_bpe_excerpt_boundary_is_independent_of_actual_stream(lab):
    run_id, dataset, tokeniser = make_run(lab, kind="bpe", texts=("ab " * 500, "ab " * 300 + "🌙é" * 10))
    pinned = source(lab, run_id)
    _, initial = saved(lab, run_id, 0)
    codec = tokeniser_from_bytes(initial["tokeniser_bytes"])
    actual = native_source(lab, run_id, dataset, tokeniser)
    assert codec.token_text(int(actual[0])) == "ab"

    excerpt = value(read(lab, pinned, "excerpt", start=1, count=15, width=4))
    window = value(read(lab, pinned, "stream_window", start=0, width=4))
    assert excerpt["rows"][0]["ids"] == codec.encode(excerpt["excerpt"]["text"])[:5]
    assert excerpt["rows"][0]["ids"][0] == ord("b")
    assert window["rows"][0]["ids"] == actual[:5].tolist()
    assert window["rows"][0]["ids"] != excerpt["rows"][0]["ids"]
    assert window["rows"][0]["decoded_text"] == codec.decode(actual[:5].tolist())
    x, y = get_batch(actual, 1, 4, torch.Generator(), torch.tensor([0]))
    assert window["rows"][0]["inputs"] == x[0].tolist()
    assert window["rows"][0]["targets"] == y[0].tolist()

    val = native_source(lab, run_id, dataset, tokeniser, "val")
    start = val.tolist().index(0x9F)  # second byte of the authored moon
    fragment = value(read(lab, pinned, "stream_window", "val", start=start, width=1))
    piece = fragment["rows"][0]["pieces"][0]
    assert piece == {"id": 0x9F, "kind": "partial_utf8", "text": "�", "bytes_hex": "9f"}


def test_current_privacy_is_checked_before_dataset_data_even_for_a_public_run(lab, monkeypatch):
    run_id, dataset_id, _ = make_run(lab)
    pinned = source(lab, run_id, consent=False)
    info = datasets.read_dataset(lab.data_dir, dataset_id)
    datasets._write_json(lab.data_dir / "datasets" / dataset_id / "info.json", asdict(replace(info, private=True)))
    from modellab.datasets import linked

    def unexpected(*args, **kwargs):
        pytest.fail("opened data before consent")

    with monkeypatch.context() as guard:
        guard.setattr(datasets, "split_source", unexpected)
        guard.setattr(linked, "check_originals", unexpected)
        response = read(lab, pinned, "excerpt")
        error(response, 403, "private_target_dataset")
        assert "Authored stream" not in response.text
    explicit = lab.client.post(READ, json={
        "source": pinned, "selection": {"mode": "excerpt", "split": "train"}, "confirm_current_private": True,
    })
    assert value(explicit)["excerpt"]["text"].startswith("ab ab")


def test_recorded_private_run_refuses_before_archive_and_shares_unchanged_consent(lab, monkeypatch):
    from modellab.inspect import checkpoint

    run_id, _, _ = make_run(lab, private=True)
    pinned = source(lab, run_id)

    def unexpected(*args, **kwargs):
        pytest.fail("opened a private saved payload")

    with monkeypatch.context() as guard:
        guard.setattr(checkpoint, "_bytes", unexpected)
        error(read(lab, {**pinned, "confirm_private": False}, "excerpt"), 403, "private_training_data")
    assert value(read(lab, pinned, "excerpt"))["excerpt"]["text"].startswith("ab ab")


def test_current_privacy_and_identity_are_rechecked_after_reading(lab, monkeypatch):
    from modellab.inspect import model_targets

    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id, consent=False)
    read_prepared = model_targets.read_prepared

    def changed(data_dir, info, *args, **kwargs):
        prepared = read_prepared(data_dir, info, *args, **kwargs)
        path = lab.data_dir / "datasets" / dataset / "info.json"
        datasets._write_json(path, asdict(replace(info, private=True)))
        return prepared

    monkeypatch.setattr(model_targets, "read_prepared", changed)
    monkeypatch.setattr(model_targets, "retained_original",
                        lambda *args, **kwargs: pytest.fail("opened an original after current consent changed"))
    refused = read(lab, pinned, "excerpt")
    error(refused, 403, "private_target_dataset")
    assert "ab ab" not in refused.text


def test_split_and_actual_sampler_allocation_are_bounded_before_source_reads(lab, monkeypatch):
    from modellab.inspect import model_targets

    run_id, _, _ = make_run(lab)
    pinned = source(lab, run_id)

    def unexpected(*args, **kwargs):
        pytest.fail("read data or restored a generator before checking its size")

    monkeypatch.setattr(model_targets, "read_prepared", unexpected)
    monkeypatch.setattr(model_targets, "_batch_generator", unexpected)
    monkeypatch.setattr(model_targets, "MAX_RANDOM_STARTS", 5)
    error(read(lab, pinned, "next_batch"), 413, "target_read_budget")
    monkeypatch.setattr(model_targets, "MAX_IDS", 2)
    error(read(lab, pinned, "stream_window"), 413, "target_read_budget")
    error(read(lab, pinned, "excerpt", count=257), 422, "invalid_request")
    error(read(lab, pinned, "next_batch", "val"), 422, "invalid_request")


@pytest.mark.parametrize("size", [1, 16 * 1024 + 1])
def test_malformed_or_oversized_native_rng_cannot_claim_a_next_batch(lab, monkeypatch, size):
    from modellab.inspect import model_targets

    run_id, _, _ = make_run(lab)
    path, payload = saved(lab, run_id, 0)
    payload["batch_rng"] = torch.zeros(size, dtype=torch.uint8)
    torch.save(payload, path)
    pinned = source(lab, run_id)

    def unexpected(*args, **kwargs):
        pytest.fail("read dataset before ruling out invalid saved state")

    monkeypatch.setattr(model_targets, "read_prepared", unexpected)
    reply = value(read(lab, pinned, "next_batch"))
    assert reply["next_batch"]["status"] == "unavailable"
    assert reply["next_batch"]["reason"] == "invalid_batch_state"


def test_a_changed_current_excerpt_is_labelled_and_cannot_substitute_for_the_stream(lab):
    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    info = datasets.read_dataset(lab.data_dir, dataset)
    path = lab.data_dir / "datasets" / dataset
    held = "As read today"
    (path / "train.txt").write_text(held, encoding="utf-8")
    (path / "val.txt").touch()
    datasets._write_json(path / "info.json", asdict(replace(info, format_version=1, data_files=[], fingerprint=None,
                                                          train_chars=len(held), val_chars=0)))
    excerpt = value(read(lab, pinned, "excerpt", start=len(held) - 1))
    assert excerpt["excerpt"]["text"] == held[-1]
    assert excerpt["dataset"]["current_fingerprint"] is None
    assert excerpt["dataset"]["split_text_match"] is False
    assert excerpt["shown_shape"] == [0, 0]
    assert excerpt["rows"] == []
    assert excerpt["excerpt"]["origins"] == []
    error(read(lab, pinned, "stream_window"), 409, "input_evidence_mismatch")


def test_changed_ids_cannot_pass_by_replacing_only_the_shard_checksum(lab):
    run_id, dataset, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    folder = encoded.shard_folder(lab.data_dir, dataset, tokeniser)
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text())
    entry = record["splits"]["train"]["shards"][0]
    shard = folder / entry["file"]
    old = shard.read_bytes()
    raw = (b"\x00\x00" if old[:2] != b"\x00\x00" else b"\x01\x00") + old[2:]
    shard.write_bytes(raw)
    entry["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest.write_text(json.dumps(record), encoding="utf-8")
    result = read(lab, pinned, "stream_window")
    error(result, 409, "input_evidence_mismatch")
    assert not result.json().get("rows")


def test_named_token_location_disconnect_is_unavailable_without_reencoding(lab, tmp_path):
    from test_data_locations import location

    drive = tmp_path / "named-drive"
    place = location(lab, drive)
    run_id, _, _ = make_run(lab, config={"token_location_id": place})
    pinned = source(lab, run_id)
    assert value(read(lab, pinned, "stream_window"))["rows"]
    drive.rename(tmp_path / "disconnected")
    error(read(lab, pinned, "stream_window"), 409, "location_offline")


def test_shards_cannot_be_rebuilt_and_exact_revision_cannot_change(lab, monkeypatch):
    run_id, dataset_id, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    shard = next(encoded.shard_folder(lab.data_dir, dataset_id, tokeniser).glob("train-*.bin"))
    shard.unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("tried to encode a new token cache")

    monkeypatch.setattr(encoded, "token_source", forbidden)
    error(read(lab, pinned, "stream_window"), 409, "token_files_unavailable")
    assert not shard.exists()

    path, _ = saved(lab, run_id, 0)
    substitute = Path(path).with_suffix(".replacement")
    substitute.write_bytes(path.read_bytes())
    os.replace(substitute, path)
    error(read(lab, pinned, "excerpt"), 409, "checkpoint_changed")


@pytest.mark.parametrize("declare_change", [True, False])
def test_private_changed_split_needs_current_consent_even_with_the_old_fingerprint(lab, monkeypatch, declare_change):
    from modellab.datasets import linked
    from modellab.inspect import model_targets

    run_id, dataset, _ = make_run(lab, private=True)
    pinned = source(lab, run_id)
    old = datasets.read_dataset(lab.data_dir, dataset)
    changed = "Changed private records. " * 18
    new = lab.client.post("/api/datasets", json={
        "name": "Authored replacement", "private": True,
        "sources": [{"type": "text", "title": "Authored replacement", "text": changed}],
    }).json()
    new_dir = lab.data_dir / "datasets" / new["id"]
    directory = lab.data_dir / "datasets" / dataset
    for entry in new["data_files"]:
        path = entry["path"]
        (directory / path).write_bytes((new_dir / path).read_bytes())
    datasets._write_json(directory / "info.json", asdict(replace(
        old, data_files=new["data_files"], train_chars=new["train_chars"], val_chars=new["val_chars"],
        splits=new["splits"] if declare_change else old.splits,
    )))

    def unexpected(*args, **kwargs):
        raise AssertionError("opened private input without confirming the changed split")

    with monkeypatch.context() as guard:
        if declare_change:
            guard.setattr(model_targets, "read_prepared", unexpected)
        guard.setattr(model_targets, "retained_original", unexpected)
        guard.setattr(linked, "check_originals", unexpected)
        refused = read(lab, pinned, "excerpt")
        error(refused, 403, "private_target_dataset")
        assert "Changed private records" not in refused.text
    confirmed = lab.client.post(READ, json={
        "source": pinned, "selection": {"mode": "excerpt", "split": "train"}, "confirm_current_private": True,
    })
    observed = value(confirmed)
    assert observed["excerpt"]["text"].startswith("Changed private records.")
    assert observed["dataset"]["split_text_match"] is False


@pytest.mark.parametrize("during_read", [False, True])
def test_target_catalogue_cap_precedes_json_parse_and_applies_to_rechecks(lab, monkeypatch, during_read):
    from modellab.datasets import linked
    from modellab.inspect import model_targets

    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    path = lab.data_dir / "datasets" / dataset / "info.json"
    marker = "oversized-target-catalogue-marker"
    monkeypatch.setattr(model_targets, "MAX_CATALOGUE_BYTES", path.stat().st_size + 32, raising=False)
    raw = json.loads(path.read_text())
    read_prepared = model_targets.read_prepared
    real_loads = json.loads

    def replace_catalogue():
        path.write_text(json.dumps({**raw, "preview": marker * 1000}))

    def scan(*args, **kwargs):
        result = read_prepared(*args, **kwargs)
        replace_catalogue()
        return result

    def checked_loads(value, *args, **kwargs):
        found = marker.encode() in value if isinstance(value, (bytes, bytearray)) else marker in value
        if found:
            raise AssertionError("parsed the oversized catalogue")
        return real_loads(value, *args, **kwargs)

    def unexpected(*args, **kwargs):
        raise AssertionError("opened input data after the catalogue exceeded its limit")

    monkeypatch.setattr(json, "loads", checked_loads)
    monkeypatch.setattr(model_targets, "retained_original", unexpected)
    if during_read:
        monkeypatch.setattr(model_targets, "read_prepared", scan)
    else:
        replace_catalogue()
        monkeypatch.setattr(model_targets, "read_prepared", unexpected)
        monkeypatch.setattr(linked, "check_originals", unexpected)
    error(read(lab, pinned, "excerpt"), 413, "dataset_metadata_too_large")
    # Other callers keep the ordinary catalogue reader and its previous contract.
    monkeypatch.setattr(json, "loads", real_loads)
    assert datasets.read_dataset(lab.data_dir, dataset).preview == marker * 1000


@pytest.mark.parametrize("flattened", [True, False])
def test_converted_excerpt_reports_only_recovered_document_associations(lab, flattened):
    from test_records import make_old_form

    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    _, payload = saved(lab, run_id, 0)
    tok = tokeniser_from_bytes(payload["tokeniser_bytes"])
    make_old_form(lab, dataset)
    directory = lab.data_dir / "datasets" / dataset
    prepared = (directory / "train.txt").read_text(encoding="utf-8")
    start = prepared.index("\n\n") + 2
    if flattened:
        record = datasets.read_dataset(lab.data_dir, dataset)
        record.files[0]["chars"] -= 1
        datasets._write_json(directory / "info.json", asdict(record))
    converted = lab.client.post(f"/api/datasets/{dataset}/convert")
    assert converted.is_success, converted.text

    result = value(read(lab, pinned, "excerpt", start=start, count=8, width=7))
    text = prepared[start:start + 8]
    assert result["excerpt"]["text"] == text
    assert result["rows"][0]["ids"] == tok.encode(text)
    if flattened:
        assert result["excerpt"]["origins"] == []
        assert result["excerpt"]["original"] is None
    else:
        origin, = result["excerpt"]["origins"]
        assert (origin["source_index"], origin["document_index"], origin["document_start"]) == (1, 1, 0)


@pytest.mark.parametrize(("cap", "limit"), [("MAX_PARQUET_PART_BYTES", 16), ("MAX_PARQUET_ROWS", 1)])
def test_target_parquet_limits_reject_before_materialising_values(lab, monkeypatch, cap, limit):
    from modellab.datasets import export_read
    from modellab.errors import LabError
    from modellab.inspect import model_target_text

    _, dataset, _ = make_run(lab)
    info = datasets.read_dataset(lab.data_dir, dataset)
    desc = datasets.split_source(lab.data_dir, info, "train", stored=True)
    monkeypatch.setattr(model_target_text, cap, limit, raising=False)
    real_check = export_read.checked_parquet

    class NoValues:
        def __init__(self, table):
            self.metadata = table.metadata
            self.num_row_groups = table.num_row_groups

        def iter_batches(self, *args, **kwargs):
            pytest.fail("decoded values before admitting the saved Parquet file")

    monkeypatch.setattr(export_read, "checked_parquet", lambda *a, **kw: NoValues(real_check(*a, **kw)))
    with pytest.raises(LabError) as refused:
        list(model_target_text._record_pieces(desc))
    assert refused.value.code == "target_read_budget"


def test_parquet_is_decoded_from_the_same_immutable_bytes_used_for_its_receipt(lab, monkeypatch):
    from modellab.datasets import export_read
    from modellab.inspect import model_target_text

    _, dataset, _ = make_run(lab)
    info = datasets.read_dataset(lab.data_dir, dataset)
    desc = datasets.split_source(lab.data_dir, info, "train", stored=True)
    path = lab.data_dir / "datasets" / dataset / desc["files"][0]["path"]
    expected = datasets.load_split(lab.data_dir, dataset, "train")
    real_check = export_read.checked_parquet

    def overwrite_while_decoding(*args, **kwargs):
        path.write_bytes(b"!" * path.stat().st_size)
        return real_check(*args, **kwargs)

    monkeypatch.setattr(export_read, "checked_parquet", overwrite_while_decoding)
    assert "".join(piece for piece, _ in model_target_text._record_pieces(desc)) == expected


def test_logical_size_is_checked_before_encoding_an_oversized_piece(tmp_path, monkeypatch):
    from modellab.errors import LabError
    from modellab.inspect import model_target_text

    class ExcessText(str):
        def encode(self, *args, **kwargs):
            pytest.fail("encoded a text piece already known to exceed the budget")

    monkeypatch.setattr(model_target_text, "MAX_TEXT_BYTES", 10)
    # Use a true generator because the split worker closes its input explicitly.
    def pieces(_):
        yield ExcessText("a" * 11), None

    monkeypatch.setattr(model_target_text, "_record_pieces", pieces)
    with pytest.raises(LabError) as refused:
        model_target_text._read_prepared([], tmp_path, None, source={"files": []}, start=0, count=0)
    assert refused.value.code == "target_read_budget"


def test_busy_targets_request_refuses_before_dispatching_a_worker(lab, monkeypatch):
    from modellab.inspect import checkpoint, model_target_routes

    run_id, _, _ = make_run(lab)
    pinned = source(lab, run_id)

    async def forbidden(*args, **kwargs):
        raise AssertionError("queued a worker before refusing the read")

    monkeypatch.setattr(model_target_routes, "run_in_threadpool", forbidden)
    with checkpoint.admission():
        error(read(lab, pinned, "excerpt"), 409, "model_state_busy")


def test_bounded_catalogue_refuses_a_link_even_to_a_parseable_record(lab, tmp_path):
    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    path = lab.data_dir / "datasets" / dataset / "info.json"
    target = tmp_path / "fixture-catalogue.json"
    path.rename(target)
    path.symlink_to(target)
    assert datasets.read_dataset(lab.data_dir, dataset).id == dataset
    error(read(lab, pinned, "excerpt"), 409, "dataset_unreadable")


def test_expanded_column_bound_does_not_rely_on_the_group_total(monkeypatch):
    from types import SimpleNamespace

    from modellab.datasets import records
    from modellab.errors import LabError
    from modellab.inspect import model_target_text

    names = records.record_schema().names
    metadata = SimpleNamespace(num_rows=1, num_columns=len(names), num_row_groups=1)
    group = SimpleNamespace(num_rows=1, num_columns=len(names), total_byte_size=8)
    group.column = lambda index: SimpleNamespace(total_uncompressed_size=32 if names[index] == "text" else 8)
    metadata.row_group = lambda _: group
    monkeypatch.setattr(model_target_text, "MAX_PARQUET_PART_BYTES", 16)
    with pytest.raises(LabError) as refused:
        model_target_text._admit_parquet(metadata, expected_rows=1)
    assert refused.value.code == "target_read_budget"
