"""The shared input fingerprint describes the exact text and the ordered, opened IDs."""

import hashlib

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("chunks", [
    [np.array([1, 256], dtype=">u2")],
    [np.array([1], dtype="<u4"), torch.tensor([256], dtype=torch.int64)],
    [[1, 256]],
    [1, 256],
])
def test_token_digest_is_unsigned_little_endian_32_bit_without_header(chunks):
    from modellab.datasets.input_evidence import token_id_sha256

    assert token_id_sha256(chunks) == hashlib.sha256(bytes.fromhex("01 00 00 00 00 01 00 00")).hexdigest()


@pytest.mark.parametrize("values", [[-1], [2**32], [1.5], [True], [1, True]])
def test_invalid_tokens_cannot_wrap_or_be_rounded(values):
    from modellab.datasets.input_evidence import token_id_sha256
    from modellab.errors import LabError

    with pytest.raises(LabError):
        token_id_sha256([values])


@pytest.mark.parametrize("wrong", ["split", "tokeniser", "location"])
def test_capture_checks_the_open_readers_identity(lab, tmp_path, wrong):
    from test_locations import add
    from test_runs_api import sample_config
    from modellab.datasets.encoded import token_source
    from modellab.datasets.input_evidence import capture_evidence
    from modellab.errors import LabError
    from modellab.tokenisers.store import read_ready_tokeniser

    config = sample_config(lab)
    dataset, tid = config["dataset_id"], config["tokeniser_id"]
    ready = read_ready_tokeniser(lab.data_dir, tid)
    other = (lab.client.post("/api/tokenisers", json={"dataset_id": dataset, "type": "char"}).json()["id"]
             if wrong == "tokeniser" else tid)
    place = add(lab, tmp_path / "tokens") if wrong == "location" else "local"
    train = token_source(lab.data_dir, dataset, other, "val" if wrong == "split" else "train", location_id=place)
    val = token_source(lab.data_dir, dataset, tid, "val")
    try:
        with pytest.raises(LabError, match="reader"):
            capture_evidence(lab.data_dir, config, ready.raw, train, val)
    finally:
        train.close()
        val.close()


def test_encoder_uses_the_frozen_tokeniser_during_replace_and_restore(lab, monkeypatch):
    from test_runs_api import sample_config
    from modellab.datasets import store
    from modellab.tokenisers.char import CharTokeniser
    from modellab.training import worker
    import json

    config = sample_config(lab)
    path = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
    original = path.read_bytes()
    alphabet = json.loads(original)["chars"]
    replacement = CharTokeniser(list(reversed(alphabet)))
    real_open = worker.token_source

    def during_replace(*args, **kwargs):
        path.write_text(json.dumps(replacement.to_json()))
        try:
            return real_open(*args, **kwargs)
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(worker, "token_source", during_replace)
    inputs = worker.prepare_inputs(lab.data_dir, config)
    try:
        assert inputs.tokeniser_bytes == original
        for split, ids in (("train", inputs.train_ids), ("val", inputs.val_ids)):
            text = store.load_split(lab.data_dir, config["dataset_id"], split)
            expected = inputs.tokeniser.encode(text)
            assert replacement.encode(text) != expected and ids.tensor().tolist() == expected
    finally:
        inputs.close()


def test_capture_reads_actual_ids_in_cancellable_bounded_chunks(lab, monkeypatch):
    from test_runs_api import sample_config
    from modellab.datasets import input_evidence
    from modellab.datasets.encoded import EncodeStopped
    from modellab.datasets.shards import TokenSource
    from modellab.tokenisers.store import read_ready_tokeniser

    config = sample_config(lab)
    ready = read_ready_tokeniser(lab.data_dir, config["tokeniser_id"])
    train = TokenSource.from_ids(list(range(14)), 32)
    val = torch.tensor([1, 2])
    reads = []
    actual = train.read

    def observe(start, stop):
        reads.append((start, stop))
        return actual(start, stop)

    monkeypatch.setattr(input_evidence, "CHUNK_IDS", 4)
    monkeypatch.setattr(train, "read", observe)
    with pytest.raises(EncodeStopped):
        input_evidence.capture_evidence(lab.data_dir, config, ready.raw, train, val, should_stop=lambda: bool(reads))
    assert reads == [(0, 4)]
    reads.clear()
    evidence = input_evidence.capture_evidence(lab.data_dir, config, ready.raw, train, val)
    assert reads == [(0, 4), (4, 8), (8, 12), (12, 14)]
    assert evidence["splits"]["train"]["tokens"] == 14
    assert evidence["splits"]["train"]["ids_sha256"] == hashlib.sha256(np.arange(14, dtype="<u4").tobytes()).hexdigest()
    assert evidence["splits"]["val"]["ids_sha256"] == hashlib.sha256(bytes.fromhex("01 00 00 00 02 00 00 00")).hexdigest()


@pytest.mark.parametrize("split", ["train", "val"])
def test_capture_refuses_ids_outside_the_frozen_vocabulary_in_either_split(lab, split):
    from test_runs_api import sample_config
    from modellab.datasets.input_evidence import capture_evidence
    from modellab.datasets.shards import TokenSource
    from modellab.errors import LabError
    from modellab.tokenisers.store import read_ready_tokeniser

    config = sample_config(lab)
    ready = read_ready_tokeniser(lab.data_dir, config["tokeniser_id"])
    size = ready.tokeniser.vocab_size
    train = TokenSource.from_ids([0, size if split == "train" else size - 1], size)
    val = torch.tensor([size if split == "val" else size - 1])
    with pytest.raises(LabError, match="vocabulary") as caught:
        capture_evidence(lab.data_dir, config, ready.raw, train, val)
    assert caught.value.code == "input_evidence_mismatch"
    assert split in caught.value.message and caught.value.hint


@pytest.mark.parametrize("mapped", [True, False])
def test_checksum_uses_open_ids_when_original_shard_name_is_restored(lab, monkeypatch, mapped):
    from contextlib import closing
    from test_runs_api import sample_config
    from modellab.datasets import encoded, shards
    from modellab.datasets.input_evidence import capture_evidence
    from modellab.errors import LabError
    from modellab.tokenisers.store import read_ready_tokeniser

    config = sample_config(lab)
    did, tid = config["dataset_id"], config["tokeniser_id"]
    ready = read_ready_tokeniser(lab.data_dir, tid)
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0 if mapped else 2**30)
    encoded.token_source(lab.data_dir, did, tid, "val").close()
    folder = encoded.shard_folder(lab.data_dir, did, tid)
    path = folder / "validation-00000.bin"
    original = path.read_bytes()
    replacement_id = (int.from_bytes(original[:2], "little") + 1) % ready.tokeniser.vocab_size
    path.write_bytes(replacement_id.to_bytes(2, "little") + original[2:])
    with closing(encoded.token_source(lab.data_dir, did, tid, "train")) as train, \
            closing(encoded.token_source(lab.data_dir, did, tid, "val")) as val:
        assert val.mapped == mapped
        restored = folder / "restored.bin"
        restored.write_bytes(original)
        restored.replace(path)
        with pytest.raises(LabError, match="validation.*checksum"):
            capture_evidence(lab.data_dir, config, ready.raw, train, val)
