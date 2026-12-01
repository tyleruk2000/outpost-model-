"""Hostile and interrupted saved-state inputs at the normal boundaries."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load, save


def test_archive_rejects_header_before_reading_payload(tmp_path):
    from archive import checked_archive

    path = tmp_path / "bad"
    path.write_bytes((2**32).to_bytes(8, "little"))
    with pytest.raises(ValueError, match="header"):
        checked_archive(path, lambda header: pytest.fail("Oversize header was parsed"))


def test_exclusive_output_and_link_refusal(tmp_path):
    from archive import checked_archive, publish_file

    path = tmp_path / "state"
    payload = save({"x": torch.arange(4)})
    publish_file(path, payload)
    with pytest.raises(ValueError):
        publish_file(path, b"other")
    assert path.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [path]
    for name, link in [("symbolic", os.symlink), ("hard", os.link)]:
        linked = tmp_path / name
        link(path, linked)
        with pytest.raises((ValueError, OSError)):
            checked_archive(linked, lambda header: None)
        linked.unlink()


def test_failed_publication_keeps_previous_output_and_ambiguous_stage(tmp_path, monkeypatch):
    import archive

    (tmp_path / "important").write_text("keep")

    def fail(directory, stage, destination):
        os.rename(stage, stage + "-original", src_dir_fd=directory, dst_dir_fd=directory)
        (tmp_path / stage).symlink_to(tmp_path / "important")
        raise OSError("deliberate publication failure")

    monkeypatch.setattr(archive, "_publish", fail)
    with pytest.raises(OSError):
        archive.publish_file(tmp_path / "new", b"private")
    assert (tmp_path / "important").read_text() == "keep"
    assert not (tmp_path / "new").exists()
    assert any(path.is_symlink() for path in tmp_path.iterdir())


@pytest.fixture(scope="module")
def actual(tmp_path_factory):
    from adapt import AdaptConfig, create_adaptation, run_adaptation_update
    from inputs import read_minilm_input
    from saved import save_adaptation

    if not (base := os.getenv("MODELLAB_MINILM_TEST_ASSETS")) or not (
        source := os.getenv("MODELLAB_MINILM_TEST_INPUT")
    ):
        pytest.skip("Select the approved local weights and projection.")
    torch.set_num_threads(1)
    state = create_adaptation(
        Path(base), read_minilm_input(Path(source)), AdaptConfig(steps=2), run_id="012345abcdef"
    )
    run_adaptation_update(state)
    root = tmp_path_factory.mktemp("saved")
    path = root / "saved"
    before = torch.get_rng_state().clone(), state.dropout_rng.clone(), state.sampler.rng.clone()
    receipt = save_adaptation(path, state)
    assert all(
        torch.equal(a, b) for a, b in zip(before, (torch.get_rng_state(), state.dropout_rng, state.sampler.rng))
    )
    return state, path, receipt


def test_copy_resume_digest_step_poison_and_no_overwrite(actual, tmp_path):
    import shutil

    from saved import load_adaptation, save_adaptation

    state, path, receipt = actual
    copied = tmp_path / "copy"
    shutil.copyfile(path, copied)
    restored = load_adaptation(copied, expected=receipt.identity, expected_sha256=receipt.sha256)
    assert restored.last_metrics == state.last_metrics and restored.completed == 1
    assert torch.equal(restored.dropout_rng, state.dropout_rng)
    with pytest.raises(ValueError, match="identity"):
        load_adaptation(copied, expected=replace(receipt.identity, step=0))
    with pytest.raises(ValueError, match="digest"):
        load_adaptation(copied, expected_sha256="0" * 64)
    with pytest.raises(ValueError):
        save_adaptation(copied, state)
    restored.poisoned = True
    with pytest.raises(ValueError, match="complete checkpoint"):
        save_adaptation(tmp_path / "bad", restored)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "change",
    ["missing_moment", "bad_moment", "nonfinite", "tokeniser", "rng", "schedule", "sampler", "step", "partial"],
)
def test_malformed_checkpoint_rejected_by_inference(actual, tmp_path, change):
    from saved import open_checkpoint_encoder

    _, path, _ = actual
    altered = tmp_path / "altered"
    if change == "partial":
        altered.write_bytes(path.read_bytes()[:200000])
    else:
        tensors = load(path.read_bytes())
        if change == "missing_moment":
            del tensors[next(key for key in tensors if key.startswith("optimiser.exp_avg."))]
        elif change == "bad_moment":
            tensors[next(key for key in tensors if key.startswith("optimiser.step."))].fill_(3)
        elif change == "nonfinite":
            tensors["model.encoder.layer.0.attention.self.key.bias"][0] = float("nan")
        elif change == "tokeniser":
            tensors["asset.tokenizer.json"][0] ^= 1
        elif change == "rng":
            tensors["rng.dropout"] = torch.zeros(3, dtype=torch.uint8)
        else:
            record = json.loads(tensors["record.json"].numpy().tobytes())
            if change == "schedule":
                record["config"]["steps"] = "2"
            elif change == "step":
                record["identity"]["step"] = 0
            else:
                record["sampler"]["cursor"] = True
            raw = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
            tensors["record.json"] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        altered.write_bytes(save(tensors))
    with pytest.raises(ValueError):
        open_checkpoint_encoder(altered)


def test_tuned_tree_is_exact_reopens_and_rejects_tampering(actual, tmp_path):
    from assets import BASE
    from saved import export_tuned, load_tuned, open_checkpoint_encoder

    state, path, receipt = actual
    if state.inputs.private:
        with pytest.raises(ValueError, match="private"):
            export_tuned(path, tmp_path)
    tuned = export_tuned(path, tmp_path, confirm_private=True, expected_sha256=receipt.sha256)
    assert {p.relative_to(tuned).as_posix() for p in tuned.rglob("*") if p.is_file()} == {
        *(file.path for file in BASE.files),
        "lineage.json",
    }
    for name, raw in state.assets.items():
        assert (tuned / name).read_bytes() == raw
    encoder = load_tuned(tuned, expected_id=tuned.name)
    assert torch.equal(
        encoder.embed("One control").final.vector, open_checkpoint_encoder(path).embed("One control").final.vector
    )
    with pytest.raises(ValueError):
        export_tuned(path, tmp_path, confirm_private=True)
    (tuned / "extra").write_text("extra")
    with pytest.raises(ValueError):
        load_tuned(tuned)


@pytest.mark.parametrize("change", ["parent", "bytes"])
def test_replaced_publication_never_acknowledged(tmp_path, monkeypatch, change):
    import archive

    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    publish = archive._publish

    def replace_after_rename(directory, stage, destination):
        publish(directory, stage, destination)
        if change == "parent":
            store.rename(tmp_path / "moved")
            store.mkdir(mode=0o700)
            (store / destination).write_bytes(b"keep")
        else:
            (store / destination).write_bytes(b"keep")

    monkeypatch.setattr(archive, "_publish", replace_after_rename)
    with pytest.raises(ValueError):
        archive.publish_file(store / "file", b"data")
    assert (store / "file").read_bytes() == b"keep"


def test_saved_runtime_only_blocks_numerical_resume(actual, tmp_path):
    from saved import load_adaptation, open_checkpoint_encoder

    _, path, _ = actual
    tensors = load(path.read_bytes())
    rec = json.loads(tensors["record.json"].numpy().tobytes())
    rec["runtime"]["system"] = "OtherSystem"
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
    tensors["record.json"] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    other = tmp_path / "other"
    other.write_bytes(save(tensors))
    assert open_checkpoint_encoder(other).source == "checkpoint"
    with pytest.raises(ValueError, match="runtime"):
        load_adaptation(other)


def test_private_export_confirmation(actual, tmp_path, monkeypatch):
    import saved

    _, path, _ = actual
    original = saved._open

    def private(*args, **kwargs):
        encoder, inputs, assets, record = original(*args, **kwargs)
        return encoder, replace(inputs, private=True), assets, record

    monkeypatch.setattr(saved, "_open", private)
    with pytest.raises(ValueError, match="private"):
        saved.export_tuned(path, tmp_path)
    assert not list(tmp_path.iterdir())


def test_wrong_ranked_moment_shape_fails_before_tensor_decode(actual, tmp_path, monkeypatch):
    import archive
    from saved import load_adaptation

    _, path, _ = actual
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    key = next(k for k in header if k.startswith("optimiser.exp_avg.") and len(header[k]["shape"]) == 2)
    header[key]["shape"] = [1, 2**58]
    raw = json.dumps(header).encode()
    altered = tmp_path / "wrong"
    altered.write_bytes(len(raw).to_bytes(8, "little") + raw)
    monkeypatch.setattr(archive, "tensors_from_bytes", lambda data: pytest.fail("allocated before shape check"))
    with pytest.raises(ValueError, match="shape"):
        load_adaptation(altered)


@pytest.mark.parametrize(
    ("location", "invalid"),
    [
        (("base_receipt",), []),
        (("base_receipt", "sha256", "vocab.txt"), "x"),
        (("tokeniser_hashes", "vocab.txt"), "0" * 64),
        (("optimiser_parameter_names",), True),
        (("last_metrics",), False),
        (("last_metrics", "input_tokens"), True),
        (("last_metrics", "coordinate", "after"), []),
        (("train_recipe",), 7),
        (("identity", "config_sha256"), "0" * 64),
        (("seen_passage_ids",), ["invalid"]),
        (("evaluation", "splits", "train", "known_answer_queries"), 201),
        (("evaluation", "splits", "train", "encoding", "queries"), True),
        (("evaluation", "splits", "train", "success_at_3", "denominator"), False),
        (("evaluation", "splits", "train", "queries", 0, "inventory_count"), -1),
    ],
)
def test_record_preflight_precedes_full_file_read(actual, tmp_path, monkeypatch, location, invalid):
    import archive
    from saved import open_checkpoint_encoder

    _, original, _ = actual
    with original.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
        start, end = header["record.json"]["data_offsets"]
        stream.seek(8 + size + start)
        record = json.loads(stream.read(end - start))
    field = record
    for key in location[:-1]:
        field = field[key]
    field[location[-1]] = invalid
    raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    delta = len(raw) - (end - start)
    header["record.json"].update(shape=[len(raw)], data_offsets=[start, start + len(raw)])
    for key, tensor in header.items():
        a, b = tensor["data_offsets"]
        if key != "record.json" and a >= end:
            tensor["data_offsets"] = [a + delta, b + delta]
    encoded_header = json.dumps(header).encode()
    altered = tmp_path / "sparse-checkpoint"
    with altered.open("wb") as stream:
        stream.write(len(encoded_header).to_bytes(8, "little"))
        stream.write(encoded_header)
        stream.seek(8 + len(encoded_header) + start)
        stream.write(raw)
        stream.truncate(8 + len(encoded_header) + max(t["data_offsets"][1] for t in header.values()))

    fdopen = os.fdopen

    def guarded_fdopen(*args, **kwargs):
        stream = fdopen(*args, **kwargs)
        read = stream.read

        def bounded_read(size=-1):
            assert 0 <= size <= 2 * 1024**2, "Read the large payload before checking its small record"
            return read(size)

        stream.read = bounded_read
        return stream

    monkeypatch.setattr(archive.os, "fdopen", guarded_fdopen)
    monkeypatch.setattr(archive, "tensors_from_bytes", lambda raw: pytest.fail("Decoded malformed record payload"))
    with pytest.raises(ValueError):
        open_checkpoint_encoder(altered)


def test_failed_publication_keeps_replacement_in_check_unlink_window(tmp_path, monkeypatch):
    import archive

    stage = []

    def interrupted(directory, name, destination):
        stage.append(tmp_path / name)
        raise OSError("interrupted rename")

    unlink = os.unlink
    replacement = tmp_path / "competing-file"
    replacement.write_bytes(b"preserve")

    def racing_unlink(name, *, dir_fd):
        # Replace the inode after the cleanup's last identity check.
        os.replace(replacement, name, dst_dir_fd=dir_fd)
        unlink(name, dir_fd=dir_fd)

    monkeypatch.setattr(archive, "_publish", interrupted)
    monkeypatch.setattr(archive.os, "unlink", racing_unlink)
    with pytest.raises(OSError, match="interrupted"):
        archive.publish_file(tmp_path / "destination", b"private")
    assert stage[0].exists()
    assert replacement.read_bytes() == b"preserve"
    assert not (tmp_path / "destination").exists()
