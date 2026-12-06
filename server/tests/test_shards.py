"""Token ids in binary shards and the loader that reads them: the right dtype, the same
ids as the tokeniser gives, the same batches and losses as the ids in memory, epochs,
resuming an encode, sharing a source between threads, deleting under a reader, and
what a run records of the data it trained on."""

import hashlib
import json
import shutil
import threading

import numpy
import pytest
import torch
from test_records import make_old_form
from test_runs_api import sample_config, start, wait_for, wait_for_status

from modellab.datasets import encoded, shards
from modellab.datasets.shards import EpochOrder, TokenSource
from modellab.datasets.sources import TextSource
from modellab.datasets.store import create_dataset, load_split
from modellab.tokenisers import encode_process
from modellab.tokenisers.store import create_tokeniser, load_tokeniser
from modellab.training import loop
from shared_deletion import delete_item


def char_split(lab):
    dataset = create_dataset(lab.data_dir, "Sample", None)
    tokeniser = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
    return dataset.id, tokeniser.id


def small_shards(monkeypatch, tokens_per_shard: int = 1000, slice_chars: int = 400) -> None:
    """Shards of a few hundred ids, so the sample's splits run across several, and
    every split mapped rather than read into memory."""
    monkeypatch.setattr(shards, "SHARD_BYTES", tokens_per_shard * 2)
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
    monkeypatch.setattr(encoded, "CHAR_SLICE", slice_chars)


# ---------------------------------------------------------------- writing and reading shards


def test_shards_hold_the_tokenisers_ids_as_16_bit_little_endian_numbers(lab, monkeypatch):
    small_shards(monkeypatch)
    dataset_id, tokeniser_id = char_split(lab)
    source = encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")
    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    folder = encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["tokeniser"]["dtype"] == "uint16" and manifest["dataset_id"] == dataset_id
    entry = manifest["splits"]["train"]
    assert entry["tokens"] == len(expected) and len(entry["shards"]) > 10
    assert entry["made_from"]["text_sha256"] == load_dataset(lab, dataset_id)["splits"]["train"]["text_sha256"]
    raw = b"".join((folder / shard["file"]).read_bytes() for shard in entry["shards"])
    assert numpy.frombuffer(raw, dtype="<u2").tolist() == expected
    assert source.mapped and source.tensor().dtype == torch.long and source.tensor().tolist() == expected
    assert [shard["file"] for shard in entry["shards"][:2]] == ["train-00000.bin", "train-00001.bin"]


def load_dataset(lab, dataset_id: str) -> dict:
    return lab.client.get(f"/api/datasets/{dataset_id}").json()


def test_a_vocabulary_over_65536_tokens_is_kept_in_32_bits(lab):
    # A character tokeniser of 70,000 distinct characters (none of them surrogates).
    chars = [chr(code) for code in range(0x100, 0x100 + 80_000) if not 0xD800 <= code <= 0xDFFF][:70_000]
    text = "".join(chars) * 2
    dataset = create_dataset(lab.data_dir, "Wide", None, [TextSource(type="text", title="t", text=text)])
    tokeniser = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
    assert tokeniser.vocab_size > 2**16
    source = encoded.token_source(lab.data_dir, dataset.id, tokeniser.id, "train")
    manifest = shards.read_manifest(encoded.shard_folder(lab.data_dir, dataset.id, tokeniser.id))
    assert manifest["tokeniser"]["dtype"] == "uint32"
    expected = load_tokeniser(lab.data_dir, tokeniser.id).encode(load_split(lab.data_dir, dataset.id, "train"))
    assert max(expected) > 2**16 and source.tensor().tolist() == expected


def test_the_dtype_is_the_narrowest_the_vocabulary_fits():
    assert shards.dtype_for(256) == shards.dtype_for(65_536) == "uint16"
    assert shards.dtype_for(65_537) == "uint32"


def test_a_token_source_reads_windows_across_shards_and_every_kind_of_slice(tmp_path):
    writer = encode_process.ShardWriter(tmp_path, "train", "uint16", 7, {"made": "test"})
    ids = list(range(50))
    for end in range(0, 50, 5):
        writer.add(end + 5, ids[end : end + 5])
    written = writer.close()
    assert [shard["tokens"] for shard in written] == [5] * 10  # 5 fit, 5 more would not
    for mapped in (0, None):
        source = TokenSource.open(tmp_path, written, "uint16", map_above=mapped)
        assert source.mapped == (mapped == 0) and len(source) == 50
        assert source[3:17].tolist() == ids[3:17]  # across three shards
        assert source[torch.tensor(40) : torch.tensor(40) + 10].tolist() == ids[40:50]
        assert source[45:].tolist() == ids[45:] and source[:2].tolist() == [0, 1] and source[9:9].tolist() == []
    with pytest.raises(TypeError):
        source[0:10:2]


def test_an_old_pt_cache_is_replaced_by_shards_and_removed(lab):
    dataset_id, tokeniser_id = char_split(lab)
    old = encoded.old_cache_path(lab.data_dir, dataset_id, tokeniser_id, "train")
    old.parent.mkdir(parents=True)
    old.write_bytes(b"an encoded split as Task 9 kept it")
    source = encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")
    assert len(source) and not old.exists()


def test_shards_are_kept_when_the_same_text_is_kept_in_another_form_and_remade_when_it_changes(lab):
    dataset_id, tokeniser_id = char_split(lab)
    expected = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val").tolist()
    make_old_form(lab, dataset_id)  # the same text, now in val.txt
    before = encoded.encodes
    again = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val")
    assert again.tolist() == expected and encoded.encodes == before  # checked by its hash, not encoded again
    manifest = shards.read_manifest(encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id))
    assert manifest["splits"]["validation"]["made_from"]["files"][0][0] == "val.txt"  # the record follows the files
    assert lab.client.post(f"/api/datasets/{dataset_id}/convert").status_code == 200
    assert encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val").tolist() == expected
    assert encoded.encodes == before  # converting forces no encode either
    text = lab.data_dir / "datasets" / dataset_id / "val.txt"
    make_old_form(lab, dataset_id)
    text.write_bytes(text.read_bytes() + b"!")  # edited by hand: another text
    assert len(encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val")) == len(expected) + 1
    assert encoded.encodes == before + 1


# ---------------------------------------------------------------- resuming an encode


def test_an_encode_stopped_part_way_resumes_without_redoing_finished_shards(lab, monkeypatch):
    small_shards(monkeypatch)
    dataset_id, tokeniser_id = char_split(lab)
    real_write = encode_process.ShardWriter._write
    written: list[str] = []
    slow = threading.Event()
    slow.set()

    def counted(self):
        real_write(self)
        written.append(self.shards[-1]["file"])
        if slow.is_set():
            threading.Event().wait(0.3)  # time for the waiter to stop before the next shard

    monkeypatch.setattr(encode_process.ShardWriter, "_write", counted)
    with pytest.raises(encoded.EncodeStopped):
        encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train", should_stop=lambda: len(written) >= 2)
    assert wait_for(lambda: not encoded._jobs)
    finished = list(written)
    assert 2 <= len(finished) < 10
    folder = encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id)
    first_shard = (folder / finished[0]).stat().st_mtime_ns

    slow.clear()
    written.clear()
    source = encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")
    assert written[0] == f"train-{len(finished):05d}.bin"  # carried on after the shards already made
    assert (folder / finished[0]).stat().st_mtime_ns == first_shard
    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    assert source.tensor().tolist() == expected
    assert not encode_process.progress_path(folder, "train").exists()


def test_a_progress_record_from_another_text_is_not_resumed(tmp_path):
    first = encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 1})
    first.add(3, [1, 2, 3, 4])
    first.add(6, [5])
    first._write()
    assert encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 1}).resume_char == 6
    assert encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 2}).resume_char == 0


# ---------------------------------------------------------------- the loader gives the same batches


def mapped_source(tmp_path, ids: torch.Tensor, tokens_per_shard: int, vocab_size: int) -> TokenSource:
    """The ids written as shards of `tokens_per_shard` and mapped, as a split is."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    writer = encode_process.ShardWriter(tmp_path, "train", shards.dtype_for(vocab_size), tokens_per_shard, {})
    values = ids.tolist()
    for start in range(0, len(values), 37):
        writer.add(start + 37, values[start : start + 37])
    return TokenSource.open(tmp_path, writer.close(), shards.dtype_for(vocab_size), map_above=0)


def test_the_first_50_batches_from_shards_are_those_from_the_ids_in_memory(lab, tmp_path):
    dataset_id, tokeniser_id = char_split(lab)
    ids = torch.tensor(load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train")))
    source = mapped_source(tmp_path, ids, 1000, 256)
    assert source.mapped and len(source) == len(ids)
    in_memory, from_shards = torch.Generator().manual_seed(1337), torch.Generator().manual_seed(1337)
    for _ in range(50):
        expected = loop.get_batch(ids, 32, 64, in_memory)
        got = loop.get_batch(source, 32, 64, from_shards)
        for a, b in zip(expected, got, strict=True):
            assert a.dtype == b.dtype == torch.long and torch.equal(a, b)
    assert torch.equal(in_memory.get_state(), from_shards.get_state())


def test_a_run_on_shards_has_the_same_losses_as_on_the_ids_in_memory(ctx_factory, tmp_path):
    small = {"steps": 20, "eval_interval": 20, "checkpoint_interval": 20, "batch_size": 8, "block_size": 32, "n_embd": 32}
    ctx, rows = ctx_factory(**small)
    on_disk, rows_on_disk = ctx_factory(**small)
    on_disk.train_ids = mapped_source(tmp_path / "train", ctx.train_ids, 300, ctx.tokeniser.vocab_size)
    on_disk.val_ids = mapped_source(tmp_path / "val", ctx.val_ids, 100, ctx.tokeniser.vocab_size)
    loop.train_gpt(ctx)
    loop.train_gpt(on_disk)

    def losses(found):
        kept = [row for row in found if row["type"] in ("run.step", "run.eval")]
        return [(row["type"], row.get("loss"), row.get("train_loss"), row.get("val_loss")) for row in kept]

    assert losses(rows) == losses(rows_on_disk) and len(losses(rows)) == 21


def test_many_threads_can_read_one_source_at_once(tmp_path):
    ids = torch.randint(0, 50_000, (20_000,))
    source = mapped_source(tmp_path, ids, 3000, 50_000)
    failures = []

    def read(seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        for _ in range(200):
            start = int(torch.randint(0, len(ids) - 100, (1,), generator=generator))
            if not torch.equal(source[start : start + 100], ids[start : start + 100]):
                failures.append(start)

    readers = [threading.Thread(target=read, args=(seed,)) for seed in range(8)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join()
    assert failures == []


def test_a_reader_holding_a_map_keeps_reading_after_its_dataset_is_deleted(lab, monkeypatch):
    small_shards(monkeypatch)
    sample, tokeniser_id = char_split(lab)  # the tokeniser is trained on (and keeps) the sample
    other = create_dataset(lab.data_dir, "Other", None, [TextSource(type="text", title="t", text=load_split(lab.data_dir, sample, "train"))])
    source = encoded.token_source(lab.data_dir, other.id, tokeniser_id, "train")
    assert source.mapped
    before = source.tensor()
    assert delete_item(lab.client, "dataset", other.id).status_code == 200
    assert not (lab.data_dir / "datasets" / other.id).exists()
    # The files are gone from the folder; the mapped data is the reader's until it lets go.
    assert torch.equal(source.tensor(), before) and torch.equal(source[100:164], before[100:164])


# ---------------------------------------------------------------- epochs


def test_an_epoch_uses_every_non_overlapping_sequence_once_with_a_new_cut_and_order_each_pass():
    T, B = 8, 4
    order = EpochOrder(tokens=T * 23 + 5, block_size=T, batch_size=B, seed=3)
    assert order.sequences == 22 and order.steps_per_epoch == 5  # 22 sequences: 2 left over each pass
    passes = []
    for epoch in range(3):
        starts = torch.cat([order.starts(epoch * 5 + step) for step in range(1, 6)]).tolist()
        offset = starts[0] % T
        assert all(start % T == offset for start in starts)  # one cut a pass, starts T apart
        assert len(set(starts)) == 20 and max(starts) + T + 1 <= T * 23 + 5  # each sequence once, all in the text
        passes.append((offset, starts))
    assert len({offset for offset, _ in passes}) > 1 or len({tuple(starts) for _, starts in passes}) == 3
    assert passes[0][1] != passes[1][1]
    assert [order.epoch(step) for step in (1, 5, 6, 11)] == [1, 1, 2, 3]
    assert order.epochs_done(7) == pytest.approx(1.4)
    assert torch.equal(EpochOrder(T * 23 + 5, T, B, 3).starts(8), order.starts(8))  # from the step alone
    with pytest.raises(ValueError):
        EpochOrder(tokens=T * 3, block_size=T, batch_size=B, seed=0)


def test_a_run_sampling_in_epochs_counts_its_passes_and_one_by_default_does_not(ctx_factory):
    small = {"eval_interval": 100, "checkpoint_interval": 100, "batch_size": 4, "block_size": 32, "n_embd": 32}
    ctx, rows = ctx_factory(steps=3, sampling="epochs", **small)
    ctx.train_ids = ctx.train_ids[: 32 * 9]  # 8 sequences: a pass is two steps
    loop.train_gpt(ctx)
    steps = [row for row in rows if row["type"] == "run.step"]
    assert [(row["epoch"], row["epochs_done"]) for row in steps] == [(1, 0.5), (1, 1.0), (2, 1.5)]
    default, default_rows = ctx_factory(steps=2, **small)
    loop.train_gpt(default)
    assert all("epoch" not in row for row in default_rows)


def test_a_run_in_epochs_stopped_and_carried_on_continues_the_same_pass(ctx_factory):
    small = {"eval_interval": 100, "checkpoint_interval": 100, "batch_size": 4, "block_size": 32, "n_embd": 32,
             "steps": 8, "sampling": "epochs", "warmup_steps": 2}  # fmt: skip
    whole, whole_rows = ctx_factory(**small)
    whole.train_ids = whole.train_ids[: 32 * 13]  # 12 sequences: three steps a pass
    loop.train_gpt(whole)
    cut, cut_rows = ctx_factory(stop_after=4, **small)
    cut.train_ids = whole.train_ids
    loop.train_gpt(cut)
    carried, carried_rows = ctx_factory(cut.run, resume_step=4)
    carried.train_ids = whole.train_ids
    loop.train_gpt(carried)

    def steps(found):
        return [(row["step"], row["loss"], row["epoch"]) for row in found if row["type"] == "run.step"]

    assert steps(cut_rows) + steps(carried_rows) == steps(whole_rows)
    assert steps(carried_rows)[0][0] == 5 and steps(carried_rows)[0][2] == 2  # in the middle of the second pass


def test_epochs_on_a_split_too_short_for_one_batch_are_refused(lab):
    config = sample_config(lab, sampling="epochs", block_size=64, batch_size=512)
    r = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert r.status_code == 400 and r.json()["error"]["code"] == "dataset_too_small"


def test_the_estimate_says_what_the_steps_come_to_in_epochs(lab):
    config = sample_config(lab, steps=100, batch_size=8, block_size=32)
    tokens = encoded.known_tokens(lab.data_dir, config["dataset_id"], config["tokeniser_id"])
    assert tokens == lab.client.get(f"/api/datasets/{config['dataset_id']}").json()["train_chars"]  # characters, before any encode
    random = lab.client.post("/api/kinds/gpt/estimate", json={"config": config}).json()["data"]
    assert random["mode"] == "random" and random["epochs"] == pytest.approx(100 * 8 * 32 / tokens)
    assert random["summary"].startswith("About") and "with repeats" in random["summary"]
    epochs = lab.client.post("/api/kinds/gpt/estimate", json={"config": {**config, "sampling": "epochs"}}).json()["data"]
    per_epoch = ((tokens - 32) // 32) // 8
    assert epochs["steps_per_epoch"] == per_epoch and epochs["epochs"] == pytest.approx(100 / per_epoch)
    assert epochs["tokens_per_epoch"] == per_epoch * 8 * 32


def test_an_unknown_sampling_mode_is_refused(lab):
    r = lab.client.post("/api/runs", json={"kind": "gpt", "config": sample_config(lab, sampling="sometimes")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_sampling"


# ---------------------------------------------------------------- what a run trained on


def test_a_runs_config_records_the_data_it_trained_on_and_says_when_that_changes(lab):
    run = start(lab, sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2))
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    config = lab.client.get(f"/api/runs/{run['id']}").json()["config"]
    recorded = config["trained_on"]
    dataset = lab.client.get(f"/api/datasets/{config['dataset_id']}").json()
    assert recorded["dataset_fingerprint"] == dataset["fingerprint"]
    assert recorded["text_sha256"] == {name: split["text_sha256"] for name, split in dataset["splits"].items()}
    assert recorded["tokeniser_id"] == config["tokeniser_id"] and len(recorded["tokeniser_sha256"]) == 64
    assert (recorded["sampling"], recorded["cleaning"], recorded["format_version"]) == ("random", [], 2)
    check = lab.client.get(f"/api/runs/{run['id']}/trained-on").json()
    assert check["state"] == "same" and check["recorded"] == recorded

    assert recorded["sampling_plan"]["train_tokens"] == dataset["train_chars"]  # a character tokeniser
    plan = recorded["sampling_plan"]
    assert check["epochs_done"] == pytest.approx(2 * config["batch_size"] * config["block_size"] / plan["train_tokens"])

    # Kept as text files instead: the fingerprint is of the content, so it is the same.
    make_old_form(lab, config["dataset_id"])
    assert lab.client.get(f"/api/runs/{run['id']}/trained-on").json()["state"] == "same"
    info_path = lab.data_dir / "datasets" / config["dataset_id"] / "info.json"
    assert lab.client.post(f"/api/datasets/{config['dataset_id']}/convert").status_code == 200
    assert lab.client.get(f"/api/runs/{run['id']}/trained-on").json()["state"] == "same"
    info = json.loads(info_path.read_text())
    info["fingerprint"] = "0" * 64
    info_path.write_text(json.dumps(info))  # the record of how it was made differs; the text does not
    assert lab.client.get(f"/api/runs/{run['id']}/trained-on").json()["state"] == "same_text"

    saved = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
    saved.write_text(json.dumps(json.loads(saved.read_text())), encoding="utf-8")  # the same tokens, other bytes
    assert lab.client.get(f"/api/runs/{run['id']}/trained-on").json()["state"] == "changed"
    shutil.rmtree(saved.parent)
    gone = lab.client.get(f"/api/runs/{run['id']}/trained-on").json()
    assert gone["state"] == "gone" and "no longer usable" in gone["message"]


def test_a_run_made_before_runs_recorded_their_data_says_so(lab):
    from modellab.training.runs import RunStore

    run = RunStore(lab.data_dir).create("gpt", {"dataset_id": "0123456789ab", "tokeniser_id": "0123456789ab"})
    check = lab.client.get(f"/api/runs/{run.id}/trained-on").json()
    assert check["state"] == "not_recorded" and check["recorded"] is None


def test_one_step_of_a_run_sampling_in_epochs_takes_the_runs_own_next_windows(lab, monkeypatch):
    from modellab.training import one_step

    seen = []
    real = one_step.get_batch

    def recording(ids, batch_size, block_size, generator, starts=None):
        seen.append(starts)
        return real(ids, batch_size, block_size, generator, starts)

    monkeypatch.setattr(one_step, "get_batch", recording)
    config = sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2, sampling="epochs")
    run = start(lab, config)
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    assert lab.client.post(f"/api/runs/{run['id']}/one-step", json={"steps": 2}).status_code == 200
    train = encoded.token_source(lab.data_dir, config["dataset_id"], config["tokeniser_id"], "train")
    order = EpochOrder(len(train), config["block_size"], config["batch_size"], config["seed"])
    assert [starts.tolist() for starts in seen] == [order.starts(1).tolist(), order.starts(2).tolist()]
    seen.clear()
    assert lab.client.post(f"/api/runs/{run['id']}/one-step", json={"steps": 1, "seed": 5}).status_code == 200
    assert seen == [None]  # batches of another seed are random windows


@pytest.mark.skipif(not __import__("pathlib").Path("/proc/self/maps").exists(), reason="reads /proc/self/maps (Linux)")
def test_a_finished_run_holds_no_map_of_its_shards(lab, monkeypatch):
    import gc
    from pathlib import Path

    small_shards(monkeypatch)
    config = sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2)
    folder = encoded.shard_folder(lab.data_dir, config["dataset_id"], config["tokeniser_id"])
    run = start(lab, config)
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    gc.collect()
    mapped = [line for line in Path("/proc/self/maps").read_text().splitlines() if str(folder) in line]
    assert (folder / "train-00000.bin").is_file() and mapped == []


def test_a_split_encoded_again_into_fewer_shards_leaves_none_of_the_old_ones(lab, monkeypatch):
    small_shards(monkeypatch)
    dataset_id, tokeniser_id = char_split(lab)
    encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")
    folder = encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id)
    assert len(list(folder.glob("train-*.bin"))) > 10
    (folder / "manifest.json").unlink()  # as if made by another tokeniser: encoded again
    monkeypatch.setattr(shards, "SHARD_BYTES", 64 * 1024**2)
    source = encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")
    assert sorted(path.name for path in folder.glob("train-*.bin")) == ["train-00000.bin"]
    assert source.tensor().tolist() == load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))


def test_a_finished_shard_whose_bytes_changed_is_not_resumed_from(tmp_path):
    writer = encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 1})
    writer.add(4, [1, 2, 3, 4])
    writer.add(5, [5])
    writer._write()
    assert encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 1}).resume_char == 5
    shard = tmp_path / "train-00000.bin"
    shard.write_bytes(b"\x09\x00" + shard.read_bytes()[2:])  # the same size, other ids
    assert encode_process.ShardWriter(tmp_path, "train", "uint16", 4, {"text": 1}).resume_char == 0


@pytest.mark.parametrize("dtype,width", [("uint16", 2), ("uint32", 4)])
def test_resume_discards_spilled_bytes_after_the_last_complete_shard(tmp_path, monkeypatch, dtype, width):
    monkeypatch.setattr(encode_process, "WRITE_BYTES", width)
    options = (tmp_path, "train", dtype, 2, {"text": 1})
    with encode_process.ShardWriter(*options) as first:
        first.add(2, [1, 256])
        first.add(3, [99])  # publishes the first shard and starts an unfinished one
    first_file = tmp_path / "train-00000.bin"
    expected = (1).to_bytes(width, "little") + (256).to_bytes(width, "little")
    assert first_file.read_bytes() == expected
    assert not (tmp_path / "train-00001.bin").exists()
    with encode_process.ShardWriter(*options) as resumed:
        assert resumed.resume_char == 2
        resumed.add(3, [42])
        complete = resumed.close()
    last_bytes = (42).to_bytes(width, "little")
    assert (tmp_path / "train-00001.bin").read_bytes() == last_bytes
    assert [(item["end_char"], item["tokens"], item["sha256"]) for item in complete] == [
        (2, 2, hashlib.sha256(expected).hexdigest()), (3, 1, hashlib.sha256(last_bytes).hexdigest()),
    ]


def test_sampling_is_a_setting_an_experiment_may_change(lab):
    from modellab.training import experiments

    entry = experiments.CATALOGUE[0]
    base, variant = experiments.build_configs(entry, "0123456789ab", "0123456789ab", None, {"sampling": "epochs"})
    assert base["sampling"] == variant["sampling"] == "epochs"
    default, _ = experiments.build_configs(entry, "0123456789ab", "0123456789ab", None, {})
    assert default["sampling"] == "random"


def test_two_waiters_on_one_encode_get_sources_of_their_own(lab, monkeypatch):
    dataset_id, tokeniser_id = char_split(lab)
    real = encoded._encode_here

    def slow(job, tokeniser, text):
        threading.Event().wait(0.3)  # long enough for the second caller to join the same encode
        return real(job, tokeniser, text)

    monkeypatch.setattr(encoded, "_encode_here", slow)
    before = encoded.encodes
    got: list[TokenSource] = []
    callers = [threading.Thread(target=lambda: got.append(encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")))
               for _ in range(2)]  # fmt: skip
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert encoded.encodes == before + 1 and len(got) == 2 and got[0] is not got[1]
    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    got[0].close()
    assert len(got[0]) == 0 and got[1].tensor().tolist() == expected  # the other is untouched


def test_deletion_while_the_last_waiter_opens_its_shards(lab, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _, tokeniser_id = char_split(lab)
    dataset_id = create_dataset(lab.data_dir, "another training dataset", None).id
    small_shards(monkeypatch)
    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    writing, write, opening, open_file = (threading.Event() for _ in range(4))
    encode = encoded._encode_here
    open_source = TokenSource.open
    local = threading.local()

    def held_encode(*args):
        writing.set()
        assert write.wait(10)
        return encode(*args)

    def held_open(*args, **kwargs):
        if local.hold:
            opening.set()
            assert open_file.wait(10)
        return open_source(*args, **kwargs)

    def read(hold):
        local.hold = hold
        return encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train")

    def joined():
        with encoded._jobs_lock:
            return any(job.key[:2] == (lab.data_dir, dataset_id) and job.waiters == 2 for job in encoded._jobs.values())

    monkeypatch.setattr(encoded, "_encode_here", held_encode)
    monkeypatch.setattr(TokenSource, "open", staticmethod(held_open))
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(read, False)
        try:
            assert writing.wait(10)
            last = pool.submit(read, True)
            wait_for(joined, timeout=5)
            write.set()
            first_source = first.result(10)
            assert opening.wait(5) and first_source.mapped
            removed = pool.submit(delete_item, lab.client, "dataset", dataset_id).result(5)
            assert removed.status_code == 409 and removed.json()["error"]["code"] == "deletion_busy", removed.text
        finally:
            write.set()
            open_file.set()
        last_source = last.result(5)
    first_source.close()
    assert last_source.tensor().tolist() == expected
    last_source.close()
    assert delete_item(lab.client, "dataset", dataset_id).status_code == 200


def test_one_step_still_works_after_a_run_on_the_same_dataset_has_ended(lab):
    config = sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2)
    first = start(lab, config)
    assert wait_for_status(lab.client, first["id"], "finished", "failed")["status"] == "finished"
    assert lab.client.post(f"/api/runs/{first['id']}/one-step", json={"steps": 1}).status_code == 200  # keeps its inputs
    second = start(lab, config)
    assert wait_for_status(lab.client, second["id"], "finished", "failed")["status"] == "finished"
    r = lab.client.post(f"/api/runs/{first['id']}/one-step", json={"steps": 2})  # its kept inputs, after a run closed its own
    assert r.status_code == 200, r.json()


def test_the_sampling_setting_sits_in_the_training_group():
    from modellab.kinds.gpt_kind import GPTKind

    [field] = [field for field in GPTKind().settings()["fields"] if field["name"] == "sampling"]
    assert field["group"] == "Training" and field["choices"] == ["random", "epochs"] and field["default"] == "random"
