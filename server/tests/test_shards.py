"""Token ids in binary shards and the loader that reads them: the right dtype, the same
ids as the tokeniser gives, the same batches and losses as the ids in memory, epochs,
resuming an encode, sharing a source between threads, deleting under a reader, and
what a run records of the data it trained on."""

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
    assert entry["made_from"]["dataset_fingerprint"] == load_dataset_fingerprint(lab, dataset_id)
    raw = b"".join((folder / shard["file"]).read_bytes() for shard in entry["shards"])
    assert numpy.frombuffer(raw, dtype="<u2").tolist() == expected
    assert source.mapped and source.tensor().dtype == torch.long and source.tensor().tolist() == expected
    assert [shard["file"] for shard in entry["shards"][:2]] == ["train-00000.bin", "train-00001.bin"]


def load_dataset_fingerprint(lab, dataset_id: str) -> str:
    return lab.client.get(f"/api/datasets/{dataset_id}").json()["fingerprint"]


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


def test_an_old_form_dataset_is_encoded_from_its_text_file(lab):
    dataset_id, tokeniser_id = char_split(lab)
    expected = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val").tolist()
    make_old_form(lab, dataset_id)
    before = encoded.encodes
    again = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val")
    assert again.tolist() == expected and encoded.encodes == before + 1  # its text files are another source
    made_from = shards.read_manifest(encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id))["splits"]["validation"]["made_from"]
    assert made_from["dataset_fingerprint"] is None and made_from["files"][0][0] == "val.txt"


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
    assert lab.client.delete(f"/api/datasets/{other.id}").status_code == 200
    assert not (lab.data_dir / "datasets" / other.id).exists()
    # The files are gone from the folder; the mapped data is the reader's until it lets go.
    assert torch.equal(source.tensor(), before) and torch.equal(source[100:164], before[100:164])


# ---------------------------------------------------------------- epochs


def test_epochs_visit_every_window_start_once_a_pass_in_a_new_order_each_pass():
    order = EpochOrder(starts=37, batch_size=8, seed=3)
    seen = torch.cat([order.starts(step) for step in range(1, 11)])  # 80 starts: two passes and a bit
    assert sorted(seen[:37].tolist()) == list(range(37))
    assert sorted(seen[37:74].tolist()) == list(range(37))
    assert seen[:37].tolist() != seen[37:74].tolist()
    assert [order.epoch(step) for step in (1, 4, 5, 9, 10)] == [1, 1, 2, 2, 3]
    again = EpochOrder(starts=37, batch_size=8, seed=3)
    assert torch.equal(again.starts(7), order.starts(7))  # worked out from the step alone


def test_a_run_sampling_in_epochs_trains_and_counts_its_epochs(ctx_factory):
    small = {"eval_interval": 100, "checkpoint_interval": 100, "batch_size": 8, "block_size": 32, "n_embd": 32}
    ctx, rows = ctx_factory(steps=3, sampling="epochs", **small)
    ctx.train_ids = ctx.train_ids[:32 + 20]  # 20 window starts: a pass is two and a half steps
    loop.train_gpt(ctx)
    assert [row["epoch"] for row in rows if row["type"] == "run.step"] == [1, 1, 2]
    default, default_rows = ctx_factory(steps=2, **small)
    loop.train_gpt(default)
    assert all("epoch" not in row for row in default_rows)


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

    # Kept as text files, then converted: the same text in another form.
    make_old_form(lab, config["dataset_id"])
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
    order = EpochOrder(len(train) - config["block_size"], config["batch_size"], config["seed"])
    assert [starts.tolist() for starts in seen] == [order.starts(1).tolist(), order.starts(2).tolist()]
    seen.clear()
    assert lab.client.post(f"/api/runs/{run['id']}/one-step", json={"steps": 1, "seed": 5}).status_code == 200
    assert seen == [None]  # batches of another seed are random windows
