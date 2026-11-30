"""Persistent dataset references, destination-specific tokens and verified downloads."""
import hashlib

import pytest
from test_runs_api import sample_config, start, wait_for_status

from modellab.datasets import encoded
from modellab.datasets.shards import TokenSource
from modellab.datasets.store import load_split
from modellab.errors import LabError
from modellab.tokenisers.store import create_tokeniser


def location(lab, disk):
    disk.mkdir()
    response = lab.client.post('/api/storage/locations', json={'name': 'Bookshelf', 'path': str(disk)})
    assert response.status_code == 201, response.text
    return response.json()['id']


def dataset(lab, lid, mode):
    response = lab.client.post('/api/datasets', json={'name': mode, 'sources': [
        {'type': 'folder', 'location_id': lid, 'path': 'books', 'storage_mode': mode}]})
    assert response.status_code == 200, response.text
    return response.json()


def test_logical_bytes_are_the_stored_width():
    assert TokenSource.from_ids([7], 30).itemsize == 2
    assert TokenSource.from_ids([7], 70000).itemsize == 4


def test_linked_source_and_copied_source_across_training_and_disconnect(lab, tmp_path):
    disk = tmp_path / 'drive'
    lid = location(lab, disk)
    books = disk / 'books'
    books.mkdir()
    source = books / 'tale.txt'
    original = 'A story worth learning.\n' * 240
    source.write_text(original)
    linked = dataset(lab, lid, 'in_place')
    copied = dataset(lab, lid, 'copy')
    split = original[:len(original) - len(original) // 10]
    assert load_split(lab.data_dir, linked['id'], 'train') == split
    tokenizer = create_tokeniser(lab.data_dir, lab.app.state.bus, linked['id'], 'char', None)
    config = sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2)
    config.update(dataset_id=linked['id'], tokeniser_id=tokenizer.id)
    run = start(lab, config)
    assert wait_for_status(lab.client, run['id'], 'finished', 'failed')['status'] == 'finished'
    assert list(books.iterdir()) == [source] and source.read_text() == original
    assert not list((lab.data_dir / 'datasets' / linked['id'] / 'sources').glob('**/*'))
    assert any(p.is_file() and p.read_bytes() == original.encode() for p in (lab.data_dir / 'datasets' / copied['id'] / 'sources').rglob('*'))
    disk.rename(tmp_path / 'gone')
    disk.mkdir()
    with pytest.raises(LabError):
        load_split(lab.data_dir, linked['id'], 'train')
    assert lab.client.get('/api/datasets/' + linked['id']).json()['source_availability']['connected'] is False
    assert load_split(lab.data_dir, copied['id'], 'train') == split
    assert list(disk.iterdir()) == []


def test_tokens_reopen_only_at_their_chosen_location(lab, tmp_path):
    from test_encoded import char_split
    disk = tmp_path / 'drive'
    lid = location(lab, disk)
    dataset_id, tokeniser_id = char_split(lab)
    def ids(where):
        return encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, 'train', location_id=where).tensor().tolist()
    before = encoded.encodes
    external = ids(lid)
    assert not encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id).exists()
    assert ids('local') == external == ids(lid) and encoded.encodes == before + 2
    [shard] = list(disk.rglob('train-00000.bin'))
    original_digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    disk.rename(tmp_path / 'gone')
    disk.mkdir()
    with pytest.raises(LabError):
        ids(lid)
    assert not list(disk.iterdir()) and encoded.encodes == before + 2
    disk.rmdir()
    (tmp_path / 'gone').rename(disk)
    assert hashlib.sha256(shard.read_bytes()).hexdigest() == original_digest and ids(lid) == external
    shard.rename(shard.with_suffix('.away'))
    with pytest.raises(LabError):
        ids(lid)
    assert encoded.encodes == before + 2 and not shard.exists()


def test_external_download_record_survives_restart_offline_and_reconnect(tmp_path):
    from conftest import running_lab
    from modellab.downloads.safefs import CompletedFile
    data = tmp_path / 'lab'
    disk = tmp_path / 'disk'
    payload = b'notes on training ' * 200
    with running_lab(data) as lab:
        lid = location(lab, disk)
        settings = lab.client.put('/api/downloads/settings', json={'download_location_id': lid})
        assert settings.status_code == 200, settings.text
        service = lab.app.state.downloads
        # Queue without scheduling any network transfer; save exactly the bytes a paused writer owns.
        with service._lock:
            dto = service.start('https://example.org/notes.txt', 'notes', 'notes.txt', len(payload))
            did = dto['id']
            service.pause(did)
            r = service._records[did]
            with service.open_own(r, service.part_path(r), 'wb') as part:
                part.write(payload)
            r['received_bytes'] = len(payload)
            service._save(r)
        assert dto['location_id'] == lid
        assert len(list(disk.rglob('notes.txt.part'))) == 1
    disk.rename(tmp_path / 'away')
    disk.mkdir()
    with running_lab(data) as lab:
        service = lab.app.state.downloads
        dto = service.get(did)
        assert dto['state'] == 'paused' and dto['location_connected'] is False
        assert dto['received_bytes'] == len(payload)
        assert lab.client.post('/api/downloads/' + did + '/resume').status_code == 409
        assert not list(disk.iterdir())
    disk.rmdir()
    (tmp_path / 'away').rename(disk)
    with running_lab(data) as lab:
        service = lab.app.state.downloads
        assert service.get(did)['location_connected'] is True
        r = service._records[did]
        with service._own(r) as folder:
            verified = CompletedFile.capture(folder, 'notes.txt.part')
        assert verified.sha256(8192, lambda _: None) == hashlib.sha256(payload).hexdigest()


def test_bpe_child_places_mapped_shards_and_pipeline_keeps_inventory_offline(lab, tmp_path, monkeypatch):
    from modellab.datasets import shards
    from modellab.datasets.store import create_dataset
    from modellab.tokenisers.bpe import BPETokeniser
    from modellab.tokenisers.store import _new_info, _save_trained

    disk = tmp_path / "other"
    lid = location(lab, disk)
    dataset = create_dataset(lab.data_dir, "Sample")
    text = load_split(lab.data_dir, dataset.id, "val")
    bpe = BPETokeniser.train(text[:300], 260)
    tokeniser = _save_trained(lab.data_dir, lab.app.state.bus, _new_info("bpe", dataset.id, 260), bpe)
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
    result = encoded.token_source(lab.data_dir, dataset.id, tokeniser.id, "val", location_id=lid)
    assert result.mapped and result.tensor().tolist() == bpe.encode(text)
    result.close()
    def inventory():
        stages = lab.client.get(f"/api/datasets/{dataset.id}/pipeline").json()["stages"]
        return next(stage for stage in stages if stage["stage"] == "shards")["encodings"]
    [entry] = inventory()
    assert entry["location_id"] == lid and entry["connected"]
    assert entry["example"]["ids"] == bpe.encode(text)[:16]
    disk.rename(tmp_path / "away")
    [entry] = inventory()
    assert not entry["connected"] and entry["splits"]["validation"]["tokens"] == len(bpe.encode(text))


def test_linked_cleaning_preserves_prepared_text_and_rejects_a_changed_original(lab, tmp_path):
    disk = tmp_path / "disk"
    lid = location(lab, disk)
    folder = disk / "books"
    folder.mkdir()
    file = folder / "words.txt"
    file.write_text("the   fox\t\t jumped\n" * 20)
    source = {"type": "folder", "path": "books", "location_id": lid, "storage_mode": "in_place"}
    body = {"name": "Cleaned", "sources": [source], "cleaning": [{"name": "whitespace"}]}
    response = lab.client.post("/api/datasets", json=body)
    assert response.status_code == 200, response.text
    did = response.json()["id"]
    text = load_split(lab.data_dir, did, "train")
    assert "the fox" in text
    file.write_text("revised text with different words")
    with pytest.raises(LabError, match="changed"):
        load_split(lab.data_dir, did, "train")
    assert lab.client.get("/api/datasets/" + did).json()["source_availability"]["connected"] is False


def test_missing_token_inventory_keeps_published_shards_and_dataset_until_drive_returns(lab, tmp_path):
    from test_encoded import char_split
    dataset_id, tokeniser_id = char_split(lab)
    disk = tmp_path / "disk"
    lid = location(lab, disk)
    def read():
        return encoded.token_source(lab.data_dir, dataset_id, tokeniser_id, "train", location_id=lid)
    read().close()
    [saved] = disk.rglob("train-00000.bin")
    nearby = saved.parent / "my-note.txt"
    nearby.write_text("not a training file")
    manifest = lab.data_dir / "datasets" / dataset_id / "token-locations" / lid / tokeniser_id / "manifest.json"
    manifest.rename(manifest.with_suffix(".aside"))
    before = encoded.encodes
    with pytest.raises(LabError, match="missing|changed"):
        read()
    assert encoded.encodes == before
    manifest.with_suffix(".aside").rename(manifest)
    assert lab.client.delete("/api/tokenisers/" + tokeniser_id).status_code == 200
    disk.rename(tmp_path / "away")
    assert lab.client.delete("/api/datasets/" + dataset_id).status_code == 409
    assert lab.client.get("/api/datasets/" + dataset_id).status_code == 200
    (tmp_path / "away").rename(disk)
    assert lab.client.delete("/api/datasets/" + dataset_id).status_code == 200
    assert not saved.exists() and nearby.read_text() == "not a training file"


def test_external_shard_writer_recovers_after_interruption_at_each_side_of_rename(lab, tmp_path, monkeypatch):
    from test_encoded import char_split
    from modellab.datasets import token_location
    from modellab.tokenisers.encode_process import ShardWriter
    from modellab.downloads.safefs import Folder

    did, tid = char_split(lab)
    disk = tmp_path / "disk"
    lid = location(lab, disk)
    local, placement = token_location.prepare(lab.data_dir, did, tid, lid)
    args = (local, "train", "uint16", 5, {"text": "same"}, placement)
    partial = ShardWriter(*args)
    partial.add(3, [1, 2, 3])
    partial._flush()
    partial._partial.close()  # process interruption before completing the first shard
    writer = ShardWriter(*args)
    assert not list(disk.rglob("*.tmp"))
    rename = Folder.rename_exclusive
    def interrupted(self, name, dest, target):
        rename(self, name, dest, target)
        raise OSError("interrupted immediately after atomic publication")
    with monkeypatch.context() as m:
        m.setattr(Folder, "rename_exclusive", interrupted)
        with pytest.raises((OSError, LabError)), writer:
            writer.add(3, [1, 2, 3])
            writer.close()
    with ShardWriter(*args) as resumed:
        assert resumed.resume_char == 3
        resumed.add(5, [4, 5])
        shards = resumed.close()
    with token_location.opened(placement) as folder:
        assert TokenSource.open(folder, shards, "uint16").tensor().tolist() == [1, 2, 3, 4, 5]


def test_preflight_reads_only_selected_external_byte_pair_inventory(lab, tmp_path):
    from conftest import TINY_RUN_CONFIG
    from modellab.datasets.store import create_dataset
    from modellab.tokenisers.bpe import BPETokeniser
    from modellab.tokenisers.store import _new_info, _save_trained

    disk = tmp_path / "text-drive"
    lid = location(lab, disk)
    other = tmp_path / "unused"
    other.mkdir()
    response = lab.client.post("/api/storage/locations", json={"name": "Unused drive", "path": str(other)})
    assert response.status_code == 201
    other_id = response.json()["id"]
    dataset = create_dataset(lab.data_dir, "Sample")
    text = load_split(lab.data_dir, dataset.id, "train")
    bpe = BPETokeniser.train(text[:300], 260)
    tokeniser = _save_trained(lab.data_dir, lab.app.state.bus, _new_info("bpe", dataset.id, 260), bpe)
    stored = encoded.token_source(lab.data_dir, dataset.id, tokeniser.id, "train", location_id=lid)
    assert len(stored) == len(bpe.encode(text))
    count = len(stored)
    stored.close()
    before = encoded.encodes

    def estimate(location_id):
        config = {**TINY_RUN_CONFIG, "dataset_id": dataset.id, "tokeniser_id": tokeniser.id, "token_location_id": location_id}
        return lab.client.post("/api/kinds/gpt/estimate", json={"config": config})

    assert estimate(lid).json()["data"]["train_tokens"] == count
    assert estimate("local").json()["data"]["train_tokens"] is None
    assert estimate(other_id).json()["data"]["train_tokens"] is None
    assert not list(other.iterdir())
    disk.rename(tmp_path / "offline")
    assert estimate(lid).json()["error"]["code"] == "location_offline"
    assert encoded.encodes == before
    assert not encoded.shard_folder(lab.data_dir, dataset.id, tokeniser.id).exists()


@pytest.mark.parametrize("moment", ["partial", "before_rename", "after_rename", "missing_manifest"])
def test_deleting_external_tokens_settles_known_work_and_preserves_uncertain_files(lab, tmp_path, monkeypatch, moment):
    from test_encoded import char_split
    from modellab.datasets import token_location
    from modellab.downloads.safefs import Folder
    from modellab.tokenisers.encode_process import ShardWriter

    did, tid = char_split(lab)
    disk = tmp_path / "disk"
    lid = location(lab, disk)
    local, placement = token_location.prepare(lab.data_dir, did, tid, lid)
    if moment == "missing_manifest":
        encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid).close()
        (local / "manifest.json").rename(local / "saved.aside")
    else:
        writer = ShardWriter(local, "train", "uint16", 5, {"text": "same"}, placement)
        writer.add(3, [1, 2, 3])
        if moment == "partial":
            writer._flush()
            writer._partial.close()
        else:
            rename = Folder.rename_exclusive
            def stop(self, name, dest, target):
                if moment == "after_rename":
                    rename(self, name, dest, target)
                raise OSError("interrupted at publication")
            with monkeypatch.context() as m, pytest.raises((LabError, OSError)), writer:
                m.setattr(Folder, "rename_exclusive", stop)
                writer.close()
    with token_location.opened(placement) as folder:
        folder.write("my-note.txt", b"leave this alone")
    assert lab.client.delete(f"/api/tokenisers/{tid}").status_code == 200
    response = lab.client.delete(f"/api/datasets/{did}")
    if moment == "missing_manifest":
        assert response.status_code == 409
        assert list(disk.rglob("train-*.bin")) and lab.client.get(f"/api/datasets/{did}").status_code == 200
    else:
        assert response.status_code == 200, response.text
        assert not list(disk.rglob("*.tmp")) and not list(disk.rglob("*.bin"))
    assert next(disk.rglob("my-note.txt")).read_bytes() == b"leave this alone"


@pytest.mark.parametrize("damage", ["omitted", "reordered", "repeated"])
def test_external_cache_pipeline_and_preflight_reject_inconsistent_split_membership(lab, tmp_path, monkeypatch, damage):
    import json
    from test_encoded import char_split
    from modellab.datasets import shards
    did, tid = char_split(lab)
    lid = location(lab, tmp_path / "disk")
    monkeypatch.setattr(shards, "SHARD_BYTES", 4000)
    def load():
        return encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid)
    load().close()
    manifest = lab.data_dir / "datasets" / did / "token-locations" / lid / tid / "manifest.json"
    data = json.loads(manifest.read_text())
    rows = data["splits"]["train"]["shards"]
    assert len(rows) >= 3
    if damage == "omitted":
        rows.pop()
    elif damage == "reordered":
        rows[0], rows[1] = rows[1], rows[0]
    else:
        rows[1] = rows[0]
    manifest.write_text(json.dumps(data))
    before = encoded.encodes
    with pytest.raises(LabError):
        load()
    with pytest.raises(LabError):
        encoded.known_tokens(lab.data_dir, did, tid, location_id=lid)
    assert lab.client.get(f"/api/datasets/{did}/pipeline").status_code == 409
    assert encoded.encodes == before


@pytest.mark.parametrize("other_local", [True, False])
def test_downloads_reserve_room_for_other_destinations_on_the_same_filesystem(lab, tmp_path, monkeypatch, other_local):
    first = location(lab, tmp_path / "first")
    second = "local"
    if not other_local:
        path = tmp_path / "second"
        path.mkdir()
        response = lab.client.post("/api/storage/locations", json={"name": "Second drive", "path": str(path)})
        assert response.status_code == 201
        second = response.json()["id"]
    service = lab.app.state.downloads
    monkeypatch.setattr(service, "_run_worker", lambda _: None)
    monkeypatch.setattr(service, "_destination_free", lambda _: service.reserve() + 100)
    with service._lock:
        dto = service.start("https://example.org/a", "one", "a", 60, location_id=first)
        service.pause(dto["id"])
        with pytest.raises(LabError, match="not room"):
            service.start("https://example.org/b", "two", "b", 60, location_id=second)
    assert service.pending_bytes(location_id=second) == 60


def test_dataset_list_checks_drive_once_without_opening_each_linked_document(lab, tmp_path, monkeypatch):
    from modellab.datasets import linked
    disk = tmp_path / "drive"
    lid = location(lab, disk)
    folder = disk / "books"
    folder.mkdir()
    for i in range(20):
        (folder / f"{i}.txt").write_text("distinct chapter " + str(i))
    did = dataset(lab, lid, "in_place")["id"]
    opened = []
    original = linked.original
    def count(*args):
        opened.append(1)
        return original(*args)
    monkeypatch.setattr(linked, "original", count)
    assert lab.client.get("/api/datasets").json()[0]["source_availability"]["connected"]
    assert not opened
    (folder / "0.txt").write_text("replaced contents")
    assert not lab.client.get(f"/api/datasets/{did}").json()["source_availability"]["connected"]


@pytest.mark.parametrize("damage", ["omitted", "reordered", "repeated", "end", "count", "dtype"])
def test_inconsistent_external_progress_never_resumes(lab, tmp_path, damage):
    import json
    from test_encoded import char_split
    from modellab.datasets import token_location
    from modellab.tokenisers.encode_process import ShardWriter

    did, tid = char_split(lab)
    lid = location(lab, tmp_path / "disk")
    local, placement = token_location.prepare(lab.data_dir, did, tid, lid)
    args = (local, "train", "uint16", 2, {"text": "same"}, placement)
    with ShardWriter(*args) as writer:
        for end in range(2, 7, 2):
            writer.add(end, [7, 8])
        writer.close()
    path = local / ".train.progress.json"
    progress = json.loads(path.read_text())
    rows = progress["shards"]
    if damage == "omitted":
        rows.pop()
    elif damage == "reordered":
        rows.reverse()
    elif damage == "repeated":
        rows[1] = rows[0]
    elif damage == "end":
        rows[1]["end_char"] = rows[0]["end_char"]
    elif damage == "dtype":
        progress["dtype"] = "other"
    else:
        rows[0]["tokens"] = 1
    path.write_text(json.dumps(progress))
    with pytest.raises(LabError):
        ShardWriter(*args)
    assert lab.client.delete(f"/api/tokenisers/{tid}").status_code == 200
    response = lab.client.delete(f"/api/datasets/{did}")
    assert response.status_code == 409 and (local / "placement.json").exists()


def test_download_space_probe_uses_registered_payload_directory(tmp_path):
    from modellab.downloads.service import DownloadService

    data = tmp_path / "lab"
    metadata = data / "downloads"
    payload = tmp_path / "large-files"
    metadata.mkdir(parents=True)
    payload.mkdir()
    (metadata / "files").symlink_to(payload, target_is_directory=True)
    paths = []
    def free(path):
        paths.append(path)
        return 1000
    service = DownloadService(data, free_bytes=free, reserve_bytes=0)
    try:
        service.check_room(100)
        assert paths == [payload.resolve()]
        assert service._destination_device("local") == payload.stat().st_dev
    finally:
        service.close()


def test_download_queue_reserves_location_until_its_local_record_exists(lab, tmp_path, monkeypatch):
    service = lab.app.state.downloads
    lid = location(lab, tmp_path / "disk")
    save = service._save
    results = []

    def before_save(record, *args):
        if not results:
            response = lab.client.delete(f"/api/storage/locations/{lid}")
            results.append((response.status_code, response.json()))
        return save(record, *args)

    monkeypatch.setattr(service, "_save", before_save)
    with service._lock:
        record = service.start("https://example.test/book", title="Book", file_name="book", location_id=lid)
        service.pause(record["id"])
    assert results[0][0] == 409 and results[0][1]["error"]["code"] == "location_in_use"


def test_active_external_encode_prevents_deleting_its_dataset(lab, tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from test_encoded import char_split
    from modellab.datasets.store import create_dataset

    _, tid = char_split(lab)
    # A tokeniser can be used on a second dataset, independently of its training dataset.
    source = tmp_path / "other"
    source.mkdir()
    (source / "book.txt").write_text("Different words. " * 30)
    did = create_dataset(lab.data_dir, "Other", str(source)).id
    lid = location(lab, tmp_path / "disk")
    writing, finish = threading.Event(), threading.Event()
    encode = encoded._encode_here

    def wait_to_encode(*args):
        writing.set()
        assert finish.wait(10)
        return encode(*args)

    monkeypatch.setattr(encoded, "_encode_here", wait_to_encode)
    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(encoded.token_source, lab.data_dir, did, tid, "train", location_id=lid)
        try:
            assert writing.wait(10)
            reply = lab.client.delete(f"/api/datasets/{did}")
            assert reply.status_code == 409 and reply.json()["error"]["code"] == "dataset_in_use"
        finally:
            finish.set()
        future.result().close()
    assert lab.client.delete(f"/api/datasets/{did}").status_code == 200


def test_first_token_request_offline_creates_no_empty_placement(lab, tmp_path):
    from test_encoded import char_split
    did, tid = char_split(lab)
    disk = tmp_path / "disk"
    lid = location(lab, disk)
    disk.rename(tmp_path / "away")
    with pytest.raises(LabError):
        encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid)
    assert not (lab.data_dir / "datasets" / did / "token-locations").exists()


@pytest.mark.parametrize("refusal", ["namespace", "tokeniser"])
def test_refused_first_token_placement_keeps_pipeline_deletion_and_forget_available(lab, tmp_path, monkeypatch, refusal):
    from test_encoded import char_split
    from modellab.downloads.safefs import Folder

    did, tid = char_split(lab)
    drive = tmp_path / "read-only"
    lid = location(lab, drive)
    original = drive / "notes.txt"
    original.write_bytes(b"keep")
    mkdir = Folder.mkdir

    def read_only(folder, name):
        if (refusal == "namespace" and folder.path == drive) or (refusal == "tokeniser" and name == tid):
            raise PermissionError("The selected drive is read-only")
        return mkdir(folder, name)

    with monkeypatch.context() as patch:
        patch.setattr(Folder, "mkdir", read_only)
        with pytest.raises(LabError) as blocked:
            encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid)
        assert blocked.value.code == "location_write_failed"
    response = lab.client.get(f"/api/datasets/{did}/pipeline")
    assert response.status_code == 200, response.text
    assert lab.client.delete(f"/api/storage/locations/{lid}").status_code == 200
    assert lab.client.delete(f"/api/tokenisers/{tid}").status_code == 200
    assert lab.client.delete(f"/api/datasets/{did}").status_code == 200
    assert original.read_bytes() == b"keep"


def test_lost_placement_receipt_keeps_dataset_and_never_recreates_missing_external_folder(lab, tmp_path):
    from test_encoded import char_split
    did, tid = char_split(lab)
    drive = tmp_path / "drive"
    lid = location(lab, drive)
    encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid).close()
    local = lab.data_dir / "datasets" / did / "token-locations" / lid / tid
    (local / "placement.json").rename(local / "misplaced-receipt")
    external = next(drive.rglob("train-00000.bin")).parent
    stored = external.with_name("original-token-files")
    external.rename(stored)
    with pytest.raises(LabError) as blocked:
        encoded.token_source(lab.data_dir, did, tid, "train", location_id=lid)
    assert blocked.value.code == "token_files_unavailable" and not external.exists()
    assert (stored / "train-00000.bin").is_file()
    assert lab.client.delete(f"/api/tokenisers/{tid}").status_code == 200
    assert lab.client.delete(f"/api/datasets/{did}").status_code == 409
    assert lab.client.delete(f"/api/storage/locations/{lid}").status_code == 409


@pytest.mark.parametrize("local_transfer", [False, True])
def test_external_queue_stays_available_when_local_payload_drive_disconnects(tmp_path, local_transfer):
    from conftest import running_lab

    data, payload = tmp_path / "lab", tmp_path / "local-payload"
    (data / "downloads").mkdir(parents=True)
    payload.mkdir()
    (data / "downloads" / "files").symlink_to(payload, target_is_directory=True)
    with running_lab(data) as lab:
        lid = location(lab, tmp_path / "external")
        service = lab.app.state.downloads
        with service._lock:
            if local_transfer:
                first = service.start("https://example.test/a", "Local", "a", 10)
                service.pause(first["id"])
            payload.rename(tmp_path / "disconnected")
            service.check_room(1, location_id=lid)
            remote = service.start("https://example.test/b", "Other drive", "b", 20, location_id=lid)
            service.pause(remote["id"])
        plan = lab.client.get("/api/downloads/plan")
        assert plan.status_code == 200
        assert plan.json()["disk"]["free_bytes"] is None and plan.json()["disk"]["free_after_bytes"] is None
        assert remote["id"] in {row["id"] for row in plan.json()["queue"]}
        assert service.pending_bytes(location_id=lid) == 20 + (10 if local_transfer else 0)
        assert lab.client.get(f"/api/downloads/{remote['id']}").json()["destination"]["free_bytes"] is not None
        with pytest.raises(LabError) as blocked:
            service.check_room(1, location_id="local")
        assert blocked.value.code == "location_offline"
        if local_transfer:
            view = lab.client.get(f"/api/downloads/{first['id']}")
            assert view.status_code == 200 and view.json()["destination"]["free_bytes"] is None
        assert not payload.exists()
        (tmp_path / "disconnected").rename(payload)
        assert lab.client.get("/api/downloads/plan").json()["disk"]["free_bytes"] is not None


def test_offline_local_payload_during_restart_preserves_downloads_and_external_registration(tmp_path):
    from conftest import running_lab

    data, payload = tmp_path / "lab", tmp_path / "local-payload"
    (data / "downloads").mkdir(parents=True)
    payload.mkdir()
    (data / "downloads" / "files").symlink_to(payload, target_is_directory=True)
    with running_lab(data) as lab:
        lid = location(lab, tmp_path / "external")
        service = lab.app.state.downloads
        with service._lock:
            local = service.start("https://example.test/a", "On removable disk", "a", 10)
            service.pause(local["id"])
            record = service._get(local["id"])
            with service.open_own(record, service.part_path(record), "wb") as part:
                part.write(b"abcd")
            record["received_bytes"] = 4
            service._save(record, durable=True)
    saved = tmp_path / "unplugged"
    payload.rename(saved)
    with running_lab(data) as lab:
        assert lab.client.get("/api/downloads/plan").status_code == 200
        service = lab.app.state.downloads
        assert service.pending_bytes(location_id=lid) == 6
        with service._lock:
            remote = service.start("https://example.test/b", "On external", "b", 20, location_id=lid)
            service.pause(remote["id"])
        detail = lab.client.get(f"/api/downloads/{local['id']}").json()
        assert detail["download"]["received_bytes"] == 4 and detail["destination"]["free_bytes"] is None
        assert not payload.exists()
        payload.mkdir()
        assert lab.client.get("/api/downloads/plan").json()["disk"]["free_bytes"] is None
        assert not list(payload.iterdir())
        payload.rmdir()
        saved.rename(payload)
        assert lab.client.get("/api/downloads/plan").json()["disk"]["free_bytes"] is not None
        assert (payload / local["id"] / "a.part").read_bytes() == b"abcd"


def test_reset_forgets_local_payload_receipt_and_keeps_external_bytes(tmp_path):
    from conftest import running_lab
    from test_reset_data import preview, reset

    data, drive = tmp_path / "lab", tmp_path / "removable"
    (data / "downloads").mkdir(parents=True)
    drive.mkdir()
    (drive / "keep.txt").write_bytes(b"keep this file on the drive")
    (data / "downloads" / "files").symlink_to(drive, target_is_directory=True)
    with running_lab(data) as lab:
        receipt = data / "downloads" / ".local-payload"
        assert receipt.is_file()
        plan = preview(lab)
        assert reset(lab, plan).status_code == 200
        assert not receipt.exists()
        assert (drive / "keep.txt").read_bytes() == b"keep this file on the drive"
