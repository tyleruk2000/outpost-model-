"""The saved counting lesson through the same routes and files a learner uses."""
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import pytest

from conftest import running_lab
from modellab.datasets.store import DatasetInfo
from shared_deletion import delete_item

BASE = "/api/ngram"


def inputs(lab, train="ababa", val="baaa", *, private=False, kind="char", dataset_id="dada00000001"):
    directory = lab.data_dir / "datasets" / dataset_id
    directory.mkdir(parents=True)
    info = DatasetInfo(dataset_id, "Local writing", None, [], [], len(train), len(val),
                       "2026-11-30", train[:40], private=private)
    (directory / "info.json").write_text(json.dumps(asdict(info)))
    for split, text in (("train", train), ("val", val)):
        (directory / f"{split}.txt").write_text(text, encoding="utf-8")
    body = {"dataset_id": dataset_id, "type": kind}
    if kind == "bpe":
        body["vocab_size"] = 257
    response = lab.client.post("/api/tokenisers", json=body)
    assert response.status_code == 200, response.text
    tokeniser_id = response.json()["id"]
    deadline = time.monotonic() + 30
    while lab.client.get(f"/api/tokenisers/{tokeniser_id}").json()["status"] == "training":
        assert time.monotonic() < deadline
        time.sleep(.02)
    return {"dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "order": 3, "alpha": 1}


def start(lab, settings):
    response = lab.client.post(f"{BASE}/fit", json=settings)
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


def finished(lab, job_id):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        response = lab.client.get(f"{BASE}/jobs/{job_id}")
        assert response.status_code == 200, response.text
        value = response.json()
        if value["state"] != "running":
            return value
        time.sleep(.01)
    pytest.fail("The lesson did not finish.")


def fit(lab, settings):
    job_id = start(lab, settings)
    job = finished(lab, job_id)
    assert job["state"] == "completed", job
    return job_id, job["result"]["model_id"]


def stream(lab, url, body):
    response = lab.client.post(f"{url}/continue", json=body)
    assert response.status_code == 200, response.text
    return [json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line]


def test_fitted_counts_reopen_and_export(lab, tmp_path, monkeypatch):
    settings = inputs(lab)
    # One physical read covers only two tokens. A three-token history and target
    # can only be counted if history carries between reads.
    from modellab.ngram import service
    monkeypatch.setattr(service, "CHUNK_IDS", 2)
    monkeypatch.setattr(service.encoded.sh, "SHARD_BYTES", 4)
    job, model = fit(lab, settings)
    url = f"{BASE}/models/{model}"
    info = lab.client.get(url).json()
    assert len(list((lab.data_dir / "datasets").rglob("train-*.bin"))) == 3
    assert (info["training_tokens"], info["contexts"], info["pairs"]) == (5, 4, 4)
    assert info["input_evidence"]["splits"]["train"]["ids_sha256"] == hashlib.sha256(
        bytes.fromhex("0100000002000000010000000200000001000000")).hexdigest()
    def inspect(lab, text, candidate):
        response = lab.client.post(url + "/inspect", json={"text": text, "candidate_id": candidate})
        assert response.status_code == 200
        return response.json()
    assert inspect(lab, "aba", 2)["candidate_count"] == 1
    assert inspect(lab, "a", 1)["candidate_count"] == 0  # aa occurs only in validation.
    options = {"ids": [2, 1], "seed": 6, "max_new_tokens": 16}
    first = stream(lab, url, options)
    assert len([event for event in first if "token" in event]) == 16
    raw = lab.client.get(url + "/export").content
    assert raw == (lab.data_dir / "ngram" / f"{model}.json").read_bytes()
    assert len(raw) == info["saved_bytes"]
    from modellab.ngram.store import load_artifact, save_artifact
    path = tmp_path / "portable.json"
    path.write_bytes(raw)
    saved = load_artifact(path)
    assert saved.model.rows[(2, 1)].counts == {2: 1}
    save_artifact(tmp_path / "again.json", saved)
    assert (tmp_path / "again.json").read_bytes() == raw
    with running_lab(lab.data_dir) as reopened:
        assert reopened.client.get(url).json() == info
        assert inspect(reopened, "aba", 2) == inspect(lab, "aba", 2)
        assert stream(reopened, url, options) == first
    assert finished(lab, job)["result"] == {"model_id": model}


def test_model_collection_empty_and_limits(lab):
    result = lab.client.get(BASE + "/models")
    assert result.status_code == 200
    payload = result.json()
    assert payload["models"] == []
    assert payload["limits"]["max_new_tokens"] >= 256


def test_private_consent_follows_the_model_after_source_removal(lab, tmp_path):
    settings = inputs(lab, private=True)
    _, model = fit(lab, settings)
    url = f"{BASE}/models/{model}"
    (lab.data_dir / "tokenisers" / settings["tokeniser_id"]).rename(tmp_path / "moved-tokeniser")
    removal = delete_item(lab.client, "dataset", settings["dataset_id"])
    assert removal.status_code == 200, removal.text
    body = {"text": "ab", "max_new_tokens": 2}
    refusal = lab.client.post(url + "/continue", json=body)
    assert refusal.status_code == 403
    assert refusal.json()["error"]["code"] == "private_training_data"
    assert stream(lab, url, {**body, "confirm_private": True})[-1]["done"]


def test_fit_refuses_another_datasets_tokeniser_before_encoding(lab):
    private = inputs(lab, train="private pieces " * 12, private=True, kind="bpe")
    public = inputs(lab, dataset_id="dada00000002")
    job = finished(lab, start(lab, {**public, "tokeniser_id": private["tokeniser_id"]}))
    assert job["state"] == "failed" and job["error"]["code"] == "ngram_tokeniser_dataset", job
    assert "dataset" in job["error"]["hint"] and "tokeniser" in job["error"]["hint"]
    assert not (lab.data_dir / "datasets" / public["dataset_id"] / "encoded").exists()
    assert lab.client.get(BASE + "/models").json()["models"] == []


def test_damaged_model_does_not_hide_sibling_and_can_be_deleted(lab):
    _, good = fit(lab, inputs(lab))
    bad = "aaaaaaaaaaaa4aaabaaaaaaaaaaaaaaa"
    folder = lab.data_dir / "ngram"
    (folder / (bad + ".json")).write_text('{"version":99}')
    listing = lab.client.get(BASE + "/models").json()["models"]
    assert {model["id"] for model in listing} == {good, bad}
    assert next(model for model in listing if model["id"] == bad)["error"]["hint"]
    for suffix in ("", "/export"):
        assert lab.client.get(f"{BASE}/models/{bad}" + suffix).status_code == 409
    sentinel = lab.data_dir / "keep.txt"
    sentinel.write_text("keep")
    assert delete_item(lab.client, "ngram-model", bad).status_code == 200
    from test_reset_data import preview, reset
    plan = preview(lab)
    assert next(entry for entry in plan["entries"] if entry["path"] == "ngram")["count"] == 1
    assert reset(lab, plan).status_code == 200
    assert sentinel.read_text() == "keep" and not folder.exists()


def test_exact_unicode_decode_across_requests(lab):
    settings = inputs(lab, train="é é é é", val="éé", kind="bpe")
    _, model = fit(lab, settings)
    url = f"{BASE}/models/{model}"
    first = stream(lab, url, {"ids": [97], "seed": 566, "max_new_tokens": 1})
    assert first[1]["token"] == {"id": 195, "text": "�"}
    second = stream(lab, url, {"ids": first[-1]["ids"], "seed": 333, "max_new_tokens": 1})
    assert second[1]["history_ids"] == [97, 195]
    assert second[1]["token"] == {"id": 169, "text": "�"}
    assert second[-1] == {"done": True, "text": "aé", "ids": [97, 195, 169],
                          "text_edit": {"remove_chars": 1, "append_from": 1}}
    by_ids = lab.client.post(url + "/inspect", json={"ids": second[-1]["ids"]}).json()
    by_text = lab.client.post(url + "/inspect", json={"text": "aé"}).json()
    assert by_ids["history_ids"] == [195, 169] and by_text["history_ids"] == [97, 256]


def test_direct_request_bounds_and_types(lab):
    settings = inputs(lab)
    _, model = fit(lab, settings)
    url = f"{BASE}/models/{model}"
    for extra in ({"max_new_tokens": 4097}, {"temperature": True}, {"temperature": -1},
                  {"confirm_private": 1}, {"ids": [False]}, {"ids": [3]}, {"ids": [0]*8193},
                  {"ids": None, "text": "😊" * 1025}, {"seed": 1 << 64}, {"text": "a"}):
        assert 400 <= lab.client.post(url + "/continue", json={"ids": [1], **extra}).status_code < 500
    for field, value in (("alpha", True), ("order", 2.5), ("order", True), ("alpha", -1)):
        assert lab.client.post(BASE + "/fit", json={**settings, field: value}).status_code == 422
    for raw in ('{"text":"a","temperature":NaN}', '{"text":"a","temperature":1e999}'):
        assert lab.client.post(url + "/continue", content=raw, headers={"content-type": "application/json"}).status_code == 422


@pytest.mark.parametrize("split,cap", [("train", 4), ("val", 3), ("source", 8), ("too_short", 0)])
def test_size_refusal_before_counting(lab, monkeypatch, split, cap):
    from modellab.ngram import service, limits
    settings = inputs(lab, train="a😊aaa" if split == "source" else "ababa", val="a" if split == "too_short" else "baaa")
    if split == "source":
        # Undercount characters in the manifest: actual UTF-8 bytes must still be checked.
        folder = lab.data_dir / "datasets" / settings["dataset_id"]
        info = json.loads((folder / "info.json").read_text())
        info.update(train_chars=2, val_chars=1)
        (folder / "info.json").write_text(json.dumps(info))
        monkeypatch.setattr(limits, "MAX_SOURCE_BYTES", 11)
        monkeypatch.setattr(service.encoded, "token_source", lambda *a, **kw: pytest.fail("Encoded an oversized source"))
    elif split in ("train", "val"):
        monkeypatch.setattr(limits, "MAX_" + split.upper() + "_IDS", cap)
    monkeypatch.setattr(service, "fit_counts", lambda *a, **kw: pytest.fail("Counted an oversized or short split"))
    job = finished(lab, start(lab, settings))
    assert job["state"] == "failed" and job["error"]["code"] == "ngram_limit", job
    assert lab.client.get(BASE + "/models").json()["models"] == []


@pytest.mark.parametrize("phase", ["counting", "saving"])
def test_cancel_wins_before_publication_and_releases_readers(lab, monkeypatch, phase):
    from threading import Event
    from contextlib import contextmanager
    from modellab.ngram import service, store
    from test_reset_data import reset
    settings = inputs(lab)
    reached, release = Event(), Event()
    def hold():
        reached.set()
        assert release.wait(10)
    if phase == "saving":
        original = store.staged_artifact
        @contextmanager
        def delayed(*args):
            with original(*args) as staged:
                hold()
                yield staged
        monkeypatch.setattr(store, "staged_artifact", delayed)
    else:
        monkeypatch.setattr(service, "CHUNK_IDS", 2)
        original = service.Job.progress
        def delayed(self, stage, done=0, total=0, **facts):
            original(self, stage, done, total, **facts)
            if stage == "counting" and done == 2:
                hold()
        monkeypatch.setattr(service.Job, "progress", delayed)
    job_id = start(lab, settings)
    try:
        assert reached.wait(10)
        status = lab.client.get(f"{BASE}/jobs/{job_id}").json()
        assert status["state"] == "running" and status["stage"] == phase
        if phase == "counting":
            assert (status["done"], status["total"], status["contexts"], status["pairs"]) == (2, 5, 1, 1)
        assert lab.client.post(BASE + "/fit", json=settings).status_code == 409
        assert reset(lab).status_code == 409
        assert lab.client.post(f"{BASE}/jobs/{job_id}/cancel").status_code == 200
    finally:
        release.set()
    assert finished(lab, job_id)["state"] == "cancelled"
    assert not list((lab.data_dir / "ngram").iterdir())
    assert reset(lab).status_code == 200
    assert lab.client.get(f"{BASE}/jobs/{job_id}").status_code == 404


def test_linked_collection_never_reads_or_deletes_outside(lab, tmp_path):
    settings = inputs(lab)
    outside = tmp_path / "outside"
    outside.mkdir()
    model_id = "aaaaaaaaaaaa4aaabaaaaaaaaaaaaaaa"
    sentinel = outside / (model_id + ".json")
    sentinel.write_bytes(b"keep")
    (lab.data_dir / "ngram").symlink_to(outside)
    assert finished(lab, start(lab, settings))["state"] == "failed"
    assert lab.client.get(BASE + "/models").status_code == 409
    assert lab.client.get(f"{BASE}/models/{model_id}/export").status_code == 409
    assert delete_item(lab.client, "ngram-model", model_id).status_code == 409
    assert lab.client.get("/api/settings/reset-preview").status_code == 409
    assert list(outside.iterdir()) == [sentinel] and sentinel.read_bytes() == b"keep"


def test_changed_source_during_preparation_cannot_publish(lab, monkeypatch):
    from modellab.ngram import service
    settings = inputs(lab)
    original = service.encoded.token_source
    def changed(data_dir, dataset_id, tokeniser_id, split, **kwargs):
        if split == "train":
            (data_dir / "datasets" / dataset_id / "train.txt").write_text("bbabb")
        return original(data_dir, dataset_id, tokeniser_id, split, **kwargs)
    monkeypatch.setattr(service.encoded, "token_source", changed)
    result = finished(lab, start(lab, settings))
    assert result["state"] == "failed" and result["error"]["code"] == "input_evidence_mismatch"
    assert lab.client.get(BASE + "/models").json()["models"] == []


def test_external_token_location_checked_for_room_before_encoding(lab, tmp_path, monkeypatch):
    from test_locations import add
    from modellab.downloads.safefs import Folder
    folder = tmp_path / "token-drive"
    location = add(lab, folder)
    settings = {**inputs(lab), "token_location_id": location}
    original = Folder.free_bytes
    monkeypatch.setattr(Folder, "free_bytes", lambda self: 0 if self.path == folder.resolve() else original(self))
    job = finished(lab, start(lab, settings))
    assert job["state"] == "failed" and job["error"]["code"] == "ngram_limit"
    assert not (lab.data_dir / "datasets" / settings["dataset_id"] / "encoded").exists()


def test_disconnect_after_first_draw_releases_admission(lab, monkeypatch):
    import asyncio
    from modellab.ngram import routes
    settings = inputs(lab)
    _, mid = fit(lab, settings)
    original = routes.continuation
    draws = []
    def observed(*args, **kwargs):
        for step in original(*args, **kwargs):
            draws.append(step["index"])
            yield step
    monkeypatch.setattr(routes, "continuation", observed)
    url = f"{BASE}/models/{mid}/continue"
    async def call():
        disconnected = asyncio.Event()
        sent = False
        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": b'{"ids":[1],"max_new_tokens":500}', "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}
        async def send(message):
            if message["type"] == "http.response.body" and b'"index":0' in message["body"]:
                disconnected.set()
        scope = {"type": "http", "method": "POST", "path": url, "headers": [
            (b"host", b"testserver"), (b"content-type", b"application/json")], "query_string": b"", "root_path": ""}
        await lab.app(scope, receive, send)
    asyncio.run(call())
    assert 1 <= len(draws) < 500
    assert delete_item(lab.client, "ngram-model", mid).status_code == 200


def test_busy_model_cannot_be_deleted_and_late_cancel_preserves_completion(lab):
    from threading import Event
    _, mid = fit(lab, inputs(lab))
    reached, release = Event(), Event()
    def score(job):
        reached.set()
        assert release.wait(10)
        job.complete({"model_id": mid})
    job_id = lab.app.state.ngram.start("scoring", score, model_id=mid)
    try:
        assert reached.wait(5)
        assert delete_item(lab.client, "ngram-model", mid).status_code == 409
    finally:
        release.set()
    assert finished(lab, job_id)["state"] == "completed"
    assert lab.client.post(f"{BASE}/jobs/{job_id}/cancel").json()["state"] == "completed"
    assert delete_item(lab.client, "ngram-model", mid).status_code == 200


def test_unsafe_artifact_files_are_never_followed(lab, tmp_path):
    import os
    _, mid = fit(lab, inputs(lab))
    path = lab.data_dir / "ngram" / (mid + ".json")
    sentinel = tmp_path / "outside.json"
    path.rename(sentinel)
    original = sentinel.read_bytes()
    # A symbolic link and a FIFO are refused by the preview; a hard link is a plain file
    # there, so it is removed, which removes only that name. What a link points to is never touched.
    for link, status in ((lambda: path.symlink_to(sentinel), 409), (lambda: os.link(sentinel, path), 200),
                         (lambda: os.mkfifo(path), 409)):
        link()
        assert lab.client.get(f"{BASE}/models/{mid}/export").status_code == 409
        removal = delete_item(lab.client, "ngram-model", mid)
        assert removal.status_code == status, removal.text
        assert sentinel.read_bytes() == original
        if status == 409:
            assert removal.json()["error"]["code"] == "deletion_not_ours"
            path.unlink()
        assert not path.exists() and not path.is_symlink()


def test_untrusted_tokeniser_descriptor_preflight(lab):
    from modellab.ngram.store import checked_tokeniser
    for desc in [
        {"type": "char", "chars": ["a", "a"]}, {"type": "char", "chars": [True]},
        {"type": "bpe", "merges": [{"left": False, "right": 2, "count": 1}]},
        {"type": "bpe", "merges": [{"left": 256, "right": 64, "count": 1}]},
        {"type": "bpe", "merges": [{"left": 1, "right": 2, "count": 1}] * 2},
        {"type": "bpe", "merges": [{"left": i, "right": i, "count": 1} for i in range(255, 307)]},
    ]:
        with pytest.raises(ValueError):
            checked_tokeniser(json.dumps(desc).encode())
    settings = inputs(lab)
    (lab.data_dir / "tokenisers" / settings["tokeniser_id"] / "tokeniser.json").write_text(json.dumps(desc))
    job = finished(lab, start(lab, settings))
    assert job["state"] == "failed" and job["error"]["code"] == "ngram_tokeniser"


def test_model_decoder_rejects_invalid_schema_rows_and_evidence(lab, tmp_path):
    from modellab.ngram.store import load_artifact
    from modellab.errors import LabError
    _, mid = fit(lab, inputs(lab))
    path = lab.data_dir / "ngram" / (mid + ".json")
    good = json.loads(path.read_bytes())
    copies = []
    for field, value in (("version", True), ("version", 2), ("id", "bad"), ("order", True),
                         ("pairs", True), ("contexts", 8), ("dataset_private", 0), ("fit_seconds", -1),
                         ("fit_seconds", float("inf")), ("alpha", float("nan")), ("vocab_size", 99)):
        copies.append({**good, "header": {**good["header"], field: value}})
    for row in ([[True], 2, [2, 2]], [[1], 2, [2, 1, 2, 1]], [[1], 2, [2, 1]], [[1], 2, [2, True]],
                [[1, 0, 2], 2, [2, 2]], [[1], 2, [3, 2]], [[1], True, [2, 1]], [[1], 3, [2, 3]]):
        copies.append({**good, "rows": [row, *good["rows"][1:]]})
    copies.append({**good, "rows": [good["rows"][0], *good["rows"][:-1]]})
    ev = good["header"]["input_evidence"]
    copies.append({**good, "header": {**good["header"], "input_evidence": {**ev, "tokeniser_sha256": "1"*64}}})
    for bad in copies:
        temporary = tmp_path / "edited.json"
        text = '{"header":' + json.dumps(bad["header"]) + ',"rows":[\n'
        temporary.write_text(text + ',\n'.join(json.dumps(row) for row in bad["rows"]) + '\n]}\n')
        with pytest.raises(LabError):
            load_artifact(temporary)


def test_browsing_only_reads_metadata_but_actions_validate_damaged_body(lab, monkeypatch):
    from modellab.ngram import store
    settings = inputs(lab)
    _, mid = fit(lab, settings)
    path = lab.data_dir / "ngram" / (mid + ".json")
    raw = path.read_bytes()
    path.write_bytes(raw[:raw.index(b'\n') + 1] + b"unreadable count rows")
    url = f"{BASE}/models/{mid}"
    with monkeypatch.context() as patch:
        patch.setattr(store, "_decode", lambda *a, **kw: pytest.fail("Read counts while browsing"))
        assert lab.client.get(BASE + "/models").json()["models"][0]["id"] == mid
        assert lab.client.get(url).json()["saved_bytes"] == path.stat().st_size
    assert lab.client.post(url + "/inspect", json={"text": "a"}).status_code == 409
    assert lab.client.post(url + "/continue", json={"text": "a"}).status_code == 409
    assert lab.client.get(url + "/export").json()["error"]["hint"]
    assert delete_item(lab.client, "ngram-model", mid).status_code == 200


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_whole_outpost_sized_fixture_reloads(lab, kind):
    from modellab.datasets.store import SAMPLE_PATH
    from modellab.ngram.store import load_artifact
    sample = SAMPLE_PATH.read_text(encoding="utf-8")
    train = (sample * (1_289_495 // len(sample) + 1))[:1_289_495]
    settings = inputs(lab, train, sample, kind=kind)
    _, mid = fit(lab, settings)
    saved = load_artifact(lab.data_dir / "ngram" / (mid + ".json"))
    expected = saved.tokeniser.encode(train)
    assert saved.model.training_tokens == len(expected)
    assert sum(r.total for h, r in saved.model.rows.items() if len(h) == 2) == len(expected)-2
    assert saved.input_evidence["splits"]["train"]["text_sha256"] == hashlib.sha256(train.encode()).hexdigest()


def test_continue_long_history_with_short_suffix_corrects_an_unfinished_character(lab):
    settings = inputs(lab, train="é é é é", val="éé", kind="bpe")
    _, mid = fit(lab, settings)
    url = f"{BASE}/models/{mid}"
    # A transcript longer than one input request. Its last decoded character is
    # unfinished. Four exact trailing IDs retain both model and UTF-8 context.
    transcript = "a" * 9000 + "�"
    event = stream(lab, url, {"ids": [97, 97, 97, 195], "seed": 333, "max_new_tokens": 1})[-1]
    edit = event["text_edit"]
    assert edit["remove_chars"] == 1
    assert transcript[:-edit["remove_chars"]] + event["text"][edit["append_from"]:] == "a" * 9000 + "é"


def test_shutdown_joins_cancelled_fit_before_returning(lab, monkeypatch):
    from threading import Event, Thread
    from modellab.ngram import service
    settings = inputs(lab)
    reached, release = Event(), Event()
    original = service.fit_counts
    def hold(*args, **kw):
        reached.set()
        assert release.wait(5)
        return original(*args, **kw)
    monkeypatch.setattr(service, "fit_counts", hold)
    job_id = start(lab, settings)
    assert reached.wait(5)
    thread = Thread(target=lab.app.state.ngram.shutdown)
    thread.start()
    try:
        assert lab.app.state.ngram.job.stop.wait(5)
        assert thread.is_alive()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert finished(lab, job_id)["state"] == "cancelled"
    assert not list((lab.data_dir / "ngram").iterdir())


def test_fit_uses_the_selected_token_location_for_both_readers(lab, tmp_path):
    from test_locations import add
    from test_runs_api import sample_config
    config = sample_config(lab)
    drive = tmp_path / "drive"
    place = add(lab, drive)
    settings = {key: config[key] for key in ("dataset_id", "tokeniser_id")}
    _, mid = fit(lab, {**settings, "token_location_id": place, "order": 2, "alpha": 1})
    info = lab.client.get(f"{BASE}/models/{mid}").json()
    assert info["token_location_id"] == place
    assert list(drive.rglob("train-*.bin")) and list(drive.rglob("validation-*.bin"))
    assert not list((lab.data_dir / "datasets").rglob("*.bin"))
    assert info["input_evidence"]["splits"]["val"]["tokens"] > 2


def test_tokeniser_expansion_and_vocab_limits_checked_before_construction(monkeypatch):
    from modellab.ngram import limits, store
    monkeypatch.setattr(store, "tokeniser_from_bytes", lambda _: pytest.fail("Constructed an oversized tokeniser"))
    too_many = {"type": "char", "chars": [chr(0x1000+i) for i in range(limits.MAX_VOCAB)]}
    with pytest.raises(ValueError):
        store.checked_tokeniser(json.dumps(too_many).encode())
    monkeypatch.setattr(limits, "MAX_EXPANDED_BYTES", 259)
    merges = [{"left": 1, "right": 2, "count": 2}, {"left": 3, "right": 4, "count": 2}]
    with pytest.raises(ValueError):
        store.checked_tokeniser(json.dumps({"type": "bpe", "merges": merges}).encode())


def test_wrong_manifest_id_fails_before_opening_source(lab, monkeypatch):
    from modellab.datasets import store
    settings = inputs(lab)
    folder = lab.data_dir / "datasets" / settings["dataset_id"]
    manifest = json.loads((folder / "info.json").read_text())
    other = folder.with_name("dada00000002")
    other.mkdir()
    for path in folder.iterdir():
        if path.is_file():
            (other / path.name).write_bytes(path.read_bytes())
    (other / "info.json").write_text(json.dumps({**manifest, "id": other.name, "private": True}))
    (folder / "info.json").write_text(json.dumps({**manifest, "id": other.name}))
    reads = []
    original = store.split_source
    def observed(*args, **kwargs):
        reads.append(args[1].id)
        return original(*args, **kwargs)
    monkeypatch.setattr(store, "split_source", observed)
    result = finished(lab, start(lab, settings))
    assert result["state"] == "failed" and not reads
    assert lab.client.get(BASE + "/models").json()["models"] == []


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_growing_source_never_reaches_character_or_child_bpe_encoding(lab, monkeypatch, kind):
    from modellab.ngram import service
    settings = inputs(lab, "ab ab", "bb", kind=kind)
    original = service.encoded.token_source
    encoded_lengths = []
    def grow(data_dir, dataset_id, tokeniser_id, split, **kwargs):
        if split == "train":
            (data_dir / "datasets" / dataset_id / "train.txt").write_text("b " * 600)
        reader = original(data_dir, dataset_id, tokeniser_id, split, **kwargs)
        encoded_lengths.append(len(reader))
        return reader
    monkeypatch.setattr(service.encoded, "token_source", grow)
    monkeypatch.setattr(service.limits, "MAX_SOURCE_BYTES", 8)
    job = finished(lab, start(lab, settings))
    assert job["state"] == "failed"
    assert all(length <= 5 for length in encoded_lengths)
    assert all(path.stat().st_size <= 10 for path in (lab.data_dir / "datasets").rglob("*.bin"))


@pytest.mark.parametrize("replacement", ["big", "link", "fifo"])
def test_lesson_rechecks_actual_tokeniser_under_its_file_budget(lab, tmp_path, monkeypatch, replacement):
    from modellab.ngram import service
    settings = inputs(lab)
    tok = lab.data_dir / "tokenisers" / settings["tokeniser_id"] / "tokeniser.json"
    original = service.input_evidence.capture_evidence
    unrestricted = []
    read_bytes = Path.read_bytes
    def observe(path):
        if path == tok:
            unrestricted.append(path)
            if replacement == "fifo":
                raise AssertionError("An unrestricted read of the FIFO would block the worker.")
        return read_bytes(path)
    def change(*args, **kwargs):
        if replacement == "link":
            good = tmp_path / "same-bytes-tokeniser"
            tok.rename(good)
            tok.symlink_to(good)
        elif replacement == "fifo":
            import os
            tok.rename(tmp_path / "original-tokeniser")
            os.mkfifo(tok)
        else:
            with tok.open("wb") as f:
                f.truncate(service.limits.MAX_TOKENISER_BYTES + 1)
        return original(*args, **kwargs)
    monkeypatch.setattr(service.input_evidence, "capture_evidence", change)
    monkeypatch.setattr(Path, "read_bytes", observe)
    job = finished(lab, start(lab, settings))
    assert not unrestricted and job["state"] == "failed"
    assert lab.client.get(BASE + "/models").json()["models"] == []


def test_large_integer_spelling_of_smoothing_draws_and_exports(lab):
    _, mid = fit(lab, {**inputs(lab), "alpha": 1e20})
    path = lab.data_dir / "ngram" / (mid + ".json")
    raw = path.read_bytes()
    assert b'"alpha":1e+20' in raw
    edited = raw.replace(b'"alpha":1e+20', b'"alpha":100000000000000000000', 1)
    path.write_bytes(edited)
    draws = stream(lab, f"{BASE}/models/{mid}", {"ids": [1], "seed": 3, "max_new_tokens": 2})
    assert draws[-1]["done"] and len(draws[-1]["ids"]) == 3
    assert lab.client.get(f"{BASE}/models/{mid}/export").content == edited


def test_growing_legacy_split_gets_a_bounded_evidence_recheck(lab, monkeypatch):
    from modellab.ngram import service
    from modellab.datasets import store as datasets
    settings = inputs(lab)
    original = service.input_evidence.capture_evidence
    unbounded_hashes, verified_chars = [], []
    def observe_hash(*args):
        unbounded_hashes.append(True)
        return "f" * 64
    monkeypatch.setattr(datasets, "text_file_sha256", observe_hash)
    def change(*args, **kwargs):
        path = lab.data_dir / "datasets" / settings["dataset_id"] / "train.txt"
        path.write_text("a" * 8192)
        reader = datasets.iter_source
        def measured(source, piece_chars=4_000_000):
            for piece in reader(source, piece_chars=piece_chars):
                verified_chars.append(len(piece))
                yield piece
        monkeypatch.setattr(datasets, "iter_source", measured)
        return original(*args, **kwargs)
    monkeypatch.setattr(service.input_evidence, "capture_evidence", change)
    monkeypatch.setattr(service.limits, "MAX_SOURCE_BYTES", 10)
    job = finished(lab, start(lab, settings))
    assert job["state"] == "failed" and job["error"]["code"] == "input_evidence_mismatch"
    assert not unbounded_hashes and verified_chars == [6]  # one past the admitted five


def test_lesson_does_not_join_live_unbounded_encoder(lab, monkeypatch):
    from contextlib import closing
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from modellab.datasets import encoded
    settings = inputs(lab)
    original = encoded._encode_here
    working, finish = Event(), Event()
    def hold(*args, **kwargs):
        working.set()
        assert finish.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(encoded, "_encode_here", hold)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(encoded.token_source, lab.data_dir, settings["dataset_id"], settings["tokeniser_id"], "train")
        try:
            assert working.wait(5)
            status = finished(lab, start(lab, settings))
            assert status["state"] == "failed" and status["error"]["code"] == "encoding_busy"
        finally:
            finish.set()
        with closing(future.result(timeout=5)) as train:
            assert len(train) == 5
    assert fit(lab, settings)[1]


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_transient_source_replacement_and_restore_keeps_admitted_ids(lab, monkeypatch, kind):
    from modellab.datasets import encoded
    from modellab.ngram.store import read_model
    text = "ab ab ab"
    settings = inputs(lab, text, "ab ab", kind=kind)
    original = encoded.token_source
    def replace_and_restore(data, dataset_id, tokeniser_id, split, **kwargs):
        if split != "train":
            return original(data, dataset_id, tokeniser_id, split, **kwargs)
        path = data / "datasets" / dataset_id / "train.txt"
        path.write_text("ba ba ba")
        try:
            return original(data, dataset_id, tokeniser_id, split, **kwargs)
        finally:
            path.write_text(text)
    monkeypatch.setattr(encoded, "token_source", replace_and_restore)
    _, mid = fit(lab, settings)
    saved = read_model(lab.data_dir, mid)
    ids = saved.tokeniser.encode(text)
    assert ids != saved.tokeniser.encode("ba ba ba")
    expected = hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()
    assert saved.input_evidence["splits"]["train"]["ids_sha256"] == expected
