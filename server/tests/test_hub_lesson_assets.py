"""The Hub lesson's pinned downloads (plan task 2): the CLIPSeg files and the example
picture, fetched through Downloads only when the person presses, checked by size and
SHA-256, published read-only, and read by stat alone for the page's status.

No network: Downloads' transfer (`fetcher.run`) is replaced by one that serves fixture
bytes, and the tests that use the real manifest never start the queue."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import stat
import time
from pathlib import Path

import pytest

from modellab.downloads import fetcher
from modellab.downloads.service import DownloadService
from modellab.errors import LabError
from modellab.hub_lesson import assets, catalogue

REVISION = "999e0328d9e10b484360c477313983f9afdd7050"
MODEL_FOLDER = "clipseg-rd64-refined-999e0328"


def _no_network(transfer):
    raise AssertionError(f"a test fetched {transfer.url}")


@pytest.fixture(autouse=True)
def _never_fetch(monkeypatch):
    """Nothing in this file reaches the network, even if a queue starts."""
    monkeypatch.setattr(fetcher, "run", _no_network)


class Served:
    """Small fixture files standing in for the pinned ones, and a transport that serves them."""

    def __init__(self, monkeypatch):
        self.bytes: dict[str, bytes] = {}
        self.fetched: list[str] = []
        pinned = {}
        for kind, names in (("model", [f.name for f in catalogue.manifest().models[catalogue.CLIPSEG].files]),
                            ("picture", [assets.PICTURE_NAME])):
            files = []
            for real in assets._pinned(kind):
                content = f"fixture bytes of {real.name}\n".encode()
                self.bytes[real.url] = content
                files.append(assets.Pinned(real.name, real.url, len(content), hashlib.sha256(content).hexdigest()))
            assert [f.name for f in files] == names
            pinned[kind] = tuple(files)
        monkeypatch.setattr(assets, "_pinned", lambda kind: pinned[kind])
        monkeypatch.setattr(fetcher, "run", self.transport)
        self.pinned = pinned

    def transport(self, transfer):
        self.fetched.append(transfer.url)
        content = self.bytes[transfer.url]
        with transfer.open_part(False) as stream:
            stream.write(content)
        transfer.progress(len(content), len(content))


def _service(data: Path, **options) -> DownloadService:
    options.setdefault("free_bytes", lambda path: 10**13)
    return DownloadService(data, attempts=1, backoff_first=0, backoff_longest=0, **options)


def _wait(condition, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


def _finished(hub: assets.HubAssets, kind: str) -> None:
    _wait(lambda: not hub.busy())
    thread = hub._threads.get(kind)
    if thread is not None:
        thread.join(10)


@pytest.fixture
def served(monkeypatch):
    return Served(monkeypatch)


@pytest.fixture
def published(tmp_path, served):
    """The model files and the picture downloaded and published from the fixture bytes."""
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    downloads.start_scheduler()
    try:
        for kind in ("model", "picture"):
            hub.download(kind)
            _finished(hub, kind)
            assert assets.files_state(data, kind, hub) == "ready", hub.progress(kind)
        yield data, hub, downloads
    finally:
        hub.close()
        downloads.close()


# ---------------------------------------------------------------- what is planned


def test_download_requires_acknowledgement(lab):
    for path in ("/api/hub-lesson/download", "/api/hub-lesson/picture"):
        assert lab.client.post(path, json={}).status_code == 422
        assert lab.client.post(path, json={"acknowledge": False}).status_code == 422
        assert lab.client.post(path, json={"acknowledge": True, "url": "https://example.org/x"}).status_code == 422
    assert lab.app.state.downloads.lists()["in_progress"] == []
    assert not (lab.data_dir / assets.COLLECTION).exists()


def test_download_plans_eight_files_at_the_pinned_revision(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)  # no queue started: nothing is fetched
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        ids = hub.download("model")["downloads"]
        files = catalogue.manifest().models[catalogue.CLIPSEG].files
        assert len(ids) == 8 == len(files)
        for record_id, pinned in zip(ids, files, strict=True):
            record = downloads._records[record_id]
            assert record["url"] == f"https://huggingface.co/CIDAS/clipseg-rd64-refined/resolve/{REVISION}/{pinned.name}"
            assert record["expected_bytes"] == pinned.bytes and record["sha256_expected"] == pinned.sha256
            assert record["purpose"] == {"kind": "hub-lesson", "key": pinned.name}
            assert record["limit_bytes"] == pinned.bytes
        assert "pytorch_model.bin" not in {r["file_name"] for r in downloads._records.values()}
        assert sum(r["expected_bytes"] for r in downloads._records.values()) == 604_641_231
        assert assets.files_state(data, "model", hub) == "downloading"
        # Pressing again while it runs joins the same downloads, never a second set.
        assert hub.download("model")["downloads"] == ids
        assert len(downloads._records) == 8
    finally:
        hub.close()
        downloads.close()
    assert not hub.busy()


def test_picture_is_fetched_from_the_pinned_http_address(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        [record_id] = hub.download("picture")["downloads"]
        record = downloads._records[record_id]
        picture = catalogue.manifest().picture
        assert record["url"] == picture.url == "http://images.cocodataset.org/val2017/000000039769.jpg"
        assert record["expected_bytes"] == 173_131 == picture.bytes
        assert record["sha256_expected"] == picture.sha256
        assert record["purpose"] == {"kind": "hub-lesson", "key": assets.PICTURE_NAME}
    finally:
        hub.close()
        downloads.close()


def test_not_enough_disk_refuses_with_sizes(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data, free_bytes=lambda path: 100 * 1024 * 1024)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        with pytest.raises(LabError) as error:
            hub.download("model")
        assert error.value.code == "disk_low" and error.value.status == 507
        # Downloads' own refusal, naming what is needed and what is free.
        assert "it needs 605 MB more" in error.value.message and "the disk has 105 MB free" in error.value.message
        assert downloads._records == {}
        assert not hub.busy()
    finally:
        hub.close()
        downloads.close()


def test_downloads_unavailable_is_said_and_starts_nothing(tmp_path):
    data = tmp_path / "data"
    data.mkdir()

    def unavailable():
        raise LabError("downloads_unavailable", "Downloads are not available.", status=503)

    hub = assets.HubAssets(data, downloads=unavailable)
    with pytest.raises(LabError) as error:
        hub.download("model")
    assert error.value.code == "downloads_unavailable"
    assert not hub.busy() and assets.files_state(data, "model", hub) == "absent"


# ---------------------------------------------------------------- publishing


def test_downloads_publish_a_read_only_folder_with_a_receipt(published):
    data, hub, downloads = published
    folder = data / assets.COLLECTION / MODEL_FOLDER
    assert stat.S_IMODE(folder.stat().st_mode) == 0o500
    names = sorted(p.name for p in folder.iterdir())
    assert names == sorted([f.name for f in catalogue.manifest().models[catalogue.CLIPSEG].files] + ["receipt.json"])
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o444 for p in folder.iterdir())
    picture = data / assets.COLLECTION / "examples" / assets.PICTURE_NAME
    assert picture.is_file() and stat.S_IMODE(picture.stat().st_mode) == 0o444
    assert stat.S_IMODE(picture.parent.stat().st_mode) == 0o500
    assert assets.verify_model_folder(data) == folder.resolve()
    assert assets.verify_picture(data) == picture.resolve()
    # The copies in Downloads are retired once published: the history stays, the bytes go.
    assert all(r["placed"] == "removed" for r in downloads._records.values())
    assert not [p for p in (data / "downloads" / "files").rglob("*") if p.is_file()]
    assert not [p for p in (data / assets.COLLECTION).iterdir() if p.name.startswith(".")]


def test_a_wrong_checksum_publishes_nothing(tmp_path, served):
    data = tmp_path / "data"
    data.mkdir()
    wrong = served.pinned["model"][3]
    served.bytes[wrong.url] = b"not the pinned bytes!"[: wrong.bytes].ljust(wrong.bytes, b"!")
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    downloads.start_scheduler()
    try:
        hub.download("model")
        # Downloads checks the SHA-256 on arrival and stops it as needing attention.
        _wait(lambda: assets.files_state(data, "model", hub) == "failed")
        detail = hub.progress("model")
        assert detail["error"] and "checksum" in detail["error"]
        assert not (data / assets.COLLECTION / MODEL_FOLDER).exists()
    finally:
        hub.close()
        downloads.close()
    assert not (data / assets.COLLECTION / MODEL_FOLDER).exists()


def test_publishing_checks_the_bytes_again(tmp_path, served, monkeypatch):
    """A file that matched in Downloads but differs from the manifest when copied is refused."""
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    downloads.start_scheduler()
    original = assets._pinned

    def changed_after_planning(kind):
        files = list(original(kind))
        if kind == "model" and hub._jobs.get("model") is not None and hub._jobs["model"].stage == "verifying":
            files[0] = assets.Pinned(files[0].name, files[0].url, files[0].bytes, "0" * 64)
        return tuple(files)

    monkeypatch.setattr(assets, "_pinned", changed_after_planning)
    try:
        hub.download("model")
        _finished(hub, "model")
        assert assets.files_state(data, "model", hub) == "failed"
        assert "SHA-256" in hub.progress("model")["error"]
        assert not (data / assets.COLLECTION / MODEL_FOLDER).exists()
        assert not [p for p in (data / assets.COLLECTION).iterdir() if p.name.startswith(".")]
    finally:
        hub.close()
        downloads.close()


def test_an_interrupted_download_publishes_nothing(tmp_path, served, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        ids = hub.download("model")["downloads"]  # queue not started: all eight wait
        downloads.cancel(ids[5])
        _finished(hub, "model")
        assert assets.files_state(data, "model", hub) == "failed"
        assert hub.progress("model")["error"]
        assert not (data / assets.COLLECTION / MODEL_FOLDER).exists()
        # The rest of the set is stopped too, so nothing is left fetching for nobody.
        assert all(downloads._records[i]["state"] == "cancelled" for i in ids)
    finally:
        hub.close()
        downloads.close()


def test_try_again_after_a_failure_downloads_afresh(tmp_path, served):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        first = hub.download("picture")["downloads"]
        downloads.cancel(first[0])
        _finished(hub, "picture")
        assert assets.files_state(data, "picture", hub) == "failed"
        downloads.start_scheduler()
        second = hub.download("picture")["downloads"]
        assert second != first
        _finished(hub, "picture")
        assert assets.files_state(data, "picture", hub) == "ready"
    finally:
        hub.close()
        downloads.close()


def test_a_file_changed_after_publishing_reads_as_changed(published):
    data, hub, _ = published
    folder = data / assets.COLLECTION / MODEL_FOLDER
    target = folder / "vocab.json"
    os.utime(target)  # a touch: same bytes, a new modification time
    assert assets.files_state(data, "model", hub) == "changed"
    # One byte changed with the size and the modification time put back: the stat
    # matches the receipt, so only the full check before a run can tell.
    folder.chmod(0o700)
    target.chmod(0o644)
    before = target.stat()
    content = bytearray(target.read_bytes())
    content[0] ^= 1
    target.write_bytes(bytes(content))
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    target.chmod(0o444)
    folder.chmod(0o500)
    with pytest.raises(LabError) as error:
        assets.verify_model_folder(data)
    assert error.value.code == "hub_model_files_changed" and error.value.status == 409


def test_a_missing_or_extra_file_reads_as_changed(published):
    data, hub, _ = published
    folder = data / assets.COLLECTION / MODEL_FOLDER
    folder.chmod(0o700)
    (folder / "pytorch_model.bin").write_bytes(b"x")
    assert assets.files_state(data, "model", hub) == "changed"
    (folder / "pytorch_model.bin").unlink()
    (folder / "merges.txt").unlink()
    assert assets.files_state(data, "model", hub) == "changed"
    with pytest.raises(LabError) as error:
        assets.verify_model_folder(data)
    assert error.value.code == "hub_model_files_changed"


def test_verify_before_download_says_not_downloaded(tmp_path):
    with pytest.raises(LabError) as error:
        assets.verify_model_folder(tmp_path)
    assert error.value.code == "hub_model_not_downloaded" and error.value.status == 409
    assert assets.files_state(tmp_path, "model") == "absent"
    assert assets.files_state(tmp_path / "missing", "picture") == "absent"


def test_a_changed_folder_is_replaced_by_downloading_again(published):
    data, hub, downloads = published
    folder = data / assets.COLLECTION / MODEL_FOLDER
    os.utime(folder / "config.json")
    assert assets.files_state(data, "model", hub) == "changed"
    hub.download("model")
    _finished(hub, "model")
    assert assets.files_state(data, "model", hub) == "ready", hub.progress("model")
    assets.verify_model_folder(data)
    assert not [p for p in (data / assets.COLLECTION).iterdir() if p.name.startswith(".")]


def test_a_ready_folder_is_not_downloaded_again(published):
    data, hub, downloads = published
    before = len(downloads._records)
    assert hub.download("model") == {"downloads": []}
    assert len(downloads._records) == before


def test_status_reads_no_file_bytes(published, monkeypatch):
    data, hub, _ = published
    guarded = {f.name for f in catalogue.manifest().models[catalogue.CLIPSEG].files} | {assets.PICTURE_NAME}
    real_os_open, real_open = os.open, builtins.open

    def os_open(path, *args, **kwargs):
        if os.path.basename(os.fsdecode(path)) in guarded:
            raise AssertionError(f"status opened {path}")
        return real_os_open(path, *args, **kwargs)

    def open_(path, *args, **kwargs):
        if not isinstance(path, int) and os.path.basename(os.fsdecode(path)) in guarded:
            raise AssertionError(f"status opened {path}")
        return real_open(path, *args, **kwargs)

    def read_bytes(self):
        raise AssertionError(f"status read {self}")

    monkeypatch.setattr(os, "open", os_open)
    monkeypatch.setattr(builtins, "open", open_)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert assets.files_state(data, "model", hub) == "ready"
    assert assets.files_state(data, "picture", hub) == "ready"


def test_status_route_reports_the_files(lab, monkeypatch):
    body = lab.client.get("/api/hub-lesson").json()
    assert body["model_files"] == "absent" and body["picture"] == "absent"
    assert body["file_downloads"] == {"model": {"downloads": [], "error": None},
                                      "picture": {"downloads": [], "error": None}}
    monkeypatch.setattr(lab.app.state.hub_assets, "progress",
                        lambda kind: {"state": "downloading", "downloads": ["abc"], "error": None})
    body = lab.client.get("/api/hub-lesson").json()
    assert body["model_files"] == "downloading"
    assert body["file_downloads"]["model"] == {"downloads": ["abc"], "error": None}


def test_routes_start_the_downloads(lab, monkeypatch):
    started = []
    monkeypatch.setattr(lab.app.state.hub_assets, "download",
                        lambda kind: started.append(kind) or {"downloads": ["a" * 12]})
    assert lab.client.post("/api/hub-lesson/download", json={"acknowledge": True}).json() == {"downloads": ["a" * 12]}
    assert lab.client.post("/api/hub-lesson/picture", json={"acknowledge": True}).json() == {"downloads": ["a" * 12]}
    assert started == ["model", "picture"]


# ---------------------------------------------------------------- Storage, reset and busy


def _publish_into(lab, served) -> None:
    hub = lab.app.state.hub_assets
    lab.app.state.downloads.start_scheduler()
    for kind in ("model", "picture"):
        hub.download(kind)
        _finished(hub, kind)
        assert assets.files_state(lab.data_dir, kind, hub) == "ready", hub.progress(kind)


# ---------------------------------------------------------------- the card's own text


def _card_url(served) -> str:
    return next(f.url for f in served.pinned["model"] if f.name == "README.md")


def test_card_route_sends_the_downloaded_card_as_text(lab, served):
    _publish_into(lab, served)
    reply = lab.client.get("/api/hub-lesson/card")
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"text": served.bytes[_card_url(served)].decode("utf-8")}
    assert reply.headers["cache-control"] == "no-store"


def test_card_route_refuses_before_the_files_are_downloaded(lab):
    reply = lab.client.get("/api/hub-lesson/card")
    assert reply.status_code == 409
    assert reply.json()["error"]["code"] == "hub_model_not_downloaded"


def test_card_route_refuses_a_changed_card(lab, served):
    _publish_into(lab, served)
    folder = lab.data_dir / assets.COLLECTION / MODEL_FOLDER
    card = folder / "README.md"
    # Same size and modification time, one byte different: only the card's own SHA-256 tells.
    before = card.stat()
    folder.chmod(0o700)
    card.chmod(0o644)
    content = bytearray(card.read_bytes())
    content[0] ^= 1
    card.write_bytes(bytes(content))
    os.utime(card, ns=(before.st_atime_ns, before.st_mtime_ns))
    card.chmod(0o444)
    folder.chmod(0o500)
    reply = lab.client.get("/api/hub-lesson/card")
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "hub_model_files_changed"
    os.utime(card)  # a touch: the stat no longer matches the receipt
    reply = lab.client.get("/api/hub-lesson/card")
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "hub_model_files_changed"


def test_card_reads_only_the_card(published, monkeypatch):
    """The card route opens README.md and the receipt, never the 603 MB of weights."""
    data, _, _ = published
    guarded = {f.name for f in catalogue.manifest().models[catalogue.CLIPSEG].files} - {"README.md"}
    real_os_open = os.open

    def os_open(path, *args, **kwargs):
        if os.path.basename(os.fsdecode(path)) in guarded:
            raise AssertionError(f"the card route opened {path}")
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", os_open)
    assert assets.model_card(data).startswith("fixture bytes of README.md")


def test_storage_lists_and_removes_the_model_folder(lab, served):
    _publish_into(lab, served)
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/hub-lesson-download").json()}
    assert set(rows) == {MODEL_FOLDER, "examples"}
    model_bytes = sum(f.bytes for f in served.pinned["model"])
    receipt = (lab.data_dir / assets.COLLECTION / MODEL_FOLDER / "receipt.json").stat().st_size
    assert rows[MODEL_FOLDER]["bytes"] == model_bytes + receipt
    assert rows[MODEL_FOLDER]["used_by"] == []
    assert "CLIPSeg" in rows[MODEL_FOLDER]["name"] and "picture" in rows["examples"]["name"]
    for item_id in (MODEL_FOLDER, "examples"):
        preview = lab.client.get(f"/api/deletions/hub-lesson-download/{item_id}").json()
        assert not preview["blocked"]
        done = lab.client.post(f"/api/deletions/hub-lesson-download/{item_id}", json={"token": preview["token"]})
        assert done.status_code == 200, done.text
    assert not (lab.data_dir / assets.COLLECTION / MODEL_FOLDER).exists()
    assert not (lab.data_dir / assets.COLLECTION / "examples").exists()
    assert lab.client.get("/api/deletions/hub-lesson-download").json() == []
    assert lab.client.get("/api/hub-lesson").json()["model_files"] == "absent"


def test_storage_refuses_while_the_files_are_being_published(lab, served):
    _publish_into(lab, served)
    preview = lab.client.get(f"/api/deletions/hub-lesson-download/{MODEL_FOLDER}").json()
    hub = lab.app.state.hub_assets
    with hub._locks["model"]:
        assert lab.client.get(f"/api/deletions/hub-lesson-download/{MODEL_FOLDER}").json()["blocked"]
        refused = lab.client.post(f"/api/deletions/hub-lesson-download/{MODEL_FOLDER}", json={"token": preview["token"]})
        assert refused.status_code == 409
    assert (lab.data_dir / assets.COLLECTION / MODEL_FOLDER).is_dir()


def test_storage_names_the_folders(lab, served):
    _publish_into(lab, served)
    rest = {row["id"]: row["name"] for row in lab.client.get("/api/storage").json()["rest"]}
    assert rest[assets.COLLECTION].startswith("Use a model from the Hub")


def test_reset_refuses_while_publishing(lab):
    plan = lab.client.get("/api/settings/reset-preview").json()
    hub = lab.app.state.hub_assets
    with hub._locks["picture"]:
        result = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
        assert result.status_code == 409 and result.json()["error"]["code"] == "reset_busy"


def test_reset_deletes_the_read_only_folders(lab, served):
    _publish_into(lab, served)
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert assets.COLLECTION in {entry["path"] for entry in plan["entries"]}
    result = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
    assert result.status_code == 200, result.text
    assert not (lab.data_dir / assets.COLLECTION).exists()
    assert lab.client.get("/api/hub-lesson").json()["model_files"] == "absent"


def test_system_reports_busy_while_publishing(lab):
    hub = lab.app.state.hub_assets
    assert lab.client.get("/api/system").json()["activity"]["busy"] is False
    with hub._locks["model"]:
        assert lab.client.get("/api/system").json()["activity"]["busy"] is True


def test_close_stops_a_waiting_download(tmp_path, served):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        hub.download("model")
        assert hub.busy()
        hub.close()
        assert not hub.busy()
        with pytest.raises(LabError) as error:
            hub.download("model")
        assert error.value.code == "hub_assets_closed"
    finally:
        downloads.close()


WEB_FIXTURES = Path(__file__).resolve().parents[2] / "web/src/features/hubLesson/fixtures"


def test_the_web_tests_use_the_status_routes_real_reply(lab):
    """`web/src/features/hubLesson/fixtures/status.json` is `GET /api/hub-lesson` on a new
    data folder, with the machine's own facts (the environment's path, `sandbox`) fixed,
    so the page's tests are shaped by the real reply. The web's `lessonStatus` starts from it."""
    body = lab.client.get("/api/hub-lesson").json()
    body["environment"] = {"present": False, "absolute": True, "python": "/lab/examples/hub_models/.venv/bin/python"}
    body["sandbox"] = True
    body["paths"] = {"lab_folder": "/lab", "model_folder": "/lab-data/hub-models/clipseg-rd64-refined-999e0328",
                     "example_picture": "/lab-data/hub-models/examples/coco-000000039769.jpg"}
    assert json.loads((WEB_FIXTURES / "status.json").read_text(encoding="utf-8")) == body, json.dumps(body, indent=1)


def test_downloads_are_off_in_the_container(lab, monkeypatch):
    """In the Docker image (Linux, no sandbox-exec, no uv) neither the run nor the script
    can use the files, so the 604.6 MB is not fetched for nothing; the status says so first."""
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    assert lab.client.get("/api/hub-lesson").json()["downloads_off"] is True
    for path in ("/api/hub-lesson/download", "/api/hub-lesson/picture"):
        refused = lab.client.post(path, json={"acknowledge": True})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "hub_downloads_off"
    assert lab.app.state.downloads.lists()["in_progress"] == []
    assert not lab.app.state.hub_assets.busy()


def test_downloads_stay_on_without_sandbox_exec(lab, monkeypatch):
    """A Linux computer without sandbox-exec cannot run step 3, but the card and the
    script of step 4 still use the files: the download stays on."""
    monkeypatch.delenv("MODELLAB_CONTAINER", raising=False)
    monkeypatch.setattr(catalogue, "SANDBOX_EXEC", Path("/nonexistent/sandbox-exec"))
    body = lab.client.get("/api/hub-lesson").json()
    assert body["sandbox"] is False and body["downloads_off"] is False
    started = []
    monkeypatch.setattr(lab.app.state.hub_assets, "download", lambda kind: started.append(kind) or {"downloads": []})
    assert lab.client.post("/api/hub-lesson/download", json={"acknowledge": True}).status_code == 200
    assert started == ["model"]


# ---------------------------------------------------------------- the lab stopping mid-download


def test_stopping_the_lab_leaves_the_downloads_to_carry_on_next_time(tmp_path, served):
    """As every download in the lab: stopping keeps the partial files (Downloads carries
    them on at the next start), rather than cancelling 604.6 MB half fetched."""
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        ids = hub.download("model")["downloads"]  # queue not started: all eight wait
        hub.close()
        assert not hub.busy()
        assert [downloads._records[i]["state"] for i in ids] == ["queued"] * 8
    finally:
        downloads.close()


def test_the_next_start_rejoins_the_downloads_and_publishes_them(tmp_path, served):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    first = assets.HubAssets(data, downloads=lambda: downloads)
    second = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        ids = first.download("model")["downloads"]
        first.close()
        before = len(downloads._records)
        second.rejoin()
        # The page says what is happening, and pressing again joins the same downloads.
        assert assets.files_state(data, "model", second) == "downloading"
        assert second.progress("model")["downloads"] == ids
        assert assets.files_state(data, "picture", second) == "absent"  # never pressed
        assert len(downloads._records) == before
        downloads.start_scheduler()
        _finished(second, "model")
        assert assets.files_state(data, "model", second) == "ready", second.progress("model")
    finally:
        second.close()
        downloads.close()


def test_rejoining_starts_nothing_and_connects_nowhere(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    try:
        hub.rejoin()
        assert not hub.busy() and downloads._records == {}
    finally:
        hub.close()
        downloads.close()


def test_rejoining_without_downloads_is_quiet(tmp_path):
    def unavailable():
        raise LabError("downloads_unavailable", "Downloads are not available.", status=503)

    hub = assets.HubAssets(tmp_path, downloads=unavailable)
    hub.rejoin()
    assert not hub.busy()


def test_the_lab_rejoins_at_start(tmp_path, monkeypatch):
    from tests.conftest import running_lab

    calls = []
    monkeypatch.setattr(assets.HubAssets, "rejoin", lambda self: calls.append(self))
    with running_lab(tmp_path / "data") as lab:
        assert calls == [lab.app.state.hub_assets]


def test_publishing_one_kind_leaves_the_other_kinds_work_alone(tmp_path, served):
    """The picture and the model may publish at the same time: each clears only its own
    left-over work folders, never the other's half-copied one."""
    data = tmp_path / "data"
    root = data / assets.COLLECTION
    (root / ".stage-model-inprogress").mkdir(parents=True)
    (root / ".stage-picture-leftover").mkdir()
    downloads = _service(data)
    hub = assets.HubAssets(data, downloads=lambda: downloads)
    downloads.start_scheduler()
    try:
        hub.download("picture")
        _finished(hub, "picture")
        assert assets.files_state(data, "picture", hub) == "ready", hub.progress("picture")
        assert (root / ".stage-model-inprogress").is_dir()
        assert not (root / ".stage-picture-leftover").exists()
    finally:
        hub.close()
        downloads.close()


def test_a_stop_while_checking_the_files_is_a_stop_not_a_change(published):
    # InterruptedError (what a run's Stop raises from check_stop) is an OSError: it must not
    # read as "the model files changed", whose hint says to download them again.
    data, _, _ = published

    def stop():
        raise InterruptedError("stopped")

    with pytest.raises(InterruptedError):
        assets.verify_model_folder(data, stop)
    with pytest.raises(InterruptedError):
        assets.verify_picture(data, stop)
    assert assets.verify_model_folder(data)
