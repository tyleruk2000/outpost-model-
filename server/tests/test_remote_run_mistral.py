"""Mistral's pinned files and the saved Mistral runs (lab-4gh.10, phase 4): fetched through
Downloads only on a press, checked by size and SHA-256, moved (never copied) into place,
read by stat alone for the page; runs read from their reports and exported from their steps.

No network: Downloads' transfer (`fetcher.run`) is replaced by one that serves fixture
bytes, and the tests that use the real manifest never start the queue."""
from __future__ import annotations

import hashlib
import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from modellab.downloads import fetcher
from modellab.downloads.service import DownloadService
from modellab.errors import LabError
from modellab.remote_run import export, fixture, lab_adapters, mistral_assets, mistral_runs, peft_format, routes
from modellab.remote_run import rules as rules_record

REVISION = "f34bdf28eac2f42ef39caa783a0790ca99ba9bc8"
PAGE = {"X-Modellab-Page": "1"}


def _no_network(transfer):
    raise AssertionError(f"a test fetched {transfer.url}")


@pytest.fixture(autouse=True)
def _never_fetch(monkeypatch):
    monkeypatch.setattr(fetcher, "run", _no_network)

    def refuse(*args, **kwargs):
        raise AssertionError("a Mistral test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


class Served:
    """Small fixture files standing in for the pinned ones, and a transport that serves them."""

    def __init__(self, monkeypatch):
        self.bytes: dict[str, bytes] = {}
        self.fetched: list[str] = []
        files = []
        for real in mistral_assets.pinned():
            content = f"fixture bytes of {real.name}\n".encode()
            self.bytes[real.url] = content
            files.append(mistral_assets.Pinned(real.name, real.url, len(content), hashlib.sha256(content).hexdigest()))
        self.files = tuple(files)
        monkeypatch.setattr(mistral_assets, "pinned", lambda: self.files)
        monkeypatch.setattr(fetcher, "run", self.transport)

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


PLENTY = lambda path: 10**13  # noqa: E731


@pytest.fixture
def data(tmp_path):
    folder = (tmp_path / "data")
    folder.mkdir()
    return folder.resolve()


# ---------------------------------------------------------------- the manifest and the plan


def test_the_manifest_pins_twelve_files_at_one_commit_and_no_second_copy_of_the_weights():
    files = mistral_assets.pinned()
    assert mistral_assets.REVISION == REVISION and len(files) == 12
    assert all(p.url == f"https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/resolve/{REVISION}/{p.name}" for p in files)
    assert not any(p.name.endswith(".bin") for p in files)
    shards = [p for p in files if p.name.startswith("model-")]
    assert [p.bytes for p in shards] == [4_943_162_336, 4_999_819_336, 4_540_516_344]
    assert mistral_assets.TOTAL_BYTES == 14_485_829_002
    for name, item in mistral_assets.MANIFEST["files"].items():
        # Large files are pinned by the Hub's own SHA-256 of them; small ones by their git object id.
        if item["upstream_algorithm"] == "sha256":
            assert item["upstream_digest"] == item["sha256"], name
        else:
            assert item["upstream_algorithm"] == "git" and len(item["upstream_digest"]) == 40, name


def test_the_plan_shows_the_disk_now_and_after_and_sends_nothing(data):
    plan = mistral_assets.plan(data, free_bytes=lambda path: 60 * 1024 ** 3)
    assert plan["needed_bytes"] == plan["total_bytes"] == mistral_assets.TOTAL_BYTES
    assert plan["free_after_bytes"] == 60 * 1024 ** 3 - mistral_assets.TOTAL_BYTES
    assert plan["room"] is True and plan["keep_free_bytes"] == 25 * 1024 ** 3
    assert plan["host"] == "huggingface.co" and "No token" in plan["sends"]
    # The large files' addresses are passed on to Hugging Face's file storage: the person is told so.
    assert "another address" in plan["sends"] and "at most 5 times" in plan["sends"]
    tight = mistral_assets.plan(data, free_bytes=lambda path: 30 * 1024 ** 3)
    assert tight["room"] is False


def test_a_press_that_would_leave_under_25_gib_free_is_refused_before_anything_is_queued(data):
    downloads = _service(data)
    assets = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=lambda path: 30 * 1024 ** 3)
    try:
        with pytest.raises(LabError) as refused:
            assets.download()
        assert refused.value.code == "mistral_disk_space" and refused.value.status == 507
        assert downloads.lists()["in_progress"] == [] and not assets.busy()
    finally:
        assets.close()
        downloads.close()


def test_a_press_queues_the_twelve_pinned_files_with_their_size_and_sha256(data):
    downloads = _service(data)  # no queue started: nothing is fetched
    assets = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    try:
        ids = assets.download()["downloads"]
        assert len(ids) == 12
        for record_id, pinned in zip(ids, mistral_assets.pinned(), strict=True):
            record = downloads._records[record_id]
            assert record["url"] == pinned.url
            assert record["expected_bytes"] == pinned.bytes and record["sha256_expected"] == pinned.sha256
            assert record["purpose"] == {"kind": "remote-run-mistral", "key": pinned.name}
        assert assets.status()["progress"]["state"] == "downloading"
        assert assets.download()["downloads"] == ids  # a second press while it runs starts nothing new
    finally:
        assets.close()
        downloads.close()


# ---------------------------------------------------------------- the download, end to end on fixture bytes


@pytest.fixture
def published(data, monkeypatch):
    served = Served(monkeypatch)
    downloads = _service(data)
    assets = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    downloads.start_scheduler()
    try:
        assets.download()
        _wait(lambda: not assets.busy())
        yield data, assets, downloads, served
    finally:
        assets.close()
        downloads.close()


def test_the_files_are_moved_into_place_checked_and_read_only(published):
    data, assets, downloads, served = published
    assert assets.status()["progress"]["error"] is None
    assert mistral_assets.published(data) == "ready"
    folder = data / "remote-run" / "mistral" / f"Mistral-7B-Instruct-v0.2-{REVISION[:8]}"
    assert sorted(p.name for p in folder.iterdir()) == sorted([p.name for p in served.files] + ["receipt.json"])
    for pinned in served.files:
        path = folder / pinned.name
        assert path.read_bytes() == served.bytes[pinned.url]
        assert path.stat().st_mode & 0o777 == 0o444
    # Moved, not copied: Downloads keeps the record, not the bytes.
    records = [downloads._records[item] for item in assets.status()["progress"]["downloads"]]
    assert all(record["placed"] == "moved" for record in records)
    assert mistral_assets.verify(data) == folder
    assert len(served.fetched) == 12


def test_a_changed_file_reads_as_changed_by_stat_alone(published):
    data, *_ = published
    folder = data / "remote-run" / "mistral" / f"Mistral-7B-Instruct-v0.2-{REVISION[:8]}"
    target = folder / "config.json"
    target.chmod(0o644)
    target.write_bytes(b"x" * target.stat().st_size)
    assert mistral_assets.published(data) == "changed"
    with pytest.raises(LabError) as changed:
        mistral_assets.verify(data)
    assert changed.value.code == "mistral_files_changed"


def test_a_second_press_after_publishing_starts_nothing(published):
    data, assets, downloads, served = published
    assert assets.download() == {"downloads": []}
    assert len(served.fetched) == 12


def test_a_file_that_does_not_match_publishes_nothing(data, monkeypatch):
    served = Served(monkeypatch)
    url = served.files[0].url
    served.bytes[url] = b"other bytes of the same length!!"[:len(served.bytes[url])]
    downloads = _service(data)
    assets = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    downloads.start_scheduler()
    try:
        assets.download()
        _wait(lambda: not assets.busy() or assets.status()["progress"]["state"] == "failed")
        assert mistral_assets.published(data) == "absent"
        assert not any(name.startswith(".stage-") for name in (data / "remote-run" / "mistral").iterdir()) \
            if (data / "remote-run" / "mistral").exists() else True
    finally:
        assets.close()
        downloads.close()


def test_after_a_restart_the_lab_waits_again_for_a_press_s_downloads_and_starts_none(data, monkeypatch):
    served = Served(monkeypatch)
    downloads = _service(data)
    first = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    ids = first.download()["downloads"]
    first.close()  # the lab stops before any file has come
    again = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    try:
        again.rejoin()
        assert again.busy() and again.status()["progress"] == dict(state="downloading", downloads=ids, error=None)
        assert len(downloads.lists()["in_progress"]) == 12  # the press's own entries: none added
        downloads.start_scheduler()
        _wait(lambda: not again.busy())
        assert mistral_assets.published(data) == "ready" and len(served.fetched) == 12
    finally:
        again.close()
        downloads.close()


def test_at_start_with_no_press_to_rejoin_nothing_is_queued(data):
    downloads = _service(data)
    assets = mistral_assets.MistralAssets(data, downloads=lambda: downloads, free_bytes=PLENTY)
    try:
        assets.rejoin()
        assert not assets.busy() and downloads.lists()["in_progress"] == []
        assert assets.status()["progress"]["state"] == "idle"
    finally:
        assets.close()
        downloads.close()


# ---------------------------------------------------------------- routes


def test_the_status_route_is_local_and_writes_nothing(lab):
    before = sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*"))
    body = lab.client.get("/api/remote-run/mistral").json()
    after = sorted(p.relative_to(lab.data_dir) for p in lab.data_dir.rglob("*"))
    assert after == before
    assert body["files_state"] == "absent" and body["progress"]["state"] == "idle"
    assert body["runs"] == {"runs": [], "total": 0, "unreadable": 0}
    assert "mistral_lora/run.py train --model" in body["commands"]["train"]
    assert lab.app.state.downloads.lists()["in_progress"] == []


MISTRAL_FIXTURE = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures" / "mistral-fresh.json"
MACHINE_DEPENDENT = ("free_bytes", "free_after_bytes", "room", "folder")


def test_the_web_fixture_is_the_status_route_s_reply_on_a_fresh_lab(lab):
    """The screen's tests use this reply. Only what depends on the machine differs: the free
    disk, the data folder's path and the fresh run id in the commands."""
    body = lab.client.get("/api/remote-run/mistral").json()
    fixture = json.loads(MISTRAL_FIXTURE.read_text(encoding="utf-8"))
    def same(reply):
        rest = {key: value for key, value in reply.items() if key not in MACHINE_DEPENDENT}
        return {**rest, "commands": {key: value for key, value in reply["commands"].items() if key not in ("probe", "train")}}
    assert same(body) == same(fixture)
    assert fixture["free_after_bytes"] == fixture["free_bytes"] - fixture["needed_bytes"]


def test_the_download_route_needs_the_press_and_the_page(lab):
    for body in ({}, {"acknowledge": False}, {"acknowledge": True, "url": "https://example.org/x"}):
        assert lab.client.post("/api/remote-run/mistral/download", json=body, headers=PAGE).status_code == 422
    assert lab.client.post("/api/remote-run/mistral/download", json={"acknowledge": True}).status_code in (403, 428)
    assert lab.app.state.downloads.lists()["in_progress"] == []


# ---------------------------------------------------------------- saved runs and their export


@pytest.fixture(autouse=True)
def _small_shapes(monkeypatch):
    """The saved steps below are the lab's test adapter (`fixture.py`: Mistral's layout in
    small), so the shapes a Mistral step must have are made that small too; the two tests of
    the shapes themselves put Mistral's own back."""
    monkeypatch.setattr(mistral_runs, "SHAPES", dict(layers=fixture.LAYERS, inputs=fixture.HIDDEN,
                                                     outputs={"q_proj": fixture.HIDDEN, "v_proj": fixture.VALUE}))


def _save(path: Path, *, step: int, manifest_changes=None) -> dict:
    tensors = {"adapter." + name: value for name, value in fixture.lab_tensors().items()}
    manifest = {**dict(kind="mistral_lora", recipe_version=mistral_runs.RECIPE["version"], step=step,
                       adapter=mistral_runs.RECIPE["adapter"], source_revision="s" * 64), **(manifest_changes or {})}
    raw = peft_format.write_safetensors(tensors, {"manifest": json.dumps(manifest)})
    path.write_bytes(raw)
    return dict(file=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), step=step)


def _run(data: Path, run_id: str = "a" * 32, **changes) -> Path:
    folder = data / "remote-run" / "mistral-runs" / run_id
    folder.mkdir(parents=True)
    saves = [_save(folder / f"step-{n}.safetensors", step=n) for n in (4, 8, 12)]
    report = {**dict(version=1, mode="train", finished=True, recipe_version=mistral_runs.RECIPE["version"],
                     model=dict(repository="mistralai/Mistral-7B-Instruct-v0.2", revision=REVISION),
                     started_at="2026-12-28T01:00:00+00:00", saves=saves, device="mps",
                     updates=[dict(step=n, loss=2.0 - n / 10, seconds=10.0) for n in range(1, 13)],
                     held_back_loss_before=2.1, held_back_loss_after=1.4, memory={}), **changes}
    (folder / "report.json").write_text(json.dumps(report))
    return folder


def test_finished_runs_are_listed_and_a_damaged_one_is_counted_not_listed(data):
    _run(data)
    _run(data, "b" * 32, finished=False)
    (data / "remote-run" / "mistral-runs" / ("c" * 32)).mkdir()
    listed = mistral_runs.list_runs(data)
    assert [run["id"] for run in listed["runs"]] == ["a" * 32] and listed["unreadable"] == 2
    assert listed["runs"][0]["steps"] == [4, 8, 12]


def test_a_saved_step_becomes_an_export_that_holds(data):
    _run(data)
    adapter = mistral_runs.lab_adapter(SimpleNamespace(data_dir=data), "a" * 32, 12)
    assert (adapter.base_repository, adapter.rank, adapter.alpha) == ("mistralai/Mistral-7B-Instruct-v0.2", 8, 16)
    report = export.export(data, adapter, rules_record.load())
    assert report["round_trip"]["holds"] is True and report["source"]["kind"] == "mistral_lora"
    assert report["source"]["step"] == 12


@pytest.mark.parametrize("damage", ["bytes", "manifest"])
def test_a_step_that_is_not_the_one_its_run_recorded_is_refused(data, damage):
    folder = _run(data)
    if damage == "bytes":
        raw = bytearray((folder / "step-12.safetensors").read_bytes())
        raw[-1] ^= 1
        (folder / "step-12.safetensors").write_bytes(bytes(raw))
    else:
        report = json.loads((folder / "report.json").read_text())
        report["saves"][2] = _save(folder / "step-12.safetensors", step=12, manifest_changes={"step": 8})
        (folder / "report.json").write_text(json.dumps(report))
    with pytest.raises(LabError) as refused:
        mistral_runs.lab_adapter(SimpleNamespace(data_dir=data), "a" * 32, 12)
    assert refused.value.code == "remote_run_mistral_step_changed"


MISTRAL_SHAPES = dict(layers=32, inputs=4096, outputs={"q_proj": 4096, "v_proj": 1024})


def test_a_step_without_mistral_s_own_shapes_is_not_exported_as_a_mistral_adapter(data, monkeypatch):
    """The export's checks ask only that the shapes agree with each other; a two-layer adapter
    of width 64 would pass them, so the Mistral reader refuses it before the export."""
    monkeypatch.setattr(mistral_runs, "SHAPES", MISTRAL_SHAPES)
    _run(data)
    with pytest.raises(LabError) as refused:
        mistral_runs.lab_adapter(SimpleNamespace(data_dir=data), "a" * 32, 12)
    assert refused.value.code == "remote_run_mistral_step_changed" and "shapes" in refused.value.message


def test_a_step_with_mistral_s_own_shapes_is_read(data, monkeypatch):
    monkeypatch.setattr(mistral_runs, "SHAPES", MISTRAL_SHAPES)
    folder = data / "remote-run" / "mistral-runs" / ("d" * 32)
    folder.mkdir(parents=True)
    tensors = {}
    for layer in range(32):
        for module, outputs in (("q_proj", 4096), ("v_proj", 1024)):
            stem = f"adapter.base_model.model.model.layers.{layer}.self_attn.{module}"
            tensors[f"{stem}.lora_A.default.weight"] = ("F32", (8, 4096), bytes(8 * 4096 * 4))
            tensors[f"{stem}.lora_B.default.weight"] = ("F32", (outputs, 8), bytes(outputs * 8 * 4))
    manifest = dict(kind="mistral_lora", recipe_version=mistral_runs.RECIPE["version"], step=12,
                    adapter=mistral_runs.RECIPE["adapter"], source_revision="s" * 64)
    raw = peft_format.write_safetensors(tensors, {"manifest": json.dumps(manifest)})
    (folder / "step-12.safetensors").write_bytes(raw)
    save = dict(file="step-12.safetensors", bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), step=12)
    (folder / "report.json").write_text(json.dumps(dict(
        mode="train", finished=True, recipe_version=mistral_runs.RECIPE["version"],
        model=dict(revision=REVISION), started_at="2026-12-28T01:00:00+00:00", saves=[save])))
    adapter = mistral_runs.lab_adapter(SimpleNamespace(data_dir=data), "d" * 32, 12)
    assert sum(len(data) for _, _, data in adapter.tensors.values()) // 4 == lab_adapters.MISTRAL_ELEMENTS == 3_407_872


def test_an_unknown_run_or_step_is_not_found(data):
    _run(data)
    for run_id, step in (("b" * 32, 12), ("a" * 32, 5), ("../x", 12), ("a" * 32, None)):
        with pytest.raises(LabError) as missing:
            mistral_runs.lab_adapter(SimpleNamespace(data_dir=data), run_id, step)
        assert missing.value.code == "remote_run_mistral_step_not_found"


def test_the_export_route_exports_a_saved_mistral_step(lab):
    _run(lab.data_dir.resolve())
    reply = lab.client.post("/api/remote-run/exports", json={"source": "mistral", "id": "a" * 32, "step": 12})
    assert reply.status_code == 200, reply.json()
    assert reply.json()["source"]["name"] == "Mistral adapter"
    saved = {source["id"]: source for source in lab.client.get("/api/remote-run/adapters").json()["saved"]}
    assert [(item["id"], item["steps"]) for item in saved["mistral"]["adapters"]] == [("a" * 32, [4, 8, 12])]
    assert saved["mistral"]["adapters"][0]["assessment"]["verdict"] == "can_export"


def test_the_mistral_kind_is_the_only_one_the_lab_trains_that_can_run_there():
    record = rules_record.load()
    from modellab.remote_run import eligibility
    verdicts = {kind["id"]: eligibility.assess(kind["facts"], record)["verdict"] for kind in lab_adapters.lab_kinds()}
    assert verdicts == {"chat_lesson": "cannot_run", "own_qwen": "cannot_run", "gpt2": "cannot_run",
                        "model_tree": "cannot_run", "mistral": "can_export"}
    assert routes.SOURCES == {"mistral": mistral_runs.lab_adapter}


# ---------------------------------------------------------------- Storage


def test_storage_lists_and_deletes_the_downloaded_files(lab, monkeypatch):
    data = lab.data_dir.resolve()
    folder = data / "remote-run" / "mistral" / mistral_assets.FOLDER
    folder.mkdir(parents=True)
    (folder / "config.json").write_bytes(b"{}")
    (folder / "config.json").chmod(0o444)
    rows = lab.client.get("/api/deletions/remote-run-mistral-files").json()
    assert [row["id"] for row in rows] == [mistral_assets.FOLDER]
    preview = lab.client.get(f"/api/deletions/remote-run-mistral-files/{mistral_assets.FOLDER}").json()
    done = lab.client.post(f"/api/deletions/remote-run-mistral-files/{mistral_assets.FOLDER}", json={"token": preview["token"]})
    assert done.status_code == 200, done.json()
    assert not folder.exists()


def test_storage_deletes_a_saved_run(lab):
    folder = _run(lab.data_dir.resolve())
    rows = lab.client.get("/api/deletions/remote-run-mistral-run").json()
    assert [row["id"] for row in rows] == ["a" * 32]
    preview = lab.client.get(f"/api/deletions/remote-run-mistral-run/{'a' * 32}").json()
    assert lab.client.post(f"/api/deletions/remote-run-mistral-run/{'a' * 32}", json={"token": preview["token"]}).status_code == 200
    assert not folder.exists()


def test_storage_deletes_a_probe_s_folder_too(lab):
    """The probe command writes `<id>-probe` beside the runs: never listed as a run, but deletable."""
    folder = lab.data_dir.resolve() / "remote-run" / "mistral-runs" / ("e" * 32 + "-probe")
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps(dict(mode="probe", finished=True)))
    assert mistral_runs.list_runs(lab.data_dir)["runs"] == []
    rows = lab.client.get("/api/deletions/remote-run-mistral-run").json()
    assert [(row["id"], row["name"]) for row in rows] == [("e" * 32 + "-probe", "Mistral probe " + "e" * 32)]
    preview = lab.client.get(f"/api/deletions/remote-run-mistral-run/{'e' * 32}-probe").json()
    assert lab.client.post(f"/api/deletions/remote-run-mistral-run/{'e' * 32}-probe", json={"token": preview["token"]}).status_code == 200
    assert not folder.exists()
    for bad in ("../x-probe", "e" * 31 + "-probe", "e" * 32 + "-probes"):
        assert lab.client.get(f"/api/deletions/remote-run-mistral-run/{bad}").status_code == 404
