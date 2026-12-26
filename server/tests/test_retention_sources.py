"""Exercise actual selected versions and retirement on disposable managed roots."""
from shared_deletion import delete_item
import shutil

import pytest
import torch

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner
from modellab.errors import LabError
from modellab.inspect.checkpoint import Source, StateRequest, observe
from modellab.training.runs import RunStore
from test_retention_host import root as managed_root  # noqa: F401
from test_training_lesson_inspection import saved_lesson  # noqa: F401


@pytest.fixture
def managed_saves(managed_root, saved_lesson):
    original, info = saved_lesson
    shutil.copytree(original, managed_root, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".retention-*"))
    store = RunStore(managed_root)
    run_id = info["id"]
    snapshot = store.snapshot_path(run_id, 12)
    snapshot.parent.mkdir(exist_ok=True)
    saved = torch.load(store.checkpoint_path(run_id, 12), map_location="cpu", weights_only=True)
    for key in ("optimiser", "batch_rng", "cpu_rng", "training_rng"):
        saved.pop(key, None)
    torch.save(saved, snapshot)
    return store, run_id, snapshot


def test_pair_protects_its_second_source_before_the_first_measurement(managed_saves):
    store, run_id, snapshot = managed_saves
    data = store.root.parent
    before = snapshot.stat()
    pair = (Source(run_id, StateRequest(step=0, confirm_private=True)),
            Source(run_id, StateRequest(step=12, format="snapshot", confirm_private=True)))
    with running_lab(data) as lab:
        host = lab.app.state.worker._host
        assert host is not None
        with host.active():
            def measure(view):
                with pytest.raises(LabError) as blocked:
                    store.delete_snapshots(run_id)
                assert blocked.value.code == "checkpoint_in_use"
                current = snapshot.stat()
                assert (current.st_ino, current.st_size) == (before.st_ino, before.st_size)
                return view.manifest.format

            assert observe(data, pair, measure) == ("checkpoint", "snapshot")
            store.delete_snapshots(run_id)
            assert not snapshot.exists() and store.checkpoint_path(run_id, 12).is_file()


def test_managed_inspection_cannot_choose_receipts_from_a_busy_replacement(managed_saves, monkeypatch):
    store, run_id, snapshot = managed_saves
    data = store.root.parent
    moved = data.with_name("original")
    replacement = data.with_name("replacement")
    shutil.copytree(data, replacement, ignore=shutil.ignore_patterns(".retention-*"))
    (replacement / "runs" / run_id / "snapshots" / snapshot.name).unlink()
    catalogue_admission.enrol(replacement)
    host = catalogue_owner.elect(data)
    assert host is not None
    original = store._info

    def changed_inventory(*args, **kwargs):
        data.rename(moved)
        replacement.rename(data)
        try:
            return original(*args, **kwargs)
        finally:
            data.rename(replacement)
            moved.rename(data)

    monkeypatch.setattr(store, "_info", changed_inventory)
    try:
        with host.active(), catalogue_admission.owner(replacement) as owner, owner.exclusive():
            assert store.get_for_inspection(run_id).snapshots == [12]
    finally:
        host.close()


@pytest.mark.parametrize("action", ["rewind", "delete", "archive"])
def test_retirement_is_refused_before_changing_a_run_with_an_active_reader(managed_saves, action):
    store, run_id, snapshot = managed_saves
    data = store.root.parent
    run_path = store.root / run_id
    before = (run_path / "status.json").read_bytes()
    with running_lab(data) as lab:
        host = lab.app.state.worker._host
        with host.active():
            def measure(view):
                with pytest.raises(LabError) as blocked:
                    if action == "rewind":
                        store.rewind(run_id, 0)
                    elif action == "delete":
                        store.delete(run_id)
                    else:
                        lab.app.state.storage.start(run_id, "archive")
                assert blocked.value.code == "checkpoint_in_use"
                assert snapshot.is_file() and (run_path / "status.json").read_bytes() == before
                return view.manifest.format

            selected = Source(run_id, StateRequest(step=12, format="snapshot", confirm_private=True))
            assert observe(data, (selected,), measure) == ("snapshot",)


def test_independent_reader_prevents_manual_snapshot_retirement(managed_saves):
    store, run_id, snapshot = managed_saves
    data = store.root.parent
    host = catalogue_owner.elect(data)
    assert host is not None
    try:
        with host.active(), catalogue_admission.reader(data):
            with pytest.raises(LabError) as blocked:
                store.delete_snapshots(run_id)
            assert blocked.value.code == "retention_busy"
            assert snapshot.is_file()
        with host.active():
            store.delete_snapshots(run_id)
        assert not snapshot.exists()
    finally:
        host.close()


def test_projection_reserves_all_four_real_files_before_decoding_any(managed_saves, monkeypatch):
    from conftest import TINY_RUN_CONFIG, train_to_completion
    from modellab.inspect.model_projections_host import CheckedEmbeddingProvider
    from test_model_projections_jobs import wait_for

    store, lesson_id, _ = managed_saves
    data = store.root.parent
    inputs = store.get(lesson_id, measure=False).config
    read = CheckedEmbeddingProvider.read
    attempted = []
    with running_lab(data) as lab:
        config = {**TINY_RUN_CONFIG, "dataset_id": inputs["dataset_id"], "tokeniser_id": inputs["tokeniser_id"],
                  "steps": 3, "snapshot_interval": 1, "checkpoint_interval": 3, "save_initial": True,
                  "batch_size": 2, "block_size": 8}
        run_id = train_to_completion(lab, config)
        sources = []
        for step in (0, 1, 2, 3):
            response = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": step, "confirm_private": True})
            assert response.status_code == 200, response.text
            selected = response.json()
            sources.append({"run_id": run_id, "step": step, "expected_revision": selected["revision"],
                            "confirm_private": True})
        snapshot = store.snapshot_path(run_id, 2)
        before = snapshot.stat()

        def probe(provider, source, **kwargs):
            if not attempted:
                try:
                    store.delete_snapshots(run_id)
                except LabError as error:
                    attempted.append(error.code)
                else:
                    attempted.append("retired")
            return read(provider, source, **kwargs)

        monkeypatch.setattr(CheckedEmbeddingProvider, "read", probe)
        response = lab.client.post("/api/model-projections/start", json={"sources": sources, "reference_step": 0})
        assert response.status_code == 202, response.text
        claim = wait_for(lab.client, {"ticket": response.json()["ticket"], "confirm_private": True})
        assert attempted == ["checkpoint_in_use"]
        assert claim["phase"] == "ready", claim
        assert len(claim["receipt"]["frames"]) == 4
        after = snapshot.stat()
        assert (after.st_ino, after.st_size) == (before.st_ino, before.st_size)


def test_hosted_adapter_cache_refuses_the_same_path_with_a_new_version(managed_saves):
    from modellab.chat.inspector import revision
    from modellab.kinds.registry import load_adapter

    store, run_id, _ = managed_saves
    data = store.root.parent
    saved = store.checkpoint_path(run_id, 0)
    candidate = saved.with_suffix(".copy")
    with running_lab(data) as lab:
        host = lab.app.state.worker._host
        with host.active():
            first = load_adapter(data, run_id, 0, host_owned=True)
            shutil.copyfile(saved, candidate)
            candidate.replace(saved)
            later = load_adapter(data, run_id, 0, host_owned=True)
            assert later is not first and revision(later) != revision(first)


def test_actual_generation_keeps_the_selected_snapshot_live_until_the_stream_ends(managed_saves, monkeypatch):
    from modellab.chat import routes

    store, run_id, snapshot = managed_saves
    full = store.checkpoint_path(run_id, 12)
    full.rename(full.with_suffix(".unselected"))
    data = store.root.parent
    native = routes._steps
    attempts = []
    with running_lab(data) as lab:
        def generate(*args, **kwargs):
            try:
                store.delete_snapshots(run_id)
            except LabError as error:
                attempts.append(error.code)
            else:
                attempts.append("retired")
            yield from native(*args, **kwargs)

        monkeypatch.setattr(routes, "_steps", generate)
        response = lab.client.post("/api/generate", json={
            "run_id": run_id, "step": 12, "text": "The red fox", "confirm_private": True, "max_new_tokens": 1,
        })
        assert response.status_code == 200, response.text
        assert attempts == ["checkpoint_in_use"] and snapshot.exists()
        assert '"error":' not in response.text
        deleted = delete_item(lab.client, "run-snapshots", run_id)
        assert deleted.status_code == 200, deleted.text
        assert not snapshot.exists()


def test_ready_native_frequency_result_protects_snapshot_through_consumption(managed_saves):
    from test_model_token_frequency_integration import post, start, wait

    store, run_id, snapshot = managed_saves
    with running_lab(store.root.parent) as lab:
        response = lab.client.post(f"/api/runs/{run_id}/model-state", json={
            "step": 12, "format": "snapshot", "confirm_private": True,
        })
        assert response.status_code == 200, response.text
        revision = response.json()["revision"]
        ticket = start(lab, {"run_id": run_id, "step": 12, "format": "snapshot",
                             "expected_revision": revision, "confirm_private": True})
        wait(lab, ticket)
        removed = delete_item(lab.client, "run-snapshots", run_id)
        assert removed.status_code == 409 and removed.json()["error"]["code"] == "checkpoint_in_use", removed.text
        assert snapshot.is_file()
        result = post(lab, "result", ticket)
        assert result["source"]["format"] == "snapshot" and result["source"]["revision"] == revision
        removed = delete_item(lab.client, "run-snapshots", run_id)
        assert removed.status_code == 200, removed.text
        assert not snapshot.exists()


def test_chat_recorded_snapshot_never_resolves_the_full_save_at_the_same_step(managed_saves):
    store, run_id, _ = managed_saves
    with running_lab(store.root.parent) as lab:
        exact = lab.client.post(f"/api/runs/{run_id}/model-state", json={
            "step": 12, "format": "snapshot", "confirm_private": True,
        })
        assert exact.status_code == 200, exact.text
        body = {"run_id": run_id, "step": 12, "revision": exact.json()["revision"], "ids": [1], "confirm_private": True}
        qualified = lab.client.post("/api/chat/check-point", json={**body, "format": "snapshot"})
        assert qualified.status_code == 200, qualified.text
        assert qualified.json()["tokens"][0]["id"] == 1
        stale = lab.client.post("/api/chat/check-point", json=body)
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "chat_checkpoint_changed"


def test_native_ready_capture_holds_the_full_source_through_actual_claim(managed_saves, monkeypatch):
    from modellab.inspect import model_debugger_host
    from test_model_debugger_integration import request_for, start, terminal

    store, run_id, _ = managed_saves
    checkpoint = store.checkpoint_path(run_id, 12)
    verify = model_debugger_host.verified_capture_batch
    checks = []
    retirements = []

    def confirm(*args, **kwargs):
        batch, check = verify(*args, **kwargs)

        def during_claim():
            checks.append(True)
            if len(checks) == 2:
                try:
                    store.delete(run_id)
                except LabError as error:
                    retirements.append(error.code)
                else:
                    retirements.append("retired")
            check()

        return batch, during_claim

    monkeypatch.setattr(model_debugger_host, "verified_capture_batch", confirm)
    with running_lab(store.root.parent) as lab:
        body = request_for(lab, run_id, 12)
        result = terminal(lab, start(lab, body))
        assert retirements == ["checkpoint_in_use"] and checkpoint.is_file(), result
        assert result["phase"] == "ready", result


def _browser_receipt(lab, run_id, tab):
    selected = lab.client.post(f"/api/runs/{run_id}/model-state", json={
        "step": 12, "format": "snapshot", "confirm_private": True,
    })
    assert selected.status_code == 200, selected.text
    response = lab.client.post(f"/api/runs/{run_id}/model-state/protection-receipt", json={
        "tab": tab, "step": 12, "format": "snapshot", "expected_revision": selected.json()["revision"],
        "confirm_private": True,
    })
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()["receipt"]


def test_browser_protection_is_tab_bound_and_defers_automatic_retirement(managed_saves):
    store, run_id, snapshot = managed_saves
    tab = "a" * 32
    other_tab = "b" * 32
    with running_lab(store.root.parent) as lab:
        receipt = _browser_receipt(lab, run_id, tab)
        acquire = {"tab": tab, "receipts": [receipt], "confirm_private": True}
        stolen = lab.client.post("/api/saved-source-protection/acquire", json={**acquire, "tab": other_tab})
        assert stolen.status_code == 409, stolen.text
        forged = lab.client.post("/api/saved-source-protection/acquire", json={**acquire, "confirm_private": False})
        assert forged.status_code == 403, forged.text
        accepted = lab.client.post("/api/saved-source-protection/acquire", json=acquire)
        assert accepted.status_code == 200, accepted.text
        assert accepted.headers["Cache-Control"] == "no-store"
        renew = {"tab": tab, "lease": accepted.json()["lease"], "confirm_private": True}
        foreign = lab.client.post("/api/saved-source-protection/renew", json={**renew, "tab": other_tab})
        assert foreign.status_code == 409, foreign.text
        assert lab.client.post("/api/saved-source-protection/renew", json=renew).status_code == 200

        with lab.app.state.worker._host.active():
            store.discard_snapshot(run_id, 12, defer_when_protected=True)
        assert snapshot.is_file()
        removed = delete_item(lab.client, "run-snapshots", run_id)
        assert removed.status_code == 200, removed.text
        assert not snapshot.exists() and store.checkpoint_path(run_id, 12).is_file()
        assert lab.client.post("/api/saved-source-protection/renew", json=renew).status_code == 409


def test_browser_renewal_only_reads_descriptors_and_stops_at_the_engagement_limit(managed_saves, monkeypatch):
    from modellab.inspect import checkpoint
    from modellab.training.retention import browser as retention_browser

    store, run_id, snapshot = managed_saves
    tab = "a" * 32
    now = [1000.0]
    monkeypatch.setattr(retention_browser, "monotonic", lambda: now[0])
    with running_lab(store.root.parent) as lab:
        receipt = _browser_receipt(lab, run_id, tab)
        accepted = lab.client.post("/api/saved-source-protection/acquire", json={
            "tab": tab, "receipts": [receipt], "confirm_private": True,
        })
        assert accepted.status_code == 200 and accepted.json()["expires_in_ms"] == 90000
        request = {"tab": tab, "lease": accepted.json()["lease"], "confirm_private": True}
        monkeypatch.setattr(checkpoint, "_checked_archive", lambda *_: pytest.fail("renewal decoded the saved file"))
        for passed in range(80, 600, 80):
            now[0] = 1000.0 + passed
            response = lab.client.post("/api/saved-source-protection/renew", json=request)
            assert response.status_code == 200, response.text
            assert response.json()["expires_in_ms"] == 1000 * min(90, 600 - passed)
        now[0] = 1600.0
        refused = lab.client.post("/api/saved-source-protection/renew", json=request)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "checkpoint_protection_unavailable"
        assert snapshot.is_file()
        with lab.app.state.worker._host.active():
            _, sources = retention_browser.protected(store.root.parent, run_id)
        assert not sources


def test_browser_capacity_does_not_evict_the_other_tab(managed_saves, monkeypatch):
    from modellab.training.retention import browser as retention_browser

    store, run_id, _ = managed_saves
    tabs = ("a" * 32, "b" * 32)
    monkeypatch.setattr(retention_browser, "_MAX_TABS", 1)
    with running_lab(store.root.parent) as lab:
        first = None
        for tab in tabs:
            receipt = _browser_receipt(lab, run_id, tab)
            response = lab.client.post("/api/saved-source-protection/acquire", json={
                "tab": tab, "receipts": [receipt], "confirm_private": True,
            })
            if first is None:
                assert response.status_code == 200, response.text
                first = response.json()["lease"]
            else:
                assert response.status_code == 409 and response.json()["error"]["code"] == "checkpoint_protection_capacity"
        query = {"tab": tabs[0], "lease": first, "confirm_private": True}
        assert lab.client.post("/api/saved-source-protection/renew", json=query).status_code == 200
        release = lab.client.post("/api/saved-source-protection/release", json={"tab": tabs[0], "lease": first})
        assert release.status_code == 200 and release.json() == {"released": True}
        assert lab.client.post("/api/saved-source-protection/renew", json=query).status_code == 409


def test_archive_construction_failure_releases_the_external_reader_fence(managed_saves, tmp_path, monkeypatch):
    from modellab import storage

    store, run_id, snapshot = managed_saves
    root = store.root.parent
    archive = tmp_path / "archive"
    archive.mkdir()
    with running_lab(root) as lab:
        settings = lab.client.put("/api/settings", json={"archive_dir": str(archive)})
        assert settings.status_code == 200, settings.text
        thread = storage.threading.Thread

        def reject(*args, **kwargs):
            if kwargs.get("name", "").startswith("storage-"):
                raise RuntimeError("injected transfer construction failure")
            return thread(*args, **kwargs)

        monkeypatch.setattr(storage.threading, "Thread", reject)
        with lab.app.state.worker._host.active():
            with pytest.raises(LabError) as failed:
                lab.app.state.storage.start(run_id, "archive")
        assert failed.value.code == "archive_files"
        with catalogue_admission.reader(root):
            pass
        assert snapshot.exists()


def test_explicit_reset_releases_only_its_disposable_catalogue_browser_records(managed_saves):
    from modellab.training.retention import browser as retention_browser

    store, run_id, _ = managed_saves
    tab = "a" * 32
    with running_lab(store.root.parent) as lab:
        receipt = _browser_receipt(lab, run_id, tab)
        acquired = lab.client.post("/api/saved-source-protection/acquire", json={
            "tab": tab, "receipts": [receipt], "confirm_private": True,
        })
        assert acquired.status_code == 200, acquired.text
        preview = lab.client.get("/api/settings/reset-preview").json()
        reset = lab.client.post("/api/settings/reset", json={"token": preview["token"], "confirmation": "DELETE MODEL LAB DATA"})
        assert reset.status_code == 200, reset.text
        with lab.app.state.worker._host.active():
            _, current = retention_browser.protected(store.root.parent, run_id)
        assert not current


def test_named_snapshot_cannot_be_retired_during_its_active_read(managed_saves, tmp_path):
    from conftest import TINY_RUN_CONFIG, train_to_completion
    from test_data_locations import location

    store, lesson_id, _ = managed_saves
    data = store.root.parent
    inputs = store.get(lesson_id, measure=False).config
    drive = tmp_path / "weights"
    with running_lab(data) as lab:
        config = {**TINY_RUN_CONFIG, "dataset_id": inputs["dataset_id"], "tokeniser_id": inputs["tokeniser_id"],
                  "steps": 2, "snapshot_interval": 1, "checkpoint_interval": 2, "batch_size": 2, "block_size": 8,
                  "checkpoint_location_id": location(lab, drive)}
        run_id = train_to_completion(lab, config)
        [snapshot] = drive.rglob("step_1.pt")
        version = snapshot.stat()
        source = Source(run_id, StateRequest(step=1, format="snapshot", confirm_private=True))
        with lab.app.state.worker._host.active():
            def check(view):
                with pytest.raises(LabError) as blocked:
                    store.delete_snapshots(run_id)
                assert blocked.value.code == "checkpoint_in_use"
                assert view.manifest.file_bytes == version.st_size == snapshot.stat().st_size
                return view.manifest.format

            assert observe(data, (source,), check) == ("snapshot",)
            store.delete_snapshots(run_id)
        assert not snapshot.exists()


def test_verified_native_continue_holds_the_full_source_through_restore(managed_saves, monkeypatch):
    from threading import Event

    from conftest import TINY_RUN_CONFIG
    from modellab.training import worker as worker_module
    from test_runs_api import wait_for_status

    store, lesson_id, _ = managed_saves
    inputs = store.get(lesson_id, measure=False).config
    first, proceed = Event(), Event()
    retirements = []
    with running_lab(store.root.parent) as lab:
        bus = lab.app.state.bus
        publish = bus.publish

        def stop_boundary(row):
            publish(row)
            if row.get("type") == "run.checkpoint" and row.get("step") == 1:
                first.set()
                assert proceed.wait(10)

        with monkeypatch.context() as barrier:
            barrier.setattr(bus, "publish", stop_boundary)
            config = {**TINY_RUN_CONFIG, "dataset_id": inputs["dataset_id"], "tokeniser_id": inputs["tokeniser_id"],
                      "steps": 3, "checkpoint_interval": 1, "batch_size": 2, "block_size": 8}
            started = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
            assert started.status_code == 200, started.text
            run_id = started.json()["id"]
            try:
                assert first.wait(10)
                stopped = lab.client.post(f"/api/runs/{run_id}/stop")
                assert stopped.status_code == 200, stopped.text
            finally:
                proceed.set()
            assert wait_for_status(lab.client, run_id, "stopped", "failed")["status"] == "stopped"

        path = store.checkpoint_path(run_id, 1)
        before = path.stat()
        native = worker_module.prepare_gpt_state

        def prepare(*args, **kwargs):
            try:
                store.delete(run_id)
            except LabError as error:
                retirements.append(error.code)
            else:
                retirements.append("retired")
            return native(*args, **kwargs)

        monkeypatch.setattr(worker_module, "prepare_gpt_state", prepare)
        resumed = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1})
        assert resumed.status_code == 200, resumed.text
        result = wait_for_status(lab.client, run_id, "finished", "failed")
        assert result["status"] == "finished" and result["checkpoints"] == [1, 2, 3], result
        assert retirements == ["checkpoint_in_use"]
        assert path.stat().st_size == before.st_size and path.stat().st_ino == before.st_ino
