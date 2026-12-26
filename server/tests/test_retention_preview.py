"""Measure saved file lengths without recovery, refitting or checkpoint decode."""
import hashlib
import json
import os
from contextlib import contextmanager

import pytest
import torch

from conftest import TINY_RUN_CONFIG, running_lab, train_to_completion
from modellab.downloads.safefs import Folder
from modellab.training import placed_weights
from modellab.training.retention import browser as retention_browser, preview as retention_preview
from test_data_locations import location
from test_retention_host import root as managed_root  # noqa: F401
from test_storage_runs import transfer
from test_training_lesson import fitted_inputs

LIMIT = {"version": 1, "mode": "limit_bytes", "limit_bytes": 1, "keep_initial": True, "keep_final": True}


def tree(folder):
    return {
        str(path.relative_to(folder)): (
            path.lstat().st_ino, path.lstat().st_mode,
            os.readlink(path) if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file() else None,
        ) for path in folder.rglob("*")
    }


def native(lab, destination="local"):
    return train_to_completion(lab, {**TINY_RUN_CONFIG, **fitted_inputs(lab), "steps": 3, "save_initial": True,
                                     "snapshot_interval": 1, "checkpoint_interval": 3, "batch_size": 2,
                                     "block_size": 8, "checkpoint_location_id": destination})


def preview(lab, run, policy=None):
    return lab.client.post(f"/api/runs/{run}/retention/preview", json={} if policy is None else {"policy": policy})


def no_checkpoint_load(*args, **kwargs):
    pytest.fail("A passive preview attempted to decode or recover saved state.")


def forbid_saved_payload_reads(monkeypatch):
    real_open = Folder.open

    class DescriptorOnly:
        def __init__(self, stream):
            self.fileno = stream.fileno

        read = staticmethod(no_checkpoint_load)

    @contextmanager
    def open(self, name, mode, **options):
        assert mode == "rb"
        with real_open(self, name, mode, **options) as stream:
            yield DescriptorOnly(stream) if name.startswith("step_") and name.endswith(".pt") else stream

    monkeypatch.setattr(Folder, "open", open)
    monkeypatch.setattr(torch, "load", no_checkpoint_load)
    monkeypatch.setattr(placed_weights, "_finish", no_checkpoint_load)


def test_local_preview_counts_real_bytes_without_loading_or_writing(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        run = native(lab)
        directory = managed_root / "runs" / run
        before = tree(managed_root)
        forbid_saved_payload_reads(monkeypatch)
        rng = torch.random.get_rng_state()
        response = preview(lab, run, LIMIT)
        assert response.status_code == 200, response.text
        assert response.headers["Cache-Control"] == "no-store"
        body = response.json()
        actual = {("checkpoint" if path.parent.name == "checkpoints" else "snapshot", int(path.stem[5:])): path.stat().st_size
                  for path in directory.glob("*/step_*.pt")}
        assert body["policy_status"] == "keep_all_default"
        assert body["supports_policy"] and body["placement"] == "settled"
        assert {(entry["format"], entry["step"]): entry["bytes"] for entry in body["entries"] } == actual
        assert all(entry["byte_source"] == "measured" and entry["ownership"] == "registered" for entry in body["entries"])
        assert body["totals"]["held"]["exact_bytes"] == sum(actual.values())
        assert body["plan_state"] == "protected_excess"
        assert body["estimate"]["basis"] == "recorded_configuration_and_matching_tokeniser"
        assert body["estimate"]["checkpoint_bytes"] > body["estimate"]["snapshot_bytes"] > 0
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert all(not entry["would_remove"] and "continuation_unverified" in entry["protected"]
                   for entry in body["entries"] if entry["format"] == "checkpoint")
        assert tree(managed_root) == before
        assert not (directory / "checkpoint-retention.json").exists()


def test_bad_policy_and_unknown_file_never_offer_a_removal(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        run = native(lab)
        directory = managed_root / "runs" / run
        (directory / "checkpoint-retention.json").write_bytes(b'{"mode":"limit_bytes","limit_bytes":true}')
        stray = directory / "snapshots" / "step_100.pt"
        stray.symlink_to(directory / "checkpoints" / "step_0.pt")
        before = tree(managed_root)
        monkeypatch.setattr(torch, "load", no_checkpoint_load)
        response = preview(lab, run, LIMIT)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["policy_status"] == "suspended"
        assert all(not entry["would_remove"] for entry in body["entries"])
        unknown = next(entry for entry in body["entries"] if entry["step"] == 100)
        assert (unknown["byte_source"], unknown["bytes"], unknown["ownership"]) == ("unknown", None, "unknown_owner")
        assert body["totals"]["held"]["exact_bytes"] is None
        assert tree(managed_root) == before and stray.is_symlink()


def test_named_online_and_disconnected_preview_uses_truthful_lengths(managed_root, tmp_path, monkeypatch):
    drive = tmp_path / "weights"
    with running_lab(managed_root) as lab:
        run = native(lab, location(lab, drive))
        original = tree(managed_root)
        remote = tree(drive)
        monkeypatch.setattr(torch, "load", no_checkpoint_load)
        monkeypatch.setattr(placed_weights, "_finish", no_checkpoint_load)
        online = preview(lab, run, LIMIT)
        assert online.status_code == 200, online.text
        assert online.json()["placement"] == "settled"
        assert all(entry["byte_source"] == "measured" for entry in online.json()["entries"])
        disconnected = drive.with_name("disconnected")
        drive.rename(disconnected)
        offline = preview(lab, run, LIMIT)
        assert offline.status_code == 200, offline.text
        assert offline.json()["placement"] == "offline"
        assert all(entry["byte_source"] == "recorded" and not entry["would_remove"] for entry in offline.json()["entries"])
        assert offline.json()["totals"]["held"]["exact_bytes"] is None
        assert sum(entry["bytes"] for entry in offline.json()["entries"]) == sum(entry["bytes"] for entry in online.json()["entries"])
        assert tree(managed_root) == original and tree(disconnected) == remote


def test_named_inflight_record_is_presented_without_recovery(managed_root, tmp_path, monkeypatch):
    with running_lab(managed_root) as lab:
        run = native(lab, location(lab, tmp_path / "external"))
        directory = managed_root / "runs" / run
        index = directory / "placed-weights.json"
        placement = json.loads(index.read_text())
        placement["pending"] = {"op": "delete", "kind": "snapshots", "name": "step_2.pt",
                                "version": placement["files"]["snapshots"]["step_2.pt"]}
        index.write_text(json.dumps(placement))
        before = (tree(managed_root), tree(tmp_path / "external"))
        forbid_saved_payload_reads(monkeypatch)
        body = preview(lab, run, LIMIT).json()
        assert body["placement"] == "moving"
        assert body["totals"]["held"]["exact_bytes"] is None
        assert all(row["byte_source"] == "recorded" and not row["would_remove"] for row in body["entries"])
        assert before == (tree(managed_root), tree(tmp_path / "external"))


def test_archive_measures_connected_bytes_and_restored_copies_have_no_receipt(managed_root, tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    archive.mkdir()
    with running_lab(managed_root) as lab:
        run = native(lab)
        settings = lab.client.put("/api/settings", json={"archive_dir": str(archive)})
        assert settings.status_code == 200, settings.text
        transfer(lab, run, "archive")
        before = (tree(managed_root), tree(archive))
        with monkeypatch.context() as checks:
            forbid_saved_payload_reads(checks)
            body = preview(lab, run, LIMIT).json()
            assert body["placement"] == "archived" and not body["supports_policy"]
            assert all(row["byte_source"] == "measured" and not row["eligible"] for row in body["entries"])
            assert body["totals"]["held"]["exact_bytes"] == sum(
                path.stat().st_size for path in (archive / "runs" / run).glob("*/step_*.pt")
            )
            offline = archive.with_name("offline")
            archive.rename(offline)
            body = preview(lab, run, LIMIT).json()
            assert body["placement"] == "archived" and body["totals"]["held"]["exact_bytes"] is None
            assert all(row["byte_source"] == "recorded" and row["availability"] == "offline"
                       for row in body["entries"])
            archive = offline.rename(archive)
            assert before == (tree(managed_root), tree(archive))
        transfer(lab, run, "restore")
        forbid_saved_payload_reads(monkeypatch)
        body = preview(lab, run, LIMIT).json()
        assert body["placement"] == "settled" and body["supports_policy"]
        assert all(row["ownership"] == "unregistered" and not row["would_remove"] for row in body["entries"])


def test_local_unfinished_receipt_preserves_every_file(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        run = native(lab)
        receipts = managed_root / "runs" / run / ".checkpoint-retention" / "receipts"
        (receipts / "checkpoint-9.pending").write_bytes(b"unsettled")
        before = tree(managed_root)
        forbid_saved_payload_reads(monkeypatch)
        response = preview(lab, run, LIMIT)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["placement"] == "moving"
        assert body["totals"]["held"]["exact_bytes"] is None
        assert all(not row["would_remove"] for row in body["entries"])
        assert before == tree(managed_root)


def test_exact_browser_selection_preserves_only_the_selected_snapshot(managed_root):
    with running_lab(managed_root) as lab:
        run = native(lab)
        base = f"/api/runs/{run}/model-state"
        source = {"step": 2, "format": "snapshot", "confirm_private": True}
        manifest = lab.client.post(base, json=source).json()
        tab = "a" * 32
        reply = lab.client.post(base + "/protection-receipt", json={
            **source, "tab": tab, "expected_revision": manifest["revision"],
        })
        assert reply.status_code == 200, reply.text
        acquire = lab.client.post("/api/saved-source-protection/acquire", json={
            "tab": tab, "receipts": [reply.json()["receipt"]], "confirm_private": True,
        })
        assert acquire.status_code == 200, acquire.text

        def snapshot_rows():
            response = preview(lab, run, LIMIT)
            assert response.status_code == 200, response.text
            return {row["step"]: row for row in response.json()["entries"] if row["format"] == "snapshot"}

        rows = snapshot_rows()
        assert "browser" in rows[2]["protected"] and not rows[2]["would_remove"]
        assert rows[1]["would_remove"]
        released = lab.client.post("/api/saved-source-protection/release", json={"tab": tab, "lease": acquire.json()["lease"]})
        assert released.json() == {"released": True}
        assert snapshot_rows()[2]["would_remove"]


@pytest.mark.parametrize("canonical", [False, True])
def test_excess_inventory_is_a_whole_refusal_at_actual_limits(managed_root, monkeypatch, canonical):
    with running_lab(managed_root) as lab:
        run = native(lab)
        directory = managed_root / "runs" / run / "snapshots"
        count = retention_preview.MAX_SAVES if canonical else retention_preview.MAX_ENTRIES
        for n in range(count):
            (directory / (f"step_{10 + n}.pt" if canonical else f"misc-{n}")).touch()
        forbid_saved_payload_reads(monkeypatch)
        response = preview(lab, run, LIMIT)
        assert response.status_code == 413 and response.headers["Cache-Control"] == "no-store"
        assert response.json()["error"]["code"] == "retention_inventory_too_large"
        assert len(list(directory.iterdir())) == count + 2


def test_replaced_payload_directory_refuses_instead_of_returning_old_totals(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        run = native(lab)
        original_measure = retention_preview._measure
        replaced = False

        def measure(folder, name):
            nonlocal replaced
            result = original_measure(folder, name)
            if not replaced and folder.path.name == "snapshots":
                original = folder.path
                original.rename(original.with_name("old-snapshots"))
                original.mkdir()
                replaced = True
            return result

        monkeypatch.setattr(retention_preview, "_measure", measure)
        response = preview(lab, run, LIMIT)
        assert replaced and response.status_code == 409
        assert response.json()["error"]["code"] == "retention_inventory_unavailable"


def test_legacy_preview_measures_and_keeps_all_and_a_bad_policy_fails_validation(lab):
    run = native(lab)
    response = preview(lab, run, LIMIT)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["placement"] == "settled" and not body["supports_policy"]
    assert body["preview_policy"] == {"mode": "keep_all", "version": 1}
    assert all(row["byte_source"] == "measured" and not row["eligible"] for row in body["entries"])
    assert not (lab.data_dir / ".retention-enrolment").exists()
    bad = preview(lab, run, {**LIMIT, "limit_bytes": True})
    assert bad.status_code == 422 and bad.headers["Cache-Control"] == "no-store"
    oversized = lab.client.post(f"/api/runs/{run}/retention/preview", content=b" " * 1025)
    assert oversized.status_code == 413 and oversized.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("placement", ["named", "archive"])
def test_destination_detached_after_scan_refuses_current_totals(managed_root, tmp_path, monkeypatch, placement):
    destination = tmp_path / "destination"
    detached = tmp_path / "detached"
    with running_lab(managed_root) as lab:
        if placement == "named":
            run = native(lab, location(lab, destination))
        else:
            destination.mkdir()
            run = native(lab)
            settings = lab.client.put("/api/settings", json={"archive_dir": str(destination)})
            assert settings.status_code == 200, settings.text
            transfer(lab, run, "archive")
        original = tree(destination)
        assert preview(lab, run).status_code == 200
        protected = retention_browser.protected

        def detach_after_scan(data_dir, run_id):
            if run_id == run and not detached.exists():
                destination.rename(detached)
            return protected(data_dir, run_id)

        with monkeypatch.context() as checks:
            checks.setattr(retention_browser, "protected", detach_after_scan)
            try:
                response = preview(lab, run, LIMIT)
                assert tree(detached) == original
            finally:
                detached.rename(destination)
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "retention_inventory_unavailable"


def test_passive_preview_never_verifies_continuation_so_full_choices_change_nothing(managed_root, monkeypatch):
    # The preview has no continuation proof (it runs no model and writes nothing),
    # so every full checkpoint stays protected whatever the initial and final
    # choices say. Only the later confirmed apply may supply a verified keeper.
    from modellab.training.retention import continuation as retention_continuation

    def no_proof(*args, **kwargs):
        pytest.fail("A passive preview attempted a continuation proof.")

    with running_lab(managed_root) as lab:
        run = native(lab)
        monkeypatch.setattr(retention_continuation, "verify", no_proof)
        results = []
        for keep_initial in (True, False):
            for keep_final in (True, False):
                body = preview(lab, run, {**LIMIT, "keep_initial": keep_initial, "keep_final": keep_final}).json()
                fulls = [entry for entry in body["entries"] if entry["format"] == "checkpoint"]
                assert [entry["step"] for entry in fulls] == [3, 0]
                assert all(not entry["would_remove"] and "continuation_unverified" in entry["protected"]
                           for entry in fulls)
                results.append({(entry["format"], entry["step"]): entry["would_remove"] for entry in body["entries"]})
        assert all(result == results[0] for result in results)
