"""External lab calls on a managed catalogue participate before selecting any source."""
import gc
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from conftest import running_lab
from modellab.catalogue import admission as catalogue_admission
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.lab import open_lab
from test_initial_checkpoint import small_config
from test_locations import add
from test_runs_api import start, wait_for_status


@pytest.fixture
def managed_run(tmp_path, request):
    from modellab.downloads.safefs import Folder

    parent = Path("/dev/shm") if sys.platform == "linux" else tmp_path
    with TemporaryDirectory(dir=parent if parent.is_dir() else tmp_path) as temporary:
        directory = Path(temporary).resolve()
        root = directory / "practice"
        root.mkdir()
        with Folder.anchored(root) as opened:
            try:
                catalogue_admission.require_local(opened)
            except catalogue_admission.AdmissionUnavailable:
                pytest.skip("A known local filesystem is needed for managed admission")
        with running_lab(root) as app:
            named = getattr(request, "param", False)
            options = {"token_location_id": add(app, directory / "tokens")} if named else {}
            run_id = start(app, small_config(app, **options))["id"]
            wait_for_status(app.client, run_id, "finished")
        catalogue_admission.enrol(root)
        yield root, run_id


def test_busy_external_operations_refuse_before_selecting(managed_run):
    root, rid = managed_run
    lab = open_lab(root)
    with catalogue_admission.owner(root) as owner, owner.exclusive():
        for call in [lab.runs, lambda: lab.load(rid), lambda: lab.trainer(rid, 2),
                     lambda: lab.text(rid), lambda: lab.load_embedding(rid),
                     lambda: lab.evaluation(rid), lambda: registry.load_adapter(root, rid, 2)]:
            with pytest.raises(LabError) as error:
                call()
            assert error.value.code == "retention_busy"


def test_external_load_holds_through_the_actual_kind_read(managed_run, monkeypatch):
    root, rid = managed_run
    kind = registry.get("gpt")
    registry.forget_adapters(rid)
    original = kind.load
    observed = []

    with catalogue_admission.owner(root) as owner:
        def hold(*args, **kwargs):
            with pytest.raises(catalogue_admission.AdmissionBusy):
                owner.exclusive()
            observed.append(True)
            return original(*args, **kwargs)

        monkeypatch.setattr(kind, "load", hold)
        model = open_lab(root).load(rid, 2)
        assert observed and model.step == 2
        with owner.exclusive():
            assert model.encode("a")


def test_trainer_holds_mapped_tokens_and_returns_an_independent_read(managed_run, monkeypatch):
    from modellab.datasets import shards

    root, rid = managed_run
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
    with catalogue_admission.owner(root) as owner:
        trainer = open_lab(root).trainer(rid, 2)
        assert trainer.train_ids.mapped
        view = trainer.train_ids.read(0, 4)
        with pytest.raises(catalogue_admission.AdmissionBusy):
            owner.exclusive()
        trainer.train_ids.close()
        with owner.exclusive():
            assert len(view) == 4 and isinstance(view.base, bytes) and not view.flags.writeable


def test_external_text_cannot_rebuild_an_absent_encoding(managed_run):
    root, rid = managed_run
    path = next((root / "datasets").rglob("encoded/*/manifest.json"))
    path.rename(path.with_name("unavailable.json"))
    before = sorted((p.relative_to(root), p.stat().st_mtime_ns) for p in root.rglob("*"))
    with pytest.raises(LabError) as error:
        open_lab(root).text(rid)
    assert error.value.code == "retention_read_only"
    assert before == sorted((p.relative_to(root), p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_other_process_reads_the_managed_lab_under_real_contention(managed_run):
    root, rid = managed_run
    program = """
from pathlib import Path
import sys
from modellab.errors import LabError
from modellab.lab import open_lab
try:
    print(open_lab(Path(sys.argv[1])).load(sys.argv[2], 2).step)
except LabError as error:
    print(error.code)
"""
    command = [sys.executable, "-c", program, str(root), rid]
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    with catalogue_admission.owner(root) as owner:
        with owner.exclusive():
            busy = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=25, check=True)
        ready = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=25, check=True)
    assert busy.stdout.strip() == "retention_busy"
    assert ready.stdout.strip() == "2"


def test_managed_adapter_reload_cannot_reuse_another_version_at_the_same_path(managed_run):
    import torch
    from modellab.training.loop import read_checkpoint

    root, rid = managed_run
    lab = open_lab(root)
    first = lab.load(rid, 2).model.tok_emb.weight[0, 0].item()
    path = root / "runs" / rid / "checkpoints" / "step_2.pt"
    checkpoint = read_checkpoint(path)
    checkpoint["model"]["tok_emb.weight"][0, 0] = 0.625
    changed = path.with_suffix(".changed")
    torch.save(checkpoint, changed)
    changed.replace(path)
    assert first != 0.625
    assert lab.load(rid, 2).model.tok_emb.weight[0, 0].item() == 0.625


def test_broken_enrolment_never_becomes_a_legacy_read(managed_run):
    root, _ = managed_run
    (root / ".retention-enrolment").rename(root / "offline-record")
    with pytest.raises(LabError) as error:
        open_lab(root).runs()
    assert error.value.code == "retention_unavailable"


@pytest.mark.parametrize("managed_run", [False, True], indirect=True, ids=["local", "named"])
@pytest.mark.parametrize("operation", ["text", "trainer"])
def test_external_prepared_read_keeps_manifest_when_text_matches(managed_run, operation):
    import json

    root, rid = managed_run
    manifest, = (root / "datasets").rglob("manifest.json")
    raw = manifest.read_bytes()
    record = json.loads(raw)
    relative, _, mtime = record["splits"]["train"]["made_from"]["files"][0]
    dataset = next(parent for parent in manifest.parents if (parent / "info.json").is_file())
    source_path = dataset / relative
    node = source_path.stat()
    os.utime(source_path, ns=(node.st_atime_ns, mtime + 10_000_000_000))
    before = manifest.stat()
    names_before = sorted(path.relative_to(manifest.parent) for path in manifest.parent.rglob("*"))
    lab = open_lab(root)
    source = lab.text(rid) if operation == "text" else lab.trainer(rid, 2).train_ids
    try:
        assert len(source) and source.read(0, 4).size == 4
    finally:
        source.close()
    after = manifest.stat()
    assert manifest.read_bytes() == raw
    assert (after.st_ino, after.st_mtime_ns, after.st_ctime_ns) == (before.st_ino, before.st_mtime_ns, before.st_ctime_ns)
    assert sorted(path.relative_to(manifest.parent) for path in manifest.parent.rglob("*")) == names_before


def test_nested_scope_refuses_a_busy_replacement_at_the_same_name(managed_run):
    from modellab.catalogue import runtime as catalogue_runtime

    root, _ = managed_run
    replacement = root.with_name("replacement")
    replacement.mkdir()
    catalogue_admission.enrol(replacement)
    previous = root.with_name("previous")
    with catalogue_runtime.external_read(root), catalogue_admission.owner(replacement) as owner, owner.exclusive():
        root.rename(previous)
        replacement.rename(root)
        try:
            with pytest.raises(LabError) as caught:
                open_lab(root).runs()
            assert caught.value.code == "retention_unavailable"
        finally:
            root.rename(replacement)
            previous.rename(root)


def test_external_managed_alias_cannot_select_an_unguarded_path(managed_run, monkeypatch):
    from modellab.training.runs import RunStore

    root, _ = managed_run
    legacy = root.with_name("legacy")
    legacy.mkdir()
    alias = root.with_name("alias")
    alias.symlink_to(root, target_is_directory=True)
    seen = []
    check = RunStore.list

    def retarget(store, **kwargs):
        seen.append(store.root)
        alias.unlink()
        alias.symlink_to(legacy, target_is_directory=True)
        return check(store, **kwargs)

    monkeypatch.setattr(RunStore, "list", retarget)
    with pytest.raises(LabError) as caught:
        open_lab(alias).runs()
    assert caught.value.code == "retention_unavailable"
    assert not seen


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_escaped_token_view_is_safe_in_child_after_parent_releases_source(managed_run, monkeypatch):
    import select
    import signal

    from modellab.datasets import shards

    root, rid = managed_run
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
    source = open_lab(root).text(rid)
    assert source.mapped
    view = source.read(0, 4)
    expected = view.tolist()
    start_read, start_write = os.pipe()
    result_read, result_write = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(start_write)
            os.close(result_read)
            if os.read(start_read, 1) != b"1":
                os._exit(2)
            try:
                source.read(0, 4)
            except LabError:
                inherited_refused = True
            else:
                inherited_refused = False
            safe = inherited_refused and view.tolist() == expected and isinstance(view.base, bytes) and not view.flags.writeable
            os.write(result_write, b"safe" if safe else b"mapped")
        finally:
            os._exit(0)
    os.close(start_read)
    os.close(result_write)
    try:
        source.close()
        del view
        gc.collect()
        with catalogue_admission.owner(root) as owner, owner.exclusive():
            os.write(start_write, b"1")
            assert select.select([result_read], [], [], 10)[0], "child did not report"
            assert os.read(result_read, 8) == b"safe"
    finally:
        os.close(start_write)
        os.close(result_read)
        if os.waitpid(pid, os.WNOHANG)[0] == 0:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


def test_failed_external_trainer_releases_lease_even_with_retained_traceback(managed_run, monkeypatch):
    from modellab.datasets import shards
    from modellab.training import loop

    root, rid = managed_run
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)

    def damaged(*_, **_options):
        raise LabError("checkpoint_unreadable", "Disposable restore refused.", status=409)

    monkeypatch.setattr(loop, "restore_checkpoint", damaged)
    with pytest.raises(LabError) as retained:
        open_lab(root).trainer(rid, 2)
    with catalogue_admission.owner(root) as owner, owner.exclusive():
        assert retained.value.code == "checkpoint_unreadable" and retained.value.__traceback__ is not None


@pytest.mark.parametrize("change", ["same_inode", "missing_native_receipt"])
def test_external_native_adapter_changed_during_load_is_not_returned_or_cached(managed_run, monkeypatch, change):
    root, rid = managed_run
    path = root / "runs" / rid / "checkpoints" / "step_2.pt"
    registry.forget_adapters(rid)
    kind = registry.get("gpt")
    load = kind.load

    def change_while_loading(*args, **kwargs):
        adapter = load(*args, **kwargs)
        if change == "same_inode":
            node = path.stat()
            os.utime(path, ns=(node.st_atime_ns, node.st_mtime_ns + 10_000_000_000))
        else:
            adapter.checkpoint_version = None
        return adapter

    with monkeypatch.context() as patch:
        patch.setattr(kind, "load", change_while_loading)
        with pytest.raises(LabError) as refused:
            open_lab(root).load(rid, 2)
        assert refused.value.code == "checkpoint_changed"
    assert all(key[0] != rid for key in registry._adapters)
    assert open_lab(root).load(rid, 2).step == 2


@pytest.mark.parametrize("boundary", ["list", "opened_runs"])
def test_managed_list_cannot_return_a_transient_replacement_catalogue(managed_run, monkeypatch, boundary):
    from modellab.downloads.safefs import Folder
    from modellab.training.runs import RunStore

    root, rid = managed_run
    moved = root.with_name("held-original")
    replacement = root.with_name("busy-replacement")
    replacement.mkdir()
    other = RunStore(replacement).create("gpt", {"steps": 0})
    catalogue_admission.enrol(replacement)
    original_list = RunStore.list
    original_names = Folder.names

    def switched(call, *args, **kwargs):
        root.rename(moved)
        replacement.rename(root)
        try:
            return call(*args, **kwargs)
        finally:
            root.rename(replacement)
            moved.rename(root)

    def during_names(folder):
        if folder.path == root / "runs":
            return switched(original_names, folder)
        return original_names(folder)

    with catalogue_admission.owner(replacement) as owner, owner.exclusive():
        if boundary == "list":
            monkeypatch.setattr(RunStore, "list", lambda *args, **kwargs: switched(original_list, *args, **kwargs))
        else:
            monkeypatch.setattr(Folder, "names", during_names)
        try:
            result = open_lab(root).runs()
        except LabError as error:
            assert boundary == "list" and error.code == "retention_unavailable"
        else:
            assert [run.id for run in result] == [rid]
            assert other.id not in [run.id for run in result]


def test_managed_trainer_refuses_a_checkpoint_changed_during_decode(managed_run, monkeypatch):
    import torch

    root, rid = managed_run
    path = root / "runs" / rid / "checkpoints" / "step_2.pt"
    load = torch.load
    changes = []

    def change_after_decode(stream, *args, **kwargs):
        selected = os.path.samestat(os.fstat(stream.fileno()), path.stat())
        result = load(stream, *args, **kwargs)
        if selected:
            node = path.stat()
            os.utime(path, ns=(node.st_atime_ns, node.st_mtime_ns + 10_000_000_000))
            changes.append(True)
        return result

    with catalogue_admission.owner(root) as owner:
        monkeypatch.setattr(torch, "load", change_after_decode)
        with pytest.raises(LabError):
            open_lab(root).trainer(rid, 2)
        assert changes == [True]
        with owner.exclusive():
            pass


@pytest.mark.parametrize("boundary", ["token_source", "_kept"])
def test_managed_text_cannot_return_tokens_from_a_transient_replacement(managed_run, monkeypatch, boundary):
    import shutil

    from modellab.datasets import encoded, shards

    root, rid = managed_run
    original_shard, = (root / "datasets").rglob("train-00000.bin")
    original = int.from_bytes(original_shard.read_bytes()[:2], "little")
    marker = 0 if original else 1
    replacement = root.with_name("other-tokens")
    shutil.copytree(root, replacement, ignore=shutil.ignore_patterns(".retention-enrolment", ".retention-admission"))
    changed_shard = replacement / original_shard.relative_to(root)
    raw = changed_shard.read_bytes()
    changed_shard.write_bytes(marker.to_bytes(2, "little") + raw[2:])
    catalogue_admission.enrol(replacement)
    remembered = root.with_name("original-tokens")
    open_source = getattr(encoded, boundary)

    def swapped(*args, **kwargs):
        root.rename(remembered)
        replacement.rename(root)
        try:
            return open_source(*args, **kwargs)
        finally:
            root.rename(replacement)
            remembered.rename(root)

    with catalogue_admission.owner(replacement) as owner, owner.exclusive():
        monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
        monkeypatch.setattr(encoded, boundary, swapped)
        try:
            source = open_lab(root).text(rid)
        except LabError as error:
            assert error.code == "retention_unavailable"
        else:
            try:
                assert source.mapped
                assert source.read(0, 1).tolist() == [original]
            finally:
                source.close()
