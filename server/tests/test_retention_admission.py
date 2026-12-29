"""All participants use disposable catalogues. No lab service is started here."""

import os
import select
import signal
import subprocess
import sys
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from modellab.catalogue import admission
from modellab.paths import SERVER


def _environment():
    return {**os.environ, "PYTHONPATH": str(SERVER)}


@contextmanager
def _peer(root, role):
    process = subprocess.Popen(
        [sys.executable, "-u", __file__, str(root), role],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=_environment(),
    )
    try:
        assert select.select([process.stdout], [], [], 10)[0], "peer admission timed out"
        yield process.stdout.readline().strip(), process
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        process.stdout.close()
        process.stdin.close()


def _try(root, role):
    with _peer(root, role) as (status, _):
        return status


@pytest.fixture
def catalogue(tmp_path):
    if sys.platform not in {"darwin", "linux"}:
        pytest.skip("Real flock tests require Darwin or Linux")
    # A container may keep its ordinary pytest directory on an overlay. Linux
    # tmpfs is one of the local filesystems admitted by this primitive.
    temp_parent = Path("/dev/shm") if sys.platform == "linux" else tmp_path
    with TemporaryDirectory(dir=temp_parent if temp_parent.is_dir() else tmp_path) as folder:
        root = Path(folder).resolve() / "catalogue"
        root.mkdir()
        yield root


def test_independent_readers_and_writer_exclusion(catalogue):
    admission.enrol(catalogue)
    with admission.owner(catalogue) as host:
        assert _try(catalogue, "owner") == "busy"
        with _peer(catalogue, "reader") as (first, normal):
            with _peer(catalogue, "reader") as (second, abrupt):
                assert (first, second) == ("held", "held")
                with pytest.raises(admission.AdmissionBusy):
                    host.exclusive()
                normal.stdin.close()
                assert normal.wait(timeout=10) == 0
                with pytest.raises(admission.AdmissionBusy):
                    host.exclusive()
                assert _try(catalogue, "owner") == "busy"
                abrupt.kill()
                abrupt.wait(timeout=10)
        with host.exclusive():
            assert _try(catalogue, "reader") == "busy"
            with pytest.raises(admission.AdmissionBusy):
                host.exclusive()
        assert _try(catalogue, "reader") == "held"
    assert _try(catalogue, "owner") == "held"


def test_nested_independent_scopes_and_owner_close(catalogue):
    admission.enrol(catalogue)
    with admission.owner(catalogue) as host:
        with pytest.raises(admission.AdmissionBusy):
            admission.owner(catalogue)
        with admission.reader(catalogue):
            with admission.reader(catalogue) as inner:
                inner.close()
                inner.close()
            with pytest.raises(admission.AdmissionBusy):
                host.exclusive()
        with host.exclusive():
            host.close()
            host.close()
            with pytest.raises(admission.AdmissionUnavailable):
                host.exclusive()
            assert _try(catalogue, "owner") == "busy"
            assert _try(catalogue, "reader") == "busy"
        assert _try(catalogue, "owner") == "held"


def test_abrupt_owner_exit_releases_ownership(catalogue):
    admission.enrol(catalogue)
    with _peer(catalogue, "owner") as (status, process):
        assert status == "held"
        with pytest.raises(admission.AdmissionBusy):
            admission.owner(catalogue)
        process.kill()
        process.wait(timeout=10)
    with admission.owner(catalogue) as owner, owner.exclusive():
        assert _try(catalogue, "reader") == "busy"


def _files(root):
    metadata = root / ".retention-admission"
    return metadata, metadata / "host-owner", metadata / "external-readers"


def test_enrolment_preserves_checkpoints_and_identities(catalogue):
    from modellab.reset_data import COLLECTIONS

    checkpoint = catalogue / "runs" / "example" / "checkpoints" / "step_2.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"keep this exact file")
    original = checkpoint.stat()
    metadata, host, readers = _files(catalogue)
    record = catalogue / ".retention-enrolment"
    assert record.name not in COLLECTIONS
    assert metadata.name not in COLLECTIONS
    for role in ("owner", "reader"):
        assert _try(catalogue, role) == "unavailable"
    assert set(catalogue.iterdir()) == {checkpoint.parents[2]}
    admission.enrol(catalogue)
    identities = [path.stat().st_ino for path in (metadata, host, readers, record)]
    with admission.owner(catalogue) as owner, owner.exclusive():
        admission.enrol(catalogue)
        assert _try(catalogue, "owner") == "busy"
    assert set(catalogue.iterdir()) == {checkpoint.parents[2], metadata, record}
    assert set(metadata.iterdir()) == {host, readers}
    assert identities == [path.stat().st_ino for path in (metadata, host, readers, record)]
    assert checkpoint.read_bytes() == b"keep this exact file"
    after = checkpoint.stat()
    assert (after.st_ino, after.st_ctime_ns) == (original.st_ino, original.st_ctime_ns)


def test_a_copied_enrolled_folder_is_refused_in_plain_words_and_can_be_enrolled_afresh(catalogue):
    """Try-out of 29 December 2026 (lab-g3c.11.9): a copy of an enrolled data folder (a restored
    backup) has new inodes, so its enrolment record no longer matches and the lab refused to
    start with "The managed catalogue's coordination files are unavailable. Reconnect its
    original storage and restore the original coordination files.", which a person cannot act
    on. The words now name the data folder, restarting, and the guide's steps for a copy;
    those steps (remove the two enrolment entries, enrol again) work."""
    import shutil

    from modellab.catalogue import runtime

    admission.enrol(catalogue)
    copy = catalogue.parent / "restored"
    shutil.copytree(catalogue, copy)
    with pytest.raises(admission.AdmissionUnavailable):
        admission.owner(copy)
    error = runtime.unavailable()
    assert error.code == "retention_unavailable"
    words = f"{error.message} {error.hint}"
    assert "coordination" not in words and "catalogue" not in words
    assert "data folder" in error.message
    assert "start the lab again" in error.hint and "copy" in error.hint and "Saved-file limits guide" in error.hint
    shutil.rmtree(copy / ".retention-admission")
    (copy / ".retention-enrolment").unlink()
    admission.enrol(copy)
    with admission.owner(copy):
        pass


def test_missing_metadata_cannot_split_an_occupied_catalogue(catalogue):
    admission.enrol(catalogue)
    metadata, _, _ = _files(catalogue)
    with _peer(catalogue, "reader") as (status, peer):
        assert status == "held"
        metadata.rename(catalogue / "moved-aside")
        assert _try(catalogue, "enrol") == "unavailable"
        assert _try(catalogue, "owner") == "unavailable"
        assert not metadata.exists()
        (catalogue / "moved-aside").rename(metadata)
        with admission.owner(catalogue) as host, pytest.raises(admission.AdmissionBusy):
            host.exclusive()
        assert peer.poll() is None


def test_missing_root_record_cannot_be_reissued_over_live_metadata(catalogue):
    admission.enrol(catalogue)
    record = catalogue / ".retention-enrolment"
    with admission.reader(catalogue):
        record.rename(catalogue / "moved-record")
        assert _try(catalogue, "enrol") == "unavailable"
        assert _try(catalogue, "owner") == "unavailable"
        assert not record.exists()


def test_interrupted_after_root_record_creation_leaves_catalogue_unavailable(catalogue):
    (catalogue / ".retention-enrolment").touch()
    assert _try(catalogue, "enrol") == "unavailable"
    assert _try(catalogue, "reader") == "unavailable"
    assert not _files(catalogue)[0].exists()


def test_nested_same_handle_keeps_outer_scope(catalogue):
    admission.enrol(catalogue)
    with admission.reader(catalogue) as outer, admission.owner(catalogue) as host:
        with outer:
            pass
        with pytest.raises(admission.AdmissionBusy):
            host.exclusive()


@pytest.mark.parametrize("part", ["root", "metadata", "enrolment", "host-owner", "external-readers"])
def test_replaced_anchor_refuses_existing_host(catalogue, part):
    admission.enrol(catalogue)
    metadata, _, _ = _files(catalogue)
    targets = {"root": catalogue, "metadata": metadata, "enrolment": catalogue / ".retention-enrolment"}
    target = targets.get(part, metadata / part)
    previous = target.with_name(target.name + "-old")
    with admission.owner(catalogue) as host:
        target.rename(previous)
        if previous.is_dir():
            target.mkdir()
        else:
            target.write_bytes(previous.read_bytes())
        with pytest.raises(admission.AdmissionUnavailable):
            host.exclusive()
        assert _try(catalogue, "owner") == "unavailable"
        assert _try(catalogue, "reader") == "unavailable"
        if previous.is_file():
            with pytest.raises(admission.AdmissionUnavailable):
                admission.enrol(catalogue)
        host.close()
        host.close()


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo", "directory"])
def test_hostile_lock_entry_refused_without_following(catalogue, kind):
    admission.enrol(catalogue)
    _, _, readers = _files(catalogue)
    victim = catalogue / "untouched"
    victim.write_text("keep")
    readers.rename(readers.with_suffix(".saved"))
    if kind == "symlink":
        readers.symlink_to(victim)
    elif kind == "hardlink":
        os.link(victim, readers)
    elif kind == "fifo":
        os.mkfifo(readers)
    else:
        readers.mkdir()
    assert _try(catalogue, "reader") == "unavailable"
    assert _try(catalogue, "owner") == "unavailable"
    assert victim.read_text() == "keep"


def test_replacement_during_flock_refuses_and_releases_original(catalogue, monkeypatch):
    import fcntl

    admission.enrol(catalogue)
    _, host, _ = _files(catalogue)
    original = host.with_suffix(".original")
    lock = fcntl.flock

    def replace_after_lock(file, flags):
        lock(file, flags)
        host.rename(original)
        host.write_bytes(original.read_bytes())

    with monkeypatch.context() as patch:
        patch.setattr(fcntl, "flock", replace_after_lock)
        with pytest.raises(admission.AdmissionUnavailable):
            admission.owner(catalogue)
    assert _try(catalogue, "owner") == "unavailable"
    original.replace(host)
    assert _try(catalogue, "owner") == "held"


def test_catalogue_and_metadata_links_are_refused(catalogue):
    admission.enrol(catalogue)
    alias = catalogue.with_name("alias")
    alias.symlink_to(catalogue, target_is_directory=True)
    with admission.owner(catalogue):
        assert _try(alias, "owner") == "unavailable"
        alias.unlink()
        alias.symlink_to(catalogue.parent, target_is_directory=True)
        assert _try(alias / catalogue.name, "reader") == "unavailable"
        # A real alternative spelling of the same directory shares its lock.
        alias_root = Path("//" + str(catalogue).lstrip("/"))
        assert catalogue.samefile(alias_root)
        assert _try(alias_root, "owner") == "busy"
        metadata, _, _ = _files(catalogue)
        elsewhere = metadata.with_name("elsewhere")
        metadata.rename(elsewhere)
        metadata.symlink_to(elsewhere, target_is_directory=True)
        assert _try(catalogue, "reader") == "unavailable"
        with pytest.raises(admission.AdmissionUnavailable):
            admission.enrol(catalogue)


def test_partial_first_enrolment_is_never_silently_repaired(catalogue):
    metadata, host, readers = _files(catalogue)
    metadata.mkdir()
    host.touch()
    for incomplete in (True, False):
        if not incomplete:
            readers.touch()  # both names exist but the creator never sealed them
        with pytest.raises(admission.AdmissionUnavailable):
            admission.enrol(catalogue)
        assert _try(catalogue, "reader") == "unavailable"
        assert _try(catalogue, "owner") == "unavailable"
        assert host.read_bytes() == b""
        assert readers.exists() is (not incomplete)


def test_concurrent_attach_during_first_enrolment(catalogue, monkeypatch):
    from modellab.downloads.safefs import Folder

    original = Folder.open
    called = []

    def before_second_file(self, name, mode, **keywords):
        if name == "external-readers" and mode == "xb":
            # Independent OS processes arrive after the owner file was created.
            called.append(True)
            assert _try(catalogue, "owner") == "unavailable"
            assert _try(catalogue, "enrol") == "unavailable"
        return original(self, name, mode, **keywords)

    monkeypatch.setattr(Folder, "open", before_second_file)
    admission.enrol(catalogue)
    assert called == [True]
    assert _try(catalogue, "owner") == "held"


def test_refused_admissions_and_repeated_close_do_not_leak(catalogue):
    import psutil

    admission.enrol(catalogue)
    with admission.owner(catalogue) as host, admission.reader(catalogue):
        before = psutil.Process().num_fds()
        for _ in range(20):
            with pytest.raises(admission.AdmissionBusy):
                host.exclusive()
            with pytest.raises(admission.AdmissionBusy):
                admission.owner(catalogue)
            nested = admission.reader(catalogue)
            nested.close()
            nested.close()
        assert psutil.Process().num_fds() == before
        _files(catalogue)[2].unlink()
        for _ in range(20):
            with pytest.raises(admission.AdmissionUnavailable):
                admission.reader(catalogue)
        assert psutil.Process().num_fds() == before


def _fork_helper(root, role):
    # Give the outer watchdog a group containing only this disposable family.
    process = subprocess.Popen(
        [sys.executable, "-u", __file__, str(root), role], start_new_session=True,
        env=_environment(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        output, errors = process.communicate(timeout=15)
        assert process.returncode == 0, errors
        return output.strip()
    except BaseException:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        raise
    finally:
        process.wait(timeout=5)
        process.stdout.close()
        process.stderr.close()


def test_fork_child_cannot_use_inherited_owner_or_extend_leases(catalogue):
    _fork_helper(catalogue, "fork")


def test_stalled_child_fork_hook_is_terminated_and_reaped(catalogue):
    child_pid = int(_fork_helper(catalogue, "fork-stall"))
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


def _fork_check(root, ready_timeout=8):
    import psutil

    admission.enrol(root)
    other = root / "other"
    other.mkdir()
    admission.enrol(other)
    with admission.owner(root) as host, host.exclusive() as probe, admission.reader(other) as reader:
        child_read, parent_write = os.pipe()
        parent_read, child_write = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(parent_write)
            os.close(parent_read)
            try:
                with pytest.raises(admission.AdmissionUnavailable):
                    host.exclusive()
                with pytest.raises(admission.AdmissionBusy):
                    admission.owner(root)
                with pytest.raises(admission.AdmissionBusy):
                    admission.reader(root)
                with admission.owner(other) as other_host, pytest.raises(admission.AdmissionBusy):
                    other_host.exclusive()
                os.write(child_write, b"1")
                assert os.read(child_read, 1) == b"1"
                with admission.owner(root) as fresh, fresh.exclusive():
                    # Inherited close after descriptor-number reuse is harmless.
                    host.close()
                    probe.close()
                    with pytest.raises(admission.AdmissionBusy):
                        admission.reader(root)
            except BaseException:
                os._exit(1)
            os._exit(0)
        os.close(child_read)
        os.close(child_write)
        child = psutil.Process(pid)
        try:
            if not select.select([parent_read], [], [], ready_timeout)[0]:
                raise TimeoutError("child ready handshake timed out")
            assert os.read(parent_read, 1) == b"1"
            host.close()
            probe.close()
            reader.close()
            with admission.owner(root) as new_host, new_host.exclusive():
                with admission.owner(other) as other_host, other_host.exclusive():
                    pass
            os.write(parent_write, b"1")
            assert child.wait(timeout=4) == 0
        finally:
            os.close(parent_read)
            os.close(parent_write)
            if child.is_running():
                child.kill()
                child.wait(timeout=4)


def test_exec_cannot_extend_leases(catalogue):
    admission.enrol(catalogue)
    with admission.owner(catalogue) as host, host.exclusive() as probe:
        peer = subprocess.Popen(
            [sys.executable, "-uc", 'import sys; print("ready"); sys.stdin.readline()'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=False,
        )
        try:
            assert select.select([peer.stdout], [], [], 8)[0]
            assert peer.stdout.readline() == b"ready\n"
            host.close()
            probe.close()
            with admission.owner(catalogue) as fresh, fresh.exclusive():
                assert _try(catalogue, "reader") == "busy"
        finally:
            peer.kill()
            peer.wait(timeout=10)
            peer.stdin.close()
            peer.stdout.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin local-volume capability")
def test_unknown_darwin_volume_refuses_before_enrolment(catalogue, monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "disk_partitions", lambda **kw: [])
    with pytest.raises(admission.AdmissionUnavailable):
        admission.enrol(catalogue)
    assert not any(catalogue.iterdir())


def test_missing_flock_capability_refuses_before_enrolment(catalogue, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(admission.AdmissionUnavailable):
        admission.enrol(catalogue)
    assert not any(catalogue.iterdir())


def test_unsupported_platform_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "unsupported")
    with pytest.raises(admission.AdmissionUnavailable):
        admission.enrol(tmp_path.resolve())
    assert not any(tmp_path.iterdir())


if __name__ == "__main__":
    path, role = Path(sys.argv[1]), sys.argv[2]
    if role == "fork-stall":
        def stalled_hook():
            print(os.getpid(), flush=True)
            signal.pause()

        os.register_at_fork(after_in_child=stalled_hook)
        with pytest.raises(TimeoutError, match="child ready handshake"):
            _fork_check(path, ready_timeout=1)
        sys.exit(0)
    if role == "fork":
        _fork_check(path)
        sys.exit(0)
    try:
        lease = getattr(admission, role)(path)
    except admission.AdmissionBusy:
        print("busy")
    except admission.AdmissionUnavailable:
        print("unavailable")
    else:
        if role == "enrol":
            print("enrolled")
            sys.exit(0)
        with lease:
            print("held")
            sys.stdin.readline()
