"""The fleet key, the machine identity and the start-up setting `MODELLAB_FLEET_PEER`.

Task 2 of `docs/superpowers/plans/2026-12-20-fleet-of-machines.md`. A test makes a key
and identity in a temporary data folder with `load_fleet_key(tmp_path)` and
`machine_identity(tmp_path)`; nothing here reads the owner's data folder or opens a
port.
"""

import contextlib
import logging
import os
import re
import stat
import threading

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab.config import network_settings
from modellab.errors import LabError
from modellab.fleet import identity
from modellab.fleet.identity import KEY_FILE, MACHINE_FILE, FleetPeer, load_fleet_key, load_fleet_peer, machine_identity
from modellab.fleet.protocol import short_key_id

HEX64 = re.compile(r"[0-9a-f]{64}")
HEX32 = re.compile(r"[0-9a-f]{32}")


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture
def plain_env(monkeypatch):
    """No fleet, network or container setting from the environment the tests run in."""
    for name in ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER",
                 "MODELLAB_ROOTS", "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ---------------------------------------------------------------- the files


def test_fleet_key_is_made_once_with_owner_only_mode(data):
    key, made = load_fleet_key(data)
    path = data / KEY_FILE
    assert made is True
    assert HEX64.fullmatch(key)
    assert path.read_bytes() == (key + "\n").encode("ascii")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.stat().st_uid == os.geteuid()
    assert load_fleet_key(data) == (key, False)
    # Nothing else was left in the folder (no temporary name).
    assert sorted(entry.name for entry in data.iterdir()) == [KEY_FILE]


def test_fleet_key_comes_from_secrets(data, monkeypatch):
    asked = []

    def token_hex(size):
        asked.append(size)
        return "ab" * size

    monkeypatch.setattr(identity.secrets, "token_hex", token_hex)
    key, _ = load_fleet_key(data)
    assert key == "ab" * 32
    assert 32 in asked  # 256 bits


def test_fleet_key_is_made_with_owner_only_mode_whatever_the_umask(data):
    previous = os.umask(0o277)  # would leave 0400 if the mode were not set on the open file
    try:
        load_fleet_key(data)
    finally:
        os.umask(previous)
    assert stat.S_IMODE((data / KEY_FILE).stat().st_mode) == 0o600


def test_fleet_key_file_is_never_readable_by_others_while_written(data, monkeypatch):
    """The temporary file is created with 0600 (no chmod after writing)."""
    seen = []
    real_open = identity.Folder.open

    def watching_open(self, name, mode, *, permissions=0o644):
        handle = real_open(self, name, mode, permissions=permissions)
        if mode == "xb":
            seen.append((permissions, stat.S_IMODE(os.fstat(handle.fileno()).st_mode)))
        return handle

    monkeypatch.setattr(identity.Folder, "open", watching_open)
    load_fleet_key(data)
    assert seen and all(permissions == 0o600 and mode & 0o077 == 0 for permissions, mode in seen)


def test_two_first_starts_at_once_end_with_one_key(data):
    barrier = threading.Barrier(8)
    results = []

    def start():
        barrier.wait()
        results.append(load_fleet_key(data))

    threads = [threading.Thread(target=start) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    keys = {key for key, _ in results}
    assert len(keys) == 1
    assert sum(made for _, made in results) == 1
    assert (data / KEY_FILE).read_text() == keys.pop() + "\n"
    assert sorted(entry.name for entry in data.iterdir()) == [KEY_FILE]


@pytest.mark.parametrize("case", ["mode_0644", "mode_0640", "short", "long", "upper", "not_hex", "no_newline_extra",
                                  "symlink", "hardlink", "fifo", "directory", "empty"])
def test_fleet_key_with_wrong_mode_owner_or_size_is_refused(data, tmp_path, case):
    path = data / KEY_FILE
    other = tmp_path / "elsewhere"
    other.write_text("a" * 64 + "\n")
    other.chmod(0o600)
    good = "0123456789abcdef" * 4
    if case == "symlink":
        path.symlink_to(other)
    elif case == "hardlink":
        os.link(other, path)
    elif case == "fifo":
        os.mkfifo(path, 0o600)
    elif case == "directory":
        path.mkdir(mode=0o700)
    else:
        content = {
            "mode_0644": good + "\n", "mode_0640": good + "\n", "short": good[:63] + "\n", "long": good + "0\n",
            "upper": good.upper() + "\n", "not_hex": "g" * 64 + "\n", "no_newline_extra": good + "x", "empty": "",
        }[case]
        path.write_text(content)
        path.chmod({"mode_0644": 0o644, "mode_0640": 0o640}.get(case, 0o600))
    before = path.lstat()
    with pytest.raises(LabError) as raised:
        load_fleet_key(data)
    assert raised.value.code == "unsafe_fleet_key"
    # Refused, not repaired: the entry is as it was, and what a link points to untouched.
    after = path.lstat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
    assert other.read_text() == "a" * 64 + "\n"


def test_fleet_key_owned_by_someone_else_is_refused(data, monkeypatch):
    load_fleet_key(data)
    real_uid = os.geteuid()
    # The folder check runs first; let it pass, then report the file as another user's.
    real_fstat = os.fstat

    def other_owner(fd):
        found = real_fstat(fd)
        if stat.S_ISREG(found.st_mode):
            return os.stat_result((found.st_mode, found.st_ino, found.st_dev, found.st_nlink, real_uid + 1,
                                   *tuple(found)[5:]))
        return found

    monkeypatch.setattr(identity.os, "fstat", other_owner)
    with pytest.raises(LabError) as raised:
        load_fleet_key(data)
    assert raised.value.code == "unsafe_fleet_key"


def test_a_data_folder_others_can_write_is_refused(data):
    data.chmod(0o777)
    try:
        with pytest.raises(LabError) as raised:
            load_fleet_key(data)
        assert raised.value.code == "unsafe_fleet_key"
        assert not (data / KEY_FILE).exists()
    finally:
        data.chmod(0o700)


def test_a_linked_data_folder_is_refused_before_writing(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(LabError) as raised:
        load_fleet_key(link)
    assert raised.value.code == "unsafe_fleet_key"
    assert list(real.iterdir()) == []


def test_errors_and_repr_never_hold_the_key(data):
    key, _ = load_fleet_key(data)
    peer = load_fleet_peer(data)
    assert key not in repr(peer) and key not in str(peer)
    assert peer.short_key_id == short_key_id(key)
    (data / KEY_FILE).chmod(0o644)
    with pytest.raises(LabError) as raised:
        load_fleet_key(data)
    error = raised.value
    for text in (str(error), repr(error), error.message, error.hint, repr(error.__cause__)):
        assert key not in text


def test_machine_identity_is_stable_32_hex(data):
    machine = machine_identity(data)
    path = data / MACHINE_FILE
    assert HEX32.fullmatch(machine)
    assert path.read_text() == machine + "\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert machine_identity(data) == machine
    assert not (data / KEY_FILE).exists()  # the identity alone never makes a key


@pytest.mark.parametrize("case", ["mode_0644", "short", "upper", "symlink", "hardlink"])
def test_machine_identity_file_checks(data, tmp_path, case):
    path = data / MACHINE_FILE
    other = tmp_path / "elsewhere"
    other.write_text("b" * 32 + "\n")
    other.chmod(0o600)
    if case == "symlink":
        path.symlink_to(other)
    elif case == "hardlink":
        os.link(other, path)
    else:
        path.write_text({"mode_0644": "c" * 32, "short": "c" * 31, "upper": "C" * 32}[case] + "\n")
        path.chmod(0o644 if case == "mode_0644" else 0o600)
    with pytest.raises(LabError) as raised:
        machine_identity(data)
    assert raised.value.code == "unsafe_fleet_machine_id"
    assert other.read_text() == "b" * 32 + "\n"


def test_fleet_peer_holds_key_and_identity(data):
    peer = load_fleet_peer(data)
    assert isinstance(peer, FleetPeer) and peer.created is True
    assert peer.key == (data / KEY_FILE).read_text().strip()
    assert peer.machine == (data / MACHINE_FILE).read_text().strip()
    again = load_fleet_peer(data)
    assert (again.key, again.machine, again.created) == (peer.key, peer.machine, False)


# ---------------------------------------------------------------- the setting


@pytest.mark.parametrize("value, expected", [(None, False), ("0", False), ("", False), ("1", True), (" 1 ", True)])
def test_fleet_peer_setting(plain_env, value, expected):
    if value is not None:
        plain_env.setenv("MODELLAB_FLEET_PEER", value)
    assert network_settings().fleet_peer is expected


@pytest.mark.parametrize("value", ["yes", "true", "2", "on", "01"])
def test_fleet_peer_setting_fails_closed(plain_env, value):
    plain_env.setenv("MODELLAB_FLEET_PEER", value)
    with pytest.raises(LabError) as raised:
        network_settings()
    assert raised.value.code == "bad_fleet_peer"


def test_fleet_peer_follows_the_existing_bind_rules(plain_env, tmp_path):
    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    plain_env.setenv("MODELLAB_BIND", "192.168.1.20")
    with pytest.raises(LabError) as raised:
        network_settings()
    assert raised.value.code == "bad_bind"
    plain_env.setenv("MODELLAB_BIND", "127.0.0.1")
    assert network_settings().fleet_peer is True
    plain_env.setenv("MODELLAB_BIND", "0.0.0.0")
    with pytest.raises(LabError) as raised:
        network_settings()
    assert raised.value.code == "bad_bind"
    plain_env.setenv("MODELLAB_CONTAINER", "1")
    container = network_settings()
    assert container.fleet_peer is True and container.enabled is False and container.bind == "0.0.0.0"
    plain_env.delenv("MODELLAB_CONTAINER")
    plain_env.setenv("MODELLAB_NETWORK", "1")
    plain_env.setenv("MODELLAB_ROOTS", str(tmp_path))
    plain_env.setenv("MODELLAB_HOSTS", "lab.test")
    plain_env.setenv("MODELLAB_BIND", "192.168.1.20")
    network = network_settings()
    assert network.fleet_peer is True and network.enabled is True


# ---------------------------------------------------------------- the app


def test_no_fleet_file_without_the_setting(plain_env, tmp_path):
    from modellab.app import create_app

    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        assert client.app.state.fleet is None
        assert client.post("/api/fleet/peer/v1/hello", json={}).status_code == 404
    assert not (data / KEY_FILE).exists() and not (data / MACHINE_FILE).exists()


def test_the_setting_makes_both_files_and_app_state(plain_env, tmp_path):
    from modellab.app import create_app

    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    app = create_app(data, allowed_hosts=TEST_HOSTS)
    assert isinstance(app.state.fleet, FleetPeer)
    assert app.state.fleet.key == (data / KEY_FILE).read_text().strip()
    assert app.state.fleet.machine == (data / MACHINE_FILE).read_text().strip()


def test_a_bad_key_file_stops_the_start(plain_env, tmp_path):
    from modellab.app import create_app

    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    (data / KEY_FILE).write_text("0" * 64 + "\n")
    (data / KEY_FILE).chmod(0o644)
    with pytest.raises(LabError) as raised:
        create_app(data, allowed_hosts=TEST_HOSTS)
    assert raised.value.code == "unsafe_fleet_key"
    assert stat.S_IMODE((data / KEY_FILE).stat().st_mode) == 0o644  # not repaired


def test_delete_lab_data_keeps_the_key_and_identity(plain_env, tmp_path):
    from modellab.app import create_app

    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    # From this computer: the reset answers no other (test_gateway_local_only.py).
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS), client=("127.0.0.1", 50000)) as client:
        key = client.app.state.fleet.key
        machine = client.app.state.fleet.machine
        preview = client.get("/api/settings/reset-preview").json()
        assert key not in str(preview)
        assert KEY_FILE not in str(preview["entries"]) and MACHINE_FILE not in str(preview["entries"])
        done = client.post("/api/settings/reset", json={"token": preview["token"], "confirmation": preview["confirmation"]})
        assert done.status_code == 200, done.text
    assert (data / KEY_FILE).read_text() == key + "\n"
    assert (data / MACHINE_FILE).read_text() == machine + "\n"


def _reachable_get_routes(app):
    """Every registered GET route (path parameters filled with a sample value), except
    the endless event stream and the web app's catch-all."""
    routes = list(app.routes)
    while routes:
        route = routes.pop()
        if hasattr(route, "original_router"):
            routes.extend(route.original_router.routes)
            continue
        if not hasattr(route, "path") or "GET" not in (getattr(route, "methods", None) or ()):
            continue
        if route.path in ("/api/events", "/{path:path}"):
            continue
        yield re.sub(r"{[^}]+}", "000000000000", route.path)


def test_key_never_in_any_route_reply_or_log(plain_env, tmp_path, caplog):
    from modellab.app import create_app

    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        key = client.app.state.fleet.key
        paths = list(_reachable_get_routes(client.app))
        assert {"/api/system", "/api/storage", "/api/settings", "/api/settings/reset-preview"} <= set(paths)
        answered = 0
        for path in paths:
            try:
                reply = client.get(path)
            except Exception:  # a route that fails in the test client is not an answer to scan
                continue
            answered += 1
            assert key not in reply.text, path
            assert all(key not in value for value in reply.headers.values()), path
        assert answered > 100
    assert key not in caplog.text
    for record in caplog.records:
        assert key not in record.getMessage()


# ---------------------------------------------------------------- start-up


@contextlib.contextmanager
def _no_runner(port, network):
    yield None


def _start(monkeypatch, capsys, data):
    from modellab import __main__ as entry
    from modellab.coding_laboratory import launcher

    data.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("MODELLAB_DATA", str(data))
    monkeypatch.setenv("PORT", "18358")
    monkeypatch.setattr(entry.LabServer, "run", lambda self, *args, **kwargs: None)
    monkeypatch.setattr(launcher, "launch_runner", _no_runner)
    entry.main()
    return capsys.readouterr()


def test_start_up_never_prints_the_key(plain_env, tmp_path, capsys):
    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    for _ in range(2):  # the start that makes the key, then a later start
        out = _start(plain_env, capsys, data)
        key = (data / KEY_FILE).read_text().strip()
        machine = (data / MACHINE_FILE).read_text().strip()
        assert key not in out.out and key not in out.err
        path = data.resolve() / KEY_FILE
        assert str(path) in out.out
        assert f"cat {path}" in out.out
        assert short_key_id(key) in out.out and machine in out.out
        assert "Browser access is open" not in out.out  # loopback only: no access token in play


def test_start_up_in_network_mode_with_the_token_off_says_browser_access_is_open(plain_env, tmp_path, capsys):
    roots = tmp_path / "roots"
    roots.mkdir()
    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    plain_env.setenv("MODELLAB_NETWORK", "1")
    plain_env.setenv("MODELLAB_ROOTS", str(roots))
    plain_env.setenv("MODELLAB_HOSTS", "lab.test")
    plain_env.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    out = _start(plain_env, capsys, data)
    key = (data / KEY_FILE).read_text().strip()
    assert key not in out.out and key not in out.err
    assert "Browser access is open; the fleet key protects only the machine API." in out.out


def test_start_up_in_a_container_names_the_docker_command(plain_env, tmp_path, capsys):
    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    plain_env.setenv("MODELLAB_BIND", "0.0.0.0")
    plain_env.setenv("MODELLAB_CONTAINER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    out = _start(plain_env, capsys, data)
    key = (data / KEY_FILE).read_text().strip()
    assert key not in out.out and key not in out.err
    assert f"docker exec <container> cat {data.resolve() / KEY_FILE}" in out.out


def test_start_up_without_the_setting_says_nothing_of_the_fleet(plain_env, tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    out = _start(plain_env, capsys, data)
    assert "fleet" not in out.out.lower()
    assert not (data / KEY_FILE).exists() and not (data / MACHINE_FILE).exists()


def test_a_bad_key_file_stops_start_up_with_its_message_and_no_key(plain_env, tmp_path, capsys):
    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700, exist_ok=True)
    secret = "1" * 64
    (data / KEY_FILE).write_text(secret + "\n")
    (data / KEY_FILE).chmod(0o644)
    with pytest.raises(SystemExit) as stopped:
        _start(plain_env, capsys, data)
    assert stopped.value.code == 2
    out = capsys.readouterr()
    assert "fleet-key" in out.err and secret not in out.err and secret not in out.out


def test_start_up_quotes_the_key_path_so_the_command_can_be_pasted(plain_env, tmp_path, capsys):
    """A data folder whose path has a space (\"My lab\") or a quote: the printed command
    must still name the one file when pasted into a shell."""
    import shlex
    import subprocess

    plain_env.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "My lab's data"
    out = _start(plain_env, capsys, data)
    line = next(line for line in out.out.splitlines() if "Read it with:" in line)
    command = line.split("Read it with:", 1)[1].strip()
    assert shlex.split(command) == ["cat", str(data.resolve() / KEY_FILE)]
    shown = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True, check=True).stdout
    assert shown == (data / KEY_FILE).read_text()
