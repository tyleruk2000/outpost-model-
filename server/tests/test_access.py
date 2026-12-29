"""The remote lab's sign-in, storage boundaries and startup contract."""
import base64
import os
import socket
import stat

import pytest
from fastapi.testclient import TestClient

from modellab.app import create_app
from modellab.errors import LabError


@pytest.fixture
def network(tmp_path, monkeypatch):
    root = tmp_path / "allowed"
    root.mkdir()
    missing = tmp_path / "unplugged"
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_ROOTS", os.pathsep.join(map(str, (root, missing))))
    monkeypatch.setenv("MODELLAB_HOSTS", "lab.test")
    return root, tmp_path / "lab"


def remote(app, peer="192.0.2.15"):
    return TestClient(app, base_url="http://lab.test", client=(peer, 32001))


def test_off_by_default(lab):
    assert lab.client.get("/api/roots").json() == {"roots": []}
    assert not (lab.data_dir / "access-token").exists()
    assert lab.client.get("/api/system").json()["network"] is False


def test_missing_roots_and_nonlocal_bind_without_auth_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.delenv("MODELLAB_ROOTS", raising=False)
    with pytest.raises(LabError, match="MODELLAB_ROOTS"):
        create_app(tmp_path)
    monkeypatch.delenv("MODELLAB_NETWORK")
    monkeypatch.setenv("MODELLAB_BIND", "0.0.0.0")
    with pytest.raises(LabError, match="MODELLAB_BIND"):
        create_app(tmp_path)


def test_remote_shell_cookie_bearer_and_system(network, tmp_path):
    root, data = network
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("shell")
    (dist / "assets" / "app.js").write_text("asset")
    app = create_app(data, web_dist=dist)
    with remote(app) as api:
        assert api.get("/api/system").status_code == 401
        assert api.get("/datasets/new").text == "shell"
        assert api.get("/assets/app.js").text == "asset"
        for url in ("/api/events", "/v1/models", "/api/tasks", "/api/settings/reset/preview", "/api/storage/locations", "/api/nothing"):
            response = api.get(url)
            assert (response.status_code, response.json()["error"]["code"]) == (401, "access_required")
        assert api.get("/api/system", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 401
        assert api.get("/assets/app.js", headers={"Host": "wrong.test"}).status_code == 400
        assert api.post("/api/access", headers={"Origin": "http://wrong.test"}).status_code == 403
        path = data / "access-token"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        token = path.read_text().strip()
        assert len(base64.urlsafe_b64decode(token + "=")) == 32
        bearer = {"Authorization": f"Bearer {token}"}
        enabled = api.put("/api/settings", json={"openai_api": True}, headers=bearer)
        assert enabled.status_code == 200
        models = api.get("/v1/models", headers=bearer)
        assert models.status_code == 200
        signed = api.post("/api/access", json={"token": token})
        assert signed.status_code == 200 and token not in signed.text
        cookie = signed.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert api.get("/v1/models").status_code == 401
        system = api.get("/api/system").json()
        assert system["network"] and system["machine"] == socket.gethostname()
        assert system["cpu_count"] > 0 and system["free_disk_bytes"] > 0 and system["memory_bytes"] > 0
        assert system["activity"] == {
            "active_run": None, "queued": 0, "tasks": 0, "downloads": 0, "busy": False,
            "unsettled_chat_jobs": False,
            "inspections": {"debugger": 0, "projections": 0, "token_frequencies": 0, "interventions": 0, "prompt": 0, "minilm": 0},
        }
        assert system["version"] and str(root) in system["roots"]
        assert token not in api.get("/api/settings").text
        assert "access-token" not in api.get("/api/settings/reset-preview").text
        app.state.reset_gate.failed = True
        assert api.get("/api/system").json()["error"]["code"] == "reset_failed"
        assert api.post("/api/access", json={"token": token}).json()["error"]["code"] == "reset_failed"
    with remote(create_app(data), "127.0.0.1") as api:
        assert api.get("/api/system").status_code == 200
        assert (data / "access-token").read_text().strip() == token


@pytest.mark.parametrize("entry", ["link", "hardlink", "fifo", "directory", "permissions", "contents"])
def test_existing_token_must_be_a_private_owned_regular_file(network, entry, tmp_path):
    _, data = network
    data.mkdir()
    path = data / "access-token"
    other = tmp_path / "other"
    other.write_text("private")
    if entry == "link":
        path.symlink_to(other)
    elif entry == "hardlink":
        os.link(other, path)
    elif entry == "fifo":
        os.mkfifo(path)
    elif entry == "directory":
        path.mkdir()
    else:
        path.write_text("x" * 43 if entry == "permissions" else "short")
        path.chmod(0o644 if entry == "permissions" else 0o600)
    with pytest.raises(LabError, match="access-token"):
        create_app(data)
    assert other.read_text() == "private"


def test_allowed_sources_archive_browse_and_disconnected_root(network, tmp_path):
    root, data = network
    child = root / "books"
    child.mkdir()
    (child / "lesson.txt").write_text("Words to learn. " * 20)
    outside = tmp_path / "private"
    outside.mkdir()
    (root / "elsewhere").symlink_to(outside, target_is_directory=True)
    with remote(create_app(data), "127.0.0.1") as api:
        assert api.get("/api/browse", params={"path": str(root)}).json()["folders"] == [str(child)]
        for path in (outside, root / "elsewhere", root / ".." / outside.name):
            assert api.get("/api/browse", params={"path": str(path)}).json()["error"]["code"] == "path_not_allowed"
            for body in ({"source_dir": str(path)}, {"sources": [{"type": "folder", "path": str(path)}]},
                         {"sources": [{"type": "export", "path": str(path)}]}):
                assert api.post("/api/datasets", json={"name": "My documents", **body}).json()["error"]["code"] == "path_not_allowed"
            assert api.put("/api/settings", json={"archive_dir": str(path)}).json()["error"]["code"] == "path_not_allowed"
            assert api.post("/api/storage/locations", json={"name": "Disk", "path": str(path)}).json()["error"]["code"] == "path_not_allowed"
        assert not list(outside.iterdir())
        assert api.get("/api/datasets/default-source").json() == {"path": "", "exists": False}
        assert api.post("/api/datasets", json={"name": "Books", "source_dir": str(child)}).status_code == 200
        assert api.get("/api/browse", params={"path": str(tmp_path / "unplugged")}).status_code == 409
        assert not (tmp_path / "unplugged").exists()


def test_wrong_tokens_are_delayed_and_each_remote_peer_has_its_own_limit(network, monkeypatch):
    import time
    from modellab import access

    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "ATTEMPTS", 2)
    with remote(app) as api:
        start = time.monotonic()
        for _ in range(2):
            refused = api.post("/api/access", json={"token": "incorrect"})
            assert refused.status_code == 401
        assert time.monotonic() - start >= access.DELAY_SECONDS * 2
        assert api.post("/api/access", json={"token": "incorrect"}).status_code == 401
        assert app.state.access.attempts["192.0.2.15"][1] == 2  # locked, not counted further
        # A lock refuses only wrong guesses: the right token is still accepted.
        secret = (data / "access-token").read_text().strip()
        assert api.post("/api/access", json={"token": secret}).status_code == 200
        with remote(app, "192.0.2.16") as second:
            signed = second.post("/api/access", json={"token": secret})
            assert signed.status_code == 200


def test_a_locked_address_still_accepts_the_right_token_and_cookie(network, monkeypatch):
    """Docker Desktop in network mode: every LAN browser reaches the container from the
    same gateway address. A neighbour's wrong guesses lock that address, and the owner's
    token, cookie and Bearer key must still work from it; wrong guesses stay refused."""
    from modellab import access

    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    gate = app.state.access
    secret = (data / "access-token").read_text().strip()
    gateway = "192.168.65.1"
    with remote(app, gateway) as neighbour, remote(app, gateway) as owner:
        signed = owner.post("/api/access", json={"token": secret})
        assert signed.status_code == 200
        for _ in range(access.ATTEMPTS + 3):
            assert neighbour.post("/api/access", json={"token": "wrong"}).status_code == 401
            assert neighbour.get("/api/system", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert gate.attempts[gateway][1] == access.ATTEMPTS
        # Wrong credentials from the locked address are refused, the same as before the lock.
        assert neighbour.get("/api/system", cookies={"modellab_access": "0" * 64}).status_code == 401
        assert not gate.allowed(gateway, b"wrong", gate.token)
        assert not gate.allowed(gateway, None, gate.token)
        # The right ones are accepted: the signed-in browser, the Bearer key and a new sign-in.
        assert owner.get("/api/system").status_code == 200
        assert neighbour.get("/api/system", headers={"Authorization": f"Bearer {secret}"}).status_code == 200
        assert neighbour.post("/api/access", json={"token": secret}).status_code == 200
        assert gate.allowed(gateway, gate.cookie, gate.cookie)
        assert gate.attempts[gateway][1] == access.ATTEMPTS


def test_a_locked_address_waits_longer_for_each_refusal(network, monkeypatch):
    from modellab import access

    _, data = network
    gate = create_app(data).state.access
    assert gate.delay("192.0.2.50") == access.DELAY_SECONDS
    for _ in range(access.ATTEMPTS):
        gate.allowed("192.0.2.50", b"wrong", gate.token)
    assert gate.delay("192.0.2.50") == access.DELAY_SECONDS * access.LOCKED_DELAY_FACTOR
    assert gate.delay("192.0.2.51") == access.DELAY_SECONDS


@pytest.mark.parametrize("fleet", ["0", "1"])
def test_remote_protection_covers_the_registered_route_table(network, monkeypatch, fleet):
    from modellab import access
    import re

    monkeypatch.setenv("MODELLAB_FLEET_PEER", fleet)  # with fleet access on, its unsigned routes are refused too
    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    paths = set()
    with remote(app) as api:
        # (prefix, route): a router included inside a router with a prefix (the Hub
        # lesson's) keeps its routes' own paths; the prefixes of the includes add up.
        routes = [("", route) for route in app.routes]
        while routes:
            prefix, route = routes.pop()
            if hasattr(route, "original_router"):
                inner = prefix + route.include_context.prefix
                routes.extend((inner, child) for child in route.original_router.routes)
                continue
            if not hasattr(route, "path") or route.path == "/api/access":
                continue
            if route.path == "/{path:path}":
                continue
            full = prefix + route.path
            # The MCP server is the one route outside /api and /v1 (lab-lsz.7).
            assert full.startswith(("/api", "/v1")) or full == "/mcp"
            path = re.sub(r"{[^}]+}", "sample", full)
            for method in route.methods:
                result = api.request(method, path)
                # The gateway's routes too: its own refusal of another computer
                # (agents/gateway/local_only.py) sits inside this check, so a caller without the
                # token learns nothing more than on any other route.
                assert result.status_code == 401, (full, method)
            paths.add(full)
        assert {"/api/events", "/api/storage/locations", "/api/settings/reset", "/v1/chat/completions",
                "/api/hub-lesson/check", "/mcp", "/api/mcp-server"} <= paths
        assert ("/api/fleet/peer/v1/status" in paths) == (fleet == "1")
        # An initial burst of anonymous page requests never spends the sign-in budget.
        signed = api.post("/api/access", json={"token": (data / "access-token").read_text().strip()})
        assert signed.status_code == 200


def test_existing_locations_and_archive_are_rechecked_after_restart(network, monkeypatch, tmp_path):
    root, data = network
    previous = tmp_path / "old-drive"
    previous.mkdir()
    archive = previous / "archive"
    archive.mkdir()
    monkeypatch.setenv("MODELLAB_NETWORK", "0")
    with TestClient(create_app(data), base_url="http://localhost") as local:
        lid = local.post("/api/storage/locations", json={"name": "Old drive", "path": str(previous)}).json()["id"]
        assert local.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
        from modellab.settings import read_settings
        marker = read_settings(data)["archive_id"]
    before = sorted(str(p) for p in previous.rglob("*"))
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    from modellab.storage import _archive_root
    from modellab.locations import owned_folder
    with remote(create_app(data), "127.0.0.1") as api:
        assert api.post(f"/api/storage/locations/{lid}/benchmark").json()["error"]["code"] == "path_not_allowed"
        with pytest.raises(LabError) as blocked:
            with _archive_root(data, marker):
                pass
        assert blocked.value.code == "path_not_allowed"
        for collection in ("tokens", "runs", "downloads"):
            with pytest.raises(LabError) as blocked:
                with owned_folder(data, lid, collection, create=True):
                    pass
            assert blocked.value.code == "path_not_allowed"
        made = api.post("/api/datasets", json={"name": "Sample"}).json()["id"]
        result = api.post(f"/api/datasets/{made}/export", json={"folder": str(previous / "export")})
        assert result.json().get("error", {}).get("code") == "path_not_allowed"
    assert sorted(str(p) for p in previous.rglob("*")) == before


def test_previous_linked_download_storage_is_confined(network, tmp_path):
    _, data = network
    data.mkdir()
    other = tmp_path / "other-downloads"
    other.mkdir()
    (data / "downloads").symlink_to(other, target_is_directory=True)
    with remote(create_app(data), "127.0.0.1") as api:
        assert api.get("/api/system").status_code == 200
        assert api.get("/api/downloads").status_code == 503
    assert not list(other.iterdir())


def test_settings_model_list_works_with_a_session_and_respects_the_switch(network):
    _, data = network
    with remote(create_app(data)) as api:
        secret = (data / "access-token").read_text().strip()
        signed = api.post("/api/access", json={"token": secret})
        assert signed.status_code == 200
        assert api.get("/api/settings/chat/models").status_code == 403
        api.put("/api/settings", json={"openai_api": True})
        assert api.get("/api/settings/chat/models").json()["data"] == []
        response = api.post("/api/settings/chat/completions", json={"model": "missing", "messages": [{"role":"user","content":"hi"}]})
        assert response.status_code == 404 and response.json()["error"]["code"] == "model_not_found"


def test_signed_in_settings_try_it_generates_from_a_real_checkpoint(network):
    from types import SimpleNamespace
    from test_runs_api import sample_config, start, wait_for_status

    _, data = network
    with remote(create_app(data)) as api:
        signin = api.post("/api/access", json={"token": (data / "access-token").read_text().strip()})
        assert signin.status_code == 200
        lab = SimpleNamespace(client=api)
        run = start(lab, sample_config(lab, steps=2, checkpoint_interval=2))
        assert wait_for_status(api, run["id"], "finished", "failed")["status"] == "finished"
        api.put("/api/settings", json={"openai_api": True})
        model = api.get("/api/settings/chat/models").json()["data"][0]["id"]
        request = {"model": model, "messages": [{"role": "user", "content": "rain"}], "max_tokens": 1}
        response = api.post("/api/settings/chat/completions", json=request)
        assert response.status_code == 200
        assert response.json()["usage"]["completion_tokens"] == 1
        assert api.post("/v1/chat/completions", json=request).status_code == 401
        api.put("/api/settings", json={"openai_api": False})
        assert api.post("/api/settings/chat/completions", json=request).status_code == 403


def test_a_saved_run_cannot_resume_on_an_excluded_drive(network, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from test_runs_api import sample_config, start, wait_for_status

    _, data = network
    disk = tmp_path / "previous-disk"
    disk.mkdir()
    monkeypatch.setenv("MODELLAB_NETWORK", "0")
    local_app = create_app(data)
    with TestClient(local_app, base_url="http://localhost") as local:
        lid = local.post("/api/storage/locations", json={"name": "External weights", "path": str(disk)}).json()["id"]
        lab = SimpleNamespace(client=local)
        run = start(lab, sample_config(lab, steps=2, checkpoint_interval=2, checkpoint_location_id=lid))
        rid = run["id"]
        assert wait_for_status(local, rid, "finished", "failed")["status"] == "finished"
        local_app.state.worker.store.set_status(rid, "queued")
    checkpoint = next(disk.rglob("step_2.pt"))
    original = checkpoint.read_bytes()
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    with remote(create_app(data), "127.0.0.1") as api:
        failed = wait_for_status(api, rid, "failed")
        assert failed["error"]["code"] == "path_not_allowed"
    assert checkpoint.read_bytes() == original


def test_conflicting_host_and_origin_headers_are_refused_before_sign_in(network):
    _, data = network
    with remote(create_app(data)) as api:
        for name, bad, good, code in (
            ("Host", "other.test", "lab.test", "bad_host"),
            ("Origin", "http://other.test", "http://lab.test", "bad_origin"),
        ):
            result = api.get("/api/system", headers=[(name, bad), (name, good)])
            assert result.json()["error"]["code"] == code


def test_reset_preserves_network_sign_in(network):
    _, data = network
    app = create_app(data)
    with remote(app) as api:
        secret = (data / "access-token").read_text().strip()
        signed = api.post("/api/access", json={"token": secret})
        assert signed.status_code == 200
        api.post("/api/datasets", json={"name": "Disposable sample"})
        # Signed in, another computer is still refused the reset: it deletes the gateway's records
        # (the owner's decision, 29 December 2026; test_gateway_local_only.py).
        refused = api.get("/api/settings/reset-preview")
        assert refused.status_code == 403 and refused.json()["error"]["code"] == "reset_this_computer_only"
        local = remote(app, "127.0.0.1")  # the same running lab, from this computer
        preview = local.get("/api/settings/reset-preview").json()
        assert "access-token" not in str(preview)
        reset = local.post("/api/settings/reset", json={"confirmation": preview["confirmation"], "token": preview["token"]})
        assert reset.status_code == 200
        assert api.get("/api/datasets").json() == []  # the other computer is still signed in
        assert (data / "access-token").read_text().strip() == secret


def test_a_configured_data_link_is_refused_before_writing_a_token(network, tmp_path, monkeypatch):
    from modellab.config import default_data_dir
    _, data = network
    actual = tmp_path / "actual"
    actual.mkdir()
    data.symlink_to(actual, target_is_directory=True)
    monkeypatch.setenv("MODELLAB_DATA", str(data))
    with pytest.raises(LabError, match="access-token"):
        create_app(default_data_dir(preserve_leaf=True))
    assert not list(actual.iterdir())


@pytest.mark.parametrize("use", ["archive", "location"])
def test_registration_opens_the_exact_checked_selection(network, monkeypatch, use):
    from pathlib import Path
    root, data = network
    selected = root / use
    selected.mkdir()
    with remote(create_app(data), "127.0.0.1") as client:
        original = Path.resolve
        checks = 0
        def resolve(path, *args, **kwargs):
            nonlocal checks
            if path == selected:
                checks += 1
                if checks > 1:
                    raise OSError("the name changed after selection")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(Path, "resolve", resolve)
        if use == "archive":
            reply = client.put("/api/settings", json={"archive_dir": str(selected)})
        else:
            reply = client.post("/api/storage/locations", json={"name": "Teaching", "path": str(selected)})
        assert reply.is_success and checks == 1


def test_downloads_use_the_pinned_parent_for_the_payload_directory(network, monkeypatch):
    from modellab.downloads.safefs import Folder
    _, data = network
    original = Folder.at.__func__
    def open_path(cls, path, create=False):
        assert not (create and path.name == "files"), "Use the already opened parent to make files"
        return original(cls, path, create=create)
    monkeypatch.setattr(Folder, "at", classmethod(open_path))
    with remote(create_app(data), "127.0.0.1") as client:
        assert client.get("/api/downloads").status_code == 200


def test_startup_root_tuple_is_not_resolved_again(network, monkeypatch):
    from pathlib import Path
    from modellab.config import network_settings
    from modellab.path_policy import policies_for
    root, data = network
    config = network_settings()
    original = Path.resolve
    def no_second_resolution(path, *args, **kwargs):
        assert path != root, "Use the original canonical operator setting"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", no_second_resolution)
    app = create_app(data, network=config)
    assert policies_for(data) == (app.state.network.roots,)


@pytest.mark.parametrize("token_required", ["0", "1"])
def test_a_replaced_lab_data_directory_refuses_requests_and_worker_snapshots(network, monkeypatch, token_required):
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", token_required)
    from modellab.path_policy import snapshot, WorkerPolicy, confined_path
    root, data = network
    with remote(create_app(data), "127.0.0.1") as client:
        original_policy = snapshot(data)
        moved = data.with_name("original")
        data.rename(moved)
        data.mkdir()
        try:
            assert client.get("/api/browse", params={"path": str(root)}).status_code == 403
            with pytest.raises(LabError):
                snapshot(data)
            with pytest.raises(LabError):
                worker_policy = WorkerPolicy(original_policy)
                confined_path(data, root)
        finally:
            data.rmdir()
            moved.rename(data)


def test_bad_configured_roots_and_unexpandable_requests_have_clear_errors(network, monkeypatch):
    root, data = network
    with remote(create_app(data), "127.0.0.1") as client:
        r = client.get("/api/browse", params={"path": "~an-unknown-model-lab-user/documents"})
        assert r.json()["error"]["code"] == "path_not_allowed"
    file = root / "readme.txt"
    file.write_text("notes")
    for setting in (str(file), "~an-unknown-model-lab-user/documents"):
        monkeypatch.setenv("MODELLAB_ROOTS", setting)
        with pytest.raises(LabError) as caught:
            create_app(data)
        assert caught.value.code == "bad_roots"


@pytest.mark.parametrize("replacement", [False, True])
def test_detaching_the_download_catalogue_does_not_recreate_its_path(network, monkeypatch, replacement):
    from modellab.downloads.safefs import Folder
    _, data = network
    catalogue = data / "downloads"
    detached = data.with_name("detached-catalogue")
    original = Folder.lstat
    def disconnect_after_open(folder, name):
        if name == "files" and folder.path == catalogue and not detached.exists():
            catalogue.rename(detached)
            if replacement:
                catalogue.mkdir()
        return original(folder, name)
    monkeypatch.setattr(Folder, "lstat", disconnect_after_open)
    with remote(create_app(data), "127.0.0.1") as client:
        assert client.get("/api/system").is_success
        assert (detached / "files").is_dir()
        if replacement:
            assert not list(catalogue.iterdir())
        else:
            assert not catalogue.exists()


def test_a_replaced_data_store_cannot_serve_api_or_reset_preview(network):
    root, data = network
    with remote(create_app(data), "127.0.0.1") as client:
        original = data.with_name("original-data")
        data.rename(original)
        data.mkdir()
        try:
            for path in ("/api/system", "/api/settings", "/api/settings/reset-preview", "/api/roots"):
                assert client.get(path).json().get("error", {}).get("code") == "path_not_allowed"
        finally:
            data.rmdir()
            original.rename(data)


def test_an_unavailable_store_does_not_block_another_stores_requests_or_workers(network, tmp_path, monkeypatch):
    from modellab.path_policy import confined_path, snapshot

    first_root, first_data = network
    first = create_app(first_data)
    second_root = tmp_path / "other-root"
    second_root.mkdir()
    monkeypatch.setenv("MODELLAB_ROOTS", str(second_root))
    second_data = tmp_path / "other-data"
    second = create_app(second_data)
    moved = first_data.with_name("moved-data")
    with remote(first, "127.0.0.1") as a, remote(second, "127.0.0.1") as b:
        first_data.rename(moved)
        try:
            assert b.get("/api/browse", params={"path": str(second_root)}).status_code == 200
            assert snapshot(second_data).sets == ((second_root,),)
            with pytest.raises(LabError):
                confined_path(second_data, first_root)
            assert a.get("/api/browse", params={"path": str(first_root)}).status_code == 403
            for path in (first_data, moved):
                with pytest.raises(LabError):
                    snapshot(path)
        finally:
            moved.rename(first_data)


def test_worker_policy_remembers_the_original_canonical_data_alias(network, tmp_path):
    from modellab.path_policy import snapshot

    _, data = network
    data.mkdir()
    alias = tmp_path / "parent-alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    original = alias / data.name
    app = create_app(original)
    assert snapshot(data).sets == (app.state.network.roots,)
    # The original spelling disappears. A reader holding the previously saved
    # canonical spelling must still find and check its original operator policy.
    alias.unlink()
    moved = data.with_name("old-canonical-data")
    data.rename(moved)
    data.mkdir()
    try:
        with pytest.raises(LabError):
            snapshot(data)
    finally:
        data.rmdir()
        moved.rename(data)
        alias.symlink_to(tmp_path, target_is_directory=True)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/settings/chat/completions"])
@pytest.mark.parametrize("declared", [False, True])
def test_completion_body_bound_precedes_json_and_follows_access_and_switch(network, monkeypatch, path, declared):
    from modellab.openai import routes

    monkeypatch.setattr(routes, "MAX_COMPLETION_BYTES", 128, raising=False)
    _, data = network
    with remote(create_app(data)) as api:
        headers = {"Content-Type": "application/json"}
        if declared:
            headers["Content-Length"] = "129"

        def post():
            return api.post(path, headers=headers, content=iter([b" " * 65, b" " * 64]))

        assert post().status_code == 401
        token = (data / "access-token").read_text().strip()
        assert api.post("/api/access", json={"token": token}).status_code == 200
        if path.startswith("/v1"):
            headers["Authorization"] = "Bearer " + token
        assert post().json()["error"]["code"] == "api_switched_off"
        api.put("/api/settings", json={"openai_api": True})
        reply = post()
        assert reply.status_code == 413
        error = reply.json()["error"]
        assert set(error) == {"code", "type", "param", "message"}
        assert (error["code"], error["type"], error["param"]) == ("request_too_large", "invalid_request_error", None)
        assert "128" in error["message"]


def test_explicit_token_opt_out_keeps_network_boundaries(network, monkeypatch):
    root, data = network
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(data)
    with remote(app) as api:
        result = api.get("/api/system")
        assert result.status_code == 200
        assert result.json()["access_token_required"] is False
        assert not (data / "access-token").exists()
        assert api.get("/api/system", headers={"Host": "evil.test"}).status_code == 400
        assert api.put("/api/settings", json={"openai_api": True}, headers={"Origin": "http://evil.test"}).status_code == 403
        assert api.put("/api/settings", json={"openai_api": True}).status_code == 200
        assert api.get("/v1/models").status_code == 200
        signin = api.post("/api/access", json={"token": "irrelevant"})
        assert signin.json() == {"signed_in": True, "access_token_required": False}
        assert "set-cookie" not in signin.headers
        assert api.get("/api/browse", params={"path": str(root.parent)}).status_code == 403
        app.state.reset_gate.failed = True
        assert api.get("/api/system").json()["error"]["code"] == "reset_failed"


def test_token_opt_out_does_not_read_or_replace_existing_secret(network, monkeypatch):
    _, data = network
    with remote(create_app(data)) as api:
        assert api.get("/api/system").status_code == 401
    path = data / "access-token"
    original = path.read_bytes()
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    from modellab import access
    with monkeypatch.context() as guard:
        def unexpected_read(*args, **kwargs):
            raise AssertionError("Disabled authentication must not read the credential")
        guard.setattr(access, "load_token", unexpected_read)
        with remote(create_app(data)) as api:
            assert api.get("/api/system").status_code == 200
    assert path.read_bytes() == original
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "1")
    with remote(create_app(data)) as api:
        assert api.get("/api/system").status_code == 401
        assert api.get("/api/system", headers={"Authorization": "Bearer " + original.decode().strip()}).json()["access_token_required"] is True
    assert path.read_bytes() == original


@pytest.mark.parametrize("value", ["", "false", "yes", "2"])
def test_invalid_token_requirement_refused(network, monkeypatch, value):
    _, data = network
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", value)
    with pytest.raises(LabError, match="MODELLAB_REQUIRE_ACCESS_TOKEN"):
        create_app(data)


@pytest.mark.parametrize("mode", [0o777, 0o770, 0o722])
def test_token_opt_out_retains_private_data_directory_check(network, monkeypatch, mode):
    _, data = network
    data.mkdir(mode=mode)
    data.chmod(mode)
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    with pytest.raises(LabError, match="private|owned"):
        create_app(data)
    assert not (data / "access-token").exists()


def test_other_peers_cannot_lock_the_owner_out(network, monkeypatch):
    """A neighbour with many addresses fills the attempt table; the owner still gets in.

    Bound: 8 wrong tries per address per 30 s is 960 guesses an hour per address. The
    token is 32 random bytes (256 bits), so even a whole IPv4 /16 (65,536 addresses,
    about 6.3e7 guesses an hour) would need about 2^229 hours on average.
    """
    from modellab import access

    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    secret = (data / "access-token").read_text().strip().encode()
    gate = app.state.access
    assert len(base64.urlsafe_b64decode(secret + b"=")) * 8 == 256
    assert access.ATTEMPTS * 3600 // access.WINDOW_SECONDS == 960
    for number in range(access.TRACKED_PEERS + 10):
        assert not gate.allowed(f"2001:db8::{number:x}", b"wrong", gate.token)
    assert len(gate.attempts) == access.TRACKED_PEERS
    # The owner's phone has never been refused: the right token and cookie still work.
    assert gate.allowed("192.0.2.40", secret, gate.token)
    assert gate.allowed("192.0.2.41", gate.cookie, gate.cookie)
    # A peer that was not tracked still cannot learn anything from a wrong token.
    assert not gate.allowed("192.0.2.42", b"wrong", gate.token)
    with remote(app, "192.0.2.43") as api:
        assert api.post("/api/access", json={"token": secret.decode()}).status_code == 200


def test_loopback_is_never_counted_or_locked_out(network, monkeypatch):
    from modellab import access

    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    secret = (data / "access-token").read_text().strip()
    with remote(app, "127.0.0.1") as api:
        for _ in range(access.ATTEMPTS + 2):
            assert api.post("/api/access", json={"token": "wrong"}).status_code == 401
        assert api.post("/api/access", json={"token": secret}).status_code == 200
    assert "127.0.0.1" not in app.state.access.attempts


def test_sign_out_clears_the_session_cookie(network, monkeypatch):
    from modellab import access

    _, data = network
    app = create_app(data)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    secret = (data / "access-token").read_text().strip()
    with remote(app) as api:
        signed = api.post("/api/access", json={"token": secret})
        cookie = signed.headers["set-cookie"].lower()
        # A session cookie: no Expires or Max-Age, so it ends with the browser session.
        assert "expires" not in cookie and "max-age" not in cookie
        assert "httponly" in cookie and "samesite=strict" in cookie and "path=/" in cookie
        assert "secure" not in cookie  # plain http: Secure is set only over https
        assert api.get("/api/system").json()["signed_in_with_cookie"] is True
        out = api.post("/api/access/sign-out")
        assert out.status_code == 200 and out.json() == {"signed_in": False}
        cleared = out.headers["set-cookie"].lower()
        assert cleared.startswith("modellab_access=") and "max-age=0" in cleared and "path=/" in cleared
        assert "httponly" in cleared and "samesite=strict" in cleared
        assert api.get("/api/system").status_code == 401
    with remote(app, "127.0.0.1") as api:
        assert api.get("/api/system").json()["signed_in_with_cookie"] is False
