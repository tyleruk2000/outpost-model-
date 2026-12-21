"""Requests addressed to another name, or sent from another site's page, are refused
(DNS rebinding); the lab's own names, with or without a port, pass."""

import pytest

from modellab.hosts import host_name, origin_name


@pytest.mark.parametrize("host", ["evil.example:8321", "evil.example", "127.0.0.1.evil.example", "", "[::1"])
def test_a_foreign_host_is_refused_on_a_get(lab, host):
    response = lab.client.get("/api/system", headers={"Host": host})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_host"


def test_a_foreign_host_cannot_read_a_folder(lab, tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "diary.md").write_text("secret")
    response = lab.client.post(
        "/api/datasets", json={"name": "x", "source_dir": str(folder)}, headers={"Host": "evil.example:8321"}
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_host"
    assert "secret" not in response.text
    assert lab.client.get("/api/datasets").json() == []


@pytest.mark.parametrize("path", ["/api/events", "/", "/api/nothing-here"])
def test_every_route_is_covered(lab, path):
    response = lab.client.get(path, headers={"Host": "evil.example:8321"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_host"


@pytest.mark.parametrize("path", ["/api/fleet/peer/v1/status", "/api/fleet/peer/v1/hello"])
def test_every_machine_api_route_is_covered(tmp_path, monkeypatch, path):
    """With fleet access on, the machine API is behind the Host check too (lab-166)."""
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS
    from modellab.app import create_app

    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        response = client.get(path, headers={"Host": "evil.example:8321"})
        assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_host")


@pytest.mark.parametrize("origin", ["http://evil.example:8321", "http://evil.example", "null", "file://", "http://127.0.0.1.evil.example"])
def test_a_foreign_origin_is_refused(lab, origin):
    response = lab.client.post("/api/datasets", json={"name": "Sample"}, headers={"Origin": origin})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "bad_origin"
    assert lab.client.get("/api/datasets").json() == []


@pytest.mark.parametrize("host", ["127.0.0.1:8321", "127.0.0.1", "localhost:8321", "LOCALHOST", "[::1]:8321", "[::1]", "localhost."])
def test_loopback_names_pass(lab, host):
    assert lab.client.get("/api/system", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    ("host", "origin"),
    [
        ("127.0.0.1:8321", "http://127.0.0.1:8321"),  # the built app on the lab's own port
        ("localhost:8321", "http://LOCALHOST:8321"),
        ("[::1]:8321", "http://[::1]:8321"),
        ("localhost.:8321", "http://localhost:8321"),
        ("127.0.0.1", "http://127.0.0.1"),  # no port in either: both mean port 80
        ("127.0.0.1:80", "http://127.0.0.1"),
        # scripts/dev.sh: Vite on 5173 forwards /api with changeOrigin false, so the lab
        # receives the browser's own Host (127.0.0.1:5173) and Origin.
        ("127.0.0.1:5173", "http://127.0.0.1:5173"),
        ("localhost:5173", "http://localhost:5173"),
        # An SSH tunnel (or a Docker port mapping) delivers another local port's Host.
        ("127.0.0.1:8322", "http://127.0.0.1:8322"),
    ],
)
def test_the_labs_own_origin_passes(lab, host, origin):
    response = lab.client.get("/api/system", headers={"Host": host, "Origin": origin})
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("host", "origin"),
    [
        # Another web service on the lab machine's address, on another port.
        ("127.0.0.1:8321", "http://127.0.0.1:8080"),
        ("127.0.0.1:8321", "http://127.0.0.1:5173"),
        ("127.0.0.1:8321", "http://127.0.0.1"),
        ("127.0.0.1", "http://127.0.0.1:8321"),
        # Same name and port, another of the lab's names, or another scheme.
        ("127.0.0.1:8321", "http://localhost:8321"),
        ("127.0.0.1:8321", "https://127.0.0.1:8321"),
        ("127.0.0.1", "https://127.0.0.1"),
        ("127.0.0.1:443", "https://127.0.0.1"),
    ],
)
def test_another_origin_on_the_labs_names_is_refused(lab, host, origin):
    response = lab.client.post("/api/datasets", json={"name": "Sample"}, headers={"Host": host, "Origin": origin})
    assert (response.status_code, response.json()["error"]["code"]) == (403, "bad_origin")
    assert lab.client.get("/api/datasets").json() == []


def test_a_request_without_origin_passes_on_host_alone(lab):
    assert lab.client.get("/api/system", headers={"Host": "127.0.0.1:9999"}).status_code == 200
    assert lab.client.post("/api/datasets", json={"name": "Sample"}, headers={"Host": "localhost:1"}).status_code == 200


def test_a_websocket_origin_must_match_too():
    from modellab.hosts import same_origin

    assert same_origin("ws", "127.0.0.1:8321", "http://127.0.0.1:8321")
    assert same_origin("wss", "127.0.0.1:8321", "https://127.0.0.1:8321")
    assert not same_origin("ws", "127.0.0.1:8321", "http://127.0.0.1:8080")
    assert not same_origin("ws", "127.0.0.1:8321", "https://127.0.0.1:8321")
    assert not same_origin("http", "127.0.0.1:8321", "null")


def test_a_docker_mapped_port_passes(tmp_path, monkeypatch):
    """Network mode in Docker with "8080:8321": the browser names port 8080 in both Host
    and Origin, while the server listens on 8321 inside the container."""
    from fastapi.testclient import TestClient

    from modellab.app import create_app

    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_ROOTS", str(tmp_path))
    monkeypatch.setenv("MODELLAB_HOSTS", "192.168.1.20")
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(tmp_path / "data", web_dist=tmp_path / "nowhere")
    with TestClient(app, base_url="http://192.168.1.20:8080", client=("192.168.65.1", 40000)) as client:
        assert client.get("/api/system", headers={"Origin": "http://192.168.1.20:8080"}).status_code == 200
        refused = client.get("/api/system", headers={"Origin": "http://192.168.1.20:8321"})
        assert (refused.status_code, refused.json()["error"]["code"]) == (403, "bad_origin")
        refused = client.get("/api/system", headers={"Origin": "http://192.168.1.20:3000"})
        assert (refused.status_code, refused.json()["error"]["code"]) == (403, "bad_origin")


def test_the_default_allows_only_loopback_names(tmp_path):
    from fastapi.testclient import TestClient

    from modellab.app import create_app

    with TestClient(create_app(tmp_path / "data", web_dist=tmp_path / "nowhere")) as client:
        assert client.get("/api/system").status_code == 400  # the client's own `testserver`
        assert client.get("/api/system", headers={"Host": "127.0.0.1:8321"}).status_code == 200


def test_names_are_read_exactly():
    assert host_name("127.0.0.1:8321") == "127.0.0.1"
    assert host_name("[::1]:8321") == "::1"
    assert host_name("::1") is None
    assert host_name("127.0.0.1:80:80") is None
    assert host_name("127.0.0.1:port") is None
    assert origin_name("http://[::1]:5173") == "::1"
    assert origin_name("http://127.0.0.1:99999") is None
    assert origin_name("null") is None
