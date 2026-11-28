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
    "origin", ["http://127.0.0.1:8321", "http://127.0.0.1:5173", "http://localhost:5173", "http://[::1]:8321"]
)
def test_the_labs_own_origins_pass(lab, origin):
    # 5173 is the Vite dev server, which forwards /api here with the browser's Origin.
    response = lab.client.get("/api/system", headers={"Host": "127.0.0.1:8321", "Origin": origin})
    assert response.status_code == 200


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
