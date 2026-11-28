"""Serving the built web app, and stopping promptly with the live event stream open."""

import asyncio
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab.__main__ import LabServer
from modellab.app import create_app
from modellab.events import event_stream

INDEX = "<!doctype html><title>Model lab</title>"
ASSET = "console.log('lab');"


@pytest.fixture
def web_dist(tmp_path: Path) -> Path:
    """A small stand-in for `web/dist`: the page, one fingerprinted asset and one plain file."""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(INDEX)
    (dist / "assets" / "index-Ab12Cd34.js").write_text(ASSET)
    (dist / "favicon.svg").write_text("<svg/>")
    # Beside the dist folder, so a path that climbs out of it would reach this.
    (tmp_path / "secret.txt").write_text("not for the browser")
    (dist / "outside.txt").symlink_to(tmp_path / "secret.txt")
    return dist


@pytest.fixture
def served(tmp_path: Path, web_dist: Path):
    with TestClient(create_app(tmp_path / "data", web_dist=web_dist, allowed_hosts=TEST_HOSTS)) as client:
        yield client


def test_the_page_is_served_and_never_cached(served):
    response = served.get("/")
    assert response.status_code == 200
    assert response.text == INDEX
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-cache"


def test_a_client_side_route_gets_the_page(served):
    for path in ("/runs/abc123", "/explore", "/datasets/x/y"):
        response = served.get(path)
        assert response.status_code == 200, path
        assert response.text == INDEX, path
        assert response.headers["cache-control"] == "no-cache", path


def test_fingerprinted_assets_may_be_cached(served):
    response = served.get("/assets/index-Ab12Cd34.js")
    assert response.status_code == 200
    assert response.text == ASSET
    assert "immutable" in response.headers["cache-control"]


def test_other_files_are_served_but_not_cached_for_long(served):
    response = served.get("/favicon.svg")
    assert response.status_code == 200
    assert response.text == "<svg/>"
    assert response.headers["cache-control"] == "no-cache"


def test_a_missing_asset_is_a_404_not_the_page(served):
    # A stale page asking for an old bundle should fail plainly, not get HTML as script.
    response = served.get("/assets/index-Gone0000.js")
    assert response.status_code == 404


def raw_get(app, path: str) -> tuple[int, bytes]:
    """GET `path` exactly as written, straight into the app.

    An HTTP client tidies a path before sending it (httpx drops `..` segments, and
    reads `//x/...` as the host `x`); a person's browser may not, and curl's
    `--path-as-is` certainly does not, so the server must cope with the raw form.
    """
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
        "query_string": b"", "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 1), "server": ("testserver", 80),
    }
    status, body = 0, b""

    async def run() -> None:
        sent = asyncio.Event()
        requested = False

        async def receive() -> dict:
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": b"", "more_body": False}
            # Then the client goes away, once the whole response has arrived.
            await sent.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            nonlocal status, body
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                body += message.get("body", b"")
                if not message.get("more_body", False):
                    sent.set()

        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(run())
    return status, body


def test_a_path_cannot_climb_out_of_the_dist_folder(served, web_dist):
    for path in (
        "/%2e%2e/secret.txt",
        "/..%2fsecret.txt",
        "/%2e%2e%2fsecret.txt",
        "/outside.txt",  # a link inside the folder that points out of it
    ):
        response = served.get(path)
        assert "not for the browser" not in response.text, path
        assert response.status_code == 200, path
        assert response.text == INDEX, path


def test_a_raw_path_cannot_climb_out_of_the_dist_folder(served, web_dist):
    secret = web_dist.parent / "secret.txt"
    for path in ("/../secret.txt", "/assets/../../secret.txt", f"/{secret}"):  # the last is //<tmp>/secret.txt
        status, body = raw_get(served.app, path)
        assert b"not for the browser" not in body, path
        assert status in (200, 404), path
    assert raw_get(served.app, "/../secret.txt") == (200, INDEX.encode())
    assert raw_get(served.app, f"/{secret}") == (200, INDEX.encode())


def test_an_absolute_path_through_the_client_is_not_followed(served, web_dist):
    # Written out in full, so httpx sends the path //<tmp>/secret.txt as it is.
    secret = web_dist.parent / "secret.txt"
    response = served.get(f"http://testserver/{secret}")
    assert response.status_code == 200
    assert response.text == INDEX


def test_climbing_out_through_assets_gets_a_404_not_the_file(served):
    response = served.get("/assets/%2e%2e/%2e%2e/secret.txt")
    assert "not for the browser" not in response.text
    assert response.status_code == 404


def test_a_nul_in_the_path_is_not_a_server_error(served):
    for path in ("/%00", "/runs/%00x", "/assets/%00.js"):
        response = served.get(path)
        assert response.status_code in (200, 404), path
        assert "not for the browser" not in response.text, path
    assert served.get("/runs/%00x").text == INDEX


def test_api_on_its_own_is_a_json_404(served):
    for path in ("/api", "/api/"):
        response = served.get(path)
        assert response.status_code == 404, path
        assert response.json()["error"]["code"] == "not_found", path


def test_the_cdn_api_pages_are_not_served(served):
    # FastAPI's /docs and /redoc pages load their scripts from a CDN: the lab makes no
    # outbound request, so they are off, and their paths are only the web app's.
    for path in ("/docs", "/redoc"):
        response = served.get(path)
        assert response.status_code == 200, path
        assert response.text == INDEX, path
    assert served.get("/openapi.json").text == INDEX


def test_unknown_api_paths_stay_json_errors(served):
    for method in ("GET", "POST", "DELETE"):
        response = served.request(method, "/api/no-such-thing")
        assert response.status_code == 404, method
        error = response.json()["error"]
        assert error["code"] == "not_found", method
        assert error["message"] and error["hint"], method


def test_known_api_paths_still_answer(served):
    assert served.get("/api/system").status_code == 200


def test_without_a_build_the_page_says_how_to_make_one(tmp_path):
    with TestClient(create_app(tmp_path / "data", web_dist=tmp_path / "nowhere", allowed_hosts=TEST_HOSTS)) as client:
        for path in ("/", "/runs/abc"):
            response = client.get(path)
            assert response.status_code == 503, path
            assert response.headers["content-type"].startswith("text/plain"), path
            assert "pnpm build" in response.text and "scripts/start.sh" in response.text, path
        assert client.get("/api/system").status_code == 200
        assert client.get("/api/nope").json()["error"]["code"] == "not_found"


def test_an_open_event_stream_ends_when_the_app_shuts_down(tmp_path):
    app = create_app(tmp_path / "data", web_dist=tmp_path / "nowhere", allowed_hosts=TEST_HOSTS)
    subscribed = threading.Event()
    chunks: list[str] = []

    def listen() -> None:
        async def read() -> None:
            # A long heartbeat, so only the app stopping can end this stream.
            stream = event_stream(app.state.bus, heartbeat_seconds=60)
            first = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0)
            subscribed.set()
            try:
                chunks.append(await first)
            except StopAsyncIteration:
                return
            async for chunk in stream:
                chunks.append(chunk)

        asyncio.run(read())

    with TestClient(app):
        listener = threading.Thread(target=listen, daemon=True)
        listener.start()
        assert subscribed.wait(5)
        app.state.bus.publish({"type": "ping"})
        deadline = time.monotonic() + 5
        while not chunks and time.monotonic() < deadline:
            time.sleep(0.01)
        assert chunks == ['data: {"type": "ping"}\n\n']
    # Leaving the block shut the app down.
    listener.join(timeout=5)
    assert not listener.is_alive(), "the event stream kept going after the app shut down"


def test_the_server_stops_promptly_with_an_event_stream_open(tmp_path):
    app = create_app(tmp_path / "data", web_dist=tmp_path / "nowhere")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    # A long backstop, so only the stream ending on its own can make this quick.
    config = uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=30)
    server = LabServer(config)
    serving = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    serving.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.02)

        stream_ended = threading.Event()

        def browse() -> None:
            with httpx.stream("GET", f"http://127.0.0.1:{port}/api/events", timeout=30) as response:
                assert response.status_code == 200
                for _ in response.iter_raw():
                    pass
            stream_ended.set()

        browser = threading.Thread(target=browse, daemon=True)
        browser.start()
        deadline = time.monotonic() + 5
        while not app.state.bus._subscriptions:
            assert time.monotonic() < deadline, "the event stream did not open"
            time.sleep(0.02)

        asked = time.monotonic()
        server.should_exit = True  # what Ctrl-C does
        serving.join(timeout=10)
        took = time.monotonic() - asked
        assert not serving.is_alive(), "the server did not stop"
        assert took < 3, f"stopping took {took:.1f}s"
        assert stream_ended.wait(5)
    finally:
        server.should_exit = True
        sock.close()
