"""Check the Hub now (lab-5rj.4, plan task 3).

No test reaches the internet. A small HTTP server on this machine serves the Hub's
replies recorded on 21 December 2026 (`fixtures/hub_lesson/`, listed in its `index.json`);
`hub_check.HUB_API` is pointed at it and its address added to the fetcher's test-only
`ALLOWED_PRIVATE_ENDPOINTS`. It records every request it is sent.
"""

import http.server
import json
import socket
import threading
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from modellab.datasets import fetch as fetching
from modellab.hosts import PAGE_HEADER
from modellab.hub_lesson import catalogue, hub_check
from modellab.hub_lesson.catalogue import CLIPSEG, SAM3

PAGE = {PAGE_HEADER: "1"}
FIXTURES = Path(__file__).parent / "fixtures" / "hub_lesson"
INDEX = json.loads((FIXTURES / "index.json").read_text())
REAL_API = "https://huggingface.co/api/models"
# The four requests, as path and query at the Hub, and their recorded replies.
RECORDED = {urlsplit(url).path + ("?" + urlsplit(url).query if urlsplit(url).query else ""): (FIXTURES / name).read_bytes()
            for url, name in INDEX["replies"].items()}  # fmt: skip
PINNED = {key: facts.revision for key, facts in catalogue.manifest().models.items()}


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


@dataclass
class HubSite:
    base: str
    port: int
    seen: list[Seen] = field(default_factory=list)
    replies: dict[str, tuple[int, bytes]] = field(default_factory=dict)  # path -> (status, body)


def _handler(site: HubSite):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            site.seen.append(Seen(self.command, self.path, {k.lower(): v for k, v in self.headers.items()},
                                  self.rfile.read(length) if length else b""))
            status, body = site.replies.get(self.path, (404, b'{"error":"Repository not found"}'))
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

    return Handler


@pytest.fixture(scope="module")
def hub_server():
    site = HubSite(base="", port=0)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(site))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    site.port = server.server_address[1]
    site.base = f"http://127.0.0.1:{site.port}"
    yield site
    server.shutdown()
    server.server_close()


@pytest.fixture
def hub(hub_server, monkeypatch):
    """The recorded Hub, standing in for the real one, with its request log cleared."""
    monkeypatch.setattr(hub_check, "HUB_API", hub_server.base + "/api/models")
    monkeypatch.setattr(fetching, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", hub_server.port)})
    hub_server.seen.clear()
    hub_server.replies.clear()
    hub_server.replies.update({path: (200, body) for path, body in RECORDED.items()})
    return hub_server


def reply(path: str, **changes) -> bytes:
    value = json.loads(RECORDED[path])
    value.update(changes)
    return json.dumps(value).encode()


def main_path(repository: str) -> str:
    return f"/api/models/{repository}"


def pinned_path(repository: str) -> str:
    return f"/api/models/{repository}/revision/{PINNED[repository]}?blobs=true"


def test_the_recorded_replies_are_the_requests_the_check_makes():
    assert INDEX["recorded_on"] == "2026-12-21"
    expected = set()
    for repository, revision in PINNED.items():
        expected |= {f"{REAL_API}/{repository}", f"{REAL_API}/{repository}/revision/{revision}?blobs=true"}
    assert set(INDEX["replies"]) == expected
    assert hub_check.model_url(SAM3) == f"{REAL_API}/{SAM3}"
    assert hub_check.revision_url(CLIPSEG, PINNED[CLIPSEG]) == f"{REAL_API}/{CLIPSEG}/revision/{PINNED[CLIPSEG]}?blobs=true"
    for body in RECORDED.values():
        assert len(body) < hub_check.REPLY_LIMIT


def test_check_reports_unchanged_facts(lab, hub):
    r = lab.client.post("/api/hub-lesson/check", headers=PAGE)
    assert r.status_code == 200, r.text
    answer = r.json()
    assert answer["checked_at"].endswith("+00:00")
    assert set(answer["models"]) == {CLIPSEG, SAM3}
    for repository, model in answer["models"].items():
        assert model["reachable"] is True
        assert model["main_revision"] == PINNED[repository]
        assert [f for f in model["facts"] if not f["same"]] == []
    clipseg = {f["name"]: f for f in answer["models"][CLIPSEG]["facts"]}
    assert {"Revision", "Gated", "Licence tag", "Task tag", "Library"} <= set(clipseg)
    assert clipseg["Licence tag"]["now"] == "apache-2.0" and clipseg["Gated"]["now"] is False
    assert clipseg["model.safetensors size"]["now"] == 603_049_496
    assert clipseg["model.safetensors SHA-256"]["now"] == "d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55"
    assert clipseg["config.json git blob"]["now"] == "9c1a3a8693f29070857102aea691cadcb7e8a806"
    # Every pinned file is compared by size and digest; pytorch_model.bin is not among them.
    assert len(clipseg) == 5 + 2 * 8 and not any("pytorch_model" in name for name in clipseg)
    sam3 = {f["name"]: f for f in answer["models"][SAM3]["facts"]}
    assert sam3["Gated"]["now"] == "manual" and sam3["Licence tag"]["now"] == "other"
    assert sam3["Task tag"]["now"] == "mask-generation"
    assert sam3["model.safetensors size"]["now"] == 3_439_938_512


def test_check_sends_nothing_but_the_repository_names(lab, hub, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_token")
    lab.client.post("/api/hub-lesson/check", headers={**PAGE, "Cookie": "session=secret"})
    assert sorted((s.method, s.path) for s in hub.seen) == sorted(
        ("GET", path) for repository in PINNED for path in (main_path(repository), pinned_path(repository))
    )
    for seen in hub.seen:
        assert seen.body == b""
        assert "cookie" not in seen.headers
        assert "authorization" not in seen.headers
        assert set(seen.headers) <= {"host", "user-agent", "accept", "accept-encoding", "connection"}
        assert "hf_not_a_real_token" not in json.dumps(seen.headers)


def test_check_sends_no_authorisation_header(lab, hub, monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.setenv(name, "hf_not_a_real_token")
    assert lab.client.post("/api/hub-lesson/check", headers={**PAGE, "Authorization": "Bearer hf_x"}).status_code == 200
    assert len(hub.seen) == 4
    assert all("authorization" not in s.headers and "hf_" not in json.dumps(s.headers) for s in hub.seen)


def test_check_reports_a_new_main_revision_without_moving(lab, hub):
    new = "0" * 40
    hub.replies[main_path(CLIPSEG)] = (200, reply(main_path(CLIPSEG), sha=new))
    model = lab.client.post("/api/hub-lesson/check", headers=PAGE).json()["models"][CLIPSEG]
    assert model["main_revision"] == new
    # The pinned revision's facts are unchanged, and the lab stays on it.
    assert all(f["same"] for f in model["facts"])
    assert lab.client.get("/api/hub-lesson").json()["models"][CLIPSEG]["revision"] == PINNED[CLIPSEG]
    assert catalogue.manifest().models[CLIPSEG].revision == PINNED[CLIPSEG]


def test_check_reports_what_changed(lab, hub):
    hub.replies[pinned_path(SAM3)] = (200, reply(pinned_path(SAM3), gated=False))
    model = lab.client.post("/api/hub-lesson/check", headers=PAGE).json()["models"][SAM3]
    changed = [f for f in model["facts"] if not f["same"]]
    assert changed == [{"name": "Gated", "recorded": "manual", "now": False, "same": False}]
    # The recorded facts are what the lab goes by: SAM 3 is still not run.
    assert lab.client.get("/api/hub-lesson").json()["models"][SAM3]["runs_in_lab"] is False


def test_a_revision_the_hub_no_longer_answers_for_is_not_reachable(lab, hub):
    del hub.replies[pinned_path(CLIPSEG)]  # the fixture server answers 404
    models = lab.client.post("/api/hub-lesson/check", headers=PAGE).json()["models"]
    assert models[CLIPSEG]["reachable"] is False
    assert models[CLIPSEG]["main_revision"] == PINNED[CLIPSEG]
    assert all(f["now"] is None and f["same"] is False for f in models[CLIPSEG]["facts"])
    assert models[SAM3]["reachable"] is True


def test_what_the_hub_says_reaches_the_page_only_as_short_plain_values(lab, hub):
    """A reply the lab does not control: a fact's value is passed on only as a short plain
    value (text of at most 200 characters, a number, true or false), and `main` only as a
    40-digit revision; anything else reads as not given."""
    hub.replies[pinned_path(SAM3)] = (200, reply(pinned_path(SAM3), gated={"x": ["y"] * 50},
                                                  pipeline_tag="<script>" + "a" * 500, library_name=7))
    hub.replies[main_path(SAM3)] = (200, reply(main_path(SAM3), sha="not a revision <b>"))
    model = lab.client.post("/api/hub-lesson/check", headers=PAGE).json()["models"][SAM3]
    facts = {f["name"]: f for f in model["facts"]}
    assert facts["Gated"]["now"] is None and facts["Gated"]["same"] is False
    assert facts["Task tag"]["now"] is None and facts["Task tag"]["same"] is False
    assert facts["Library"]["now"] == 7 and facts["Library"]["same"] is False
    assert model["main_revision"] is None


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_check_offline_is_an_error_with_recorded_facts_kept(lab, monkeypatch):
    port = _closed_port()
    monkeypatch.setattr(hub_check, "HUB_API", f"http://127.0.0.1:{port}/api/models")
    monkeypatch.setattr(fetching, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", port)})
    before = lab.client.get("/api/hub-lesson").json()
    r = lab.client.post("/api/hub-lesson/check", headers=PAGE)
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "hub_unreachable"
    assert "recorded on 2026-12-20 still stand" in error["message"]
    assert lab.client.get("/api/hub-lesson").json() == before


@pytest.mark.parametrize("body, how", [(b"<html>busy</html>", "was not JSON"), (b"[1, 2]", "was not a JSON object"),
                                       (b'{"a": "' + b"x" * (1024 * 1024) + b'"}', "was larger than")])
def test_a_reply_that_is_not_what_the_hub_sends_is_refused(lab, hub, body, how):
    hub.replies[main_path(CLIPSEG)] = (200, body)
    r = lab.client.post("/api/hub-lesson/check", headers=PAGE)
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "hub_unexpected" and how in r.json()["error"]["message"]


def test_each_request_is_held_to_ten_seconds():
    rules = hub_check.TIME_RULES
    assert rules.first_byte_seconds == rules.longest_seconds == 10


def test_check_refuses_a_request_without_the_page_header(lab, hub):
    r = lab.client.post("/api/hub-lesson/check")
    assert (r.status_code, r.json()["error"]["code"]) == (403, "page_request_required")
    assert hub.seen == []


def test_opening_the_status_asks_the_hub_nothing(lab, hub):
    assert lab.client.get("/api/hub-lesson").status_code == 200
    assert hub.seen == []


WEB_FIXTURES = Path(__file__).resolve().parents[2] / "web/src/features/hubLesson/fixtures"


def test_the_web_tests_use_the_routes_real_reply(lab, hub):
    """`web/src/features/hubLesson/fixtures/check.json` is this route's reply to the
    recorded Hub (all unchanged), with `checked_at` fixed, so the page's tests cannot
    drift from the real fact names and values."""
    body = lab.client.post("/api/hub-lesson/check", headers=PAGE).json()
    body["checked_at"] = "2026-12-21T14:02:00+00:00"
    assert json.loads((WEB_FIXTURES / "check.json").read_text(encoding="utf-8")) == body, json.dumps(body, indent=1)
