"""A site crawl against a local fixture. Only the fixture's pinned endpoint is allowed."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from modellab.datasets import fetch
from modellab.errors import LabError


@pytest.fixture
def website(monkeypatch):
    routes = {}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, time.monotonic(), self.headers["User-Agent"]))
            status, headers, body = routes.get(self.path, (404, {}, b""))
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    port = server.server_port
    monkeypatch.setattr(fetch, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", port)})

    def lookup(host, requested_port):
        assert (host, requested_port) == ("fixture.test", port), "lookup outside the site"
        return ["127.0.0.1"]

    monkeypatch.setattr(fetch, "_lookup", lookup)
    try:
        yield f"http://fixture.test:{port}", routes, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def page(body):
    return 200, {"Content-Type": "text/html; charset=utf-8"}, body.encode()


def robots(body):
    return 200, {"Content-Type": "text/plain"}, body.encode()


def redirect(url):
    return 302, {"Location": url}, b""


def run(website, tmp_path, **options):
    from modellab.datasets.site import crawl

    base, _, _ = website
    return crawl(base + "/docs/", path_prefix="/docs", out=tmp_path / "pages",
                 **{"max_bytes": 1_000_000, "interval": 0, **options})


def test_breadth_first_deduplicates_text_and_addresses_and_keeps_provenance(website, tmp_path):
    base, routes, requests = website
    routes.update({
        "/docs/": page('<main>Introduction</main><nav><a href="one">Next</a><a href="two">Two</a>'
                       '<a href="one#details">Details</a><a href="copy">Copy</a></nav>'),
        "/docs/one": page('<article><header>A chapter</header>One</article><footer><a href="last">Index</a></footer>'),
        "/docs/two": page("<main>Two</main>"),
        "/docs/copy": page("<p>Two</p><nav>Changed navigation</nav>"),
        "/docs/last": page("Too far"),
    })
    counts = []
    result = run(website, tmp_path, max_pages=4, progress=lambda *args: counts.append(args))
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/", "/docs/one", "/docs/two", "/docs/copy"]
    assert [p["url"] for p in result["pages"]] == [base + r[0] for r in requests[1:]]
    assert [p["status"] for p in result["pages"]] == ["kept", "kept", "kept", "duplicate"]
    assert result["pages"][-1]["duplicate_of"] == base + "/docs/two"
    assert [Path(e["file"]).read_text() for e in result["entries"]] == ["Introduction", "A chapter\nOne", "Two"]
    assert result["entries"][0]["path"] == base + "/docs/"
    assert counts[-1] == (4, 4, base + "/docs/copy")
    assert result["bytes"] == sum(len(value[2]) for key, value in routes.items() if key != "/docs/last")


def test_checks_every_link_and_redirect_before_lookup_and_obeys_robots(website, tmp_path):
    base, routes, requests = website
    routes.update({
        "/robots.txt": robots("User-agent: ModelLab\nDisallow: /docs/*private\nAllow: /docs/public-private$\n"),
        "/docs/": page('<p>Start</p><a href="http://elsewhere.test/x">Other</a><a href="/docs2/x">Outside</a>'
                       '<a href="%2e%2e/x">Outside</a><a href="private">Disallowed</a><a href="public-private">Allowed</a>'
                       '<a href="outside">Redirect 1</a><a href="blocked">Redirect 2</a><a href="prefix">Redirect 3</a>'
                       '<a href="ok">Redirect 4</a><a href="done">Direct</a>'),
        "/docs/public-private": page("Allowed"),
        "/docs/outside": redirect("http://elsewhere.test/x"),
        "/docs/blocked": redirect("/docs/other-private"),
        "/docs/prefix": redirect("/docs2/x"),
        "/docs/ok": redirect("/docs/done#anchor"),
        "/docs/done": page("Done"),
    })
    result = run(website, tmp_path)
    assert [r[0] for r in requests] == [
        "/robots.txt", "/docs/", "/docs/public-private", "/docs/outside", "/docs/blocked",
        "/docs/prefix", "/docs/ok", "/docs/done",
    ]
    assert all("ModelLab" in r[2] for r in requests)
    assert result["pages"][-1]["final_url"] == base + "/docs/done"
    assert result["pages"][-1]["url"] == base + "/docs/ok"


@pytest.mark.parametrize("response", [redirect("http://elsewhere.test/robots.txt"), (403, {}, b""), (503, {}, b"")])
def test_robots_failure_stops_before_start_page(website, tmp_path, response):
    _, routes, requests = website
    routes["/robots.txt"] = response
    with pytest.raises(LabError):
        run(website, tmp_path)
    assert [r[0] for r in requests] == ["/robots.txt"]


def test_robots_can_exclude_start_page(website, tmp_path):
    _, routes, requests = website
    routes["/robots.txt"] = robots("User-agent: *\nDisallow: /")
    with pytest.raises(LabError, match="robots"):
        run(website, tmp_path)
    assert [r[0] for r in requests] == ["/robots.txt"]


def test_paces_every_request_including_policy_and_redirects(website, tmp_path):
    _, routes, requests = website
    routes.update({"/robots.txt": robots("User-agent: *\nCrawl-delay: 0.04\n"),
                   "/docs/": redirect("/docs/a"), "/docs/a": page("Read me")})
    run(website, tmp_path, interval=0.015)
    assert len(requests) == 3
    assert all(later[1] - earlier[1] >= 0.035 for earlier, later in zip(requests, requests[1:]))


def test_cancel_during_pause_sends_no_more_requests(website, tmp_path):
    _, routes, requests = website
    routes["/docs/"] = page("Avoid")
    with pytest.raises(fetch.FetchStopped):
        run(website, tmp_path, interval=1,
            should_stop=lambda: bool(requests) and time.monotonic() - requests[0][1] > 0.04)
    assert [r[0] for r in requests] == ["/robots.txt"]


def test_source_byte_allowance_counts_every_body_even_duplicates(website, tmp_path):
    _, routes, requests = website
    routes.update({"/docs/": page('<a href="two">Two</a>'), "/docs/two": page("Two")})
    with pytest.raises(LabError, match="bytes"):
        run(website, tmp_path, max_bytes=22)
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/", "/docs/two"]


@pytest.mark.parametrize(("url", "prefix"), [
    ("http://127.0.0.1/docs", "/docs"), ("https://user@example.org/docs", "/docs"),
    ("https://example.org/docs2", "/docs"), ("https://example.org/docs", "/x/../docs"),
])
def test_invalid_starts_fail_without_network(url, prefix):
    from modellab.datasets.site import check_start

    with pytest.raises(LabError):
        check_start(url, prefix)


def test_each_hop_checks_every_dns_answer_before_connecting(website, tmp_path, monkeypatch):
    base, routes, requests = website
    routes["/docs/"] = redirect("/docs/next")
    routes["/docs/next"] = page("Must not arrive")
    looked_up = []

    def lookup(host, port):
        looked_up.append((host, port))
        # The final hop has a second address that is outside the fixture's exemption.
        return ["127.0.0.1"] if len(looked_up) <= 2 else ["127.0.0.1", "127.0.0.2"]

    monkeypatch.setattr(fetch, "_lookup", lookup)
    with pytest.raises(LabError, match="not a public internet address"):
        run(website, tmp_path)
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/"]
    assert looked_up == [("fixture.test", int(base.rsplit(":", 1)[1]))] * 3


def test_reencoding_cannot_write_past_the_source_allowance(website, tmp_path):
    _, routes, _ = website
    routes["/docs/"] = (200, {"Content-Type": "text/plain; charset=latin-1"}, b"\xe9" * 30)
    with pytest.raises(LabError, match="bytes"):
        run(website, tmp_path, max_bytes=32)
    assert not list((tmp_path / "pages").iterdir())


def _prepare_local_fixture(manifest, out, progress, max_bytes):
    """Give only the spawned test process access to the fixture's loopback port."""
    from functools import partial
    from urllib.parse import urlsplit

    from modellab.datasets import build_process, site

    address = urlsplit(manifest[0]["start_url"])
    assert address.hostname == "127.0.0.1"
    fetch.ALLOWED_PRIVATE_ENDPOINTS = {(address.hostname, address.port)}
    site.crawl = partial(site.crawl, interval=0)
    build_process.prepare_source(manifest, out, progress, max_bytes)


def test_posting_a_site_builds_child_text_and_persists_page_addresses(lab, website, monkeypatch):
    from modellab.datasets import build_process

    base, routes, requests = website
    start = base.replace("fixture.test", "127.0.0.1") + "/docs/"
    routes["/docs/"] = page("<article>A child reads this short chapter.</article>")
    monkeypatch.setattr(build_process, "prepare_source", _prepare_local_fixture)
    response = lab.client.post("/api/datasets", json={
        "name": "Fixture", "sources": [{"type": "site", "start_url": start, "max_pages": 1}],
    })
    assert response.status_code == 200, response.text
    info = response.json()
    deadline = time.monotonic() + 10
    while info["status"] == "building" and time.monotonic() < deadline:
        time.sleep(0.02)
        info = lab.client.get(f"/api/datasets/{info['id']}").json()
    assert info["status"] == "ready", info.get("error")
    assert info["sources"][0]["pages"][0]["final_url"] == start
    assert info["sources"][0]["pages"][0]["status"] == "kept"
    assert info["sources"][0]["chars"] == len("A child reads this short chapter.")
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/"]


def test_link_depth_includes_redirects_and_allows_other_branches(website, tmp_path, monkeypatch):
    from modellab.datasets import site

    monkeypatch.setattr(site, "MAX_LINK_DEPTH", 3, raising=False)
    _, routes, requests = website
    routes.update({
        "/docs/": page('<a href="chapter">Book</a><a href="about">About</a>'),
        "/docs/chapter": redirect("chapter-1"),
        "/docs/chapter-1": page('<a href="chapter-2">Next</a>'),
        "/docs/chapter-2": page('<a href="chapter-3">Next</a>'),
        "/docs/about": page('<a href="authors">Authors</a>'),
        "/docs/authors": redirect("author"),
        "/docs/author": redirect("biography"),
    })
    run(website, tmp_path)
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/", "/docs/chapter", "/docs/chapter-1",
                                       "/docs/about", "/docs/chapter-2", "/docs/authors", "/docs/author"]


def test_path_variety_limits_queries_in_the_queue_and_on_redirects(website, tmp_path, monkeypatch):
    from modellab.datasets import site

    monkeypatch.setattr(site, "MAX_ADDRESSES_PER_PATH", 2, raising=False)
    _, routes, requests = website
    calendar = "".join(f'<a href="calendar?day={i}">Day {i}</a>' for i in range(8))
    routes.update({
        "/docs/": page(calendar + '<a href="more">Related</a><a href="guide">Guide</a>'),
        "/docs/calendar?day=0": page("Monday"),
        "/docs/calendar?day=1": page("Tuesday"),
        "/docs/more": redirect("calendar?day=8"),
        "/docs/guide": page("Guide"),
    })
    run(website, tmp_path, max_pages=5)
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/", "/docs/calendar?day=0", "/docs/calendar?day=1",
                                       "/docs/more", "/docs/guide"]


def test_escaped_robots_syntax_matches_literal_uri_characters(website, tmp_path):
    _, routes, requests = website
    routes.update({
        "/robots.txt": robots("User-agent: *\nDisallow: /docs/a%2Ab$\nDisallow: /docs/*%24cost$\n"),
        "/docs/": page('<a href="a*b">Literal star</a><a href="a%2ab">Encoded star</a>'
                       '<a href="the$cost">Dollar</a><a href="the%24cost">Encoded dollar</a>'
                       '<a href="ab">Item</a><a href="a*b/details">Details</a>'),
        "/docs/ab": page("Item"), "/docs/a*b/details": page("Details"),
    })
    run(website, tmp_path)
    assert [r[0] for r in requests] == ["/robots.txt", "/docs/", "/docs/ab", "/docs/a*b/details"]
