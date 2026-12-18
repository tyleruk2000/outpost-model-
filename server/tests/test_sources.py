"""Dataset sources: extraction, uploads, statistics, and fetching from a web address.

Fetching is tested against a small HTTP server on this machine (`web`): no test
reaches the internet. That server is on 127.0.0.1, which the address check refuses,
so the tests that fetch from it add it to `ALLOWED_PRIVATE_ENDPOINTS` (`allow_web`),
which only code can set.
"""

import http.server
import json
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest

from modellab.app import create_app
from modellab.datasets import extract as extraction
from modellab.datasets import fetch as fetching
from modellab.datasets import sources, store, uploads
from modellab.datasets.extract import extract, html_to_text
from modellab.datasets.fetch import check_url, fetch, fetched_text
from modellab.datasets.sources import (
    resolve_inside,
    safe_file_name,
    text_stats,
)
from modellab.errors import LabError


def make_pdf(text: str | None) -> bytes:
    """A one-page PDF: with `text` drawn as a text layer, or (None) only a tiny image, as a scan has."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(300, 200)
    if text is not None:
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        fonts = DictionaryObject({NameObject("/F1"): writer._add_object(font)})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        content = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    else:
        content = b"q 100 0 0 100 50 50 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\xff\xff\x00 EI Q"
    stream = DecodedStreamObject()
    stream.set_data(content)
    page[NameObject("/Contents")] = writer._add_object(stream)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


PAGE = """<!DOCTYPE html>
<html><head><title>Not this</title><style>body { color: red }</style>
<script>var secret = "script text";</script></head>
<body>
  <h1>A heading</h1>
  <p>First   paragraph,
     over two lines &amp; an entity.</p>
  <noscript>no script text</noscript>
  <ul><li>one</li><li>two</li></ul>
  <pre>  kept
    as is</pre>
  <script>alert("more script text")</script>
</body></html>"""


# ---------------------------------------------------------------- extraction


def test_html_keeps_the_text_and_drops_markup_scripts_and_styles():
    text = html_to_text(PAGE)
    assert text == "A heading\nFirst paragraph, over two lines & an entity.\none\ntwo\n  kept\n    as is"
    for absent in ["<", "script text", "color", "Not this"]:
        assert absent not in text


def test_an_unclosed_head_ends_at_the_body():
    assert html_to_text("<html><head><title>t</title><body><p>Body text</p>") == "Body text"


def test_pdf_text_is_read_and_a_scan_is_refused_with_the_reason():
    assert extract(make_pdf("Hello from a PDF"), "pdf") == "Hello from a PDF"
    with pytest.raises(extraction.Unreadable, match="No text layer; this looks like a scan"):
        extract(make_pdf(None), "pdf")
    with pytest.raises(extraction.Unreadable, match="Could not be read as a PDF"):
        extract(b"%PDF-1.4 not really", "pdf")


def test_binary_and_non_utf8_text_are_refused_with_reasons():
    with pytest.raises(extraction.Unreadable, match="binary"):
        extract(b"\x00\x01\x02text", "text")
    with pytest.raises(extraction.Unreadable, match="Not UTF-8"):
        extract(b"caf\xe9", "text")
    with pytest.raises(extraction.Unreadable, match="empty"):
        extract(b"", "text")
    with pytest.raises(extraction.Unreadable, match="markup"):
        extract(b"<html><script>x</script></html>", "html")
    assert extract(b"caf\xe9", "text", "iso-8859-1") == "café"


def test_utf16_and_utf32_text_is_read_by_its_byte_order_mark():
    for codec in ["utf-16", "utf-16-le", "utf-16-be", "utf-32"]:
        data = "Grüße, text".encode(codec)
        if codec.endswith(("-le", "-be")):  # these write no mark of their own
            data = ("\ufeff" + "Grüße, text").encode(codec)
        assert extract(data, "text") == "Grüße, text"
    page = "<p>Wide page</p>".encode("utf-16")
    assert extract(page, "html") == "Wide page"
    assert extract("Named".encode("utf-16-le"), "text", "utf-16-le") == "Named"
    with pytest.raises(extraction.Unreadable, match="binary"):
        extract("a\x00b".encode("utf-16"), "text")
    for codec in ["no-such-encoding", "base64", "hex", "rot13", "zlib"]:
        with pytest.raises(extraction.Unreadable, match="not an encoding the lab knows"):
            extract(b"x", "text", codec)


def test_text_is_kept_exactly_as_written():
    assert extract("a\r\nbé ".encode(), "text") == "a\r\nbé "


# ---------------------------------------------------------------- safe names


@pytest.mark.parametrize(
    ("name", "safe"),
    [
        ("../../x.txt", "x.txt"),
        ("..\\..\\windows\\x.txt", "x.txt"),
        ("/etc/passwd", "passwd"),
        ("...", "upload"),
        (".hidden", "hidden"),
        ("a<b>:c?.md", "a_b__c_.md"),
        ("notes été.txt", "notes été.txt"),
        ("x" * 300 + ".txt", "x" * 96 + ".txt"),
        ("x" * 300, "x" * 100),
        ("CON", "_CON"),
        ("CON .txt", "_CON .txt"),
        ("lPt7  .tar.gz", "_lPt7  .tar.gz"),
        ("nul.txt", "_nul.txt"),
        ("com1.tar.gz", "_com1.tar.gz"),
        ("console.txt", "console.txt"),
    ],
)
def test_safe_file_names(name, safe):
    assert safe_file_name(name) == safe


def test_resolve_inside_refuses_paths_that_leave(tmp_path):
    assert resolve_inside(tmp_path, "a.txt") == (tmp_path / "a.txt").resolve()
    for bad in ["../a.txt", "/etc/passwd", ".", "a/../../b"]:
        with pytest.raises(LabError) as caught:
            resolve_inside(tmp_path, bad)
        assert caught.value.code == "path_outside"


# ---------------------------------------------------------------- statistics


def test_stats_on_a_known_text():
    stats = text_stats(["The cat sat.\nThe dog didn't.\n", "the end"])
    assert stats["chars"] == 29 + 7
    assert stats["words"] == 8  # the cat sat the dog didn't the end
    assert stats["lines"] == 3
    assert stats["top_words"][0] == ["the", 3]
    assert ["didn't", 1] in stats["top_words"]
    assert stats["distinct_chars"] == len(set("The cat sat.\nThe dog didn't.\nthe end"))
    assert stats["top_chars"][0] == [" ", 5]


def test_stats_are_the_same_when_counted_in_slices(monkeypatch):
    text = "alpha beta\ngamma delta epsilon\n" * 50
    whole = text_stats([text])
    monkeypatch.setattr(sources, "_STATS_SLICE", 7)
    assert text_stats([text]) == whole


# ---------------------------------------------------------------- uploads


def upload(client, name: str, data: bytes):
    return client.post("/api/uploads", files={"file": (name, data, "application/octet-stream")})


def test_an_upload_is_stored_under_a_safe_name(lab):
    r = upload(lab.client, "../../x.txt", b"hello upload")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "x.txt" and body["bytes"] == 12
    stored = lab.data_dir / "uploads" / body["id"] / "x.txt"
    assert stored.read_bytes() == b"hello upload"
    assert not (lab.data_dir.parent / "x.txt").exists() and not (lab.data_dir / "x.txt").exists()


def test_an_upload_cannot_overwrite_its_own_description(lab):
    for name in [".upload.json", "info.json"]:
        body = upload(lab.client, name, b"the person's own text").json()
        folder = lab.data_dir / "uploads" / body["id"]
        assert (folder / body["name"]).read_bytes() == b"the person's own text"
        assert uploads.get_upload(lab.data_dir, body["id"]).name == body["name"]


def test_a_body_cut_off_mid_file_is_not_kept(lab):
    boundary = "b0undary"
    cut = f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.txt\"\r\n\r\npartial".encode()
    r = lab.client.post("/api/uploads", content=cut, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "upload_malformed"
    assert list((lab.data_dir / "uploads").iterdir()) == []


def test_an_upload_must_be_one_file_in_a_multipart_form(lab):
    r = lab.client.post("/api/uploads", content=b"plain body", headers={"Content-Type": "text/plain"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "upload_not_multipart"
    r = lab.client.post("/api/uploads", data={"field": "value"}, files={"other": ("", b"", "text/plain")})
    assert r.json()["error"]["code"] == "upload_no_file"
    r = lab.client.post("/api/uploads", files=[("a", ("a.txt", b"a", "text/plain")), ("b", ("b.txt", b"b", "text/plain"))])
    assert r.status_code == 400 and r.json()["error"]["code"] == "upload_one_file"
    # Nothing half-written is left behind.
    uploads = lab.data_dir / "uploads"
    assert not uploads.exists() or list(uploads.iterdir()) == []


def set_last_used(data_dir, upload_id: str, when: datetime) -> None:
    path = data_dir / "uploads" / upload_id / ".upload.json"
    info = json.loads(path.read_text())
    path.write_text(json.dumps({**info, "last_used_at": when.isoformat(timespec="seconds")}))


def test_old_uploads_and_cut_off_ones_are_cleared_at_start_up(lab):
    fresh = upload(lab.client, "fresh.txt", b"fresh").json()["id"]
    old = upload(lab.client, "old.txt", b"old").json()["id"]
    set_last_used(lab.data_dir, old, datetime.now(UTC) - timedelta(days=2))
    uploads = lab.data_dir / "uploads"
    (uploads / ".staging-0123456789ab").mkdir()
    (uploads / "not-ours").mkdir()  # something else in the folder is left alone
    create_app(lab.data_dir, allowed_hosts=["testserver"])
    assert sorted(path.name for path in uploads.iterdir()) == sorted([fresh, "not-ours"])


def test_using_an_upload_keeps_it_another_day(lab):
    uploaded = upload(lab.client, "a.txt", b"some text " * 20).json()["id"]
    now = datetime.now(UTC)
    set_last_used(lab.data_dir, uploaded, now - timedelta(hours=20))
    r = lab.client.post("/api/datasets", json={"name": "d", "sources": [{"type": "upload", "id": uploaded}]})
    assert r.status_code == 200, r.text
    # Unused, it would go 4 hours from now; used just now, it stays a day.
    assert uploads.clear_stale_uploads(lab.data_dir, now=now + timedelta(hours=10)) == []
    assert uploads.clear_stale_uploads(lab.data_dir, now=now + timedelta(hours=25)) == [uploaded]


# ---------------------------------------------------------------- the address check


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8321/api/system",  # the lab's own API
        "http://localhost/",
        "http://192.168.1.1/",  # a home router
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://169.254.169.254/latest/meta-data/",  # a cloud machine's metadata service
        "http://100.64.0.1/",  # shared address space
        "http://0.0.0.0:8321/",
        "http://[::1]:8321/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fe80::1]/",
        "http://[fd00::1]/",
        "http://224.0.0.1/",
        "http://[::7f00:1]/",  # IPv4-compatible: 127.0.0.1
        "http://[::]/",
        "http://[64:ff9b::c0a8:101]/",  # NAT64 of 192.168.1.1
        "http://[64:ff9b:1::c0a8:101]/",  # local-use NAT64 of 192.168.1.1
        "http://[64:ff9b:1::808:808]/",  # local-use NAT64 is refused whatever it carries
        "http://[2002:c0a8:101::1]/",  # 6to4 of 192.168.1.1
        "http://[fec0::1]/",  # site-local
        "http://[ff02::1]/",  # multicast
        "http://[100::1]/",  # discard-only
    ],
)
def test_addresses_on_this_machine_or_the_home_network_are_refused(url):
    with pytest.raises(LabError) as caught:
        check_url(url)
    assert caught.value.code == "fetch_failed"
    assert "not a public internet address" in caught.value.message and url in caught.value.message
    assert "upload" in caught.value.hint


@pytest.mark.parametrize(
    ("url", "says"),
    [
        ("file:///etc/passwd", "only http and https"),
        ("ftp://example.org/x", "only http and https"),
        ("javascript:alert(1)", "only http and https"),
        ("http://", "names no server"),
        ("https://user:pw@example.org/", "user name or password"),
        ("http://example.org:99999/", "not a web address"),
    ],
)
def test_addresses_that_are_not_http_are_refused(url, says):
    with pytest.raises(LabError) as caught:
        check_url(url, resolve=False)
    assert caught.value.code == "fetch_failed" and says in caught.value.message


@pytest.mark.parametrize(
    "address",
    ["2606:4700:4700::1111", "64:ff9b::808:808", "2002:808:808::1", "::ffff:8.8.8.8", "8.8.8.8"],
)
def test_public_addresses_pass_including_ipv6_that_carries_a_public_ipv4(address):
    assert fetching._is_public(address)


def test_a_public_address_passes_the_check_without_a_lookup():
    target = check_url("https://93.184.215.14/a%20b?q=1", resolve=False)
    assert (target.scheme, target.host, target.port, target.path) == ("https", "93.184.215.14", 443, "/a%20b?q=1")


def test_the_override_cannot_come_from_a_request(lab):
    r = lab.client.post(
        "/api/datasets",
        json={"name": "d", "sources": [{"type": "url", "url": "http://127.0.0.1:1/", "allow_private": True}]},
    )
    assert r.status_code == 422
    r = lab.client.post("/api/datasets", json={"name": "d", "sources": [{"type": "url", "url": "http://127.0.0.1:1/"}]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "fetch_failed"
    assert lab.client.get("/api/datasets").json() == []


# ---------------------------------------------------------------- fetching, from a server on this machine


@dataclass
class Web:
    """The fixture server: its base address and how many requests it has answered."""

    base: str
    port: int
    requests: list[str]


SLOW_SECONDS = 3.0


def _handler(requests: list[str], other_port: int):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # quiet
            pass

        def send(self, status: int, body: bytes, content_type: str = "text/plain; charset=utf-8", **headers) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if "length" not in headers:
                self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                if name != "length":
                    self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def drip(self, data: bytes) -> None:
            """Send `data` a byte every 50 ms, for at most SLOW_SECONDS."""
            deadline = time.monotonic() + SLOW_SECONDS
            try:
                for byte in data:
                    if time.monotonic() > deadline:
                        return
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

        def do_GET(self) -> None:
            requests.append(self.path)
            path = self.path
            if path == "/hello.txt":
                self.send(200, "Hello from the fixture.\n".encode() * 20)
            elif path == "/page.html":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/latin1.txt":
                self.send(200, b"caf\xe9 au lait\n" * 10, "text/plain; charset=ISO-8859-1")
            elif path == "/doc.pdf":
                self.send(200, make_pdf("Fixture PDF text"), "application/pdf")
            elif path == "/untyped":
                self.send(200, make_pdf("Untyped PDF"), "application/octet-stream")
            elif path == "/image.png":
                self.send(200, b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "image/png")
            elif path.startswith("/hops/"):
                left = int(path.removeprefix("/hops/"))
                if left == 0:
                    self.send(200, b"arrived after the hops\n")
                else:
                    self.send(302, b"", Location=f"/hops/{left - 1}")
            elif path == "/to-elsewhere":
                self.send(302, b"", Location=f"http://127.0.0.1:{other_port}/hello.txt")
            elif path == "/to-file":
                self.send(301, b"", Location="file:///etc/passwd")
            elif path == "/big":
                # No Content-Length: the size is known only by counting.
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                for _ in range(100):
                    self.wfile.write(b"x" * 1000)
            elif path == "/claims-huge":
                self.send(200, b"small", length=True, Content_Length=str(10**12))
            elif path == "/slow":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                deadline = time.monotonic() + SLOW_SECONDS
                try:
                    while time.monotonic() < deadline:
                        self.wfile.write(b"a")
                        self.wfile.flush()
                        time.sleep(0.05)
                except OSError:
                    pass
            elif path == "/header-drip":
                # The status line and headers, a byte at a time: inside one `getresponse`.
                self.drip(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n" + b"X-Pad: " + b"a" * 1000)
            elif path == "/chunked-drip":
                # One chunk at once, then the next chunk's size line a byte at a time.
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n")
                self.wfile.write(b"5\r\nhello\r\n")
                self.drip(b"0" * 1000)
            elif path == "/to-http":
                self.send(302, b"", Location="http://example.org/")
            elif path == "/gzip":
                self.send(200, b"\x1f\x8b", Content_Encoding="gzip")
            else:
                self.send(404, b"not here")

    return Handler


@pytest.fixture(scope="module")
def web():
    requests: list[str] = []
    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler([], 0))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(requests, other.server_address[1]))
    server.daemon_threads = True
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (server, other)]
    for thread in threads:
        thread.start()
    port = server.server_address[1]
    yield Web(base=f"http://127.0.0.1:{port}", port=port, requests=requests)
    for s in (server, other):
        s.shutdown()
        s.server_close()


@pytest.fixture
def allow_web(web, monkeypatch):
    monkeypatch.setattr(fetching, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", web.port), ("::1", web.port)})
    return web


def test_the_fixture_is_refused_without_the_override(web):
    with pytest.raises(LabError) as caught:
        fetch(f"{web.base}/hello.txt")
    assert caught.value.code == "fetch_failed" and "not a public internet address" in caught.value.message


def test_fetch_reads_text_and_records_where_it_came_from(allow_web):
    seen = []
    fetched = fetch(f"{allow_web.base}/hello.txt", on_progress=lambda done, total: seen.append((done, total)))
    assert fetched.data == b"Hello from the fixture.\n" * 20
    assert (fetched.url, fetched.final_url, fetched.content_type, fetched.charset) == (
        f"{allow_web.base}/hello.txt",
        f"{allow_web.base}/hello.txt",
        "text/plain",
        "utf-8",
    )
    assert datetime.fromisoformat(fetched.fetched_at) <= datetime.now(UTC)
    assert seen[-1] == (480, 480)


def test_a_name_is_looked_up_and_each_address_checked(allow_web):
    assert fetch(f"http://localhost:{allow_web.port}/hello.txt").data.startswith(b"Hello")


def test_fetched_html_pdf_and_declared_charsets_become_text(allow_web):
    assert fetched_text(fetch(f"{allow_web.base}/page.html")).startswith("A heading\nFirst paragraph")
    assert fetched_text(fetch(f"{allow_web.base}/doc.pdf")) == "Fixture PDF text"
    assert fetched_text(fetch(f"{allow_web.base}/untyped")) == "Untyped PDF"  # known by its bytes
    assert fetched_text(fetch(f"{allow_web.base}/latin1.txt")).startswith("café au lait")


def test_a_page_naming_its_encoding_only_in_a_meta_tag_is_read_in_it():
    page = '<html><head><meta charset="windows-1252"></head><body><p>caf\xe9</p></body></html>'.encode("latin-1")
    fetched = fetching.Fetched("https://example.org/", "https://example.org/", "", "text/html", None, page)
    assert fetched_text(fetched) == "café"


def test_binary_content_is_a_clear_error(allow_web):
    with pytest.raises(LabError) as caught:
        fetched_text(fetch(f"{allow_web.base}/image.png"))
    assert caught.value.code == "fetch_failed"
    assert "image/png" in caught.value.message and "binary" in caught.value.message


def test_redirects_are_followed_up_to_five(allow_web):
    fetched = fetch(f"{allow_web.base}/hops/5")
    assert fetched.data == b"arrived after the hops\n" and fetched.final_url == f"{allow_web.base}/hops/0"
    with pytest.raises(LabError) as caught:
        fetch(f"{allow_web.base}/hops/6")
    assert "redirected more than 5 times" in caught.value.message


def test_each_redirect_is_checked_again(allow_web):
    # The second server is on this machine too but not allowed: a redirect cannot reach it.
    with pytest.raises(LabError) as caught:
        fetch(f"{allow_web.base}/to-elsewhere")
    assert "it redirected to http://127.0.0.1:" in caught.value.message
    assert "not a public internet address" in caught.value.message
    with pytest.raises(LabError) as caught:
        fetch(f"{allow_web.base}/to-file")
    assert "only http and https" in caught.value.message


def test_the_size_limit_is_counted_as_bytes_arrive(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "MAX_BYTES", 50_000)
    with pytest.raises(LabError) as caught:
        fetch(f"{allow_web.base}/big")  # 100,000 bytes, no length given
    assert "larger than the limit" in caught.value.message
    monkeypatch.setattr(fetching, "MAX_BYTES", 100_000)
    assert len(fetch(f"{allow_web.base}/big").data) == 100_000


def test_a_length_over_the_limit_is_refused_before_reading(allow_web):
    with pytest.raises(LabError) as caught:
        fetch(f"{allow_web.base}/claims-huge")
    assert "larger than the limit of 50 MB" in caught.value.message


def _timed_failure(url: str, **fetch_options) -> tuple[LabError, float]:
    started = time.monotonic()
    with pytest.raises(LabError) as caught:
        fetch(url, **fetch_options)
    return caught.value, time.monotonic() - started


# A fetch the watchdog ends must end well before the drip server would have let it
# (SLOW_SECONDS): under half of that, a bound a loaded machine still meets.
UNWATCHED = SLOW_SECONDS / 2


def test_headers_sent_a_byte_at_a_time_hit_the_first_byte_limit(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "FIRST_BYTE_SECONDS", 0.5)
    error, took = _timed_failure(f"{allow_web.base}/header-drip")
    assert "nothing of the file arrived within 0.5 seconds" in error.message and "10 minutes" in error.hint
    assert 0.5 <= took < UNWATCHED, took


def test_chunk_sizes_sent_a_byte_at_a_time_hit_the_speed_floor(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "SPEED_WINDOW_SECONDS", 0.5)
    error, took = _timed_failure(f"{allow_web.base}/chunked-drip")
    assert "under 50 kB a second over 0.5 seconds" in error.message
    assert 0.5 <= took < UNWATCHED, took


def test_a_slow_body_hits_the_speed_floor(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "SPEED_WINDOW_SECONDS", 0.5)
    error, took = _timed_failure(f"{allow_web.base}/slow")  # 20 bytes a second
    assert "under 50 kB a second" in error.message
    assert took < UNWATCHED, took


def test_a_download_fast_enough_still_ends_at_the_longest_time(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "MIN_BYTES_PER_SECOND", 1)
    monkeypatch.setattr(fetching, "LONGEST_SECONDS", 0.6)
    error, took = _timed_failure(f"{allow_web.base}/slow")
    assert "the most a download may take" in error.message
    assert 0.6 <= took < UNWATCHED, took


def test_a_stop_during_a_drip_ends_the_fetch_promptly(allow_web):
    started = time.monotonic()
    with pytest.raises(fetching.FetchStopped):
        fetch(f"{allow_web.base}/header-drip", should_stop=lambda: time.monotonic() - started > 0.3)
    assert time.monotonic() - started < UNWATCHED


def test_a_slow_name_lookup_is_under_the_first_byte_limit(allow_web, monkeypatch):
    monkeypatch.setattr(fetching, "FIRST_BYTE_SECONDS", 0.3)
    monkeypatch.setattr(fetching, "_lookup", lambda host, port: time.sleep(3) or ["127.0.0.1"])
    error, took = _timed_failure(f"http://slow-name.invalid:{allow_web.port}/hello.txt")
    assert "looking up the name slow-name.invalid took longer than 0.3 seconds" in error.message
    assert took < 3 / 2  # the lookup stand-in sleeps 3 s


def test_a_redirect_from_https_down_to_http_is_refused(monkeypatch):
    # The fixture speaks plain http, so the connection is stood in for: an https address
    # answering with a redirect to an http one.
    class Redirect:
        status, reason = 302, "Found"

        def getheader(self, name, default=None):
            return "http://example.org/plain" if name == "Location" else default

    class Connection:
        def close(self):
            pass

    monkeypatch.setattr(fetching, "_lookup", lambda host, port: ["93.184.215.14"])
    monkeypatch.setattr(fetching, "_open", lambda target, watchdog: (Connection(), Redirect()))
    with pytest.raises(LabError) as caught:
        fetch("https://example.org/")
    assert "redirected from https to http://example.org/plain" in caught.value.message


def test_other_failures_name_the_address_and_the_reason(allow_web):
    for path, says in [("/missing", "answered 404 Not Found"), ("/gzip", "compressed (gzip)")]:
        with pytest.raises(LabError) as caught:
            fetch(allow_web.base + path)
        assert caught.value.code == "fetch_failed"
        assert caught.value.message.startswith(f"Could not fetch {allow_web.base}{path}: ") and says in caught.value.message
    closed = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler([], 0))
    port = closed.server_address[1]
    closed.server_close()  # nothing listens there now
    fetching.ALLOWED_PRIVATE_ENDPOINTS.add(("127.0.0.1", port))
    with pytest.raises(LabError) as caught:
        fetch(f"http://127.0.0.1:{port}/")
    assert "could not connect to 127.0.0.1" in caught.value.message


# ---------------------------------------------------------------- datasets from web addresses


class Recorder:
    """A bus that keeps what is published.

    A build marks its dataset ready or failed on disk a moment before it publishes
    `dataset.ready` or `dataset.failed`, so a test that has seen the status change
    waits for that last event with `wait_finished` before reading `events`.
    """

    FINAL = ("dataset.ready", "dataset.failed")

    def __init__(self) -> None:
        self.events: list[dict] = []
        self._finished = threading.Event()

    def publish(self, event: dict) -> None:
        self.events.append(event)
        if event.get("type") in self.FINAL:
            self._finished.set()

    def wait_finished(self, timeout: float = 10.0) -> dict:
        """The build's last event, once it has been published."""
        assert self._finished.wait(timeout), "the build published neither dataset.ready nor dataset.failed"
        return self.events[-1]


def wait_built(data_dir, dataset_id: str, timeout: float = 10.0) -> store.DatasetInfo:
    deadline = time.monotonic() + timeout
    while (info := store.read_dataset(data_dir, dataset_id)).status == "building":
        assert time.monotonic() < deadline, "the dataset did not finish building"
        time.sleep(0.02)
    return info


def test_a_dataset_from_an_address_builds_in_the_background(lab, allow_web):
    bus = Recorder()
    url = f"{allow_web.base}/page.html"
    made = store.create_dataset(lab.data_dir, "web", sources=[sources.UrlSource(type="url", url=url)], bus=bus)
    assert made.status == "building" and made.sources == [{"type": "url", "label": url, "files": 0, "chars": 0}]
    info = wait_built(lab.data_dir, made.id)
    assert info.status == "ready", info.error
    [source] = info.sources
    assert source["type"] == "url" and source["label"] == url and source["url"] == url
    assert source["files"] == 1 and source["chars"] == len(html_to_text(PAGE))
    assert source["content_type"] == "text/html" and datetime.fromisoformat(source["fetched_at"])
    train = store.load_split(lab.data_dir, made.id, "train") + store.load_split(lab.data_dir, made.id, "val")
    assert "<" not in train and "script text" not in train and "A heading" in train
    # The download is kept with the dataset, as it came.
    assert (lab.data_dir / "datasets" / made.id / "sources" / "1-page.html").read_bytes() == PAGE.encode()
    assert bus.wait_finished()["type"] == "dataset.ready"
    kinds = [event["type"] for event in bus.events]
    assert kinds[-1] == "dataset.ready" and "dataset.progress" in kinds
    downloads = [event for event in bus.events if event["type"] == "dataset.progress" and event["stage"] == "download"]
    assert downloads[-1] == {
        "type": "dataset.progress", "dataset_id": made.id, "stage": "download", "source": 0, "label": url,
        "done": len(PAGE.encode()), "total": len(PAGE.encode()),
    }  # fmt: skip
    reads = [event for event in bus.events if event["type"] == "dataset.progress" and event["stage"] == "read"]
    assert reads == [{"type": "dataset.progress", "dataset_id": made.id, "stage": "read", "label": url, "done": 1, "total": 1}]
    # What was asked for is kept only until the dataset is ready.
    assert not (lab.data_dir / "datasets" / made.id / "request.json").exists()


def test_the_route_answers_at_once_and_lists_the_dataset_as_building(lab, allow_web, monkeypatch):
    # The fetch cannot end before this limit, so an answer inside it did not wait for the fetch.
    # The limit leaves room for a slow shared runner (a fixed half second failed there at 0.53 s).
    limit = 3.0
    monkeypatch.setattr(fetching, "LONGEST_SECONDS", limit)
    started = time.monotonic()
    r = lab.client.post("/api/datasets", json={"name": "slow", "sources": [{"type": "url", "url": f"{allow_web.base}/slow"}]})
    assert r.status_code == 200 and r.json()["status"] == "building"
    assert time.monotonic() - started < limit
    assert lab.client.get("/api/datasets").json()[0]["status"] == "building"
    # Nothing can use it until it is ready.
    r = lab.client.post("/api/tokenisers", json={"dataset_id": r.json()["id"], "type": "char"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "dataset_not_ready"


def test_a_failed_download_fails_the_dataset_with_the_reason(lab, allow_web):
    bus = Recorder()
    url = f"{allow_web.base}/missing"
    made = store.create_dataset(lab.data_dir, "web", sources=[sources.UrlSource(type="url", url=url)], bus=bus)
    info = wait_built(lab.data_dir, made.id)
    assert info.status == "failed" and info.error["code"] == "fetch_failed"
    assert url in info.error["message"] and "404" in info.error["message"]
    assert bus.wait_finished() == {"type": "dataset.failed", "dataset_id": made.id}
    with pytest.raises(LabError) as caught:
        store.get_dataset(lab.data_dir, made.id)
    assert caught.value.code == "dataset_not_ready" and caught.value.status == 409
    # Nothing half-made is left; what was asked for is kept, so it can be retried.
    assert sorted(path.name for path in (lab.data_dir / "datasets" / made.id).iterdir()) == ["info.json", "request.json"]
    assert [path.name for path in (lab.data_dir / "datasets").iterdir()] == [made.id]


def test_a_public_text_is_fetched_with_its_licence_recorded(lab, allow_web, monkeypatch):
    entry = {**sources.PUBLIC_TEXTS[0], "url": f"{allow_web.base}/hello.txt"}
    monkeypatch.setattr(sources, "PUBLIC_TEXTS", [entry])
    r = lab.client.post("/api/datasets", json={"name": "p", "sources": [{"type": "public", "id": entry["id"]}]})
    info = wait_built(lab.data_dir, r.json()["id"])
    [source] = info.sources
    assert (source["type"], source["label"], source["licence"], source["url"]) == (
        "public",
        entry["title"],
        entry["licence"],
        entry["url"],
    )
    r = lab.client.post("/api/datasets", json={"name": "p", "sources": [{"type": "public", "id": "nope"}]})
    assert r.json()["error"]["code"] == "public_text_not_found"


def test_the_public_texts_are_listed_without_fetching_anything(lab, web):
    before = len(web.requests)
    texts = lab.client.get("/api/datasets/public-texts").json()
    assert 3 <= len(texts) <= 8 and len({entry["id"] for entry in texts}) == len(texts)
    for entry in texts:
        assert set(entry) == {"id", "title", "about", "url", "bytes", "licence", "source", "sha256", "needs_download"}
        assert entry["url"].startswith("https://") and entry["licence"]
        # One over 50 MB comes through a download, checked against the checksum its publisher gives.
        assert entry["needs_download"] == (entry["bytes"] > sources.MAX_BYTES)
        assert not entry["needs_download"] or len(entry["sha256"]) == 64
        check_url(entry["url"], resolve=False)
    assert len(web.requests) == before


def test_stopping_the_lab_interrupts_a_download(lab, allow_web, monkeypatch):
    made = store.create_dataset(lab.data_dir, "slow", sources=[sources.UrlSource(type="url", url=f"{allow_web.base}/slow")])
    time.sleep(0.2)
    started = time.monotonic()
    store.stop_building(lab.data_dir)
    assert time.monotonic() - started < 1.0
    info = store.read_dataset(lab.data_dir, made.id)
    assert info.status == "failed" and info.error["code"] == "dataset_interrupted"


def test_a_dataset_left_building_is_marked_interrupted_at_start_up(lab):
    made = store.create_dataset(lab.data_dir, "s", None)
    path = lab.data_dir / "datasets" / made.id / "info.json"
    path.write_text(path.read_text().replace('"status": "ready"', '"status": "building"'))
    (lab.data_dir / "datasets" / ".staging-0123456789ab").mkdir()
    create_app(lab.data_dir, allowed_hosts=["testserver"])
    info = store.read_dataset(lab.data_dir, made.id)
    assert info.status == "failed" and info.error["code"] == "dataset_interrupted"
    assert not (lab.data_dir / "datasets" / ".staging-0123456789ab").exists()


def test_an_https_certificate_that_cannot_be_checked_is_refused(allow_web, tmp_path):
    import shutil
    import ssl
    import subprocess

    if shutil.which("openssl") is None:
        pytest.skip("openssl is needed to make a certificate for the test")
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )  # fmt: skip
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler([], 0))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    fetching.ALLOWED_PRIVATE_ENDPOINTS.add(("127.0.0.1", port))
    try:
        with pytest.raises(LabError) as caught:
            fetch(f"https://127.0.0.1:{port}/hello.txt")
        assert "certificate could not be checked" in caught.value.message
    finally:
        server.shutdown()
        server.server_close()


def test_pasted_text_is_limited_by_its_bytes_not_its_characters(monkeypatch):
    from pydantic import ValidationError

    monkeypatch.setattr(sources, "MAX_BYTES", 10)
    sources.TextSource(type="text", title="t", text="é" * 5)  # 10 bytes
    with pytest.raises(ValidationError, match="larger than the limit"):
        sources.TextSource(type="text", title="t", text="é" * 6)  # 6 characters, 12 bytes


def test_a_stop_during_a_stalled_tls_handshake_ends_promptly(allow_web):
    """A server that accepts the connection and never answers the handshake: without the
    watchdog holding the TLS socket, the fetch would wait for the first-byte limit."""
    import socket

    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    held: list[socket.socket] = []
    threading.Thread(target=lambda: held.append(listener.accept()[0]), daemon=True).start()
    fetching.ALLOWED_PRIVATE_ENDPOINTS.add(("127.0.0.1", port))
    started = time.monotonic()
    try:
        with pytest.raises(fetching.FetchStopped):
            fetch(f"https://127.0.0.1:{port}/", should_stop=lambda: time.monotonic() - started > 0.3)
        assert time.monotonic() - started < fetching.FIRST_BYTE_SECONDS / 2
    finally:
        for sock in held:
            sock.close()
        listener.close()


def test_upload_expiry_boundary_and_passive_reads_preserve_saved_data(lab, tmp_path):
    """Expiry is a startup action, not a side effect of viewing saved records."""
    text = b"A radio note for practice. " * 30
    uploaded = upload(lab.client, "boundary.txt", text).json()["id"]
    made = lab.client.post("/api/datasets", json={"name": "Kept notes", "sources": [
        {"type": "upload", "id": uploaded},
    ]})
    assert made.status_code == 200, made.text
    dataset_id = made.json()["id"]
    directory = lab.data_dir / "datasets" / dataset_id
    before = {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    assert before
    now = datetime.now(UTC).replace(microsecond=0)
    set_last_used(lab.data_dir, uploaded, now - timedelta(hours=24))
    assert uploads.clear_stale_uploads(lab.data_dir, now=now) == []
    # Make this item expired, then prove passive reads do not clean or refresh it.
    set_last_used(lab.data_dir, uploaded, now - timedelta(hours=25))
    original_info = (lab.data_dir / "uploads" / uploaded / ".upload.json").read_bytes()
    for route in ["/api/storage", "/api/system", f"/api/datasets/{dataset_id}"]:
        assert lab.client.get(route).status_code == 200
    uploads.get_upload(lab.data_dir, uploaded)
    assert (lab.data_dir / "uploads" / uploaded / ".upload.json").read_bytes() == original_info
    outside = tmp_path / "unowned"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("keep")
    (lab.data_dir / "uploads" / "abcdef012345").symlink_to(outside, target_is_directory=True)
    foreign = lab.data_dir / "uploads" / "foreign-files"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("keep")
    assert uploads.clear_stale_uploads(lab.data_dir, now=now) == [uploaded]
    assert marker.read_text() == "keep"
    assert (foreign / "keep.txt").read_text() == "keep"
    assert {str(p.relative_to(directory)): p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before
    assert lab.client.get(f"/api/datasets/{dataset_id}").status_code == 200
