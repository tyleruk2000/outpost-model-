"""Downloads: the fetcher's streaming mode, the download manager and its routes.

Nothing here reaches the internet. Files are served by a small HTTP server on this
machine (`site`), which can cut a connection part way through a body, refuse ranges,
change a file's ETag between attempts, send slowly, stall, and state a size that is
wrong. It is on 127.0.0.1, which the fetcher refuses, so its address is added to the
fetcher's test-only `ALLOWED_PRIVATE_ENDPOINTS`. Time rules and waits are made short.
"""

import hashlib
import http.server
import re
import socket
import threading
import time
from dataclasses import dataclass, field

import pytest

from modellab.datasets import fetch as fe
from modellab.downloads import service as dl
from modellab.downloads.plan import QueueItem, forecast_queue
from modellab.errors import LabError
from shared_deletion import delete_item

# ---------------------------------------------------------------- the fixture site


@dataclass
class Served:
    """How the site serves one file."""

    data: bytes
    etag: str | None = '"v1"'
    ranges: bool = True  # honour Range
    if_range: bool = True  # honour If-Range (send the whole file when it names another version)
    drops: list[int] = field(default_factory=list)  # for each of the next requests, cut it after this many body bytes
    rate: float | None = None  # bytes a second
    length: int | None = None  # the Content-Length to claim, if not the true one
    no_length: bool = False  # say no length: the end is when the connection closes
    stall_after: int | None = None  # stop sending after this many body bytes, and hold the connection
    status: int | None = None  # answer with this status instead
    then: "Served | None" = None  # what the file becomes once a connection has been cut (changed at its source)


@dataclass
class Site:
    base: str
    port: int
    files: dict[str, Served]
    requests: list[dict]

    def url(self, name: str) -> str:
        return f"{self.base}/{name}"


def _handler(files: dict[str, Served], requests: list[dict]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            name = self.path.lstrip("/")
            requests.append({"path": self.path, "range": self.headers.get("Range"), "if_range": self.headers.get("If-Range")})
            if name.startswith("to/"):
                self.send_response(302)
                self.send_header("Location", "/" + name.removeprefix("to/"))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if name == "to-private":
                self.send_response(302)
                self.send_header("Location", "http://10.1.2.3/file")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            served = files.get(name)
            if served is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if served.status is not None:
                self.send_response(served.status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data, start = served.data, 0
            wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
            validator = self.headers.get("If-Range")
            fresh = validator is not None and served.if_range and validator != served.etag
            if wanted and served.ranges and not fresh:
                start = int(wanted.group(1))
                if start >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(int(wanted.group(2)), len(data) - 1) if wanted.group(2) else len(data) - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                data = data[: end + 1]
            else:
                self.send_response(200)
            body = data[start:]
            if not served.no_length:
                self.send_header("Content-Length", str(served.length if served.length is not None else len(body)))
            if served.etag:
                self.send_header("ETag", served.etag)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            drop = served.drops.pop(0) if served.drops else None
            sent = 0
            try:
                while sent < len(body):
                    piece = body[sent : sent + 16384]
                    if drop is not None and sent + len(piece) >= drop:
                        self.wfile.write(piece[: max(0, drop - sent)])
                        self.wfile.flush()
                        if served.then is not None:
                            files[name] = served.then
                        self.connection.shutdown(socket.SHUT_RDWR)
                        return
                    if served.stall_after is not None and sent >= served.stall_after:
                        time.sleep(3)
                        return
                    self.wfile.write(piece)
                    self.wfile.flush()
                    sent += len(piece)
                    if served.rate:
                        time.sleep(len(piece) / served.rate)
            except OSError:
                pass

    return Handler


@pytest.fixture(scope="module")
def _server():
    files: dict[str, Served] = {}
    requests: list[dict] = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(files, requests))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    yield Site(base=f"http://127.0.0.1:{port}", port=port, files=files, requests=requests)
    server.shutdown()
    server.server_close()


@pytest.fixture
def site(_server, monkeypatch):
    _server.files.clear()
    _server.requests.clear()
    monkeypatch.setattr(fe, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", _server.port)})
    return _server


def payload(size: int, seed: int = 0) -> bytes:
    """`size` bytes that differ from place to place, so a misplaced range shows."""
    block = hashlib.sha256(str(seed).encode()).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(block + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:size])


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """No test here may reach the internet: the fetcher's name lookups fail (the local
    fixtures are addressed as 127.0.0.1, which needs none)."""
    import socket

    from modellab.datasets import fetch

    def refuse(host: str, port: int) -> list[str]:
        raise socket.gaierror(f"the tests do not look up {host}")

    monkeypatch.setattr(fetch, "_lookup", refuse)


FAST = fe.TimeRules(first_byte_seconds=2.0, min_bytes_per_second=1_000, speed_window_seconds=0.4, longest_seconds=None)


# ---------------------------------------------------------------- the fetcher's streaming mode


def test_a_stream_asks_for_the_rest_of_a_file_with_range_and_if_range(site):
    site.files["f.bin"] = Served(payload(100_000))
    with fe.open_stream(site.url("f.bin"), {"Range": "bytes=40000-", "If-Range": '"v1"'}, FAST) as answer:
        assert answer.status == 206
        assert answer.headers["content-range"] == "bytes 40000-99999/100000"
        body = b"".join(answer.chunks())
    assert body == site.files["f.bin"].data[40000:]
    assert site.requests[-1]["range"] == "bytes=40000-" and site.requests[-1]["if_range"] == '"v1"'


def test_a_stream_checks_every_redirect_as_a_fetch_does(site):
    site.files["f.bin"] = Served(b"x" * 10)
    with fe.open_stream(site.url("to/f.bin"), rules=FAST) as answer:
        assert answer.final_url == site.url("f.bin") and b"".join(answer.chunks()) == b"x" * 10
    with pytest.raises(LabError) as caught, fe.open_stream(site.url("to-private"), rules=FAST):
        pass
    assert "10.1.2.3, which is not a public internet address" in caught.value.message
    assert caught.value.retryable is False


def test_a_stream_gives_every_answer_to_the_caller(site):
    with fe.open_stream(site.url("missing"), rules=FAST) as answer:
        assert answer.status == 404


def test_a_stalled_stream_is_ended_as_something_to_try_again(site):
    site.files["f.bin"] = Served(payload(200_000), stall_after=32768)
    started = time.monotonic()
    with pytest.raises(LabError) as caught, fe.open_stream(site.url("f.bin"), rules=FAST) as answer:
        for _ in answer.chunks():
            pass
    assert "under 1 kB a second over 0.4 seconds" in caught.value.message
    assert caught.value.retryable is True and time.monotonic() - started < 2.5


def test_waiting_on_a_speed_limit_is_not_a_stall(site):
    site.files["f.bin"] = Served(payload(40000))
    strict = fe.TimeRules(first_byte_seconds=2.0, min_bytes_per_second=10_000_000, speed_window_seconds=0.2, longest_seconds=None)
    received = bytearray()
    with fe.open_stream(site.url("f.bin"), rules=strict) as answer:
        for chunk in answer.chunks():
            received += chunk
            with answer.held():
                time.sleep(0.25)  # longer than the window, at a speed far under the floor
    assert bytes(received) == site.files["f.bin"].data


def test_a_stream_can_be_stopped(site):
    site.files["f.bin"] = Served(payload(400_000), rate=100_000)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    with pytest.raises(fe.FetchStopped), fe.open_stream(site.url("f.bin"), rules=FAST, should_stop=stop.is_set) as answer:
        for _ in answer.chunks():
            pass


def test_a_fetch_still_refuses_what_it_cannot_hold_and_says_how_large(site, monkeypatch):
    monkeypatch.setattr(fe, "MAX_BYTES", 1000)
    site.files["f.bin"] = Served(payload(5000))
    with pytest.raises(fe.TooLarge) as caught:
        fe.fetch(site.url("f.bin"))
    assert caught.value.size == 5000 and "larger than the limit" in caught.value.message


# ---------------------------------------------------------------- the download manager


FAST_OPTIONS = {"rules": FAST, "backoff_first": 0.05, "backoff_longest": 0.2, "reserve_bytes": 0, "free_bytes": lambda path: 10**12}


@pytest.fixture
def manager(tmp_path):
    """A download manager on a temporary data folder, with short waits; closed after."""
    made = []

    def make(**options):
        service = dl.open_service(tmp_path / "data", None, **{**FAST_OPTIONS, **options})
        service.start_scheduler()
        made.append(service)
        return service

    yield make
    for service in made:
        service.close()
    dl.close_service(tmp_path / "data")


def settle(service, download_id: str, states=("completed", "needs_attention", "cancelled"), timeout: float = 10.0) -> dict:
    """Wait for the download to reach one of `states`; returns it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = service.get(download_id)
        if found["state"] in states:
            return found
        time.sleep(0.02)
    raise AssertionError(f"still {service.get(download_id)['state']} after {timeout} s")


def until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.02)


def stopped(service, download_id: str) -> bool:
    """True once the download's transfer has wound down (read under the manager's lock,
    which the transfer holds while it says how it ended)."""
    with service._lock:
        return download_id not in service._workers


def on_disk(service, dto: dict) -> bytes:
    return (service.data_dir / dto["file_path"]).read_bytes()


def test_a_download_resumes_after_the_connection_is_cut_and_the_file_is_whole(site, manager):
    data = payload(300_000)
    site.files["f.bin"] = Served(data, drops=[100_000, 50_000])  # body bytes of each request
    service = manager()
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    done = settle(service, started["id"])
    assert done["state"] == "completed" and on_disk(service, done) == data
    assert not (service.data_dir / (done["file_path"] + ".part")).exists()
    ranges = [request["range"] for request in site.requests]
    assert ranges[0] is None and ranges[1] == "bytes=100000-" and ranges[2] == "bytes=150000-"
    assert all(request["if_range"] == '"v1"' for request in site.requests[1:])
    detail = service.detail(started["id"])
    assert detail["integrity"]["verified"] is True and detail["integrity"]["size_ok"] is True
    states = [event["state"] for event in detail["events"]]
    assert states[:2] == ["queued", "running"] and states[-2:] == ["verifying", "completed"]
    assert any("connection closed before the file was complete" in event.get("detail", "") for event in detail["events"])


def test_a_server_that_will_not_resume_starts_again_and_says_so(site, manager):
    data = payload(200_000)
    site.files["f.bin"] = Served(data, ranges=False, drops=[80_000])
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data))["id"])
    assert done["state"] == "completed" and on_disk(service, done) == data
    notes = [event.get("detail", "") for event in service.detail(done["id"])["events"]]
    assert any("would not continue from where the download stopped" in note for note in notes)


def test_a_file_whose_validator_changed_is_started_again_not_resumed(site, manager):
    old, new = payload(200_000, 1), payload(200_000, 2)
    # Changed at its source between the first attempt and the second.
    site.files["f.bin"] = Served(old, drops=[60_000], then=Served(new, etag='"v2"'))
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=200_000)["id"])
    assert on_disk(service, done) == new  # none of the old file's first part is kept
    notes = [event.get("detail", "") for event in service.detail(done["id"])["events"]]
    assert any("changed at its source" in note and "ETag" in note for note in notes)


def test_a_tail_of_a_changed_file_is_refused_even_when_the_server_ignores_if_range(site, manager):
    old, new = payload(200_000, 3), payload(200_000, 4)
    site.files["f.bin"] = Served(old, drops=[60_000], then=Served(new, etag='"v2"', if_range=False))
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=200_000)["id"])
    assert on_disk(service, done) == new
    assert any(request["range"] is None for request in site.requests[1:])  # asked again from the start


def test_a_wrong_checksum_is_fetched_once_more_then_fails_keeping_nothing(site, manager):
    data = payload(50_000)
    site.files["f.bin"] = Served(data)
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data), sha256="0" * 64)["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "checksum_mismatch"
    assert "twice" in done["error"]["message"]
    assert len(site.requests) == 2
    assert not list((service.data_dir / done["file_path"]).parent.iterdir())  # no .part, no file


def test_a_server_stating_another_size_is_refused_and_nothing_kept(site, manager):
    site.files["f.bin"] = Served(payload(50_000))
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=60_000)["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "size_changed"
    assert "50,000 bytes, not the 60,000" in done["error"]["message"]
    assert not list((service.data_dir / done["file_path"]).parent.iterdir())


def test_a_file_with_no_stated_length_is_held_to_the_size_expected(site, manager):
    site.files["big.bin"] = Served(payload(50_000), no_length=True)
    site.files["small.bin"] = Served(payload(30_000), no_length=True)
    service = manager()
    larger = settle(service, service.start(site.url("big.bin"), "A file", "big.bin", expected_bytes=40_000)["id"])
    assert larger["error"]["code"] == "size_changed" and "More than the 40,000 bytes" in larger["error"]["message"]
    smaller = settle(service, service.start(site.url("small.bin"), "A file", "small.bin", expected_bytes=40_000)["id"])
    assert smaller["error"]["code"] == "size_mismatch" and "30,000 bytes, not the 40,000 expected, twice" in smaller["error"]["message"]
    for done in (larger, smaller):
        assert not list((service.data_dir / done["file_path"]).parent.iterdir())


def test_a_server_claiming_a_length_and_sending_less_is_continued(site, manager):
    data = payload(120_000)
    site.files["f.bin"] = Served(data, drops=[30_000])
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin")["id"])  # no size known beforehand
    assert done["state"] == "completed" and on_disk(service, done) == data and done["total_bytes"] == len(data)


def test_pause_keeps_the_part_and_resume_carries_on(site, manager):
    data = payload(400_000)
    site.files["f.bin"] = Served(data, rate=400_000)
    service = manager()
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data))
    until(lambda: service.get(started["id"])["received_bytes"] > 50_000)
    assert service.pause(started["id"])["state"] == "paused"
    until(lambda: stopped(service, started["id"]))
    held = (service.data_dir / (started["file_path"] + ".part")).stat().st_size
    assert 0 < held < len(data)
    time.sleep(0.2)
    assert service.get(started["id"])["state"] == "paused"  # stays paused
    site.files["f.bin"].rate = None
    service.resume(started["id"])
    done = settle(service, started["id"])
    assert on_disk(service, done) == data and site.requests[-1]["range"] == f"bytes={held}-"


def test_cancel_removes_the_part_file(site, manager):
    site.files["f.bin"] = Served(payload(400_000), rate=300_000)
    service = manager()
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=400_000)
    until(lambda: service.get(started["id"])["received_bytes"] > 30_000)
    assert service.cancel(started["id"])["state"] == "cancelled"
    until(lambda: stopped(service, started["id"]))
    assert not (service.data_dir / (started["file_path"] + ".part")).exists()
    with pytest.raises(LabError) as caught:
        service.pause(started["id"])
    assert caught.value.status == 409
    service.remove(started["id"])
    assert service.lists()["history_total"] == 0


def test_the_speed_limit_holds_loosely(site, manager):
    data = payload(300_000)
    site.files["f.bin"] = Served(data)
    service = manager()
    service.update_settings({"rate_limit_bytes_per_second": 400_000})
    began = time.monotonic()
    done = settle(service, service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data))["id"])
    took = time.monotonic() - began
    # 300 kB at 400 kB/s is 0.75 s, less the quarter second's burst allowed.
    assert done["state"] == "completed" and took >= 0.4
    assert service.plan()["rate_limit_bytes_per_second"] == 400_000


def test_no_more_run_at_once_than_allowed(site, manager):
    for name in ("a", "b", "c"):
        site.files[name] = Served(payload(60_000), rate=200_000)
    service = manager()
    service.update_settings({"concurrency": 1})
    ids = [service.start(site.url(name), name, name, expected_bytes=60_000)["id"] for name in ("a", "b", "c")]
    most = 0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        states = [service.get(download_id)["state"] for download_id in ids]
        most = max(most, sum(state in ("running", "verifying") for state in states))
        if all(state == "completed" for state in states):
            break
        time.sleep(0.01)
    assert most == 1 and all(service.get(download_id)["state"] == "completed" for download_id in ids)
    # In the order they were started.
    assert [request["path"] for request in site.requests] == ["/a", "/b", "/c"]


def test_pause_all_and_resume_all(site, manager):
    for name in ("a", "b"):
        site.files[name] = Served(payload(200_000), rate=200_000)
    service = manager()
    ids = [service.start(site.url(name), name, name, expected_bytes=200_000)["id"] for name in ("a", "b")]
    until(lambda: any(service.get(i)["state"] == "running" for i in ids))
    assert service.pause_all() == 2
    assert {service.get(i)["state"] for i in ids} == {"paused"}
    for name in ("a", "b"):
        site.files[name].rate = None
    assert service.resume_all() == 2
    assert all(settle(service, i)["state"] == "completed" for i in ids)


def test_a_download_survives_a_restart_of_the_lab(site, manager):
    data = payload(400_000)
    site.files["f.bin"] = Served(data, rate=500_000)
    first = manager()
    started = first.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data))
    until(lambda: first.get(started["id"])["received_bytes"] > 60_000)
    first.close()  # the lab stops mid-transfer
    assert first.get(started["id"])["state"] == "running"  # as left on disk
    site.files["f.bin"].rate = None
    second = manager()  # the lab starts again: it reads the record and carries on
    done = settle(second, started["id"])
    assert done["state"] == "completed" and on_disk(second, done) == data
    assert site.requests[-1]["range"] is not None
    assert any(event.get("detail") == "Resuming after the lab restarted." for event in second.detail(started["id"])["events"])


def test_a_paused_download_stays_paused_across_a_restart(site, manager):
    site.files["f.bin"] = Served(payload(400_000), rate=300_000)
    first = manager()
    started = first.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=400_000)
    until(lambda: first.get(started["id"])["received_bytes"] > 30_000)
    first.pause(started["id"])
    first.close()
    count = len(site.requests)
    second = manager()
    time.sleep(0.3)
    assert second.get(started["id"])["state"] == "paused" and len(site.requests) == count


def test_a_part_file_that_disagrees_with_the_record_is_trusted_by_its_size(site, manager, tmp_path):
    data = payload(300_000)
    site.files["f.bin"] = Served(data, rate=300_000)
    first = manager()
    started = first.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data))
    until(lambda: first.get(started["id"])["received_bytes"] > 50_000)
    first.pause(started["id"])
    first.close()
    part = first.data_dir / (started["file_path"] + ".part")
    with open(part, "r+b") as file:
        file.truncate(20_000)  # less than recorded: a crash before the last write reached the disk
    site.files["f.bin"].rate = None
    second = manager()
    second.resume(started["id"])
    done = settle(second, started["id"])
    assert on_disk(second, done) == data and site.requests[-1]["range"] == "bytes=20000-"
    assert any("trusted" in event.get("detail", "") or "carries on from what it holds" in event.get("detail", "")
               for event in second.detail(started["id"])["events"])  # fmt: skip


def test_a_file_put_in_place_just_before_a_crash_is_checked_not_fetched_again(site, manager, tmp_path):
    data = payload(50_000)
    site.files["f.bin"] = Served(data)
    first = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)  # its queue is never started
    made = first.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (first.data_dir / made["file_path"]).write_bytes(data)  # renamed into place; the record not yet saying so
    second = manager()
    done = settle(second, made["id"])
    assert done["state"] == "completed" and site.requests == []
    assert any("already in place" in event.get("detail", "") for event in second.detail(made["id"])["events"])


def test_too_little_free_disk_is_refused_with_the_numbers(site, manager):
    service = manager(reserve_bytes=1_000_000_000, free_bytes=lambda path: 1_500_000_000)
    with pytest.raises(LabError) as caught:
        service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=800_000_000)
    assert caught.value.code == "disk_low" and caught.value.status == 507
    assert "800 MB more" in caught.value.message and "1.5 GB free" in caught.value.message and "1.0 GB" in caught.value.message


def test_running_low_on_disk_mid_transfer_stops_it_needing_attention(site, manager, monkeypatch):
    from modellab.downloads import fetcher

    monkeypatch.setattr(fetcher, "DISK_CHECK_BYTES", 50_000)
    free = {"bytes": 10**12}
    site.files["f.bin"] = Served(payload(400_000), rate=400_000)
    service = manager(reserve_bytes=1000, free_bytes=lambda path: free["bytes"])
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=400_000)
    until(lambda: service.get(started["id"])["received_bytes"] > 20_000)
    free["bytes"] = 500  # something else filled the disk
    done = settle(service, started["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "disk_low"
    assert "nearly full" in done["error"]["message"]
    assert (service.data_dir / (started["file_path"] + ".part")).stat().st_size > 0  # kept
    free["bytes"] = 10**12
    site.files["f.bin"].rate = None
    service.retry(started["id"])
    assert settle(service, started["id"])["state"] == "completed"


def test_failures_are_retried_with_backoff_then_need_attention_until_retried(site, manager):
    site.files["f.bin"] = Served(payload(10_000), status=503)
    service = manager(attempts=3)
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=10_000)
    done = settle(service, started["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "gave_up"
    assert len(site.requests) == 3 and "HTTP 503" in done["error"]["message"]
    site.files["f.bin"].status = None
    service.retry(started["id"])
    assert settle(service, started["id"])["state"] == "completed"


def test_a_file_that_has_gone_needs_attention_at_once(site, manager):
    service = manager()
    done = settle(service, service.start(site.url("gone.bin"), "A file", "gone.bin")["id"])
    assert done["error"]["code"] == "not_found" and len(site.requests) == 1


def test_the_speed_history_and_plan(site, manager):
    data = payload(300_000)
    site.files["f.bin"] = Served(data, rate=150_000)
    site.files["g.bin"] = Served(data)
    service = manager()
    service.update_settings({"concurrency": 1})
    first = service.start(site.url("f.bin"), "First", "f.bin", expected_bytes=len(data))
    second = service.start(site.url("g.bin"), "Second", "g.bin", expected_bytes=len(data))
    until(lambda: service.get(first["id"])["bytes_per_second"])
    plan = service.plan()
    assert [item["id"] for item in plan["queue"]] == [first["id"], second["id"]]
    assert plan["counts"]["active"] == 1 and plan["counts"]["waiting"] == 1 and plan["basis"] == "measured"
    ahead, behind = plan["queue"]
    assert ahead["starts_in_seconds"] == 0 and behind["starts_in_seconds"] == ahead["finishes_in_seconds"] > 0
    assert plan["finishes_in_seconds"] == behind["finishes_in_seconds"]
    settle(service, first["id"])
    detail = service.detail(first["id"])
    assert detail["speed_history"] and all(point["bytes_per_second"] >= 0 for point in detail["speed_history"])
    assert detail["timing"]["peak_bytes_per_second"] > 0


def test_the_forecast_shares_the_speed_and_cannot_time_what_follows_an_unknown_size():
    items = [QueueItem("a", "active", 100), QueueItem("b", "active", 300), QueueItem("c", "waiting", 100)]
    a, b, c = forecast_queue(items, concurrency=2, bytes_per_second=100)
    # a and b share 100 B/s: a ends at 2 s; then b and c share it: c ends at 4 s, b at 5 s.
    assert (a.finishes_in_seconds, c.starts_in_seconds, c.finishes_in_seconds, b.finishes_in_seconds) == (2, 2, 4, 5)
    blind = forecast_queue([QueueItem("a", "active", None), QueueItem("b", "waiting", 10)], 1, 100)
    assert blind[0].starts_in_seconds == 0 and blind[1].starts_in_seconds is None


def test_a_rate_limiter_spaces_out_what_passes():
    limiter = dl.RateLimiter(100_000)
    waits = [limiter.reserve(25_000) for _ in range(8)]
    assert waits[0] == 0 and waits[-1] == pytest.approx(1.75, abs=0.05)
    limiter.set_limit(None)
    assert limiter.reserve(10**9) == 0


# ---------------------------------------------------------------- the routes


class Recorder:
    """A bus that keeps what is published."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, event: dict) -> None:
        self.events.append(event)


@pytest.fixture
def api(lab, monkeypatch):
    """The lab's app with a download manager of short waits, and what it publishes."""
    recorder = Recorder()
    service = dl.open_service(lab.data_dir, recorder, **FAST_OPTIONS)
    service.start_scheduler()
    lab.app.state.downloads = service
    yield lab, service, recorder
    dl.close_service(lab.data_dir)


def test_the_lists_and_the_controls_over_http(site, api):
    lab, service, recorder = api
    assert lab.client.get("/api/downloads").json() == {"in_progress": [], "needs_attention": [], "history": [], "history_total": 0, "set_aside": []}
    site.files["f.bin"] = Served(payload(300_000), rate=300_000)
    started = service.start(site.url("f.bin"), "A file", "f.bin", expected_bytes=300_000)
    until(lambda: service.get(started["id"])["state"] == "running")
    listed = lab.client.get("/api/downloads").json()
    assert [item["id"] for item in listed["in_progress"]] == [started["id"]]
    paused = lab.client.post(f"/api/downloads/{started['id']}/pause").json()["download"]
    assert paused["state"] == "paused"
    again = lab.client.post(f"/api/downloads/{started['id']}/retry")
    assert again.status_code == 409 and again.json()["error"]["code"] == "download_conflict"
    site.files["f.bin"].rate = None
    assert lab.client.post(f"/api/downloads/{started['id']}/resume").json()["download"]["state"] == "queued"
    settle(service, started["id"])
    listed = lab.client.get("/api/downloads").json()
    assert listed["in_progress"] == [] and [item["id"] for item in listed["history"]] == [started["id"]]
    detail = lab.client.get(f"/api/downloads/{started['id']}").json()
    assert set(detail) >= {"download", "source", "integrity", "destination", "timing", "speed_history", "events", "attempts"}
    assert detail["destination"]["file_path"].startswith("downloads/files/")
    assert lab.client.get("/api/downloads/history?offset=0&limit=5").json()["total"] == 1
    assert lab.client.delete(f"/api/downloads/{started['id']}").json() == {"ok": True}
    assert lab.client.get(f"/api/downloads/{started['id']}").status_code == 404
    kinds = {event["type"] for event in recorder.events}
    assert {"download.updated", "download.removed"} <= kinds
    states = [event["download"]["state"] for event in recorder.events if event["type"] == "download.updated"]
    assert "paused" in states and states[-1] == "completed"


def test_the_settings_over_http(api):
    lab, _, recorder = api
    assert lab.client.get("/api/downloads/settings").json() == {"concurrency": 2, "rate_limit_bytes_per_second": None}
    changed = lab.client.put("/api/downloads/settings", json={"concurrency": 4, "rate_limit_bytes_per_second": 500_000}).json()
    assert changed == {"concurrency": 4, "rate_limit_bytes_per_second": 500_000}
    assert lab.client.put("/api/downloads/settings", json={"rate_limit_bytes_per_second": None}).json()["rate_limit_bytes_per_second"] is None
    assert lab.client.put("/api/downloads/settings", json={"concurrency": 9}).status_code == 422
    assert lab.client.put("/api/downloads/settings", json={"speed": 1}).status_code == 422
    assert lab.client.get("/api/downloads/plan").json()["concurrency"] == 4
    assert recorder.events[-1]["type"] == "downloads.settings"
    # Kept for the next start.
    assert dl.DownloadService(lab.data_dir, **FAST_OPTIONS).settings["concurrency"] == 4


def test_checking_a_size_before_confirming_it(site, api, monkeypatch):
    lab, _, _ = api
    from modellab.downloads import routes

    monkeypatch.setattr(routes, "MAX_BYTES", 100_000)
    site.files["f.bin"] = Served(payload(250_000))
    found = lab.client.post("/api/downloads/check", json={"url": site.url("to/f.bin")}).json()
    assert found["bytes"] == 250_000 and found["resumable"] is True and found["final_url"] == site.url("f.bin")
    assert found["needs_download"] is True and found["fits"] is True and found["over_cap"] is False
    assert site.requests[-1]["range"] == "bytes=0-0"  # the file itself was not downloaded
    site.files["g.bin"] = Served(payload(1000), ranges=False)
    small = lab.client.post("/api/downloads/check", json={"url": site.url("g.bin")}).json()
    assert small["bytes"] == 1000 and small["resumable"] is False and small["needs_download"] is False
    missing = lab.client.post("/api/downloads/check", json={"url": site.url("nothing")})
    assert missing.status_code == 400 and "404" in missing.json()["error"]["message"]
    refused = lab.client.post("/api/downloads/check", json={"url": "http://127.0.0.1:1/x"})
    assert refused.json()["error"]["code"] == "fetch_failed" and "not a public internet address" in refused.json()["error"]["message"]


def test_the_app_has_a_download_manager_that_stops_with_it(tmp_path):
    from fastapi.testclient import TestClient

    from modellab.app import create_app
    from tests.conftest import TEST_HOSTS

    app = create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        assert client.get("/api/downloads/plan").json()["counts"] == {"active": 0, "waiting": 0, "paused": 0, "attention": 0}
        assert app.state.downloads._thread.is_alive()
    assert not app.state.downloads._thread.is_alive()


def test_no_download_thread_is_left_once_the_manager_is_closed(site, manager):
    site.files["f.bin"] = Served(payload(400_000), rate=200_000)
    service = manager()
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=400_000)
    until(lambda: service.get(made["id"])["received_bytes"] > 0)
    # This manager's own threads, not any thread of the same name: another test's
    # manager in the same process must not decide this test.
    threads = [service._thread, service._workers[made["id"]].thread]
    service.close()
    assert not any(thread.is_alive() for thread in threads)


def test_a_closed_manager_is_not_made_again_by_work_that_comes_late(tmp_path):
    """Once the lab has closed a data folder's download manager (it is stopping), work
    that finishes late, such as a dataset build's clean-up, is told downloads are closed:
    no new manager is made, and no queue starts, until the lab opens it again."""
    data = tmp_path / "data"
    first = dl.open_service(data, None, **FAST_OPTIONS)
    first.start_scheduler()
    dl.close_service(data)
    with pytest.raises(LabError) as refused:
        dl.service_for(data)
    assert refused.value.code == "downloads_closed" and refused.value.status == 503
    assert dl.running_service(data) is None and dl.available(data) is None
    again = dl.open_service(data, None, **FAST_OPTIONS)  # the lab starting again
    try:
        assert dl.service_for(data) is again and again._thread.is_alive()
    finally:
        dl.close_service(data)


def test_a_build_that_ends_after_the_lab_stops_leaves_no_download_manager_running(site, api, small_limits, monkeypatch):
    """A build says it is ready before its clean-up has run. If the lab stops in between
    (here held there until it has), the clean-up must not make the folder's download
    manager again, with its queue running, after the lab has closed it."""
    import shutil

    from modellab.datasets import builds

    lab, _, _ = api
    site.files["f.txt"] = Served(story_text(80_000, seed=3))  # large: fetched through a download
    holding, release = threading.Event(), threading.Event()
    held = {}
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kwargs):
        if threading.current_thread().name.startswith("dataset-") and "thread" not in held:
            held["thread"] = threading.current_thread()
            holding.set()
            release.wait(10)
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(builds.shutil, "rmtree", rmtree)
    before = {thread for thread in threading.enumerate() if thread.name == "downloads"}
    source = {"type": "url", "url": site.url("f.txt"), "confirmed_bytes": len(site.files["f.txt"].data)}
    dataset_id = lab.client.post("/api/datasets", json={"name": "late", "sources": [source]}).json()["id"]
    assert holding.wait(20) and made(lab, dataset_id).status == "ready"
    dl.close_service(lab.data_dir)  # the lab stops while the build is still clearing up
    release.set()
    held["thread"].join(10)
    assert not held["thread"].is_alive()
    assert dl.running_service(lab.data_dir) is None
    assert not any(thread.is_alive() for thread in threading.enumerate() if thread.name == "downloads" and thread not in before)


def test_a_downloaded_file_is_moved_into_its_dataset_not_copied(site, api, small_limits):
    """The dataset's folder and the downloads folder are on one file system (both in the
    data folder), so the file is renamed, not copied: the same file, by inode, ends up in
    the dataset. A storage location elsewhere (Task 35) must change this."""
    import os

    lab, service, _ = api
    text = story_text(150_000, seed=21)
    site.files["big.txt"] = Served(text)
    inodes = {}
    real = service.placed

    def placed(download_id, where, how):
        inodes["placed"] = os.stat(where).st_ino
        return real(download_id, where, how)

    service.placed = placed
    real_wait = service.wait

    def wait(download_id, should_stop, on_update=None):
        completed = real_wait(download_id, should_stop, on_update)
        with completed.open() as stream:
            inodes["downloaded"] = os.fstat(stream.fileno()).st_ino
        return completed

    service.wait = wait
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
    assert made(lab, lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"]).status == "ready"
    assert inodes["placed"] == inodes["downloaded"]


@pytest.mark.serial
def test_checking_a_large_file_lets_go_of_pythons_lock_as_it_goes(tmp_path):
    """The checksum is worked out a large block at a time, during which `hashlib` lets go
    of Python's lock, so a training thread is never held up by it.

    Measured so that a busy machine cannot fail it: Python's switch interval is made long
    (0.2 s), so a thread that keeps the lock holds another up for at least that long, and
    one that lets go of it hardly at all. The longest gap between a torch loop's steps is taken
    beside the checksum, and beside a control thread that keeps the lock (plain Python), on
    the same machine at the same moment; the checksum's gap must be far the shorter.
    """
    import sys

    import torch

    from modellab.datasets import fetch as fe_module

    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)  # its queue is never started: nothing is fetched
    record = service._records[service.start("https://example.org/big.bin", "Big", "big.bin")["id"]]
    with service.open_own(record, service.part_path(record), "wb") as file:
        file.truncate(256 * 1024**2)  # sparse: read back as zeros, hashed like any other bytes
    matrix = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))

    def longest_gap(work, seconds: float = 0.6) -> float:
        stop = threading.Event()
        thread = threading.Thread(target=work, args=(stop,))
        previous = sys.getswitchinterval()
        sys.setswitchinterval(0.2)
        worst = 0.0
        try:
            thread.start()
            last = began = time.monotonic()
            while last - began < seconds:
                (matrix @ matrix).sum().item()
                now = time.monotonic()
                worst, last = max(worst, now - last), now
        finally:
            stop.set()
            thread.join()
            sys.setswitchinterval(previous)
        return worst

    def keeps_the_lock(stop: threading.Event) -> None:
        count, deadline = 0, time.monotonic() + 1.0  # ends by itself, however long it held the lock
        while not stop.is_set() and time.monotonic() < deadline:
            count += 1

    def checksums(stop: threading.Event) -> None:
        worker = dl._Worker(stop=stop)
        while not stop.is_set():
            try:
                service._hash(record, worker)
            except fe_module.FetchStopped:
                return

    held = longest_gap(keeps_the_lock)
    hashing = longest_gap(checksums)
    assert held > 0.15, f"the control held the loop up only {held:.3f} s: the measurement cannot tell"
    assert hashing < held / 2, f"the checksum held the loop up {hashing:.3f} s, the control {held:.3f} s"

def story_text(size: int, seed: int = 0) -> bytes:
    """About `size` bytes of plain text in paragraphs, the same for the same seed."""
    import random

    rng = random.Random(seed)
    words = ["the", "cat", "sat", "on", "a", "mat", "and", "dog", "ran", "far", "away", "home", "it's"]
    out = []
    length = 0
    while length < size:
        paragraph = " ".join(rng.choice(words) for _ in range(rng.randint(5, 60))) + ".\n\n"
        out.append(paragraph)
        length += len(paragraph)
    return "".join(out).encode()[:size]


@pytest.fixture
def small_limits(monkeypatch):
    """Files over 60 kB are large (fetched through a download), and a file over 100 kB is
    read a piece at a time: the limits of 50 MB and 64 MiB, scaled down."""
    from modellab.datasets import build_process, sources
    from modellab.downloads import routes

    for module in (sources, fe, build_process, routes):
        monkeypatch.setattr(module, "MAX_BYTES", 60_000)
    monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 100_000)
    monkeypatch.setattr(build_process, "PIECE_BYTES", 16_384)
    monkeypatch.setattr(build_process, "CLEAN_CHARS", 20_000)


def made(lab, dataset_id: str, timeout: float = 20.0):
    from modellab.datasets import store

    until(lambda: store.read_dataset(lab.data_dir, dataset_id).status != "building", timeout)
    return store.read_dataset(lab.data_dir, dataset_id)


def test_a_large_web_file_is_downloaded_once_its_size_is_confirmed(site, api, small_limits):
    from modellab.datasets import store

    lab, service, _ = api
    text = story_text(300_000)
    site.files["big.txt"] = Served(text)
    url = site.url("big.txt")
    unconfirmed = made(lab, lab.client.post("/api/datasets", json={"name": "big", "sources": [{"type": "url", "url": url}]}).json()["id"])
    assert unconfirmed.status == "failed" and unconfirmed.error["code"] == "download_not_confirmed"
    size = lab.client.post("/api/downloads/check", json={"url": url}).json()
    assert size["bytes"] == len(text) and size["needs_download"] is True
    site.files["big.txt"].drops = [120_000]  # cut once part way: the download carries on
    source = {"type": "url", "url": url, "confirmed_bytes": size["bytes"]}
    info = made(lab, lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"])
    assert info.status == "ready", info.error
    (summary,) = info.sources
    assert summary["bytes"] == len(text) and summary["url"] == url
    download = service.get(summary["download_id"])
    # Read where it was downloaded, then moved into the dataset once it was ready.
    assert download["placed"] == "moved" and download["placed_at"] == f"datasets/{info.id}/sources/1-big.txt"
    assert (lab.data_dir / download["placed_at"]).read_bytes() == text
    assert not (lab.data_dir / download["file_path"]).exists()
    assert store.load_split(lab.data_dir, info.id, "train") + store.load_split(lab.data_dir, info.id, "val") == text.decode()
    assert [request["range"] for request in site.requests if request["path"] == "/big.txt"].count("bytes=120000-") == 1


def test_a_downloaded_dataset_read_in_pieces_is_the_one_read_whole(site, api, small_limits, monkeypatch, tmp_path):
    """The same text, downloaded and read a piece at a time, and read at once from a
    folder: the same records, statistics and fingerprint, with and without cleaning."""
    from modellab.datasets import build_process

    lab, _, _ = api
    text = story_text(200_000, seed=3)
    text = text[:50_000] + b"\r\n\r\n\n" + text[50_000:90_000] + b"\n\n\n\n" + text[90_000:]  # line-break runs to cut across
    site.files["big.txt"] = Served(text)
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "big.txt").write_bytes(text)
    cleaning = [{"name": "whitespace"}, {"name": "exact_duplicates"}, {"name": "min_length", "min_chars": 30}]
    for steps in (None, cleaning):
        source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
        body = {"name": "pieces", "sources": [source], **({"cleaning": steps} if steps else {})}
        pieces = made(lab, lab.client.post("/api/datasets", json=body).json()["id"])
        monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 10**12)
        body = {"name": "whole", "sources": [{"type": "folder", "path": str(folder)}], **({"cleaning": steps} if steps else {})}
        whole = lab.client.post("/api/datasets", json=body).json()
        monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 100_000)
        assert pieces.status == "ready" and whole["status"] == "ready"
        assert pieces.fingerprint == whole["fingerprint"] and pieces.splits == whole["splits"]
        assert pieces.stats == whole["stats"] and pieces.cleaning == whole["cleaning"] and pieces.preview == whole["preview"]
        assert [entry["rows"] for entry in pieces.data_files] == [entry["rows"] for entry in whole["data_files"]]


def test_a_large_public_text_needs_its_size_confirmed(api, monkeypatch):
    lab, _, _ = api
    r = lab.client.post("/api/datasets", json={"name": "t", "sources": [{"type": "public", "id": "tinystories-train"}]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "download_not_confirmed"
    assert "1.9 GB" in r.json()["error"]["message"]
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "1000000000")
    source = {"type": "public", "id": "tinystories-train", "confirmed_bytes": 1_924_281_556}
    r = lab.client.post("/api/datasets", json={"name": "t", "sources": [source]})
    assert r.status_code == 413 and r.json()["error"]["code"] == "dataset_too_large"


def test_a_dataset_trains_from_the_mapped_shards_of_a_downloaded_split(site, api, small_limits, monkeypatch):
    """A dataset made through a download, its split encoded into shards that are mapped
    rather than read into memory: the same batches as the ids in memory for the same
    seed, and a run trains a few steps on it."""
    import torch

    from modellab.datasets import encoded, shards, store
    from modellab.tokenisers.store import load_tokeniser
    from modellab.training import loop
    from tests.conftest import TINY_RUN_CONFIG

    lab, _, _ = api
    monkeypatch.setattr(shards, "MAP_ABOVE_BYTES", 0)
    monkeypatch.setattr(shards, "SHARD_BYTES", 20_000)  # several shards
    text = story_text(240_000, seed=5)
    site.files["big.txt"] = Served(text)
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
    info = made(lab, lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"])
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": info.id, "type": "char"}).json()
    mapped = encoded.token_source(lab.data_dir, info.id, tokeniser["id"], "train")
    manifest = shards.read_manifest(encoded.shard_folder(lab.data_dir, info.id, tokeniser["id"]))
    assert mapped.mapped and len(manifest["splits"]["train"]["shards"]) > 1
    ids = torch.tensor(load_tokeniser(lab.data_dir, tokeniser["id"]).encode(store.load_split(lab.data_dir, info.id, "train")))
    in_memory, from_shards = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for _ in range(10):
        for a, b in zip(loop.get_batch(ids, 8, 32, in_memory), loop.get_batch(mapped, 8, 32, from_shards), strict=True):
            assert torch.equal(a, b)
    mapped.close()
    config = {**TINY_RUN_CONFIG, "dataset_id": info.id, "tokeniser_id": tokeniser["id"], "steps": 3, "eval_interval": 3,
              "checkpoint_interval": 3, "batch_size": 4, "block_size": 32, "n_embd": 32}  # fmt: skip
    run = lab.client.post("/api/runs", json={"kind": "gpt", "config": config}).json()
    until(lambda: lab.client.get(f"/api/runs/{run['id']}").json()["status"] in ("finished", "failed"), 30)
    assert lab.client.get(f"/api/runs/{run['id']}").json()["status"] == "finished"


def test_cancelling_a_dataset_pauses_its_download_and_retrying_carries_on(site, api, small_limits):
    lab, service, _ = api
    text = story_text(300_000, seed=9)
    site.files["big.txt"] = Served(text, rate=300_000)
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
    dataset_id = lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"]
    until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["received_bytes"] > 30_000)
    assert lab.client.post(f"/api/datasets/{dataset_id}/cancel").status_code == 200
    (download,) = service.for_dataset(dataset_id)
    assert download["state"] == "paused"
    until(lambda: stopped(service, download["id"]))
    held = (lab.data_dir / (download["file_path"] + ".part")).stat().st_size
    site.files["big.txt"].rate = None
    assert lab.client.post(f"/api/datasets/{dataset_id}/retry").status_code == 200
    info = made(lab, dataset_id)
    assert info.status == "ready", info.error
    assert [d["id"] for d in service.for_dataset(dataset_id)] == [download["id"]]  # the same download, carried on
    assert site.requests[-1]["range"] == f"bytes={held}-"


def test_deleting_a_dataset_cancels_its_unfinished_download(site, api, small_limits):
    lab, service, _ = api
    site.files["big.txt"] = Served(story_text(300_000), rate=200_000)
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": 300_000}
    dataset_id = lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"]
    until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["received_bytes"] > 0)
    lab.client.post(f"/api/datasets/{dataset_id}/cancel")
    (download,) = service.for_dataset(dataset_id)
    until(lambda: stopped(service, download["id"]))
    assert delete_item(lab.client, "dataset", dataset_id).status_code == 200
    assert service.get(download["id"])["state"] == "cancelled"
    assert not (lab.data_dir / (download["file_path"] + ".part")).exists()


def test_an_interrupted_dataset_is_retried_from_its_finished_download(site, api, small_limits):
    """The lab stopped while a dataset waited for its download: the dataset is marked
    interrupted at the next start, the download carries on, and retrying the dataset
    uses the finished file without fetching it again."""
    from modellab.datasets import builds, store

    lab, service, _ = api
    text = story_text(200_000, seed=11)
    site.files["big.txt"] = Served(text, rate=400_000)
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
    dataset_id = lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"]
    until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["received_bytes"] > 0)
    store.stop_building(lab.data_dir)  # the lab stopping: the build is interrupted, the download is not
    site.files["big.txt"].rate = None
    (download,) = service.for_dataset(dataset_id)
    settle(service, download["id"])
    asked = len(site.requests)
    builds.fail_interrupted_builds(lab.data_dir)
    assert store.read_dataset(lab.data_dir, dataset_id).error["code"] == "dataset_interrupted"
    assert lab.client.post(f"/api/datasets/{dataset_id}/retry").status_code == 200
    assert made(lab, dataset_id).status == "ready" and len(site.requests) == asked


# ---------------------------------------------------------------- records made or edited by hand


def crafted(data_dir, download_id: str, **fields) -> None:
    """A record written into the downloads folder by hand, as an attacker or a mistake might."""
    import json

    folder = data_dir / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    record = {"id": download_id, "title": "x", "url": "http://127.0.0.1:1/x", "state": "queued", "received_bytes": 0,
              "total_bytes": None, "expected_bytes": None, "created_at": "2026-11-29T00:00:00+00:00", "events": [],
              "purpose": {"kind": "dataset", "dataset_id": "d0d0d0d0d0d0", "key": "source 0"}, **fields}  # fmt: skip
    (folder / f"{download_id}.json").write_text(json.dumps(record), encoding="utf-8")


def test_a_record_whose_path_leads_outside_is_set_aside_and_never_acted_on(tmp_path):
    victim = tmp_path / "outside" / "victim.txt"
    victim.parent.mkdir()
    victim.write_text("keep me", encoding="utf-8")
    data = tmp_path / "data"
    cases = {
        "aaaaaaaaaaa1": {"state": "completed", "file_path": "../outside/victim.txt", "file_name": "victim.txt"},  # remove
        "aaaaaaaaaaa2": {"state": "queued", "file_path": "../../outside/victim.txt", "file_name": "../../outside/victim.txt"},  # cancel
        "aaaaaaaaaaa3": {"state": "paused", "file_path": str(victim), "file_name": str(victim)},  # forget_dataset
        "aaaaaaaaaaa4": {"state": "queued", "file_path": str(victim), "file_name": "victim.txt"},  # taken as "already in place"
        "../escaping0": {"state": "queued", "file_path": "downloads/files/x/y", "file_name": "y"},
    }
    for download_id, fields in cases.items():
        if "/" not in download_id:
            crafted(data, download_id, **fields)
    service = dl.DownloadService(data, **FAST_OPTIONS)
    service.start_scheduler()
    try:
        assert service.lists()["history_total"] == 0 and service.lists()["in_progress"] == []
        for download_id in [key for key in cases if "/" not in key]:
            with pytest.raises(LabError) as caught:
                service.remove(download_id)
            assert caught.value.code == "download_not_found"
            with pytest.raises(LabError):
                service.cancel(download_id)
            assert (data / "downloads" / f"{download_id}.quarantined").is_file()
        service.forget_dataset("d0d0d0d0d0d0")
        time.sleep(0.2)  # the queue has had its chance to act on any of them
        assert victim.read_text(encoding="utf-8") == "keep me"
    finally:
        service.close()


def test_a_record_whose_folder_is_a_link_elsewhere_is_set_aside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.bin").write_bytes(b"theirs")
    data = tmp_path / "data"
    (data / "downloads" / "files").mkdir(parents=True)
    (data / "downloads" / "files" / "bbbbbbbbbbbb").symlink_to(outside, target_is_directory=True)
    crafted(data, "bbbbbbbbbbbb", state="completed", file_path="downloads/files/bbbbbbbbbbbb/f.bin", file_name="f.bin")
    service = dl.DownloadService(data, **FAST_OPTIONS)
    with pytest.raises(LabError):
        service.remove("bbbbbbbbbbbb")
    assert (outside / "f.bin").read_bytes() == b"theirs"


def test_the_one_deletion_helper_refuses_a_path_outside_the_download_folder(tmp_path):
    outside = tmp_path / "victim.txt"
    outside.write_text("keep me", encoding="utf-8")
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    record = service._records[service.start("https://example.org/f.bin", "F", "f.bin")["id"]]
    from modellab.downloads.safefs import UnsafeFile

    for path in (outside, service.folder_of(record) / ".." / ".." / ".." / ".." / "victim.txt"):
        with pytest.raises(UnsafeFile):
            service._remove(record, path)
    assert outside.read_text(encoding="utf-8") == "keep me"


# ---------------------------------------------------------------- the person's pause or cancel stands


def held(service, name: str):
    """Hold the service's worker as it enters `service.<name>`: returns (reached, go)."""
    reached, go = threading.Event(), threading.Event()
    real = getattr(service, name)

    def wrapper(*args, **kwargs):
        reached.set()
        assert go.wait(10)
        return real(*args, **kwargs)

    setattr(service, name, wrapper)
    return reached, go


def test_a_pause_as_the_in_place_check_begins_stays_paused(site, tmp_path):
    data = payload(30_000)
    site.files["f.bin"] = Served(data)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (service.data_dir / made["file_path"]).write_bytes(data)  # in place, the record not yet saying so
    reached, go = held(service, "_in_place_and_whole")
    service.start_scheduler()
    try:
        assert reached.wait(5)
        service.pause(made["id"])
        go.set()
        until(lambda: stopped(service, made["id"]))
        assert service.get(made["id"])["state"] == "paused"  # not left "verifying" with no worker
        service.resume(made["id"])
        assert settle(service, made["id"])["state"] == "completed" and site.requests == []
    finally:
        go.set()
        service.close()


def test_a_cancel_during_the_check_of_a_file_already_in_place_removes_it(site, tmp_path):
    data = payload(30_000)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data))
    final = service.data_dir / made["file_path"]
    final.write_bytes(data)
    reached, go = held(service, "_hash")
    service.start_scheduler()
    try:
        assert reached.wait(5)
        service.cancel(made["id"])
        go.set()
        until(lambda: stopped(service, made["id"]))
        assert service.get(made["id"])["state"] == "cancelled" and not final.exists()
    finally:
        go.set()
        service.close()


def test_a_cancel_during_the_last_check_of_a_bad_file_makes_no_more_requests_even_after_a_restart(site, manager, tmp_path):
    site.files["f.bin"] = Served(payload(30_000))
    first = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = first.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000, sha256="0" * 64)
    reached, go = held(first, "_hash")
    first.start_scheduler()
    try:
        assert reached.wait(5)
        first.cancel(made["id"])
        go.set()
        until(lambda: stopped(first, made["id"]))
        assert first.get(made["id"])["state"] == "cancelled" and len(site.requests) == 1
        assert not list((first.data_dir / made["file_path"]).parent.iterdir())
    finally:
        go.set()
        first.close()
    second = manager()  # the lab starts again
    time.sleep(0.3)
    assert second.get(made["id"])["state"] == "cancelled" and len(site.requests) == 1


def test_a_pause_while_a_bad_file_is_checked_is_not_overwritten_by_its_refetch(site, tmp_path):
    site.files["f.bin"] = Served(payload(30_000))
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000, sha256="0" * 64)
    reached, go = held(service, "_hash")
    service.start_scheduler()
    try:
        assert reached.wait(5)
        service.pause(made["id"])
        go.set()
        until(lambda: stopped(service, made["id"]))
        assert service.get(made["id"])["state"] == "paused" and len(site.requests) == 1
    finally:
        go.set()
        service.close()


def test_the_attempts_do_not_reset_unless_the_kept_part_grows(site, manager):
    # A server that ignores ranges and drops each time: every attempt starts again from
    # nothing, so the part never grows past its best, and the download gives up.
    site.files["f.bin"] = Served(payload(200_000), ranges=False, drops=[50_000] * 20)
    service = manager(attempts=4)
    done = settle(service, service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=200_000)["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "gave_up" and len(site.requests) <= 5


def test_raising_the_speed_limit_takes_effect_at_once(site, manager):
    data = payload(400_000)
    site.files["f.bin"] = Served(data)
    service = manager()
    service.update_settings({"rate_limit_bytes_per_second": 16_000})
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data))
    until(lambda: service.get(made["id"])["received_bytes"] > 0)
    began = time.monotonic()
    service.update_settings({"rate_limit_bytes_per_second": None})
    settle(service, made["id"])
    assert time.monotonic() - began < 2.0  # at 16 kB/s what was left would take over 20 s


# ---------------------------------------------------------------- the cap and the disk, across a build


def test_the_sources_together_are_held_to_the_cap_before_anything_is_fetched(site, api, small_limits, monkeypatch):
    lab, _, _ = api
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "500000")
    sources = [{"type": "url", "url": site.url(name), "confirmed_bytes": 300_000} for name in ("a.txt", "b.txt")]
    r = lab.client.post("/api/datasets", json={"name": "two", "sources": sources})
    assert r.status_code == 413 and r.json()["error"]["code"] == "dataset_too_large" and site.requests == []


def test_a_build_that_would_not_fit_is_refused_with_the_numbers(site, api, small_limits):
    lab, service, _ = api
    service.reserve_bytes = 1_000_000
    service.free_bytes = lambda path: 1_400_000
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": 300_000}
    r = lab.client.post("/api/datasets", json={"name": "big", "sources": [source], "cleaning": [{"name": "nfc"}]})
    error = r.json()["error"]
    assert r.status_code == 507 and error["code"] == "disk_low" and site.requests == []
    # 300 kB downloaded, 225 kB of records (0.75 of the text), 300 kB for a cleaned copy.
    assert "downloaded" in error["message"] and "cleaned copy" in error["message"] and "1 MB free" in error["message"]


def test_running_low_on_disk_while_a_dataset_is_read_stops_it_and_removes_what_it_wrote(api, child_reads, monkeypatch, tmp_path):
    import dataset_children

    from modellab.datasets import builds, store

    lab, service, _ = api
    free = {"bytes": 10**12}
    service.reserve_bytes = 1_000_000
    service.free_bytes = lambda path: free["bytes"]
    monkeypatch.setattr(builds, "READ", dataset_children.sleeping_read)
    folder = tmp_path / "texts"
    folder.mkdir()
    (folder / "a.txt").write_text("words " * 2_000_000, encoding="utf-8")  # 12 MB: read in the background
    real_room = builds._check_room

    def room(*args, **kwargs):
        real_room(*args, **kwargs)
        if args[-1] == "now its sources are in":
            free["bytes"] = 500_000  # from here, while the child reads: something else filled the disk

    monkeypatch.setattr(builds, "_check_room", room)
    dataset_id = lab.client.post("/api/datasets", json={"name": "big", "sources": [{"type": "folder", "path": str(folder)}]}).json()["id"]
    info = made(lab, dataset_id, timeout=10)
    assert info.status == "failed" and info.error["code"] == "disk_low" and "what it had written was removed" in info.error["message"]
    assert not any(path.name.startswith(".staging-") for path in (lab.data_dir / "datasets").iterdir())
    assert store.read_dataset(lab.data_dir, dataset_id).status == "failed"


def test_a_file_of_unknown_size_is_taken_once_confirmed_and_held_to_what_the_cap_leaves(site, api, small_limits, monkeypatch):
    lab, service, _ = api
    text = story_text(120_000, seed=13)
    site.files["big.txt"] = Served(text, no_length=True)
    unconfirmed = made(lab, lab.client.post("/api/datasets", json={"name": "u", "sources": [{"type": "url", "url": site.url("big.txt")}]}).json()["id"])
    assert unconfirmed.error["code"] == "download_not_confirmed" and '"unknown"' in unconfirmed.error["hint"]
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": "unknown"}
    info = made(lab, lab.client.post("/api/datasets", json={"name": "u", "sources": [source]}).json()["id"])
    assert info.status == "ready", info.error
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "100000")  # less than the file: stopped as it arrives
    dataset_id = lab.client.post("/api/datasets", json={"name": "capped", "sources": [source]}).json()["id"]
    until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["state"] == "needs_attention")
    assert service.for_dataset(dataset_id)[0]["error"]["code"] == "too_large"
    lab.client.post(f"/api/datasets/{dataset_id}/cancel")


@pytest.mark.parametrize(("shown", "active"), [(100_023, 300_000), (300_000, 100_023)])
def test_unknown_size_download_obeys_both_the_confirmed_ceiling_and_the_active_cap(site, api, monkeypatch, shown, active):
    lab, service, _ = api
    site.files["novel.txt"] = Served(story_text(140_000), ranges=False, no_length=True)
    url = site.url("novel.txt")
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", str(shown))
    checked = lab.client.post("/api/downloads/check", json={"url": url}).json()
    assert checked["bytes"] is None and checked["cap_bytes"] == shown
    # A different cap is in force when the saved choice is used.
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", str(active))
    source = {"type": "url", "url": url, "confirmed_bytes": "unknown", "confirmed_limit_bytes": checked["cap_bytes"]}
    response = lab.client.post("/api/datasets", json={"name": "bounded", "sources": [source]})
    assert response.status_code == 200, response.text
    dataset_id = response.json()["id"]
    try:
        until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["state"] == "needs_attention")
        transfer, = service.for_dataset(dataset_id)
        assert transfer["error"]["code"] == "too_large"
        assert f"{min(shown, active):,} bytes" in transfer["error"]["message"]
        assert transfer["received_bytes"] <= min(shown, active)
        assert not (lab.data_dir / transfer["file_path"]).exists()
    finally:
        lab.client.post(f"/api/datasets/{dataset_id}/cancel")


@pytest.mark.parametrize("consent", [
    {"confirmed_limit_bytes": 1200},
    {"confirmed_bytes": 500, "confirmed_limit_bytes": 1200},
    {"confirmed_bytes": "unknown", "confirmed_limit_bytes": 0},
    {"confirmed_bytes": "unknown", "confirmed_limit_bytes": True},
])
def test_unknown_size_ceiling_requires_positive_bytes_and_unknown_size_consent(api, consent):
    lab, _, _ = api
    source = {"type": "url", "url": "https://example.org/file", **consent}
    reply = lab.client.post("/api/datasets", json={"name": "invalid", "sources": [source]})
    assert reply.status_code == 422
    assert lab.client.get("/api/datasets").json() == []


def test_downloads_leave_three_checkpoints_of_the_run_ahead_free(tmp_path):
    service = dl.DownloadService(tmp_path / "data", **{**FAST_OPTIONS, "reserve_bytes": 1_000_000_000})
    assert service.reserve() == 1_000_000_000
    service.checkpoint_bytes = lambda: 500_000_000
    assert service.reserve() == 1_500_000_000
    service.checkpoint_bytes = lambda: 1 / 0  # an estimate that fails is no reason to refuse
    assert service.reserve() == 1_000_000_000


def test_the_worker_says_how_large_a_checkpoint_of_the_run_ahead_is(lab):
    from test_runs_api import sample_config, start

    assert lab.app.state.worker.checkpoint_bytes_ahead() is None
    config = sample_config(lab, steps=100_000, eval_interval=100_000, checkpoint_interval=100_000)
    first, second = start(lab, config), start(lab, config)
    try:
        until(lambda: lab.app.state.worker.active_run_id == first["id"])
        assert lab.app.state.worker.checkpoint_bytes_ahead() > 0
    finally:
        lab.client.post(f"/api/runs/{second['id']}/stop")
        lab.client.post(f"/api/runs/{first['id']}/stop")


# ---------------------------------------------------------------- links in place of a download's own files


def victim_file(tmp_path, content: bytes = b"theirs!!") -> object:
    victim = tmp_path / "outside" / "victim.bin"
    victim.parent.mkdir(exist_ok=True)
    victim.write_bytes(content)
    return victim


def test_a_running_download_whose_part_is_a_link_is_set_aside_at_start_up(site, manager, tmp_path):
    import json

    site.files["f.bin"] = Served(payload(30_000))
    victim = victim_file(tmp_path)
    first = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = first.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000)
    record_path = first.root / f"{made['id']}.json"
    record = json.loads(record_path.read_text())
    record["state"] = "running"  # as the lab left it, mid-transfer
    record_path.write_text(json.dumps(record))
    (first.data_dir / (made["file_path"] + ".part")).symlink_to(victim)
    second = manager()
    time.sleep(0.3)
    assert victim.read_bytes() == b"theirs!!" and site.requests == []
    assert [entry["id"] for entry in second.set_aside()] == [made["id"]] and "partial file" in second.set_aside()[0]["reason"]


def test_a_part_made_a_link_while_paused_is_refused_on_resume(site, tmp_path):
    site.files["f.bin"] = Served(payload(30_000))
    victim = victim_file(tmp_path)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000)
    service.pause(made["id"])
    service.start_scheduler()
    try:
        (service.data_dir / (made["file_path"] + ".part")).symlink_to(victim)
        service.resume(made["id"])
        done = settle(service, made["id"])
        assert done["state"] == "needs_attention" and done["error"]["code"] == "unsafe_file"
        assert victim.read_bytes() == b"theirs!!" and site.requests == []
    finally:
        service.close()


def test_a_final_file_that_is_a_link_is_never_hashed_or_taken_as_in_place(site, tmp_path):
    victim = victim_file(tmp_path, payload(30_000))
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000, sha256=hashlib.sha256(victim.read_bytes()).hexdigest())
    (service.data_dir / made["file_path"]).symlink_to(victim)  # of the right size and checksum, even
    hashed = []
    real = service._hash
    service._hash = lambda *args, **kwargs: hashed.append(1) or real(*args, **kwargs)
    service.start_scheduler()
    try:
        done = settle(service, made["id"])
        assert done["state"] == "needs_attention" and done["error"]["code"] == "unsafe_file" and hashed == []
        assert victim.read_bytes() == payload(30_000)
    finally:
        service.close()
    again = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)  # and at the next start, it is set aside
    assert [entry["id"] for entry in again.set_aside()] == [made["id"]]


def test_a_set_aside_record_can_be_removed_with_its_own_folder_only(tmp_path):
    victim = victim_file(tmp_path)
    data = tmp_path / "data"
    folder = data / "downloads" / "files" / "cccccccccccc"
    folder.mkdir(parents=True)
    (folder / "f.bin.part").symlink_to(victim)
    crafted(data, "cccccccccccc", state="running", file_path="downloads/files/cccccccccccc/f.bin", file_name="f.bin")
    service = dl.DownloadService(data, **FAST_OPTIONS)
    (entry,) = service.set_aside()
    assert entry["id"] == "cccccccccccc" and "is a link" in entry["reason"]
    service.remove_set_aside("cccccccccccc")
    assert service.set_aside() == [] and not folder.exists() and victim.read_bytes() == b"theirs!!"
    with pytest.raises(LabError):
        service.remove_set_aside("../../outside")


def test_a_cancelled_download_whose_files_were_left_has_them_removed_at_start_up(site, tmp_path):
    import json

    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin")
    part = service.data_dir / (made["file_path"] + ".part")
    part.write_bytes(b"half")
    record_path = service.root / f"{made['id']}.json"
    record = json.loads(record_path.read_text())
    record["state"] = "cancelled"  # the lab died before the transfer removed its part
    record_path.write_text(json.dumps(record))
    dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    assert not part.exists()


def test_a_record_with_a_field_of_the_wrong_kind_is_set_aside(tmp_path):
    data = tmp_path / "data"
    crafted(data, "dddddddddddd", state="queued", file_path="downloads/files/dddddddddddd/f.bin", file_name="f.bin", total_bytes="lots")
    service = dl.DownloadService(data, **FAST_OPTIONS)
    assert service.pending_bytes() == 0 and "total_bytes" in service.set_aside()[0]["reason"]


# ---------------------------------------------------------------- a download's own limit


def test_a_stated_length_over_the_downloads_limit_is_refused_before_any_of_it(site, manager):
    site.files["f.bin"] = Served(payload(300_000))
    service = manager()
    made = service.start(site.url("f.bin"), "F", "f.bin", limit_bytes=100_000)
    done = settle(service, made["id"])
    assert done["state"] == "needs_attention" and done["error"]["code"] == "too_large" and "None of it was taken" in done["error"]["message"]
    assert not (service.data_dir / (made["file_path"] + ".part")).exists()
    nothing = settle(service, service.start(site.url("f.bin"), "F", "g.bin", limit_bytes=0)["id"])
    assert nothing["error"]["code"] == "too_large"


def test_retrying_a_dataset_counts_only_what_its_downloads_still_have_to_write(site, api, small_limits):
    from modellab.datasets import builds, store

    lab, service, _ = api
    text = story_text(200_000, seed=31)
    site.files["big.txt"] = Served(text, rate=400_000)
    source = {"type": "url", "url": site.url("big.txt"), "confirmed_bytes": len(text)}
    dataset_id = lab.client.post("/api/datasets", json={"name": "big", "sources": [source]}).json()["id"]
    until(lambda: service.for_dataset(dataset_id) and service.for_dataset(dataset_id)[0]["received_bytes"] > 0)
    store.stop_building(lab.data_dir)
    site.files["big.txt"].rate = None
    settle(service, service.for_dataset(dataset_id)[0]["id"])
    builds.fail_interrupted_builds(lab.data_dir)
    # Room for the records (150 kB) but not for the file again as well (350 kB).
    service.reserve_bytes = 0
    service.free_bytes = lambda path: 250_000
    r = lab.client.post(f"/api/datasets/{dataset_id}/retry")
    assert r.status_code == 200, r.json()
    assert made(lab, dataset_id).status == "ready"


def test_the_sources_together_over_the_cap_are_named_as_several(site, api, small_limits, monkeypatch):
    lab, _, _ = api
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "500000")
    sources = [{"type": "url", "url": site.url(name), "confirmed_bytes": 300_000} for name in ("a.txt", "b.txt")]
    message = lab.client.post("/api/datasets", json={"name": "two", "sources": sources}).json()["error"]["message"]
    assert message.startswith("The sources together come to ")


def test_a_set_aside_record_is_listed_and_removed_over_http(api):
    lab, _, _ = api
    crafted(lab.data_dir, "eeeeeeeeeeee", state="queued", file_path="../x", file_name="x")
    service = dl.open_service(lab.data_dir, None, **FAST_OPTIONS)
    lab.app.state.downloads = service
    (entry,) = lab.client.get("/api/downloads").json()["set_aside"]
    assert entry["id"] == "eeeeeeeeeeee" and "file path" in entry["reason"]
    assert lab.client.delete("/api/downloads/set-aside/eeeeeeeeeeee").json() == {"ok": True}
    assert lab.client.get("/api/downloads").json()["set_aside"] == []
    assert lab.client.delete("/api/downloads/set-aside/eeeeeeeeeeee").status_code == 404


# ---------------------------------------------------------------- nothing under the downloads folder followed


def _unguarded_download_file_operations(package):
    """Report operations reaching files outside a recognised safefs folder."""
    import ast

    reaching = {"os", "shutil", "pathlib", "tempfile", "io", "builtins", "glob", "fcntl", "importlib"}
    allowed = {("os", "fsync"), ("pathlib", "Path")}
    file_methods = {"open", "write_text", "read_text", "read_bytes", "write_bytes", "unlink", "rmtree", "rmdir", "mkdir", "glob",
                    "iterdir", "lstat", "stat", "symlink_to", "hardlink_to", "fdopen", "truncate", "rename", "replace_file",
                    "exists", "is_file", "is_dir", "touch", "chmod", "resolve_file"}  # fmt: skip
    folder_helpers = {"_root", "_own", "at", "folder"}  # what binds a `safefs.Folder`
    found = []
    for path in sorted(package.glob("*.py")):
        if path.name == "safefs.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        folders = set()
        checked_location_receivers = set()
        for scope in ast.walk(tree):
            if not isinstance(scope, ast.FunctionDef):
                continue
            imports_registry = any(isinstance(node, ast.ImportFrom) and node.module == "modellab"
                                   and any(name.name == "locations" and name.asname is None for name in node.names)
                                   for node in ast.walk(scope))
            if imports_registry:
                for block in (node for node in ast.walk(scope) if isinstance(node, ast.With)):
                    for item in block.items:
                        call = item.context_expr
                        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "owned_folder"
                                and isinstance(call.func.value, ast.Name) and call.func.value.id == "locations"
                                and isinstance(item.optional_vars, ast.Name)):
                            checked_location_receivers.update(n for stmt in block.body for n in ast.walk(stmt)
                                                              if isinstance(n, ast.Name) and n.id == item.optional_vars.id)
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    call = item.context_expr
                    if not isinstance(call, ast.Call) or not isinstance(item.optional_vars, ast.Name):
                        continue
                    if isinstance(call.func, ast.Attribute) and call.func.attr in folder_helpers:
                        folders.add(item.optional_vars.id)
        for node in ast.walk(tree):
            where = f"{path.name}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in reaching and (root, "*") not in allowed and alias.name != "os":
                        found.append(f"{where} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in reaching:
                for alias in node.names:
                    if (node.module, alias.name) not in allowed:
                        found.append(f"{where} from {node.module} import {alias.name}")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in reaching:
                if (node.value.id, node.attr) not in allowed:
                    found.append(f"{where} {node.value.id}.{node.attr}")
            elif isinstance(node, ast.Call):
                function = node.func
                if isinstance(function, ast.Name) and function.id in ("open", "__import__", "eval", "exec"):
                    found.append(f"{where} {function.id}()")
                elif isinstance(function, ast.Name) and function.id == "getattr" and node.args and isinstance(node.args[0], ast.Name) \
                        and node.args[0].id in reaching:  # fmt: skip
                    found.append(f"{where} getattr({node.args[0].id}, ...)")
                elif isinstance(function, ast.Attribute) and function.attr in file_methods:
                    receiver = function.value
                    if not (isinstance(receiver, ast.Name) and receiver.id in folders) and receiver not in checked_location_receivers:
                        found.append(f"{where} .{function.attr}()")
    return found


def test_nothing_in_the_download_manager_touches_its_folder_but_through_safefs():
    """Every read, write, rename and deletion under the downloads folder goes through
    `downloads/safefs.py`, which never follows a link. This holds the rest of the package
    to that, so a later change cannot quietly go round it:

    - modules that reach files (`os`, `shutil`, `pathlib`, `tempfile`, `io`, `builtins`,
      `glob`, `fcntl`, `importlib`) may be imported only for the names allowed below, which
      cannot open, follow or remove anything by a path: `os.fsync` (on a descriptor the
      module already holds) and `pathlib.Path` (a type, for joining names; its file
      methods are caught by the next rule);
    - no file method (`open`, `unlink`, `rename`, `read_text`, ...) is called on anything
      but a `safefs.Folder`, bound in a `with` from one of the manager's folder helpers;
    - no `open()`, `__import__()`, `eval()`, `exec()`, nor `getattr` on one of those
      modules, which would reach the same functions by another name.
    """
    from pathlib import Path

    assert _unguarded_download_file_operations(Path(dl.__file__).parent) == []


def test_download_file_guard_rejects_unchecked_paths_and_lookalike_folder_helpers(tmp_path):
    (tmp_path / "unsafe.py").write_text(
        "from pathlib import Path\n"
        "from another_project import locations\n"
        "def touched(path):\n"
        "    Path(path).mkdir()\n"
        "    with locations.owned_folder(path) as unchecked:\n"
        "        unchecked.unlink('data')\n"
    )
    assert _unguarded_download_file_operations(tmp_path) == ["unsafe.py:4 .mkdir()", "unsafe.py:6 .unlink()"]


def test_a_reason_file_that_is_a_link_is_replaced_not_written_through_nor_read(tmp_path):
    victim = victim_file(tmp_path, b"secret contents")
    data = tmp_path / "data"
    crafted(data, "aaaaaaaaaaa7", state="queued", file_path="../x", file_name="x")  # to be set aside
    (data / "downloads" / "aaaaaaaaaaa7.quarantined.reason").symlink_to(victim)
    service = dl.DownloadService(data, **FAST_OPTIONS)
    assert victim.read_bytes() == b"secret contents"
    (entry,) = service.set_aside()
    assert "secret" not in entry["reason"] and "file path" in entry["reason"]
    # A reason left as a link by hand is not read either.
    reason = data / "downloads" / "aaaaaaaaaaa7.quarantined.reason"
    reason.unlink()
    reason.symlink_to(victim)
    (entry,) = service.set_aside()
    assert "secret" not in entry["reason"] and "not read" in entry["reason"]


def test_a_temporary_name_left_as_a_link_is_never_written_through(site, tmp_path):
    victim = victim_file(tmp_path)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin")
    (service.root / f".{made['id']}.json.tmp").symlink_to(victim)
    (service.root / ".settings.json.tmp").symlink_to(victim)
    service._save(service._records[made["id"]])
    service.update_settings({"concurrency": 3})
    assert victim.read_bytes() == b"theirs!!"
    assert dl.DownloadService(tmp_path / "data", **FAST_OPTIONS).settings["concurrency"] == 3


def test_a_field_of_the_wrong_kind_beside_good_records_stops_nothing(site, manager, tmp_path):
    import json

    data = payload(20_000)
    site.files["f.bin"] = Served(data)
    first = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    good = first.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data))
    bad = first.start(site.url("f.bin"), "G", "g.bin", expected_bytes=len(data))
    record_path = first.root / f"{bad['id']}.json"
    record = json.loads(record_path.read_text())
    record["order"] = "zzz"
    record_path.write_text(json.dumps(record))
    service = manager()
    assert settle(service, good["id"])["state"] == "completed"
    assert service._thread.is_alive() and "order" in service.set_aside()[0]["reason"]


def test_the_queue_carries_on_when_one_download_cannot_be_started(site, manager):
    data = payload(20_000)
    site.files["f.bin"] = Served(data)
    service = manager()
    real = service._run_worker
    broken = service.start(site.url("f.bin"), "Broken", "b.bin", expected_bytes=len(data))
    service._run_worker = lambda record: (_ for _ in ()).throw(RuntimeError("bad")) if record["id"] == broken["id"] else real(record)
    good = service.start(site.url("f.bin"), "Good", "g.bin", expected_bytes=len(data))
    assert settle(service, good["id"])["state"] == "completed"
    assert settle(service, broken["id"])["error"]["code"] == "record_damaged" and service._thread.is_alive()


def test_a_part_or_file_with_another_name_elsewhere_is_never_used(site, tmp_path):
    import os

    victim = victim_file(tmp_path)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    made = service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=30_000)
    service.pause(made["id"])
    os.link(victim, service.data_dir / (made["file_path"] + ".part"))  # a hard link: the same file, two names
    service.start_scheduler()
    try:
        service.resume(made["id"])
        done = settle(service, made["id"])
        assert done["state"] == "needs_attention" and done["error"]["code"] == "unsafe_file" and "hard link" in done["error"]["message"]
        assert victim.read_bytes() == b"theirs!!" and site.requests == []
    finally:
        service.close()
    assert "hard link" in dl.DownloadService(tmp_path / "data", **FAST_OPTIONS).set_aside()[0]["reason"]


def test_removing_a_set_aside_record_is_refused_while_a_live_download_has_its_id_and_old_names_are_listed(tmp_path):
    data = tmp_path / "data"
    service = dl.DownloadService(data, **FAST_OPTIONS)
    made = service.start("https://example.org/f.bin", "F", "f.bin")
    (service.root / f"{made['id']}.quarantined").write_text("{}", encoding="utf-8")  # a stale entry of a live id
    with pytest.raises(LabError) as caught:
        service.remove_set_aside(made["id"])
    assert caught.value.code == "download_conflict"
    (service.root / "ffffffffffff.json.quarantined").write_text("{}", encoding="utf-8")  # as round 1 named them
    assert "ffffffffffff" in [entry["id"] for entry in service.set_aside()]
    service.remove_set_aside("ffffffffffff")
    assert "ffffffffffff" not in [entry["id"] for entry in service.set_aside()]


def test_a_rename_refuses_a_link_and_leaves_no_link_in_place(tmp_path):
    from modellab.downloads.safefs import Folder, UnsafeFile

    victim = victim_file(tmp_path)
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "f.bin.part").symlink_to(victim)
    with Folder.at(tmp_path / "folder") as folder:
        with pytest.raises(UnsafeFile):
            folder.rename("f.bin.part", "f.bin")
        assert folder.lstat("f.bin") is None
        with pytest.raises(UnsafeFile):
            folder.open("f.bin.part", "ab")
    assert victim.read_bytes() == b"theirs!!"


def test_a_file_replaced_just_after_it_is_opened_is_read_as_the_old_file(tmp_path, monkeypatch):
    """`write` promises a reader the old file or the new. A reader that opens the old file
    just before a writer renames the new one over it holds a file with no name left (no
    links at all), which is not a hard link: it reads the old file whole. Under load this
    happened to about one read in twenty while another thread kept rewriting the file,
    and an Outpost chat comparison was reported as damaged while it was being saved."""
    import os

    from modellab.downloads import safefs
    from modellab.downloads.safefs import Folder, UnsafeFile

    real_open = os.open
    with Folder.at(tmp_path / "folder", create=True) as folder:
        folder.write("record.json", b"old")

        def open_then_replaced(path, flags, *args, **kwargs):
            handle = real_open(path, flags, *args, **kwargs)
            if not flags & (os.O_WRONLY | os.O_RDWR) and path == "record.json":
                monkeypatch.setattr(safefs.os, "open", real_open)
                folder.write("record.json", b"new")  # renamed over the file just opened
            return handle

        monkeypatch.setattr(safefs.os, "open", open_then_replaced)
        with folder.open("record.json", "rb") as stream:
            assert stream.read() == b"old"
        with folder.open("record.json", "rb") as stream:
            assert stream.read() == b"new"
        os.link(tmp_path / "folder" / "record.json", tmp_path / "elsewhere")
        with pytest.raises(UnsafeFile):  # a file with a second name is still refused
            folder.open("record.json", "rb")


@pytest.mark.parametrize("mode", ["r+b", "ab"])
def test_a_file_removed_just_after_it_is_opened_to_write_is_refused(tmp_path, monkeypatch, mode):
    """Only a reader may hold a file with no link left; a writer would write into a file
    no longer there. A finished download's checked identity still asks for one link."""
    import os

    from modellab.downloads import safefs
    from modellab.downloads.safefs import CompletedFile, Folder, UnsafeFile

    real_open = os.open

    def open_then_removed(path, flags, *args, **kwargs):
        handle = real_open(path, flags, *args, **kwargs)
        if path == "record.json":
            monkeypatch.setattr(safefs.os, "open", real_open)
            os.unlink(tmp_path / "folder" / "record.json")
        return handle

    with Folder.at(tmp_path / "folder", create=True) as folder:
        folder.write("record.json", b"old")
        completed = CompletedFile.capture(folder, "record.json")
        monkeypatch.setattr(safefs.os, "open", open_then_removed)
        with pytest.raises(UnsafeFile):
            folder.open("record.json", mode)
        folder.write("record.json", b"old")
        completed = CompletedFile.capture(folder, "record.json")
        monkeypatch.setattr(safefs.os, "open", open_then_removed)
        with pytest.raises(UnsafeFile), completed.open():
            pass


# ---------------------------------------------------------------- the lab still starts and lists downloads


def within(seconds: float, work):
    """`work()`'s result, failing (not hanging) if it takes longer than `seconds`."""
    result, thread = [], threading.Thread(target=lambda: result.append(work()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"still waiting after {seconds} s"
    return result[0] if result else None


@pytest.mark.skipif(not hasattr(__import__("os"), "mkfifo"), reason="no FIFOs here")
def test_a_fifo_where_a_record_settings_or_reason_should_be_never_hangs_the_lab(tmp_path):
    import os

    data = tmp_path / "data"
    folder = data / "downloads"
    (folder / "files").mkdir(parents=True)
    for name in ("aaaaaaaaaaa8.json", "settings.json", "aaaaaaaaaaa9.quarantined.reason"):
        os.mkfifo(folder / name)
    service = within(5, lambda: dl.DownloadService(data, **FAST_OPTIONS))
    listed = within(5, service.lists)
    assert {entry["id"] for entry in listed["set_aside"]} == {"aaaaaaaaaaa8", "aaaaaaaaaaa9"}
    assert service.settings == {"concurrency": 2, "rate_limit_bytes_per_second": None}  # a FIFO is no settings file
    within(5, lambda: service.remove_set_aside("aaaaaaaaaaa9"))


def test_a_downloads_folder_moved_elsewhere_with_a_link_is_used_there(site, tmp_path):
    data = payload(20_000)
    site.files["f.bin"] = Served(data)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "downloads" / "files").mkdir(parents=True)
    (elsewhere / "kept-files").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "downloads").symlink_to(elsewhere / "downloads", target_is_directory=True)
    (elsewhere / "downloads" / "files").rmdir()
    (elsewhere / "downloads" / "files").symlink_to(elsewhere / "kept-files", target_is_directory=True)
    service = dl.DownloadService(tmp_path / "data", **FAST_OPTIONS)
    service.start_scheduler()
    try:
        done = settle(service, service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data))["id"])
        assert done["state"] == "completed" and (elsewhere / "kept-files" / done["id"] / "f.bin").read_bytes() == data
    finally:
        service.close()


def test_a_folder_named_like_a_temporary_file_is_left_and_start_up_goes_on(tmp_path):
    data = tmp_path / "data"
    (data / "downloads" / ".x.json.tmp").mkdir(parents=True)
    service = dl.DownloadService(data, **FAST_OPTIONS)
    assert service.lists()["in_progress"] == [] and (data / "downloads" / ".x.json.tmp").is_dir()


def test_when_downloads_cannot_start_the_lab_still_does_and_says_why(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from modellab.app import create_app
    from modellab.downloads import records
    from tests.conftest import TEST_HOSTS

    def broken(self):
        raise PermissionError("the downloads folder cannot be read")

    monkeypatch.setattr(records.DownloadRecords, "_load", broken)
    app = create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        r = client.get("/api/downloads")
        assert r.status_code == 503 and r.json()["error"]["code"] == "downloads_unavailable"
        assert "cannot be read" in r.json()["error"]["message"] and "Everything else works" in r.json()["error"]["hint"]
        assert client.get("/api/system").status_code == 200 and client.get("/api/tasks").status_code == 200
        made = client.post("/api/datasets", json={"name": "Sample"}).json()
        assert made["status"] == "ready"
        assert delete_item(client, "dataset", made['id']).status_code == 200
    dl.close_service(tmp_path / "data")


def test_a_record_with_an_address_or_time_of_the_wrong_form_is_set_aside(tmp_path):
    data = tmp_path / "data"
    crafted(data, "aaaaaaaaaab1", state="queued", file_path="downloads/files/aaaaaaaaaab1/f.bin", file_name="f.bin", url="http://[x")
    crafted(data, "aaaaaaaaaab2", state="queued", file_path="downloads/files/aaaaaaaaaab2/f.bin", file_name="f.bin",
            next_attempt_at="garbage")  # fmt: skip
    service = dl.DownloadService(data, **FAST_OPTIONS)
    reasons = {entry["id"]: entry["reason"] for entry in service.set_aside()}
    assert "address" in reasons["aaaaaaaaaab1"] and "next_attempt_at" in reasons["aaaaaaaaaab2"]
    assert service.lists()["in_progress"] == []


def test_one_record_that_cannot_be_shown_is_shown_as_damaged_not_an_error_for_all(api):
    lab, service, _ = api
    good = service.start("https://example.org/good.bin", "Good", "good.bin")
    bad = service.start("https://example.org/bad.bin", "Bad", "bad.bin")
    service.pause(good["id"]), service.pause(bad["id"])
    real = service._dto
    service._dto = lambda record: (_ for _ in ()).throw(ValueError("odd")) if record["id"] == bad["id"] else real(record)
    listed = lab.client.get("/api/downloads")
    assert listed.status_code == 200
    shown = {item["id"]: item for item in listed.json()["in_progress"]}
    assert shown[good["id"]]["damaged"] is False and shown[bad["id"]]["damaged"] is True
    assert shown[bad["id"]]["error"]["code"] == "record_damaged"
    assert lab.client.get(f"/api/downloads/{bad['id']}").json()["download"]["damaged"] is True
    assert lab.client.get("/api/downloads/plan").status_code == 200


def test_waiting_for_a_download_whose_file_became_a_link_fails_with_the_reason(site, manager, tmp_path):
    data = payload(20_000)
    site.files["f.bin"] = Served(data)
    service = manager()
    done = settle(service, service.start(site.url("f.bin"), "F", "f.bin", expected_bytes=len(data))["id"])
    final = service.data_dir / done["file_path"]
    final.unlink()
    final.symlink_to(victim_file(tmp_path))
    with pytest.raises(LabError) as caught:
        service.wait(done["id"], lambda: False)
    assert caught.value.code == "unsafe_file" and "link" in caught.value.message


@pytest.mark.parametrize("registered", [False, True])
def test_url_keeps_selected_column_in_provenance(site, api, registered, child_reads):
    lab, _, _ = api
    site.files["columns.csv"] = Served(b"body,other\nA selected passage.,Another column.\n")
    source = {"type": "url", "url": site.url("columns.csv"), "text_column": "body"}
    if registered:
        source["confirmed_bytes"] = "unknown"
    result = made(lab, lab.client.post("/api/datasets", json={"name": "columns", "sources": [source]}).json()["id"])
    assert result.status == "ready", result.error
    assert result.preview == "A selected passage."
    assert result.sources[0]["text_column"] == "body"


def test_completed_download_refuses_a_different_file_after_wait(site, manager, tmp_path):
    site.files["edition.txt"] = Served(b"First edition")
    service = manager()
    done = settle(service, service.start(site.url("edition.txt"), "Edition", "edition.txt")["id"])
    completed = service.wait(done["id"], lambda: False)
    final = service.data_dir / done["file_path"]
    (tmp_path / "next-edition").write_text("Later edition")
    (tmp_path / "next-edition").replace(final)
    with pytest.raises(dl.UnsafeFile):
        with completed.open() as stream:
            stream.read()
    with pytest.raises(dl.UnsafeFile):
        service.move_into(done["id"], tmp_path / "kept", completed)
    assert not (tmp_path / "kept").exists()


def test_dataset_fails_cleanly_if_download_changes_after_reading(site, api, monkeypatch, tmp_path):
    from modellab.datasets import builds

    lab, service, _ = api
    site.files["story.txt"] = Served(b"A short original story.")
    finish = builds._finished

    def replace_edition(info, sources, summaries, result):
        finished = finish(info, sources, summaries, result)
        download = service.get(summaries[0]["download_id"])
        replacement = tmp_path / "revised.txt"
        replacement.write_text("A subsequent revision.")
        replacement.replace(lab.data_dir / download["file_path"])
        return finished

    monkeypatch.setattr(builds, "_finished", replace_edition)
    source = {"type": "url", "url": site.url("story.txt"), "confirmed_bytes": "unknown"}
    result = made(lab, lab.client.post("/api/datasets", json={"name": "story", "sources": [source]}).json()["id"])
    assert result.status == "failed" and result.error["code"] == "source_changed"
    (download,) = service.for_dataset(result.id)
    assert download["placed"] is None
    assert not (lab.data_dir / "datasets" / result.id / "sources" / "1-story.txt").exists()


def test_wait_checks_the_saved_checksum_before_reusing_a_changed_download(site, manager):
    site.files["edition.txt"] = Served(b"First edition")
    service = manager()
    done = settle(service, service.start(site.url("edition.txt"), "Edition", "edition.txt")["id"])
    final = service.data_dir / done["file_path"]
    final.write_bytes(b"Later edition")  # Same byte count as the recorded transfer.
    with pytest.raises(LabError) as caught:
        service.wait(done["id"], lambda: False)
    assert caught.value.code == "source_changed"

def test_older_completed_record_is_verified_in_place_once(site, manager, monkeypatch):
    from modellab.downloads.safefs import CompletedFile

    text = b"Original edition"
    site.files["edition.txt"] = Served(text)
    service = manager()
    done = settle(service, service.start(site.url("edition.txt"), "Edition", "edition.txt")["id"])
    with service._lock:
        record = service._records[done["id"]]
        record.pop("verified_identity")  # An old record knows the digest only.
        service._save(record)
    calls = []
    real = CompletedFile.sha256

    def count(self, *args):
        calls.append(self.name)
        return real(self, *args)

    monkeypatch.setattr(CompletedFile, "sha256", count)
    for _ in range(2):
        with service.wait(done["id"], lambda: False).open() as stream:
            assert stream.read() == text
    assert calls == ["edition.txt"]


def test_external_file_remains_on_its_selected_drive_after_a_verified_dataset_build(site, api, small_limits, tmp_path):
    from modellab.datasets.store import load_split
    from test_data_locations import location

    lab, manager, _ = api
    disk = tmp_path / "removable"
    lid = location(lab, disk)
    response = lab.client.put("/api/downloads/settings", json={"download_location_id": lid})
    assert response.status_code == 200, response.text
    body = story_text(150_000)
    site.files["book.txt"] = Served(body, drops=[75_000])
    source = {"type": "url", "url": site.url("book.txt"), "confirmed_bytes": len(body)}
    response = lab.client.post("/api/datasets", json={"name": "A book", "sources": [source]})
    info = made(lab, response.json()["id"])
    assert info.status == "ready", info.error
    record = manager.get(info.sources[0]["download_id"])
    assert record["location_id"] == lid and (disk / record["file_path"]).read_bytes() == body
    assert manager.detail(record["id"])["integrity"]["sha256_actual"] == hashlib.sha256(body).hexdigest()
    assert any(request["range"] == "bytes=75000-" for request in site.requests)
    assert not list((lab.data_dir / "datasets" / info.id / "sources").iterdir())
    disk.rename(tmp_path / "away")
    assert load_split(lab.data_dir, info.id, "train") + load_split(lab.data_dir, info.id, "val") == body.decode()
    assert manager.detail(record["id"])["download"]["location_connected"] is False


def test_a_small_url_can_keep_its_download_on_a_registered_drive(site, api, small_limits, tmp_path):
    from test_data_locations import location

    lab, service, _ = api
    disk = tmp_path / "drive"
    lid = location(lab, disk)
    lab.client.put("/api/downloads/settings", json={"download_location_id": lid})
    body = story_text(16_000)
    site.files["small.txt"] = Served(body)
    source = {"type": "url", "url": site.url("small.txt")}
    built = made(lab, lab.client.post("/api/datasets", json={"name": "Small", "sources": [source]}).json()["id"])
    assert built.status == "ready", built.error
    [download] = service.for_dataset(built.id)
    assert (disk / download["file_path"]).read_bytes() == body


def test_dangling_downloads_records_root_leaves_target_absent_and_system_running(tmp_path):
    from fastapi.testclient import TestClient
    from modellab.app import create_app
    from tests.conftest import TEST_HOSTS

    data = tmp_path / "lab"
    data.mkdir()
    unplugged = tmp_path / "missing-drive"
    (data / "downloads").symlink_to(unplugged, target_is_directory=True)
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        reply = client.get("/api/downloads")
        assert (reply.status_code, reply.json()["error"]["code"]) == (503, "downloads_unavailable")
        assert client.get("/api/system").status_code == 200
    assert not unplugged.exists()
