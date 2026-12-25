"""Outpost-shaped loopback fixture. All text in this library is synthetic."""
import hashlib
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from shared_deletion import delete_item

PREFIX = "/api/datasets/outpost-mcp/"
VERSION = "2026-07-28"
META = "io.modelcontextprotocol/"
TEXT = "Document: Example, page 2\n  Rain & <script>\n\nWater…\n(Cut short here: the rest is longer than can be sent.)"
SEARCH = 'From the library, for "rain":\nPassage 42 (document, Example, page 2): Rain.\n1 in all.'


@contextmanager
def outpost():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parms = msg["params"]
            assert self.path == "/mcp" and msg["jsonrpc"] == "2.0"
            assert self.headers["Mcp-Method"] == msg["method"]
            assert self.headers["MCP-Protocol-Version"] == parms["_meta"][META + "protocolVersion"] == VERSION
            assert parms["_meta"][META + "clientCapabilities"] == {}
            assert not self.headers.get("Authorization") and not self.headers.get("Cookie")
            name = parms.get("name")
            calls.append((msg["method"], name, parms.get("arguments")))
            result = {"resultType": "complete", "_meta": {META + "serverInfo": {"name": "outpost"}}}
            if msg["method"] == "tools/list":
                result["tools"] = [{"name": n} for n in ("search_library", "read_passage")]
            else:
                assert self.headers["Mcp-Name"] == name and name in ("search_library", "read_passage")
                result.update(content=[{"type": "text", "text": SEARCH if name == "search_library" else TEXT}], isError=False)
            data = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", calls
        finally:
            server.shutdown()
            thread.join()


def test_real_preview_then_build_offline(lab):
    with outpost() as (address, calls):
        def post(op, **params):
            answer = lab.client.post(PREFIX + op, json={"address": address, **params})
            assert answer.status_code == 200, answer.text
            assert answer.headers["cache-control"] == "no-store"
            return answer.json()
        assert post("connect")["available"]
        assert post("search", query="rain")["results"][0]["passage_id"] == 42
        preview = post("read", passage_id=42)
        assert preview["text"] == TEXT
        assert calls == [("tools/list", None, None), ("tools/call", "search_library", {"query": "rain", "page": 1}),
                         ("tools/call", "read_passage", {"passage": 42})]
    source = {"type": "outpost_mcp", "receipt_id": preview["receipt_id"]}
    answer = lab.client.post("/api/datasets", json={"name": "Fixture", "sources": [source, {"type": "sample"}], "private": True})
    assert answer.status_code == 200, answer.text
    made = answer.json()
    assert made["status"] == "ready" and made["private"]
    origin = made["sources"][0]
    assert origin["endpoint"] == address + "/mcp" and origin["passage_id"] == 42
    assert origin["sha256"] == hashlib.sha256(TEXT.encode()).hexdigest()
    assert origin["heading"] == TEXT.splitlines()[0] and origin["captured_at"] == preview["captured_at"]
    assert origin["bytes"] == len(TEXT.encode()) and origin["files"] == 1
    copies = lab.data_dir.joinpath("datasets", made["id"], "sources").iterdir()
    assert TEXT.encode() in [copy.read_bytes() for copy in copies]
    assert delete_item(lab.client, "upload", preview["receipt_id"]).status_code == 200
    assert lab.client.get("/api/datasets/" + made["id"]).json()["sources"][0] == origin


@pytest.mark.parametrize("address", ["https://example.org", "http://169.254.169.254", "127.1",
    "http://user@127.0.0.1", "http://[::ffff:127.0.0.1]", "http://[fe80::1%25eth0]",
    "http://127.0.0.1?x=1", "http://127.0.0.1/api", "http://0.0.0.0", "http://127.0.0.1#top"])
def test_refuses_other_destinations(lab, address):
    assert lab.client.post(PREFIX + "connect", json={"address": address}).status_code in (400, 422)


def test_cannot_claim_normal_upload_as_outpost(lab):
    uploaded = lab.client.post("/api/uploads", files={"file": (".outpost-mcp.json", b"{}", "application/json")}).json()
    response = lab.client.post("/api/datasets", json={"name": "Forgery", "sources": [{"type": "outpost_mcp", "receipt_id": uploaded["id"]}]})
    assert response.json()["error"]["code"] == "outpost_receipt_unavailable"


def _saved(lab):
    from modellab.datasets import outpost_mcp_receipts as receipts
    return receipts.save(lab.data_dir, "http://127.0.0.1/mcp", 42, TEXT)


@pytest.mark.parametrize("damage", ["text", "heading", "endpoint", "size", "time", "symlink"])
def test_damaged_receipt_never_builds(lab, damage):
    from modellab.datasets.outpost_mcp_receipts import SIDECAR
    preview = _saved(lab)
    directory = lab.data_dir / "uploads" / preview["receipt_id"]
    sidecar = directory / SIDECAR
    meta = json.loads(sidecar.read_bytes())
    if damage == "text":
        (directory / "passage-42.txt").write_text(TEXT + "changed")
    elif damage == "symlink":
        sidecar.rename(directory / "moved")
        sidecar.symlink_to("moved")
    else:
        fields = {"heading": ("heading", "Note: Other"), "endpoint": ("endpoint", "http://localhost/mcp"),
                  "size": ("bytes", 1), "time": ("captured_at", "2020-01-01T00:00:00+00:00")}
        key, value = fields[damage]
        meta[key] = value
        sidecar.write_text(json.dumps(meta))
    response = lab.client.post("/api/datasets", json={"name": "Try", "sources": [
        {"type": "outpost_mcp", "receipt_id": preview["receipt_id"]}]})
    assert response.json()["error"]["code"] == "outpost_receipt_unavailable"
    assert lab.client.get("/api/datasets").json() == []


def test_reserved_quota_expiry_and_reset(lab, monkeypatch):
    from datetime import UTC, datetime, timedelta
    from modellab.datasets import builds, outpost_mcp_receipts as receipts, uploads
    from modellab.datasets.sources import OutpostMcpSource
    from modellab.errors import LabError
    monkeypatch.setattr(receipts, "QUOTA_COUNT", 1)
    preview = _saved(lab)
    rid = preview["receipt_id"]
    with pytest.raises(LabError, match="limit"):
        _saved(lab)
    with builds.reserve_uploads(lab.data_dir, "fixture", [OutpostMcpSource(type="outpost_mcp", receipt_id=rid)]):
        assert delete_item(lab.client, "upload", rid).status_code == 409
    assert uploads.clear_stale_uploads(lab.data_dir, datetime.now(UTC) + timedelta(days=2)) == [rid]
    new_id = _saved(lab)["receipt_id"]
    plan = lab.client.get("/api/settings/reset-preview").json()
    response = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
    assert response.is_success, response.text
    assert not (lab.data_dir / "uploads" / new_id).exists()


def test_interrupted_preview_never_publishes(lab, monkeypatch):
    from modellab.datasets import outpost_mcp_receipts as receipts
    from modellab.downloads.safefs import Folder
    original = Folder.open
    def fail(self, name, mode, **kwargs):
        if name == receipts.SIDECAR:
            raise OSError("fixture write failure")
        return original(self, name, mode, **kwargs)
    monkeypatch.setattr(Folder, "open", fail)
    with pytest.raises(OSError):
        _saved(lab)
    assert not list((lab.data_dir / "uploads").iterdir())


def test_export_reimport_preserves_raw_origin_and_cleaned_rows(lab, tmp_path):
    from modellab.datasets.export_read import read_export
    from modellab.datasets import records
    preview = _saved(lab)
    response = lab.client.post("/api/datasets", json={"name": "Cleaned", "private": True,
        "sources": [{"type": "outpost_mcp", "receipt_id": preview["receipt_id"]}], "cleaning": [{"name": "whitespace"}]})
    info = response.json()
    assert info["status"] == "ready", info
    folder = tmp_path / "exported"
    url = "/api/datasets/" + info["id"] + "/export"
    assert lab.client.post(url, json={"folder": str(folder)}).status_code == 409
    response = lab.client.post(url, json={"folder": str(folder), "confirm_private": True})
    assert response.is_success, response.text
    restored = read_export(folder, tmp_path / "read", max_bytes=100000)
    assert restored["private"] and restored["sources"] == info["sources"]
    assert restored["sources"][0]["sha256"] == hashlib.sha256(TEXT.encode()).hexdigest()
    assert (tmp_path / "read").exists()
    dataset_dir = lab.data_dir / "datasets" / info["id"]
    for short, split in records.FILE_SPLITS.items():
        prepared = list(records.iter_rows(records.split_files(dataset_dir, info["data_files"], short)))
        assert prepared == list(records.iter_rows(sorted((folder / "data").glob(split + "-*.parquet"))))
        assert all(row["source"] == 0 for row in prepared)
    assert "  Rain" not in (folder / "train.txt").read_text()

    imported = lab.client.post("/api/datasets", json={"name": "Restored", "sources": [{"type": "export", "path": str(folder)}]})
    again = _settled(lab, imported.json()["id"])
    assert again["status"] == "ready", again
    assert again["sources"][0]["imported_from"] == str(folder)
    assert again["private"] and again["fingerprint"] != ""
    assert {key: again["sources"][0][key] for key in preview if key not in ("text", "receipt_id")} == {
        key: value for key, value in preview.items() if key not in ("text", "receipt_id")}
    assert again["train_chars"] == info["train_chars"] and again["val_chars"] == info["val_chars"]


def _settled(lab, identifier):
    until = time.monotonic() + 6
    while time.monotonic() < until:
        info = lab.client.get("/api/datasets/" + identifier).json()
        if info["status"] != "building":
            return info
        time.sleep(0.01)
    pytest.fail("Dataset fixture did not settle")


def test_retry_uses_verified_local_reply(lab, monkeypatch):
    from modellab.datasets import builds
    from modellab.errors import LabError
    preview = _saved(lab)
    original = builds._gather
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(builds, "_gather", original)
        raise LabError("fixture_stop", "Interrupted fixture")
    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    monkeypatch.setattr(builds, "_gather", fail_once)
    response = lab.client.post("/api/datasets", json={"name": "Retry", "sources": [
        {"type": "outpost_mcp", "receipt_id": preview["receipt_id"]}]})
    identifier = response.json()["id"]
    assert _settled(lab, identifier)["status"] == "failed"
    assert lab.client.post("/api/datasets/" + identifier + "/retry").is_success
    ready = _settled(lab, identifier)
    assert ready["status"] == "ready" and ready["sources"][0]["sha256"] == preview["sha256"]


def test_quota_checked_across_preview_writers(lab, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from modellab.datasets import outpost_mcp_receipts as receipts
    from modellab.errors import LabError
    monkeypatch.setattr(receipts, "QUOTA_BYTES", len(TEXT.encode()))
    def save(_):
        try:
            _saved(lab)
            return "saved"
        except LabError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, range(2))) == ["outpost_preview_quota", "saved"]




def test_search_exact_pages_empty_and_ambiguous_replies():
    from modellab.datasets import outpost_mcp as mcp
    from modellab.errors import LabError
    header = 'From the library, for "rain":\n'
    row = "Passage {} (note, A, heading): Opaque excerpt."
    first = "\n".join(row.format(n) for n in range(1, 7))
    page1 = header + first + "\nShowing 1 to 6 of 7. Ask again with page 2 for more."
    assert mcp.parse_search(page1, "rain", 1)["next_page"] == 2
    page2 = header + row.format(7) + "\nShowing 7 to 7 of 7; that is the last page."
    assert mcp.parse_search(page2, "rain", 2)["next_page"] is None
    empty = """Nothing in the library's documents or notes matches "rain". Try other words, or say the library does not hold it. Documents are added under Library."""
    assert mcp.parse_search(empty, "rain", 1) == {"results": [], "next_page": None}
    for invalid in (page1.replace("Passage 2", "Passage 1"), page1.replace("1 to 6", "5 to 6"),
                    page1[:100], SEARCH.replace("42", "9007199254740992"), SEARCH.replace("1 in all", "2 in all")):
        with pytest.raises(LabError):
            mcp.parse_search(invalid, "rain", 1)
    missing = "There is no passage 42 in the library's documents and notes. Search again with search_library."
    with pytest.raises(LabError, match="no longer holds"):
        mcp.passage_heading(missing, 42)


@pytest.mark.parametrize("body", [
    {"address": "127.0.0.1", "query": "first\nsecond"},
    {"address": "127.0.0.1", "query": "a", "page": 6},
    {"address": "127.0.0.1", "query": "a", "tool": "search_library"},
])
def test_search_rejects_invalid_arguments_before_contact(lab, body):
    assert lab.client.post(PREFIX + "search", json=body).status_code == 422
    assert lab.client.post(PREFIX + "search", json={"address": "127.0.0.1", "query": "x" * 5000}).status_code == 413


@pytest.mark.parametrize("query,allowed", [
    ("\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645", True),  # Persian with a zero-width non-joiner
    ("\u0915\u094d\u200d\u0937", True),  # Devanagari with a zero-width joiner
    ("\u200crain", False), ("rain\u200d", False), ("rain\u200c\u200cfall", False), ("rain \u200c fall", False),
    ("rain\u200bfall", False), ("rain\u202efall", False), ("first\tsecond", False),
])
def test_search_query_allows_a_joiner_only_between_visible_characters(query, allowed):
    from pydantic import ValidationError
    from modellab.datasets.outpost_mcp_routes import Search
    if allowed:
        assert Search.model_validate({"address": "127.0.0.1", "query": query}).query == query
    else:
        with pytest.raises(ValidationError):
            Search.model_validate({"address": "127.0.0.1", "query": query})


def test_admission_burst_concurrency_and_window(monkeypatch):
    from modellab.datasets import outpost_mcp as mcp
    from modellab.errors import LabError
    now = [0.]
    monkeypatch.setattr(mcp.time, "monotonic", lambda: now[0])
    gate = mcp.Admission()
    with gate.enter(), gate.enter(), pytest.raises(LabError, match="limit"), gate.enter():
        pass
    for _ in range(8):
        with gate.enter():
            pass
    with pytest.raises(LabError), gate.enter():
        pass
    for second in range(1, 51):
        now[0] = second
        with gate.enter():
            pass
    now[0] = 51
    with pytest.raises(LabError), gate.enter():
        pass
    now[0] = 61
    with gate.enter():
        assert gate.active == 1
    assert gate.active == 0


@pytest.mark.parametrize("problem,expected", [
    ("ok", "ok"), ("missing tool", "unavailable"), ("wrong id", "outpost_reply"), ("foreign server", "outpost_reply"),
    ("wrong content", "outpost_reply"), ("protocol error", "outpost_reply"), ("redirect", "outpost_unavailable"),
    ("rate limit", "outpost_busy"), ("encoded", "outpost_reply"), ("large", "outpost_reply_large"),
    ("trickle", "outpost_timeout"), ("idle", "outpost_timeout"), ("invalid UTF", "outpost_reply"),
])
def test_bounded_transport(lab, monkeypatch, problem, expected):
    import asyncio
    import httpx
    from modellab.datasets import outpost_mcp as mcp
    real_client = httpx.AsyncClient
    seen = []
    closed = []

    class Body(httpx.AsyncByteStream):
        def __init__(self, payload):
            self.payload = payload

        async def __aiter__(self):
            if problem == "trickle":
                while True:
                    await asyncio.sleep(0.001)
                    yield b" "
            yield self.payload

        async def aclose(self):
            closed.append(True)

    def respond(request):
        seen.append(request)
        # Entering HTTPS localhost uses a pinned socket destination with the
        # original name for certificate verification and the HTTP Host header.
        assert request.url.host == "127.0.0.1"
        assert request.extensions["sni_hostname"] == "localhost"
        assert request.headers["host"] == "localhost:8080"
        assert request.extensions["timeout"]["read"] == mcp.IDLE_SECONDS
        if problem == "idle":
            raise httpx.ReadTimeout("fixture")
        message = json.loads(request.content)
        result = {"resultType": "complete", "_meta": {META + "serverInfo": {"name": "outpost"}},
                  "tools": [{"name": name} for name in ("read_passage", "search_library")]}
        envelope = {"id": message["id"], "jsonrpc": "2.0", "result": result}
        status = {"redirect": 307, "rate limit": 429}.get(problem, 200)
        if problem == "foreign server":
            result["_meta"][META + "serverInfo"]["name"] = "elsewhere"
        elif problem == "wrong id":
            envelope["id"] = "wrong"
        elif problem == "missing tool":
            result["tools"].pop()
        elif problem == "wrong content":
            result["tools"] = "wrong"
        elif problem == "protocol error":
            envelope["error"] = {"message": "sensitive remote details"}
        headers = {"content-type": "application/json"}
        if problem == "redirect":
            headers["location"] = "http://127.0.0.1:4321/mcp"
        if problem == "encoded":
            headers["content-encoding"] = "gzip"
        data = json.dumps(envelope).encode()
        if problem == "large":
            data = b"x" * (mcp.DISCOVERY_BYTES + 1)
        elif problem == "invalid UTF":
            data = b"\xff"
        return httpx.Response(status, headers=headers, stream=Body(data))

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return real_client(**kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(mcp.httpx, "AsyncClient", client)
    if problem == "trickle":
        monkeypatch.setattr(mcp, "TOTAL_SECONDS", 0.025)
    response = lab.client.post(PREFIX + "connect", json={"address": "https://localhost:8080"})
    assert len(seen) == 1
    if expected in ("ok", "unavailable"):
        assert response.json()["available"] is (expected == "ok")
    else:
        assert response.json()["error"]["code"] == expected, response.text
        assert "sensitive remote details" not in response.text
    if problem != "idle":
        assert closed
    assert lab.app.state.outpost_mcp_admission.active == 0


def test_disconnect_closes_rpc_and_releases_admission(lab, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from modellab.datasets import outpost_mcp as mcp, outpost_mcp_routes as routes
    from modellab.errors import LabError

    async def exercise():
        opened = asyncio.Event()
        cancelled = asyncio.Event()
        async def pending(*args):
            opened.set()
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        async def disconnected():
            await opened.wait()
            return True
        monkeypatch.setattr(mcp, "rpc", pending)
        req = SimpleNamespace(app=lab.app, is_disconnected=disconnected)
        with pytest.raises(LabError, match="cancelled"):
            await routes._call(req, "http://127.0.0.1/mcp")
        assert cancelled.is_set() and lab.app.state.outpost_mcp_admission.active == 0
    asyncio.run(exercise())


@pytest.mark.parametrize("override,expected", [({}, True), ({"private": False}, False)])
def test_privacy_default_and_explicit_choice(lab, override, expected):
    preview = _saved(lab)
    made = lab.client.post("/api/datasets", json={"name": "Household", **override,
        "sources": [{"type": "outpost_mcp", "receipt_id": preview["receipt_id"]}]})
    assert made.json()["private"] is expected


@pytest.mark.parametrize("address,canonical", [
    ("192.168.2.1:8080", "http://192.168.2.1:8080/mcp"),
    ("https://10.4.5.6:443/mcp", "https://10.4.5.6/mcp"),
    ("localhost:8000/mcp/", "http://localhost:8000/mcp"),
    ("[fc09::a]:9000", "http://[fc09::a]:9000/mcp"),
    ("fdac::1", "http://[fdac::1]/mcp"), ("::1", "http://[::1]/mcp"),
])
def test_canonical_local_address(address, canonical):
    from modellab.datasets.outpost_mcp import endpoint
    assert endpoint(address) == canonical


@pytest.mark.parametrize("title,excerpt", [("Maps (revised): drainage", "Rainfall."),
                                          ("Maps", "Rain (wet): expected.")])
def test_search_keeps_ambiguous_rows_opaque(title, excerpt):
    from modellab.datasets import outpost_mcp as mcp
    line = f"Passage 42 (document, {title}): {excerpt}"
    text = f'From the library, for "rain":\n{line}\n1 in all.'
    row = mcp.parse_search(text, "rain", 1)["results"][0]
    assert row == {"passage_id": 42, "kind": "document", "display_text": line, "label": "", "excerpt": ""}


@pytest.mark.parametrize("replace", ["never", "at sync", "during rollback"])
def test_failed_publication_removes_own_text_and_frees_quota(lab, monkeypatch, tmp_path, replace):
    from modellab.datasets import outpost_mcp as mcp, outpost_mcp_receipts as receipts
    from modellab.downloads.safefs import Folder
    original = Folder.fsync
    root = lab.data_dir / "uploads"
    moved = tmp_path / "moved"
    replaced = []

    def replace_entry(published):
        published.rename(moved)
        published.mkdir()
        (published / "keep.txt").write_text("Replacement")

    def fail_once(directory, strict=False):
        if directory.path == root and not replaced:
            published, = [p for p in root.iterdir() if not p.name.startswith(".")]
            replaced.append(published)
            if replace == "at sync":
                replace_entry(published)
            raise OSError("fixture parent sync failure")
        return original(directory, strict)

    rename = Folder.rename_exclusive
    def swap_after_identity_check(directory, name, dest, target):
        if replace == "during rollback" and replaced and name == replaced[0].name and target.startswith(".rollback-"):
            replace_entry(root / name)
        return rename(directory, name, dest, target)

    async def read_passage(_address, tool, arguments):
        assert tool == "read_passage" and arguments == {"passage": 42}
        return TEXT

    monkeypatch.setattr(receipts, "QUOTA_COUNT", 1)
    monkeypatch.setattr(Folder, "fsync", fail_once)
    monkeypatch.setattr(Folder, "rename_exclusive", swap_after_identity_check)
    monkeypatch.setattr(mcp, "rpc", read_passage)
    body = {"address": "localhost", "passage_id": 42}
    failed = lab.client.post(PREFIX + "read", json=body)
    assert failed.status_code == 507 and failed.json()["error"]["code"] == "outpost_preview_storage"
    if replace != "never":
        assert [p.name for p in moved.iterdir()] == []
        assert (replaced[0] / "keep.txt").read_text() == "Replacement"
        assert list(root.iterdir()) == replaced
    else:
        assert list(root.iterdir()) == []
    assert lab.client.post(PREFIX + "read", json=body).is_success


@pytest.mark.parametrize("when", ["at sync", "during claim"])
def test_failed_preview_scrubs_moved_child_and_preserves_replacement(lab, monkeypatch, tmp_path, when):
    from modellab.datasets import outpost_mcp as mcp, outpost_mcp_receipts as receipts
    from modellab.downloads.safefs import Folder
    original_sync = Folder.fsync
    original_rename = Folder.rename_exclusive
    original_unlink = Folder.unlink
    uploads = lab.data_dir / "uploads"
    moved = tmp_path / "original.txt"
    raw = []

    def swap():
        raw[0].rename(moved)
        raw[0].write_bytes(b"Replacement child")

    def fail_parent(directory, strict=False):
        if directory.path == uploads and strict and not raw:
            find, = list(uploads.glob("*/passage-42.txt"))
            raw.append(find)
            assert find.read_bytes() == TEXT.encode()
            if when == "at sync":
                swap()
            raise OSError("fixture parent sync failed")
        return original_sync(directory, strict)

    # Exercise a swap in the interval before the old unlink or the new claim.
    def before_entry_change(name):
        if when == "during claim" and raw and name == raw[0].name and not moved.exists():
            swap()

    def rename(directory, name, dest, target):
        before_entry_change(name)
        return original_rename(directory, name, dest, target)

    def unlink(directory, name):
        before_entry_change(name)
        return original_unlink(directory, name)

    async def read_fixture(address, tool, arguments):
        return TEXT
    monkeypatch.setattr(mcp, "rpc", read_fixture)
    monkeypatch.setattr(receipts, "QUOTA_COUNT", 1)
    monkeypatch.setattr(Folder, "fsync", fail_parent)
    monkeypatch.setattr(Folder, "rename_exclusive", rename)
    monkeypatch.setattr(Folder, "unlink", unlink)
    body = {"address": "localhost", "passage_id": 42}
    failed = lab.client.post(PREFIX + "read", json=body)
    assert failed.status_code == 507
    assert raw[0].read_bytes() == b"Replacement child"
    assert moved.read_bytes() == b""
    assert list(raw[0].parent.iterdir()) == raw
    assert lab.client.post(PREFIX + "read", json=body).is_success


@pytest.mark.parametrize("replace", [False, True])
def test_failed_staging_open_removes_only_original_empty_directory(lab, monkeypatch, tmp_path, replace):
    from modellab.downloads.safefs import Folder
    original = Folder.folder
    uploads = lab.data_dir / "uploads"
    moved = tmp_path / "old-staging"

    def fail_first_open(parent, name, create=False):
        if parent.path == uploads and name.startswith(".staging-"):
            if replace:
                (uploads / name).rename(moved)
                (uploads / name).mkdir()
                (uploads / name / "keep").write_text("mine")
            raise OSError("fixture directory open failed")
        return original(parent, name, create)
    monkeypatch.setattr(Folder, "folder", fail_first_open)
    with pytest.raises(OSError):
        _saved(lab)
    entries = list(uploads.iterdir())
    if replace:
        assert len(entries) == 1 and (entries[0] / "keep").read_text() == "mine"
        assert list(moved.iterdir()) == []
    else:
        assert entries == []
