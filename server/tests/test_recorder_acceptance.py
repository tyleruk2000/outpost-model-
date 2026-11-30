"""Independent acceptance instruments, using synthetic bytes and local socket pairs."""
import hashlib
import io
import json
import socket
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from recorder_acceptance.observer import Body, ObservedSocket
from recorder_acceptance.parity import compare


def decode(kind, wire):
    file = io.BytesIO()
    body = Body(kind, file.write)
    for byte in wire:
        body.feed(bytes([byte]))
    return body, file


def test_representation_after_informational_status_fragmented_chunks_trailers():
    data = b"A\r\n\xff"
    wire = (b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"4;ext=y\r\n" + data + b"\r\n0\r\nX-Test: ok\r\n\r\n")
    body, output = decode("response", wire)
    assert output.getvalue() == data
    assert body.result() == {"status": 200, "bytes": 4, "sha256": hashlib.sha256(data).hexdigest(),
                             "complete": True, "error": None}


@pytest.mark.parametrize(("headers", "tail", "complete"), [
    (b"Content-Length: 20", b"abc", False), (b"Transfer-Encoding: chunked", b"5\r\nabc", False),
    (b"Transfer-Encoding: chunked", b"3\r\nabc\r\n", False), (b"Content-Length: 3", b"abc", True)])
def test_partial_prefix_survives_end(headers, tail, complete):
    body, output = decode("response", b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n\r\n" + tail)
    body.eof(orderly=True)
    assert body.result()["complete"] is complete
    assert output.getvalue() == b"abc"


def test_close_framing_needs_observed_orderly_eof():
    for orderly in [True, False]:
        body, _ = decode("response", b"HTTP/1.0 200 OK\r\n\r\nabc")
        body.eof(orderly=orderly)
        assert body.result()["complete"] is orderly


def test_request_route_scope_no_credentials_reported():
    body, output = decode("request", b"GET /capture/session/api/tags HTTP/1.1\r\nUser-Agent: private\r\n\r\n")
    assert body.result()["complete"]
    assert body.result()["target"] == "/capture/session/api/tags"
    assert "private" not in str(body.result())
    assert not output.getvalue()


def test_ambiguous_framing_and_budget_refuse_completion():
    body, _ = decode("response", b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\nxx")
    assert body.result()["error"] and not body.result()["complete"]
    body, _ = decode("response", b"x" * 65537)
    assert body.result()["error"]


def test_real_socket_short_write_and_failed_send_are_observed_only_after_success():
    tx, rx = socket.socketpair()
    sent = bytearray()

    class Short:
        attempts = 0

        def send(self, data):
            self.attempts += 1
            if self.attempts == 2:
                raise BrokenPipeError
            return tx.send(data[:3])

    with tx, rx:
        observed = ObservedSocket(Short(), sent.extend, lambda _: None, lambda: None)
        with pytest.raises(BrokenPipeError):
            observed.sendall(b"abcdef")
        assert rx.recv(16) == sent == b"abc"


def test_reader_feeds_actual_socket_bytes_before_parser():
    tx, rx = socket.socketpair()
    observed = bytearray()
    ended = []
    with tx, rx:
        tx.sendall(b"hello\nworld")
        tx.shutdown(socket.SHUT_WR)
        face = ObservedSocket(rx, lambda _: None, observed.extend, lambda: ended.append(True))
        with face.makefile("rb") as reader:
            assert reader.readline() == b"hello\n"
            assert reader.read() == b"world"
            assert observed == b"hello\nworld" and ended


def session_fixture(root, *, partial=False):
    cap = root / "capture"
    cap.mkdir()
    entries = []
    for index in [1, 2]:
        eid, key = f"e{index}", f"{index:032x}"
        req = b"{}"
        res = b"same"
        (cap / (eid + ".request")).write_bytes(req)
        (cap / (eid + ".response")).write_bytes(res)
        entries.append(dict(id=eid, turn_id="t", method="POST", path="/api/chat", status=200,
                            request_bytes=len(req), response_bytes=len(res), state="partial" if partial else "complete"))
        for role in ["relay", "recorder"]:
            dest = root / role
            dest.mkdir(exist_ok=True)
            meta = {"connection": key, "exchange": eid if role == "recorder" else None}
            for kind, content in [("request", req), ("response", res)]:
                if partial and kind == "response":
                    content = b"sam" if role == "relay" else b"same-more"
                (dest / f"{key}.{kind}").write_bytes(content)
                head = {"method":"POST", "target": ("/capture/s" if role == "relay" else "") + "/api/chat"} if kind == "request" else {"status":200}
                meta[kind] = dict(head, bytes=len(content), sha256=hashlib.sha256(content).hexdigest(),
                                  complete=not partial or kind == "request", error=None)
            (dest / f"{key}.json").write_text(json.dumps(meta))
    return {"id":"s", "exchanges":entries}, cap


def test_duplicate_content_keeps_both_connections_and_must_match_exact_bytes(tmp_path):
    manifest, cap = session_fixture(tmp_path)
    result = compare(manifest, cap, tmp_path)
    assert [row["exchange"] for row in result] == ["e1", "e2"]
    (cap / "e2.response").write_bytes(b"diff")
    with pytest.raises(ValueError, match="bytes|differ"):
        compare(manifest, cap, tmp_path)


def test_partial_lengths_compared_by_actual_common_prefix(tmp_path):
    manifest, cap = session_fixture(tmp_path, partial=True)
    result = compare(manifest, cap, tmp_path)
    assert result[0]["response"]["common_prefix_bytes"] == 3
    assert result[0]["response"]["comparison"] == "partial"
    (cap / "e2.response").write_bytes(b"samX")
    with pytest.raises(ValueError, match="prefix"):
        compare(manifest, cap, tmp_path)


def test_missing_or_ambiguous_identity_fails(tmp_path):
    manifest, cap = session_fixture(tmp_path)
    path = tmp_path / "recorder" / ("2".zfill(32) + ".json")
    meta = json.loads(path.read_text())
    meta["exchange"] = "e1"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        compare(manifest, cap, tmp_path)
    path.unlink()
    with pytest.raises(ValueError):
        compare(manifest, cap, tmp_path)


def test_cleanup_only_removes_matching_untagged_owned_image():
    from recorder_acceptance.assets import remove_overlay

    class Engine:
        def __init__(self):
            self.image = {"Id":"sha256:" + "a"*64, "Config":{"Labels":{"io.modellab.acceptance":"ours"}}, "RepoTags":[]}
            self.commands = []
        def _inspect(self, *args, **kwargs):
            return self.image
        def _docker(self, endpoint, *args):
            self.commands.append(args)

    engine = Engine()
    image = engine.image["Id"]
    with pytest.raises(ValueError):
        remove_overlay(engine, "sock", image, "other")
    engine.image["RepoTags"] = ["somebody:tag"]
    with pytest.raises(ValueError):
        remove_overlay(engine, "sock", image, "ours")
    assert not engine.commands
    engine.image["RepoTags"] = []
    remove_overlay(engine, "sock", image, "ours")
    assert engine.commands == [("image", "rm", "--no-prune", image)]


def test_terminal_capture_and_http_framing_are_separate(tmp_path):
    manifest, cap = session_fixture(tmp_path)
    manifest["exchanges"][0]["state"] = "partial"  # e.g. no final model event
    result = compare(manifest, cap, tmp_path)
    assert result[0]["response"]["comparison"] == "complete"


def test_real_preflight_authenticates_selected_manifest_and_model_bytes(tmp_path):
    from recorder_acceptance.assets import installed_manifest

    root = tmp_path / "models"
    manifest = root / "manifests/registry.ollama.ai/library/selected/local"
    manifest.parent.mkdir(parents=True)
    (root / "blobs").mkdir()
    with pytest.raises(ValueError, match="manifest"):
        installed_manifest(root, "selected:local")
    payload = b"test data"
    digest = hashlib.sha256(payload).hexdigest()
    descriptor = {"mediaType":"application/vnd.ollama.image.model", "size":len(payload), "digest":"sha256:"+digest}
    raw = json.dumps({"schemaVersion":2, "layers":[descriptor], "config":{**descriptor, "mediaType":"config"}}).encode()
    manifest.write_bytes(raw)
    blob = root / "blobs" / ("sha256-" + digest)
    blob.write_bytes(b"x" * len(payload))
    with pytest.raises(ValueError, match="digest"):
        installed_manifest(root, "selected:local")
    blob.write_bytes(payload)
    assert installed_manifest(root, "selected:local")["digest"] == hashlib.sha256(raw).hexdigest()


def test_tmpfs_snapshot_has_exact_bounded_representation_files(tmp_path):
    from recorder_acceptance.observer import snapshot
    import zipfile

    manifest, _ = session_fixture(tmp_path)
    root = tmp_path / "relay"
    saved = tmp_path / "independent.zip"
    receipt = snapshot(root, saved)
    assert receipt["sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
    with zipfile.ZipFile(saved) as data:
        assert len(data.namelist()) == len(manifest["exchanges"]) * 3
    (root / "unexpected").write_text("secret")
    with pytest.raises(ValueError):
        snapshot(root, tmp_path / "other.zip")


def test_interrupted_upstream_write_preserves_request_prefix(tmp_path):
    manifest, cap = session_fixture(tmp_path)
    key = "1".zfill(32)
    path = tmp_path / "recorder" / (key + ".json")
    meta = json.loads(path.read_text())
    manifest["exchanges"][0]["state"] = "interrupted"
    prefix = b"{"
    (path.parent / (key + ".request")).write_bytes(prefix)
    meta["request"].update(bytes=1, sha256=hashlib.sha256(prefix).hexdigest(), complete=False)
    path.write_text(json.dumps(meta))
    assert compare(manifest, cap, tmp_path)[0]["request"]["common_prefix_bytes"] == 1


def test_missing_http_framing_header_value_is_not_valid():
    body, _ = decode("response", b"HTTP/1.1 200 OK\r\nTransfer-Encoding:\r\n\r\n")
    assert body.result()["error"]


@pytest.mark.parametrize(("state", "status", "terminal", "offered", "needs_tools", "accept"), [
    ("failed", 500, False, [], False, False), ("complete", 200, False, [], False, False),
    ("complete", 200, True, [], False, True), ("complete", 200, True, [], True, False),
    ("complete", 200, True, [{"type":"function"}], True, True),
])
def test_positive_technical_generation_independent_of_answer_quality(tmp_path, state, status, terminal, offered, needs_tools, accept):
    from recorder_acceptance.journey import Journey
    runner = Journey(None, None, tmp_path, "model:local")
    exchange = {"turn_id":"turn", "method":"POST", "path":"/api/chat", "state":state, "status":status, "terminal_observed":terminal}
    record = {"result":{"state":state, "message":{"text":"The paint is GREEN. [99]", "unsupported":[99]}},
              "turn":{"id":"turn", "state":state},
              "rounds":[{"exchange":exchange, "request":{"tools":offered}, "backend_terminal":terminal}]}
    runner.generation(record, "example", require_tools=needs_tools)
    assert (not runner.problems) is accept


def test_cancellation_only_after_successful_active_generation():
    from recorder_acceptance.journey import writing_generation
    row = {"turn_id":"turn", "method":"POST", "path":"/api/chat", "state":"recording", "status":200}
    assert writing_generation(row, "turn")
    for change in ({"status":500}, {"status":None}, {"state":"complete"}, {"turn_id":"other"}, {"path":"/api/tags"}):
        assert not writing_generation({**row, **change}, "turn")


def test_sse_projection_dispatches_multiline_events_and_marks_unfinished_suffix():
    from recorder_acceptance.journey import facts
    good = (b'data: {"choices":[\r\ndata: {"delta":{"content":"first","tool_calls":[{"id":"one"}]}}]}\r\n\r\n')
    unfinished = b'data: {"choices":[{"delta":{"content":"second","tool_calls":[{"id":"two"}]}}]}\n'
    observed = facts(good + unfinished, "compatibility")
    assert observed["visible_text"] == "first" and observed["tool_call_fields"] == [{"id":"one"}]
    assert observed["unreadable_remainder"] and not observed["backend_terminal"]
    complete = facts(good + b"data: [DONE]\n\n", "compatibility")
    assert complete["backend_terminal"] and not complete["unreadable_remainder"]
    bad = facts(good + b'data: {bad}\n\n' + good, "compatibility")
    assert bad["visible_text"] == "first" and bad["unreadable_remainder"]


@pytest.mark.parametrize("failure", ["directory", "snapshot-and-diagnostic", "cleanup-too"])
def test_resource_cleanup_survives_evidence_write_errors(failure, tmp_path, monkeypatch):
    import errno
    from recorder_acceptance import assets
    rt = assets.AcceptanceRuntime(tmp_path, {"models":tmp_path/"models", "ollama":"example:local"})
    journal = {"session_id":"sid"}
    exhausted = OSError(errno.ENOSPC, "Fixture observation out of space")
    rt.state.mkdir(parents=True)
    lease = rt.state / "active.json"
    lease.write_text(json.dumps(journal))
    calls = []
    def cleanup(self, value):
        calls.append(value)
        if failure == "cleanup-too":
            raise RuntimeError("Unverified container identity")
        lease.unlink(missing_ok=True)
    def full(*args, **kwargs):
        raise exhausted
    monkeypatch.setattr(assets.DockerRuntime, "_cleanup", cleanup)
    monkeypatch.setattr(rt, "_owned", lambda *a, **kw: {"State":{"Running":True}})
    monkeypatch.setattr(rt, "_snapshot", full)
    monkeypatch.setattr(assets, "save", full)
    if failure == "directory":
        monkeypatch.setattr(Path, "mkdir", full)
    for _ in range(2):
        with pytest.raises(Exception, match="Unverified container identity" if failure == "cleanup-too" else "out of space"):
            rt._cleanup(journal)
    assert calls == [journal, journal]
    assert lease.exists() is (failure == "cleanup-too")


@pytest.mark.parametrize("survived", [True, False])
def test_terminal_guide_reads_exact_evidence_after_failed_admission(survived, tmp_path, monkeypatch, capsys):
    import http.client
    import runpy

    text = (SCRIPTS.parent / "docs/outpost-recorder.md").read_text()
    source = text.split("### Run a question from a terminal", 1)[1].split("```python\n", 1)[1].split("\n```", 1)[0]
    example = tmp_path / "record.py"
    example.write_text(source)
    doc = tmp_path / "words.txt"
    doc.write_text("Lanterns")
    requests = []
    operation = {}
    live = False

    class Reply(io.BytesIO):
        status = 200
        def getheader(self, key):
            return str(len(self.getvalue()))

    class PrivateLab:
        def __init__(self, *a, **kw):
            pass
        def request(self, method, path, *args):
            nonlocal operation, live
            path = path.removeprefix("/api/recorder")
            requests.append((method, path))
            if method == "POST":
                kind = path.split("/")[-1]
                operation = {"kind":kind, "id":"op-"+kind, "session_id":"sid", "turn_id":"tid" if kind == "turns" else None,
                             "state":"failed" if kind == "turns" else "succeeded", "error":"capture write failed"}
                if kind in ("start","stop"):
                    live = kind == "start"
                obj = {"operation":operation}
            elif path == "":
                obj = {"operation":operation, "runtime":{"session_id":"sid" if live else None, "isolation":{}}}
            elif path == "/sessions/sid":
                obj = {"capture":{"turns":[{"id":"tid","state":"interrupted"}]}, "session":{
                    "documents":[{"state":"ready","extraction":"done","text_chars":8}],
                    "confirmed_turn_ids":["tid"] if survived else []}}
            elif path == "/sessions/sid/turns/tid/result":
                obj = {"source":"read","state":"complete","observed_at":"fixture","message":{"text":"Saved despite capture failure"}}
            elif path == "/sessions/sid/export":
                self.bytes = b"fixture archive"
                return
            else:
                raise AssertionError(path)
            self.bytes = json.dumps(obj).encode()
        def getresponse(self):
            return Reply(self.bytes)
        def close(self):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(http.client, "HTTPConnection", PrivateLab)
    monkeypatch.setattr(sys, "argv", [str(example), "fixture:local", str(doc), "Question?"])
    with pytest.raises(SystemExit) as failure:
        runpy.run_path(str(example), run_name="__main__")
    output = capsys.readouterr().out
    assert failure.value.code != 0 and "capture write failed" in output and "interrupted" in output
    assert (("GET", "/sessions/sid/turns/tid/result") in requests) is survived
    if survived:
        assert "Saved despite capture failure" in output
    else:
        assert "No independent Outpost" in output
    assert ("POST", "/stop") in requests and (tmp_path / "recorder-sid.zip").exists()


def test_missing_round_or_raw_terminal_evidence_prevents_acceptance(tmp_path):
    from recorder_acceptance.journey import Journey
    runner = Journey(None, None, tmp_path, "model:local")
    record = {"result":{"state":"complete"}, "turn":{"id":"tid","state":"complete"}, "rounds":[]}
    runner.generation(record, "tools-enabled", require_tools=True)
    assert len(runner.problems) == 2
    runner.problems.clear()
    record["rounds"] = [{"exchange":{"turn_id":"tid","method":"POST","path":"/api/chat","status":200,
                                     "state":"complete","terminal_observed":True},
                         "request":{}, "backend_terminal":False}]
    runner.generation(record, "after-cancel")
    assert runner.problems


def test_preflight_refuses_curated_anchor_until_native_name_is_published(tmp_path, monkeypatch):
    from modellab.recorder import model_assets
    from recorder_acceptance.assets import installed_manifest
    from test_recorder_model_assets import NATIVE_TAG, TAG_FILE, current_store

    root = tmp_path / "models"
    canonical, anchor = current_store(root)
    monkeypatch.setattr(model_assets, "LEGACY_ANCHOR_DIGEST", anchor)
    native = root / NATIVE_TAG
    target = native.readlink()
    native.unlink()
    with pytest.raises(ValueError, match="native tag"):
        installed_manifest(root, "qwen3:0.6b")

    native.symlink_to(target)
    receipt = installed_manifest(root, "qwen3:0.6b")
    assert (receipt["layout"], receipt["digest"]) == ("manifests-v2", canonical)

    # An older store can have the canonical bytes directly at the legacy name.
    (root / TAG_FILE).write_bytes(native.read_bytes())
    native.unlink()
    receipt = installed_manifest(root, "qwen3:0.6b")
    assert (receipt["layout"], receipt["digest"]) == ("manifests", canonical)


def test_preflight_uses_native_tag_digest_and_refuses_noncanonical_link(tmp_path):
    from recorder_acceptance.assets import installed_manifest
    root = tmp_path / "models"
    blobs = root / "blobs"
    blobs.mkdir(parents=True)
    payload = b"local fixture weights"
    ident = hashlib.sha256(payload).hexdigest()
    layer = {"mediaType":"application/vnd.ollama.image.model", "digest":"sha256:"+ident, "size":len(payload)}
    canonical = {"schemaVersion":2,"layers":[layer],"config":dict(layer,mediaType="config")}
    raw = json.dumps(canonical,separators=(",",":")).encode()
    manifest_digest = hashlib.sha256(raw).hexdigest()
    (blobs / ("sha256-"+manifest_digest)).write_bytes(raw)
    (blobs / ("sha256-"+ident)).write_bytes(payload)
    native = root / "manifests-v2/ollama.com/library/selected/local"
    native.parent.mkdir(parents=True)
    native.symlink_to("../../../../blobs/sha256-"+manifest_digest)
    legacy = root / "manifests/registry.ollama.ai/library/selected/local"
    legacy.parent.mkdir(parents=True)
    anchor_layer = {"mediaType":"application/vnd.docker.distribution.manifest.v2+json","digest":"sha256:"+manifest_digest,"size":len(raw)}
    legacy.write_text(json.dumps(dict(canonical,layers=[layer,anchor_layer])))
    assert installed_manifest(root,"selected:local")["digest"] == manifest_digest
    native.unlink()
    native.symlink_to(legacy)
    with pytest.raises(ValueError):
        installed_manifest(root,"selected:local")
    native.unlink()
    native.symlink_to("../../../../blobs/sha256-"+manifest_digest)
    canonical_blob = blobs / ("sha256-"+manifest_digest)
    canonical_blob.unlink()
    canonical_blob.symlink_to(legacy)
    with pytest.raises(ValueError, match="unsafe"):
        installed_manifest(root,"selected:local")
    canonical_blob.unlink()
    canonical_blob.write_bytes(b"wrong bytes")
    with pytest.raises(ValueError, match="digest"):
        installed_manifest(root,"selected:local")
