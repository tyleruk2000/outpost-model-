"""Protocol fixtures for host coordination. These replies are constructed test data."""
import base64
import io
import json
import os
import threading
import time
import zipfile

import pytest

from modellab.recorder.capture import CaptureStore
from modellab.recorder.runtime import IsolationReport, RuntimeFailure, RuntimeHandle

BASE = "/api/recorder"
SAMPLE = b'{"message":{"content":"Fixture [1] [7]"},"done":true}\n'


# The longest a test waits for an operation to settle. An upper bound only, generous for a
# heavily loaded machine: a settled operation is not waited for any longer.
WAIT_SECONDS = 60


def wait_for(read, predicate):
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        value = read()
        if predicate(value):
            return value
        time.sleep(.01)
    raise AssertionError(f"Timed out after {WAIT_SECONDS} seconds waiting for fixture: {value}")


class ProtocolRuntime:
    """The same bounded operations as DockerRuntime, driving a real on-disk capture."""
    revision = "a" * 40
    tools_enabled = False

    def __init__(self, root):
        self.state = root / "recorder"
        self.capture_root = root / "captures"
        self.model_root = root.parent / "fixture-models"
        self.source = root.parent / "fixture-source"
        self.calls = []
        self.rows = {}
        self.wrote = threading.Event()
        self.scenario = "fast"
        self.import_state = "done"
        self.winning_state = "stopped"

    def prepare(self):
        self.state.mkdir(exist_ok=True, mode=0o700)
        result = {"revision": self.revision, "outpost": "sha256:" + "a"*64, "helper": "sha256:" + "b"*64}
        (self.state / "images.json").write_text(json.dumps(result))
        return result

    def start(self, sid, model, capture_root, model_root):
        assert capture_root == self.capture_root and model_root == self.model_root
        if model == "absent:local":
            raise RuntimeFailure("Install this exact local model first.")
        from modellab.recorder.runtime import DockerRuntime
        self.state.mkdir(exist_ok=True, mode=0o700)
        CaptureStore(self.capture_root)
        pairing = DockerRuntime(self.state, capture_root=self.capture_root)
        with pairing._locked():
            pairing._pair_store()
        (self.state / "active.json").write_text(sid)
        self.capture = CaptureStore(capture_root).create(sid, {"model": model, "source_revision": self.revision})
        return RuntimeHandle(sid, "1"*32)

    def stop(self, handle):
        if self.scenario == "bad-stop":
            raise RuntimeFailure("The fixture worker could not be excluded.")
        self.recover()

    def recover(self):
        lease = self.state / "active.json"
        if lease.exists():
            CaptureStore(self.capture_root).recover(lease.read_text())
            lease.unlink()

    def check(self, handle):
        assert not self.capture.status()["active_turn_id"]
        self.calls.append("check")
        return IsolationReport({"http_blocked": True}, {"http_blocked": True}, "fixture", "fixture:local", "a"*64)

    def control(self, handle, op, payload):
        self.calls.append(op)
        if op == "finish" and self.scenario == "drain":
            self.scenario = "fast"
            raise RuntimeFailure("Wait for the active exchange to finish.")
        if op == "begin":
            self.capture.begin(**payload)
        elif op == "finish":
            self.capture.finish(**payload)
        elif op == "cancel":
            self.capture.cancel(**payload)
        status = self.capture.status()
        return {k:status.get(k) for k in ("id", "state", "active_turn_id")} | {
            "turn_state":status["turns"][-1]["state"] if status["turns"] else None}

    def _exchange(self):
        self.capture.attach(self)
        try:
            rec = self.capture.start_exchange(self, "POST", "/api/chat", b'{"model":"fixture:local"}')
            rec.headers(200)
            rec.write(SAMPLE)
            rec.finish("partial" if self.scenario == "partial" else "complete", None, {"terminal_observed": True})
        finally:
            self.capture.detach(self)

    def outpost(self, handle, op, payload):
        self.calls.append(op)
        if op == "models":
            return {"ollama": True, "models": [{"id": "fixture:local"}]}
        if op == "import":
            result = {"status":"rejected","reason":"Fixture refused the file."} if self.import_state == "rejected" else {
                "status":"created", "document":{"id":"doc1"}}
            return {"results":[result]}
        if op == "document":
            return {"document":{"id":"doc1","extraction":self.import_state,"textChars":10,"extractionDetail":"Fixture extraction failed."}}
        if op == "document_text":
            return {"sections":[{"text":"Local fixture"}]}
        cid = payload.get("conversation_id")
        if op == "create":
            assert self.capture.status()["active_turn_id"]
            cid = f"conv{len(self.rows)+1}"
            self.rows[cid] = []
        elif cid not in self.rows:
            raise RuntimeFailure("No such conversation.", "not_found")
        rows = self.rows[cid]
        if op == "send":
            assert self.capture.status()["active_turn_id"]
            state = {"hold":"writing", "zero":"nothing-found"}.get(self.scenario, "complete")
            if self.scenario not in ("zero", "missing"):
                self._exchange()
            n = len(rows)
            rows.extend([{"role":"user","id":f"u{n}","text":payload["text"].strip()},
                         {"role":"assistant","id":f"a{n}","text":"Fixture [1] [7]", "blocks":[{"text":"Fixture [1]"}],
                          "state":state,"failure":None,"notice":None,"used":[1],"unsupported":[7],
                          "omitted":2,"repointed":[],"sources":[{"marker":1,"text":"Local fixture"}]}])
            self.wrote.set()
            if self.scenario == "uncertain":
                raise RuntimeFailure("Response lost after commit.")
        if op == "stop" and rows and rows[-1]["state"] == "writing":
            rows[-1]["state"] = self.winning_state
        return {"conversation":{"id":cid,"useLibrary":payload.get("use_library",True)}, "messages":[dict(r) for r in rows]}


@pytest.fixture
def recorder(lab, monkeypatch):
    runtime = ProtocolRuntime(lab.data_dir)
    monkeypatch.setattr(lab.app.state.recorder, "runtime", runtime)
    return lab, runtime


def act(lab, path, body=None):
    result = lab.client.post(BASE + path, json=body or {})
    assert result.status_code == 202, result.text
    return result.json()["operation"]


def operation(lab):
    response = lab.client.get(BASE)
    assert response.status_code == 200, (response.status_code, response.text)
    return response.json()["operation"]


def settled(lab):
    return wait_for(lambda: operation(lab), lambda op: op["state"] != "running")


def start(lab):
    sid = act(lab, "/start", {"model":"fixture:local"})["session_id"]
    assert settled(lab)["state"] == "succeeded"
    return sid


def ask(lab, sid, conversation_id=None):
    body = {"text":"  Fixture question?  ", "use_library":True}
    if conversation_id:
        body["conversation_id"] = conversation_id
    return act(lab, f"/sessions/{sid}/turns", body)


def detail(lab, sid):
    return lab.client.get(f"{BASE}/sessions/{sid}").json()


def test_setup_inert_and_failed_start_preserves_history(lab):
    response = lab.client.get(BASE)
    assert response.status_code == 200
    assert response.json()["history"] == [] and response.json()["operation"] is None
    assert not (lab.data_dir / "recorder/active.json").exists()


def test_prepare_missing_local_model_and_explicit_check(recorder):
    lab, rt = recorder
    act(lab, "/prepare")
    assert settled(lab)["state"] == "succeeded"
    assert lab.client.get(BASE).json()["setup"]["prepared"]["outpost"]
    act(lab, "/start", {"model":"absent:local"})
    assert settled(lab)["state"] == "failed"
    assert lab.client.get(BASE).json()["history"] == []
    sid = start(lab)
    act(lab, "/check", {"session_id":sid})
    assert settled(lab)["state"] == "succeeded"
    assert lab.client.get(BASE).json()["runtime"]["isolation"]["digest"] == "a"*64


@pytest.mark.parametrize(("scenario","expected"), [
    ("fast","complete"), ("uncertain","complete"), ("zero","complete"),
    ("missing","partial"), ("partial","partial"), ("drain","complete")])
def test_exact_saved_reply_and_capture_outcome(recorder, scenario, expected):
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = scenario
    op = ask(lab, sid)
    assert settled(lab)["state"] == "succeeded"
    first = detail(lab, sid)["capture"]["turns"][-1]
    assert first["id"] == op["turn_id"] and first["state"] == expected
    result = first["outpost_result"]
    assert result["message"]["unsupported"] == [7] and result["message"]["blocks"] != result["message"]["text"]
    assert result["message"]["omitted"] == 2 and result["assistant_id"] == "a0"
    assert rt.calls.index("check") < rt.calls.index("begin") < rt.calls.index("create") < rt.calls.index("send")
    assert rt.calls.count("send") == 1
    cid = result["conversation_id"]
    ask(lab, sid, cid)
    assert settled(lab)["state"] == "succeeded"
    second = detail(lab, sid)["capture"]["turns"][-1]["outpost_result"]
    assert second["conversation_id"] == cid and second["assistant_id"] == "a2"
    assert "set_library" in rt.calls
    if scenario == "zero":
        assert second["message"]["state"] == "nothing-found" and detail(lab,sid)["capture"]["exchanges"] == []


@pytest.mark.parametrize(("winning","expected"), [("complete","complete"),("stopped","cancelled")])
def test_cancel_completion_race_keeps_the_exact_reply_and_blocks_double_send(recorder, winning, expected):
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = "hold"
    rt.winning_state = winning
    op = ask(lab, sid)
    assert rt.wrote.wait(3)
    assert lab.client.get("/api/tasks").json()["tasks"][0]["subject"]["session_id"] == sid
    assert lab.client.post(BASE+f"/sessions/{sid}/turns", json={"text":"Again","use_library":False}).status_code == 409
    assert lab.client.post(BASE+f"/sessions/{sid}/turns/other/cancel").status_code == 409
    act(lab, f"/sessions/{sid}/turns/{op['turn_id']}/cancel")
    assert settled(lab)["state"] == "succeeded"
    assert detail(lab,sid)["capture"]["turns"][-1]["state"] == expected
    assert "stop" in rt.calls and ("cancel" in rt.calls) == (winning == "stopped")


@pytest.mark.parametrize("state", ["done", "rejected", "failed"])
def test_import_requires_usable_text_and_keeps_provenance(recorder, state):
    import hashlib
    lab, rt = recorder
    sid = start(lab)
    rt.import_state = state
    body = {"name":"fixture.md", "text":"Local fixture"}
    act(lab, f"/sessions/{sid}/documents", body)
    op = settled(lab)
    assert op["state"] == ("succeeded" if state == "done" else "failed")
    record = detail(lab,sid)["session"]["documents"][-1]
    assert record["sha256"] == hashlib.sha256(body["text"].encode()).hexdigest()
    assert record["state"] == ("ready" if state == "done" else "failed")
    assert "text" not in record


def test_stale_identifiers_and_invalid_inputs_do_not_reach_outpost(recorder):
    lab, rt = recorder
    one = start(lab)
    ask(lab,one)
    settled(lab)
    cid = detail(lab,one)["capture"]["turns"][0]["outpost_result"]["conversation_id"]
    act(lab,"/stop", {"session_id":one})
    settled(lab)
    two = start(lab)
    for sid in (one,two):
        res = lab.client.post(BASE+f"/sessions/{sid}/turns",json={"text":"keep","use_library":False,"conversation_id":cid})
        assert res.status_code == 409
    for body in ({"text":"😀"*8001,"use_library":False},{"text":"ok","use_library":False,"url":"http://elsewhere"}):
        assert lab.client.post(BASE+f"/sessions/{two}/turns",json=body).status_code == 422
    for name in ("../original.txt", "/etc/example.txt","binary.bin"):
        assert lab.client.post(BASE+f"/sessions/{two}/documents",json={"name":name,"text":"words"}).status_code == 422
    assert rt.calls.count("send") == 1


def test_history_exact_export_preview_and_deletion(recorder):
    lab, rt = recorder
    sid = start(lab)
    ask(lab,sid)
    settled(lab)
    session = f"{BASE}/sessions/{sid}"
    assert lab.client.get(session+"/export").status_code == 409
    assert delete_item(lab.client, "recorder-session", sid).status_code == 409
    row = detail(lab,sid)["capture"]["exchanges"][0]
    path = session + f"/exchanges/{row['id']}/response"
    preview = lab.client.get(path, params={"limit":8}).json()
    assert preview["total_bytes"] == len(SAMPLE) and preview["truncated"] is True
    assert base64.b64decode(preview["base64"]) == SAMPLE[:8]
    assert lab.client.get(path+"?download=true").content == SAMPLE
    assert lab.client.get(session+"/exchanges/unknown/response").status_code == 404
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    folder = rt.capture_root/sid
    (folder/"ignore").write_text("must not export")
    exported = lab.client.get(session+"/export")
    assert exported.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        assert set(archive.namelist()) == {"manifest.json","session.json",row["id"]+".request",row["id"]+".response",
                                           row["turn_id"]+".outpost.json"}
        assert archive.read(row["id"]+".response") == SAMPLE
    assert delete_item(lab.client, "recorder-session", sid).status_code == 200
    assert lab.client.get(session).status_code == 404


def delete_item(client, kind, item_id):
    # Imported here: a subprocess loads this module by path, without the tests folder on its path.
    from shared_deletion import delete_item as through_preview
    return through_preview(client, kind, item_id)


def reset(lab):
    preview = lab.client.get("/api/settings/reset-preview").json()
    return lab.client.post("/api/settings/reset",json={"token":preview["token"],"confirmation":preview["confirmation"]})


def test_failed_cleanup_blocks_reset_until_recovery(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    monkeypatch.setattr(lab.app.state.tasks, "tasks", lambda: [])
    assert reset(lab).status_code == 409
    rt.scenario = "bad-stop"
    act(lab,"/stop",{"session_id":sid})
    assert settled(lab)["state"] == "failed"
    assert reset(lab).status_code == 409
    rt.scenario = "fast"
    act(lab,"/stop",{"session_id":sid})
    assert settled(lab)["state"] == "succeeded"
    listed = lab.client.get("/api/settings/reset-preview").json()["entries"]
    assert next(e for e in listed if e["path"] == "captures")["count"] == 1
    assert reset(lab).status_code == 200
    assert lab.client.get(BASE).json()["operation"] is None
    assert not (rt.state / "active.json").exists() and not (rt.capture_root/sid).exists()


def test_foreign_store_pairing_blocks_deletion_and_reset_even_when_idle(lab):
    from modellab.recorder.runtime import DockerRuntime
    other = DockerRuntime(lab.data_dir.parent/"other", capture_root=lab.data_dir/"captures")
    store = CaptureStore(other.capture_root)
    with other._locked():
        other._pair_store()
    store.create("foreign", {"model":"fixture:local","source_revision":"fixture"})
    assert delete_item(lab.client, "recorder-session", "foreign").status_code == 409
    assert reset(lab).status_code == 409
    assert store.get("foreign")["id"] == "foreign"


def test_startup_ownership_excludes_second_host_and_recovers_dead_worker(tmp_path):
    from modellab.recorder.service import RecorderService
    from modellab.events import EventBus
    first = RecorderService(tmp_path, EventBus())
    second = RecorderService(tmp_path, EventBus())
    rt = ProtocolRuntime(tmp_path)
    rt.start("interrupted", "fixture:local", rt.capture_root, rt.model_root)
    rt.capture.begin("t","question")
    first.runtime = second.runtime = rt
    first.startup()
    assert first.detail("interrupted")["capture"]["turns"][0]["state"] == "interrupted"
    second.startup()
    try:
        assert second.status()["runtime"]["state"] == "cleanup_required"
        with pytest.raises(Exception, match="Another Model lab process"):
            second.delete("interrupted")
    finally:
        second.shutdown()
        first.shutdown()


def test_pending_extraction_becomes_interrupted_when_instance_is_recovered(recorder):
    lab, rt = recorder
    sid = start(lab)
    act(lab,f"/sessions/{sid}/documents",{"name":"fixture.txt","text":"Local fixture"})
    settled(lab)
    from modellab.recorder.service import RecorderService
    from modellab.events import EventBus
    # Simulate host death after publishing its import record but before extraction.
    path = rt.capture_root/sid/"session.json"
    record = json.loads(path.read_bytes())
    record["documents"][0]["state"] = "importing"
    path.write_text(json.dumps(record))
    lab.app.state.recorder.shutdown()
    resumed = RecorderService(lab.data_dir, EventBus())
    resumed.runtime = rt
    resumed.startup()
    try:
        doc = resumed.detail(sid)["session"]["documents"][0]
        assert doc["state"] == "interrupted" and doc["error"]
    finally:
        resumed.shutdown()


def test_unknown_send_is_not_repeated_and_runtime_stops(recorder, monkeypatch):
    from modellab.recorder import service
    monkeypatch.setattr(service, "RECONCILE_SECONDS", .03)
    lab, rt = recorder
    sid = start(lab)
    original = rt.outpost
    calls = []
    def uncertain(handle, operation, payload):
        if operation == "send":
            calls.append(operation)
            raise RuntimeFailure("Lost before commit")
        return original(handle, operation, payload)
    monkeypatch.setattr(rt, "outpost", uncertain)
    ask(lab, sid)
    assert settled(lab)["state"] == "failed"
    assert calls == ["send"] and not (rt.state/"active.json").exists()
    assert detail(lab,sid)["capture"]["turns"][-1]["state"] == "interrupted"


def test_stale_existing_conversation_fails_before_send(recorder):
    lab, rt = recorder
    sid = start(lab)
    ask(lab, sid)
    settled(lab)
    rt.rows.clear()
    ask(lab, sid, "conv1")
    assert settled(lab)["state"] == "failed"
    assert rt.calls.count("send") == 1
    assert detail(lab,sid)["capture"]["turns"][-1]["state"] == "failed"


def test_failed_export_retains_evidence_and_refuses_substituted_bodies(recorder, tmp_path):
    lab, rt = recorder
    sid = start(lab)
    ask(lab,sid)
    settled(lab)
    row = detail(lab,sid)["capture"]["exchanges"][0]
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    source = tmp_path/"private.txt"
    source.write_text("outside")
    folder = rt.capture_root/sid
    body = folder/row["response_file"]
    body.rename(folder/"saved.response")
    body.symlink_to(source)
    before = sorted(folder.iterdir())
    res = lab.client.get(BASE+f"/sessions/{sid}/export")
    assert res.status_code == 409 and "outside" not in res.text
    assert sorted(folder.iterdir()) == before and source.read_text() == "outside"
    assert (folder/row["request_file"]).exists()


def test_reset_blocks_worker_after_task_row_disappears_before_any_lease(recorder, monkeypatch):
    lab, rt = recorder
    entered, release = threading.Event(), threading.Event()
    def blocked():
        entered.set()
        assert release.wait(5)
    monkeypatch.setattr(rt, "prepare", blocked)
    act(lab, "/prepare")
    assert entered.wait(2)
    try:
        monkeypatch.setattr(lab.app.state.tasks, "tasks", lambda: [])
        assert reset(lab).status_code == 409
    finally:
        release.set()
    assert settled(lab)["state"] == "succeeded"


def test_http_body_budget_and_host_protection(lab):
    assert lab.client.get(BASE,headers={"Host":"other.test"}).status_code == 400
    assert lab.client.post(BASE+"/prepare",headers={"Origin":"http://other.test"}).status_code == 403
    res = lab.client.post(BASE+"/sessions/any/turns", content=b' '*(4*1024*1024+1),
                          headers={"Content-Type":"application/json"})
    assert res.status_code == 413
    assert lab.client.post(BASE+"/prepare",json={"argv":["any"]}).status_code == 422


def test_ecmascript_trimming_preserves_the_submitted_question(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    original = rt.outpost
    def actual_trim(handle, operation, payload):
        if operation == "send":
            payload = {**payload, "text": payload["text"].strip("\ufeff")}
        return original(handle, operation, payload)
    monkeypatch.setattr(rt, "outpost", actual_trim)
    act(lab,f"/sessions/{sid}/turns",{"text":"\ufeffFixture\ufeff","use_library":False})
    assert settled(lab)["state"] == "succeeded"
    assert detail(lab,sid)["capture"]["turns"][0]["question"] == "\ufeffFixture\ufeff"


def test_failed_check_clears_previous_isolation_reading(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    act(lab,"/check",{"session_id":sid})
    settled(lab)
    def failed(handle):
        raise RuntimeFailure("Fixture check failed.")
    monkeypatch.setattr(rt,"check",failed)
    ask(lab,sid)
    assert settled(lab)["state"] == "failed" and rt.calls.count("send") == 0
    assert lab.client.get(BASE).json()["runtime"]["isolation"] is None


def test_loopback_outpost_protocol_through_fixed_shim(recorder, monkeypatch, tmp_path):
    """Actual fixed Node shim, HTTP JSON, multipart, and an immediate saved fixture reply."""
    import shutil
    import subprocess
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from modellab.recorder.runtime import ASSETS
    lab, rt = recorder
    node = shutil.which("node")
    assert node, "The repository requires Node for this local Outpost protocol check."
    observed = []
    rows = []
    class OutpostHTTP(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            observed.append((self.command, self.path))
            if self.path == "/api/chat/models":
                self.respond({"ollama":True,"models":[{"id":"fixture:local"}]})
            elif self.path == "/api/documents/doc1":
                self.respond({"document":{"id":"doc1","extraction":"done","textChars":12}})
            elif self.path == "/api/chat/conversations/owned":
                self.respond({"conversation":{"id":"owned","useLibrary":True},"messages":rows})
            else:
                self.send_error(404)

        def do_POST(self):
            observed.append((self.command, self.path))
            assert self.headers["X-Outpost-Request"] == "1"
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/documents":
                assert b'name="file"; filename="local.md"' in raw and b"Local fixture" in raw
                self.respond({"results":[{"status":"created","document":{"id":"doc1"}}]})
                return
            body = json.loads(raw)
            if self.path == "/api/chat/conversations":
                assert body == {"model":"fixture:local","useLibrary":True}
            elif self.path == "/api/chat/conversations/owned/messages":
                assert body == {"text":"  Fixture question?  "}
                assert rt.capture.status()["active_turn_id"]
                rt._exchange()
                rows.extend([{"id":"user1","role":"user","text":"Fixture question?"},
                             {"id":"reply1","role":"assistant","state":"complete","text":"Fixture [7]",
                              "blocks":[{"text":"Fixture"}],"used":[],"unsupported":[7],"sources":[]}])
            else:
                self.send_error(404)
                return
            self.respond({"conversation":{"id":"owned","useLibrary":True},"messages":rows})

    with ThreadingHTTPServer(("127.0.0.1", 0), OutpostHTTP) as http:
        # Remap the shim's one fixed origin to an ephemeral loopback fixture
        # using a test-only preload. No production option selects a destination.
        preload = tmp_path/"loopback.mjs"
        preload.write_text(f"""
const nativeFetch = globalThis.fetch;
globalThis.fetch = (url, options) => {{
  const fixed = new URL(url);
  if (fixed.origin !== 'http://127.0.0.1:8080') throw Error('Unexpected origin');
  fixed.port = '{http.server_port}';
  return nativeFetch(fixed, options);
}};""")
        def shim(handle, operation, payload):
            result = subprocess.run([node, "--import", str(preload), str(ASSETS/"outpost-control.mjs")],
                                    input=json.dumps({"operation":operation,"payload":payload}),
                                    capture_output=True, text=True, timeout=5,
                                    env={**os.environ,"RECORDER_MODEL":"fixture:local","RECORDER_SESSION":handle.session_id})
            assert result.returncode == 0, result.stdout + result.stderr
            return json.loads(result.stdout)
        monkeypatch.setattr(rt, "outpost", shim)
        server = threading.Thread(target=http.serve_forever)
        server.start()
        try:
            sid = start(lab)
            act(lab, f"/sessions/{sid}/documents", {"name":"local.md","text":"Local fixture"})
            assert settled(lab)["state"] == "succeeded"
            ask(lab,sid)
            assert settled(lab)["state"] == "succeeded"
            result = detail(lab,sid)["capture"]["turns"][0]["outpost_result"]
            assert result["assistant_id"] == "reply1" and result["message"]["unsupported"] == [7]
            assert observed == [("POST","/api/documents"),("GET","/api/documents/doc1"),
                                ("GET","/api/chat/models"),("POST","/api/chat/conversations"),
                                ("POST","/api/chat/conversations/owned/messages"),("GET","/api/chat/conversations/owned")]
        finally:
            http.shutdown()
            server.join(3)


def test_stalled_poll_excludes_writer_and_retains_partial_evidence(recorder, monkeypatch):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = "hold"
    monkeypatch.setattr(service,"TURN_SECONDS",0)
    ask(lab,sid)
    assert settled(lab)["state"] == "failed"
    record = detail(lab,sid)["capture"]
    assert record["turns"][0]["state"] == "interrupted" and record["exchanges"][0]["response_bytes"] > 0
    assert lab.client.get(BASE).json()["runtime"]["state"] == "stopped"


def test_verified_isolation_survives_shutdown_and_checked_tools_are_per_session(recorder):
    lab, rt = recorder
    sid = act(lab, "/start", {"model":"fixture:local","tools_enabled":True})["session_id"]
    assert settled(lab)["state"] == "succeeded" and rt.tools_enabled is True
    act(lab,"/check",{"session_id":sid})
    settled(lab)
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    evidence = detail(lab,sid)["session"]["last_isolation"]
    assert evidence["model"] == "fixture:local" and evidence["checked_at"]
    start(lab)
    assert rt.tools_enabled is False


def test_cancel_after_terminal_observation_cannot_claim_to_stop_generation(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    finishing, release = threading.Event(), threading.Event()
    original = rt.control
    def drain(handle, op, payload):
        if op == "finish":
            finishing.set()
            assert release.wait(5)
        return original(handle, op, payload)
    monkeypatch.setattr(rt, "control", drain)
    op = ask(lab,sid)
    assert finishing.wait(3)
    try:
        assert lab.client.post(BASE+f"/sessions/{sid}/turns/{op['turn_id']}/cancel").status_code == 409
    finally:
        release.set()
    assert settled(lab)["state"] == "succeeded"


def test_failed_delete_keeps_original_session_and_all_bodies(recorder, monkeypatch):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    ask(lab,sid)
    settled(lab)
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    folder = rt.capture_root/sid
    before = {p.name:p.read_bytes() for p in folder.iterdir()}
    def failed(*args, **kwargs):
        raise OSError("Fixture could not rename the session.")
    monkeypatch.setattr(service.os,"rename",failed)
    assert delete_item(lab.client, "recorder-session", sid).status_code == 409
    assert {p.name:p.read_bytes() for p in folder.iterdir()} == before


def test_oversize_final_metadata_surfaces_partial_and_the_core_result_error(recorder, monkeypatch):
    from modellab.recorder import capture
    lab, rt = recorder
    sid = start(lab)
    monkeypatch.setattr(capture,"MAX_MANIFEST_BYTES",7_000)
    original = rt.outpost
    def large_result(handle, op, payload):
        value = original(handle,op,payload)
        if op == "read" and value["messages"]:
            value["messages"][-1]["blocks"] = [{"text":"x"*9000}]
        return value
    monkeypatch.setattr(rt,"outpost",large_result)
    ask(lab,sid)
    assert settled(lab)["state"] == "succeeded"
    turn = detail(lab,sid)["capture"]["turns"][0]
    assert turn["state"] == "partial" and turn["outpost_result"] is None and turn["result_error"]


def test_known_refused_send_preserves_session_without_retry(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    original = rt.outpost
    sent = []
    def refused(handle, op, payload):
        if op == "send":
            sent.append(op)
            raise RuntimeFailure("Outpost is missing its model.", "conflict", {"noModel":True})
        return original(handle,op,payload)
    monkeypatch.setattr(rt,"outpost",refused)
    ask(lab,sid)
    op = settled(lab)
    assert op["state"] == "failed" and "missing its model" in op["error"]
    assert sent == ["send"] and lab.client.get(BASE).json()["runtime"]["session_id"] == sid
    assert detail(lab,sid)["capture"]["turns"][-1]["state"] == "failed"


def test_unpaired_legacy_history_cannot_be_deleted_or_reset(lab):
    saved = CaptureStore(lab.data_dir/"captures")
    saved.create("old", {"model":"fixture:local","source_revision":"old"})
    assert lab.client.get(BASE+"/sessions/old").status_code == 200
    assert lab.client.get(BASE+"/sessions/old/export").status_code == 409
    assert delete_item(lab.client, "recorder-session", "old").status_code == 409
    assert reset(lab).status_code == 409
    assert saved.get("old")["id"] == "old"


def test_reset_protects_model_store_with_overlapping_configured_path(recorder, tmp_path):
    lab, rt = recorder
    root = lab.data_dir/"captures"
    weights = root/"models"/"blobs"
    weights.mkdir(parents=True)
    original = weights/"fixture-weight"
    original.write_text("original local model")
    rt.model_root = tmp_path/"configured-model-root"
    rt.model_root.symlink_to(weights.parent, target_is_directory=True)
    response = reset(lab)
    assert response.status_code == 409
    assert "overlap" in response.json()["error"]["message"]
    assert original.read_text() == "original local model"


def test_unconfirmed_library_setting_prevents_generation(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    ask(lab,sid)
    settled(lab)
    original = rt.outpost
    def contrary(handle, op, payload):
        result = original(handle,op,payload)
        if op == "set_library":
            result["conversation"]["useLibrary"] = not payload["use_library"]
        return result
    monkeypatch.setattr(rt, "outpost", contrary)
    ask(lab,sid,"conv1")
    assert settled(lab)["state"] == "failed"
    assert rt.calls.count("send") == 1


def test_bounded_shutdown_keeps_ownership_until_the_last_worker_exits(recorder, monkeypatch):
    from modellab.recorder import service
    from modellab.events import EventBus
    lab, rt = recorder
    entered, release = threading.Event(), threading.Event()
    def blocked():
        entered.set()
        assert release.wait(5)
    monkeypatch.setattr(service,"SHUTDOWN_SECONDS",.03)
    monkeypatch.setattr(rt,"prepare",blocked)
    act(lab,"/prepare")
    assert entered.wait(2)
    lab.app.state.recorder.shutdown()
    peer = service.RecorderService(lab.data_dir, EventBus())
    peer.runtime = rt
    try:
        peer.startup()
        assert peer.status()["runtime"]["state"] == "cleanup_required"
    finally:
        release.set()
        peer.shutdown()
    wait_for(lambda: lab.app.state.recorder._owner, lambda fd: fd is None)


@pytest.mark.parametrize("fails", [False, True])
def test_normal_host_process_exit_waits_for_verified_cleanup(tmp_path, fails):
    """A child returns from main during a slow startup with a live fixture lease."""
    import subprocess
    import sys
    from pathlib import Path
    script = """
import runpy, subprocess, sys, threading, time
from pathlib import Path
from modellab.events import EventBus
from modellab.recorder import service
Runtime = runpy.run_path(sys.argv[2])['ProtocolRuntime']
root = Path(sys.argv[1])
allocated = threading.Event()
class SlowRuntime(Runtime):
    def start(self, *args):
        result = super().start(*args)
        allocated.set()
        time.sleep(.65)
        return result
    def stop(self, handle):
        # As in DockerRuntime.stop, cleanup starts a bounded local child command.
        subprocess.run([sys.executable, "-c", "pass"], check=True, timeout=3)
        if sys.argv[3] == "fail":
            raise RuntimeError("Fixture stop could not exclude the worker.")
        super().stop(handle)
        (root/'verified-stop').write_text(handle.session_id)
svc = service.RecorderService(root, EventBus())
svc.runtime = SlowRuntime(root)
service.SHUTDOWN_SECONDS = .01
svc.startup()
op = svc.submit('start', model='fixture:local', tools_enabled=False)
assert allocated.wait(3)
(root/'expected-session').write_text(op['session_id'])
svc.shutdown()
# Natural interpreter exit. Nothing here joins or releases the service's workers.
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(Path(__file__).resolve()),
                             "fail" if fails else "stop"],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert (tmp_path/"recorder"/"active.json").exists() == fails
    if fails:
        assert "Recorder shutdown could not confirm cleanup" in result.stderr
        assert "Fixture stop could not exclude the worker." in result.stderr
    else:
        assert (tmp_path/"verified-stop").read_text() == (tmp_path/"expected-session").read_text()


@pytest.mark.parametrize(("scenario","fail_at","capture_state","source"), [
    ("fast","read","interrupted","send"), ("fast","finish","interrupted","read"),
    ("bad-stop","finish","recording","read")])
def test_terminal_message_remains_readable_independently_of_capture_settlement(
        recorder, monkeypatch, scenario, fail_at, capture_state, source):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = scenario
    original_outpost, original_control = rt.outpost, rt.control
    def outpost(handle, op, payload):
        if fail_at == "read" and op == "read":
            raise RuntimeFailure("Fixture could not re-read the saved row.")
        return original_outpost(handle,op,payload)
    def control(handle, op, payload):
        if fail_at == "finish" and op == "finish":
            raise RuntimeFailure("Wait for the active exchange to finish.")
        return original_control(handle,op,payload)
    monkeypatch.setattr(rt,"outpost",outpost)
    monkeypatch.setattr(rt,"control",control)
    monkeypatch.setattr(service,"DRAIN_SECONDS",0)
    tid = ask(lab,sid)["turn_id"]
    assert settled(lab)["state"] == "failed"
    result_url = BASE+f"/sessions/{sid}/turns/{tid}/result"
    got = lab.client.get(result_url)
    assert got.status_code == 200, got.text
    result = got.json()
    assert result["source"] == source and result["state"] == "complete" and result["result_error"] is None
    assert result["message"]["text"] == "Fixture [1] [7]" and result["message"]["unsupported"] == [7]
    assert result["message"]["blocks"] == [{"text":"Fixture [1]"}] and result["assistant_id"] == "a0"
    view = detail(lab,sid)
    assert view["session"]["confirmed_turn_ids"] == [tid]
    assert view["capture"]["turns"][0]["state"] == capture_state
    assert lab.client.get(BASE+f"/sessions/{sid}/turns/other/result").status_code == 404
    if capture_state == "recording":
        rt.scenario = "fast"
        act(lab,"/stop",{"session_id":sid})
        assert settled(lab)["state"] == "succeeded"
    with zipfile.ZipFile(io.BytesIO(lab.client.get(BASE+f"/sessions/{sid}/export").content)) as archive:
        assert json.loads(archive.read(tid+".outpost.json")) == result


@pytest.mark.parametrize(("protected","target"), [("model_root","datasets"),("source","runs"),("source","downloads")])
def test_reset_preserves_protected_originals_inside_other_reset_targets(recorder, tmp_path, protected, target):
    lab, rt = recorder
    nested = lab.data_dir/target/"protected-location"
    nested.mkdir(parents=True)
    original = nested/"original.txt"
    original.write_text("original content")
    alias = tmp_path/"configured-origin"
    alias.symlink_to(nested, target_is_directory=True)
    setattr(rt,protected,alias)
    response = reset(lab)
    assert response.status_code == 409
    assert "overlap" in response.json()["error"]["message"]
    assert original.read_text() == "original content"


@pytest.mark.parametrize("conflicting", [False,True])
def test_reconciles_late_send_only_while_exact_previous_history_is_unchanged(recorder, monkeypatch, conflicting):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    ask(lab,sid)
    settled(lab)
    original = rt.outpost
    previous = [dict(row) for row in rt.rows["conv1"]]
    sends, reads = [], []
    def late(handle, op, payload):
        data = original(handle,op,payload)
        if op == "send":
            sends.append(op)
            raise RuntimeFailure("Lost receipt before the new rows were visible.")
        if op == "read" and sends:
            reads.append(op)
            if len(reads) == 1:
                old = [dict(row) for row in previous]
                if conflicting:
                    old[0]["text"] = "Different earlier message, same ID"
                return {**data, "messages":old}
        return data
    monkeypatch.setattr(rt,"outpost",late)
    monkeypatch.setattr(service,"POLL_SECONDS",.01)
    ask(lab,sid,"conv1")
    result = settled(lab)
    assert len(sends) == 1
    if conflicting:
        assert result["state"] == "failed" and len(reads) == 1
        assert "history changed" in result["error"]
    else:
        assert result["state"] == "succeeded" and len(reads) >= 2
        assert detail(lab,sid)["capture"]["turns"][-1]["outpost_result"]["assistant_id"] == "a2"


def test_confirmed_result_limit_leaves_ids_and_an_explicit_omission(recorder, monkeypatch):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    monkeypatch.setattr(service,"RESULT_LIMIT",1024)
    original = rt.outpost
    def large_row(handle, op, payload):
        value = original(handle,op,payload)
        if value.get("messages"):
            value["messages"][-1]["blocks"] = [{"text":"x"*4000}]
        return value
    monkeypatch.setattr(rt,"outpost",large_row)
    tid = ask(lab,sid)["turn_id"]
    assert settled(lab)["state"] == "succeeded"
    result = lab.client.get(BASE+f"/sessions/{sid}/turns/{tid}/result").json()
    assert (result["assistant_id"],result["state"],result["message"]) == ("a0","complete",None)
    assert result["result_error"]
    assert detail(lab,sid)["capture"]["turns"][0]["state"] == "complete"


def test_foreign_result_file_refused_in_detail_read_and_export(recorder, tmp_path):
    lab, rt = recorder
    sid = start(lab)
    tid = ask(lab,sid)["turn_id"]
    settled(lab)
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    path = rt.capture_root/sid/(tid+".outpost.json")
    original = tmp_path/"outside"
    original.write_text("private fixture")
    path.unlink()
    path.symlink_to(original)
    for suffix in ("", f"/turns/{tid}/result", "/export"):
        response = lab.client.get(BASE+f"/sessions/{sid}"+suffix)
        assert response.status_code == 409 and "private fixture" not in response.text
    assert original.read_text() == "private fixture"


def test_mismatched_or_malformed_result_is_not_returned_as_evidence(recorder):
    lab, rt = recorder
    sid = start(lab)
    tid = ask(lab,sid)["turn_id"]
    settled(lab)
    path = rt.capture_root/sid/(tid+".outpost.json")
    data = json.loads(path.read_bytes())
    for altered in ({**data,"turn_id":"another"}, {**data,"message":"not a row"}, {}):
        path.write_text(json.dumps(altered))
        assert lab.client.get(BASE+f"/sessions/{sid}/turns/{tid}/result").status_code == 409


def test_later_oversize_observation_keeps_earlier_complete_saved_row(recorder, monkeypatch):
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    monkeypatch.setattr(service,"RESULT_LIMIT",1024)
    original = rt.outpost
    def oversize_read(handle, op, payload):
        value = original(handle,op,payload)
        if op == "read" and value.get("messages"):
            value["messages"][-1]["blocks"] = [{"text":"x"*4000}]
        return value
    monkeypatch.setattr(rt,"outpost",oversize_read)
    tid = ask(lab,sid)["turn_id"]
    assert settled(lab)["state"] == "succeeded"
    result = lab.client.get(BASE+f"/sessions/{sid}/turns/{tid}/result").json()
    assert result["source"] == "send" and result["message"]["text"] == "Fixture [1] [7]"


@pytest.mark.parametrize("permitted_members", [0, 1, 2])
def test_zero_exchange_export_checks_reserve_before_each_metadata_member(recorder, monkeypatch, permitted_members):
    from types import SimpleNamespace
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = "zero"
    tid = ask(lab,sid)["turn_id"]
    assert settled(lab)["state"] == "succeeded"
    act(lab,"/stop",{"session_id":sid})
    assert settled(lab)["state"] == "succeeded"
    folder = rt.capture_root/sid
    snapshot = {p.name:p.read_bytes() for p in folder.iterdir()}
    root_names = set(rt.capture_root.iterdir())
    assert detail(lab,sid)["capture"]["exchanges"] == []
    members = ["manifest.json", "session.json", tid+".outpost.json"]
    begun, finished = [], []
    original = zipfile.ZipFile.writestr
    def record(archive, name, body, *args, **kwargs):
        begun.append(name)
        result = original(archive, name, body, *args, **kwargs)
        finished.append(name)
        return result
    def usage(path):
        available = 8 if len(finished) >= permitted_members else 32*1024*1024
        return SimpleNamespace(free=service.FREE_RESERVE_BYTES+available)
    monkeypatch.setattr(zipfile.ZipFile, "writestr", record)
    monkeypatch.setattr(service.shutil, "disk_usage", usage)
    response = lab.client.get(BASE+f"/sessions/{sid}/export")
    assert response.status_code == 409
    assert begun == finished == members[:permitted_members]
    assert {p.name:p.read_bytes() for p in folder.iterdir()} == snapshot
    assert set(rt.capture_root.iterdir()) == root_names


def test_export_budget_includes_cumulative_payloads_and_zip_directory(recorder, monkeypatch):
    from types import SimpleNamespace
    from modellab.recorder import service
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = "zero"
    ask(lab,sid)
    settled(lab)
    act(lab,"/stop",{"session_id":sid})
    settled(lab)
    url = BASE+f"/sessions/{sid}/export"
    archive = lab.client.get(url)
    assert archive.status_code == 200
    archive_bytes = len(archive.content)
    payloads = sum(p.stat().st_size for p in (rt.capture_root/sid).iterdir())
    assert archive_bytes > payloads
    for budget, status in ((payloads, 409), (archive_bytes-1, 409), (archive_bytes, 200)):
        monkeypatch.setattr(service.shutil, "disk_usage", lambda path: SimpleNamespace(
            free=service.FREE_RESERVE_BYTES+budget))
        assert lab.client.get(url).status_code == status


def test_status_reads_a_valid_manifest_during_atomic_cancel_publication(recorder, monkeypatch):
    """Interleave a real worker manifest replacement between the reader's open and fstat."""
    lab, rt = recorder
    sid = start(lab)
    rt.scenario = "hold"
    tid = ask(lab, sid)["turn_id"]
    assert rt.wrote.wait(3)
    cancelling, opened, published = threading.Event(), threading.Event(), threading.Event()
    original_control, original_open = rt.control, os.open
    def control(handle, kind, payload):
        if kind != "cancel":
            return original_control(handle, kind, payload)
        cancelling.set()
        assert opened.wait(3)
        try:
            return original_control(handle, kind, payload)
        finally:
            published.set()
    def interleaved_open(name, flags, *args, **kwargs):
        fd = original_open(name, flags, *args, **kwargs)
        if name == "manifest.json" and cancelling.is_set() and not opened.is_set():
            opened.set()
            assert published.wait(3)
            assert os.fstat(fd).st_nlink == 0
        return fd
    monkeypatch.setattr(rt,"control",control)
    monkeypatch.setattr(os,"open",interleaved_open)
    act(lab, f"/sessions/{sid}/turns/{tid}/cancel")
    assert cancelling.wait(3)
    assert operation(lab)["turn_id"] == tid
    assert settled(lab)["state"] == "succeeded"
    assert detail(lab,sid)["capture"]["turns"][0]["state"] == "cancelled"


def test_detail_reopens_published_host_sidecar_after_replacement(recorder, monkeypatch):
    lab, rt = recorder
    sid = start(lab)
    svc = lab.app.state.recorder
    updated = svc._session(sid)
    updated["source_archive_sha256"] = "a"*64
    original = os.open
    opened = []
    def publish_before_validation(name, flags, *args, **kwargs):
        fd = original(name, flags, *args, **kwargs)
        if name == "session.json":
            opened.append(name)
            if len(opened) == 1:
                svc._save_session(updated)
                assert os.fstat(fd).st_nlink == 0
        return fd
    monkeypatch.setattr(os,"open",publish_before_validation)
    response = lab.client.get(BASE+f"/sessions/{sid}")
    assert response.status_code == 200, (response.status_code, response.text)
    assert response.json()["session"]["source_archive_sha256"] == "a"*64
    assert len(opened) == 2


@pytest.mark.parametrize("change", ["different-conversation", "different-assistant", "pending-assistant"])
def test_confirmed_receipt_and_export_agree_with_durable_binding(recorder, change):
    lab, rt = recorder
    sid = start(lab)
    tid = ask(lab, sid)["turn_id"]
    settled(lab)
    act(lab, "/stop", {"session_id":sid})
    settled(lab)
    folder = rt.capture_root / sid
    if change == "pending-assistant":
        sidecar = folder / "session.json"
        meta = json.loads(sidecar.read_bytes())
        meta["turns"][tid]["assistant_id"] = None
        sidecar.write_text(json.dumps(meta))
    else:
        receipt = folder / (tid + ".outpost.json")
        result = json.loads(receipt.read_bytes())
        if change == "different-assistant":
            result["assistant_id"] = result["message"]["id"] = "different"
        else:
            result["conversation_id"] = "different"
        receipt.write_text(json.dumps(result))
    expected = 200 if change == "pending-assistant" else 409
    for suffix in (f"/turns/{tid}/result", "/export"):
        assert lab.client.get(BASE+f"/sessions/{sid}"+suffix).status_code == expected


def test_model_assets_read_and_hostile_requests_are_inert(lab, monkeypatch):
    from modellab.recorder import model_assets
    rt = lab.client.app.state.recorder.runtime
    monkeypatch.setattr(rt, "_endpoint", lambda: pytest.fail("A read contacted Docker"))
    status = lab.client.get(BASE).json()
    assert status["setup"]["model_assets"]["model"] == "qwen3:0.6b"
    assert status["setup"]["model_assets"]["verified"] is None
    for field in ("image", "model", "url", "model_root", "command"):
        assert lab.client.post(BASE + "/model-assets", json={field:"untrusted"}).status_code == 422
    assert lab.client.post(BASE + "/model-assets?image=untrusted", json={}).status_code == 422
    assert not (rt.state / "model-preparation.json").exists()


def test_model_job_serialises_reports_per_blob_and_cancels_its_exact_operation(lab, monkeypatch):
    from modellab.recorder import model_assets
    service = lab.client.app.state.recorder
    begun = threading.Event()
    def install(runtime, cancel, report, *, finalise):
        report(model_assets.progress("Downloading model file", "sha256:"+"c"*64, 2, 7))
        begun.set()
        assert cancel.wait(4)
        model_assets.check_cancel(cancel)
    monkeypatch.setattr(model_assets, "install", install)
    op = act(lab, "/model-assets")
    assert begun.wait(2)
    try:
        assert service.reset_busy()
        assert lab.client.post(BASE+"/prepare",json={}).status_code == 409
        assert lab.client.post(BASE+"/model-assets/other/cancel",json={}).status_code == 409
        task = service.task()
        assert (task["done"],task["total"],task["unit"]) == (2,7,"bytes")
        assert operation(lab)["progress"]["digest"] == "sha256:" + "c"*64
    finally:
        act(lab, "/model-assets/" + op["id"] + "/cancel")
    assert settled(lab)["state"] == "cancelled"
    assert not service.reset_busy()


@pytest.mark.parametrize("when", ["before_finalisation", "during_receipt"])
def test_model_cancel_boundary_agrees_with_settled_receipt(lab, monkeypatch, when):
    from modellab.recorder import model_assets, runtime
    service = lab.client.app.state.recorder
    service.runtime.model_root = lab.data_dir.parent / "barrier-models"
    root = service.runtime.model_root
    root.mkdir(exist_ok=True)
    arrived, release = threading.Event(), threading.Event()
    def pause():
        arrived.set()
        assert release.wait(4)
    def verify(*args):
        if when == "before_finalisation":
            pause()
        return True
    monkeypatch.setattr(service.runtime, "_endpoint", lambda: "unix:///fixture")
    monkeypatch.setattr(model_assets, "_image", lambda *args: {"Id":"sha256:"+"f"*64})
    monkeypatch.setattr(model_assets, "verify_store", verify)
    save = runtime._save
    def saving(path, value, **kwargs):
        if path.name == "model-verified.json" and when == "during_receipt":
            pause()
        return save(path, value, **kwargs)
    monkeypatch.setattr(runtime, "_save", saving)
    op = act(lab, "/model-assets")
    assert arrived.wait(2)
    try:
        reply = lab.client.post(BASE+"/model-assets/"+op["id"]+"/cancel", json={})
        assert reply.status_code == (202 if when == "before_finalisation" else 409)
    finally:
        release.set()
    assert settled(lab)["state"] == ("cancelled" if when == "before_finalisation" else "succeeded")
    assert (service.runtime.state/"model-verified.json").exists() == (when == "during_receipt")


def test_the_isolation_probe_runs_only_from_start_check_or_a_question(recorder):
    """lab-3tl: the 1.1.1.1 probes live in runtime.check (worker.py egress). Opening and
    re-reading the screen, settling operations and waiting never call it; each explicit
    Check or question calls it once. (The real runtime's Start also runs it.)"""
    lab, rt = recorder
    for _ in range(3):
        assert lab.client.get(BASE).status_code == 200
    sid = start(lab)
    for _ in range(3):
        lab.client.get(BASE)
        detail(lab, sid)
    time.sleep(0.2)
    assert rt.calls.count("check") == 0
    act(lab, "/check", {"session_id": sid})
    assert settled(lab)["state"] == "succeeded"
    assert rt.calls.count("check") == 1
    ask(lab, sid)
    assert settled(lab)["state"] == "succeeded"
    lab.client.get(BASE)
    time.sleep(0.2)
    assert rt.calls.count("check") == 2


def test_a_lone_surrogate_in_a_recorded_reply_is_kept_as_a_replacement_character(recorder, monkeypatch):
    # lab-bl5: Outpost's JSON may carry "\ud800" (half of a UTF-16 pair), which no UTF-8
    # text can hold. Saving the observed reply used to raise, failing the turn and stopping
    # the recorder. The owner's decision: such a reply is kept and shown with U+FFFD.
    lab, rt = recorder
    sid = start(lab)
    original = rt.outpost
    def lone_half(handle, op, payload):
        value = original(handle, op, payload)
        for row in value.get("messages") or []:
            if row.get("role") == "assistant":
                row["text"] = "Fixture \ud800"
        return value
    monkeypatch.setattr(rt, "outpost", lone_half)
    tid = ask(lab, sid)["turn_id"]
    assert settled(lab)["state"] == "succeeded"
    result = lab.client.get(BASE + f"/sessions/{sid}/turns/{tid}/result").json()
    assert result["message"]["text"] == "Fixture �"
    assert detail(lab, sid)["capture"]["turns"][-1]["outpost_result"]["message"]["text"] == "Fixture �"


def _importing(rt, sid):
    """Rewrite the saved session so its one document says "importing", as it does while an import runs."""
    path = rt.capture_root/sid/"session.json"
    saved = path.read_bytes()
    record = json.loads(saved)
    record["documents"][0]["state"] = "importing"
    path.write_text(json.dumps(record))
    return path, saved


def test_import_that_ends_and_stops_between_the_read_and_the_lock_is_not_shown_interrupted(recorder):
    # lab-b0v: an import saves its end, and only then can the runtime stop and leave the live set
    # (the stop is a later operation, or shutdown joins the import first). A reader that read the
    # session while the import ran, and looks at the live set after the stop, must not call the
    # document interrupted. The end and the stop are injected straight after detail's read.
    lab, rt = recorder
    sid = start(lab)
    act(lab, f"/sessions/{sid}/documents", {"name": "fixture.txt", "text": "Local fixture"})
    assert settled(lab)["state"] == "succeeded"
    svc = lab.app.state.recorder
    path, finished = _importing(rt, sid)
    read = svc._session
    reads = []

    def read_then_end_and_stop(given):
        value = read(given)
        if not reads:
            path.write_bytes(finished)  # the import saves its end
            svc._stop()                 # then the runtime stops and leaves the live set
        reads.append(value["documents"][0]["state"])
        return value

    svc._session = read_then_end_and_stop
    try:
        doc = detail(lab, sid)["session"]["documents"][0]
    finally:
        del svc._session
    assert reads[0] == "importing" and not svc.handle and not (rt.state/"active.json").exists()
    assert doc["state"] == "ready" and doc["error"] is None and "saved_state" not in doc


def test_import_left_importing_by_a_stopped_runtime_is_still_shown_interrupted(recorder):
    # The same file with no import behind it: the runtime stopped and nothing saved an end.
    lab, rt = recorder
    sid = start(lab)
    act(lab, f"/sessions/{sid}/documents", {"name": "fixture.txt", "text": "Local fixture"})
    assert settled(lab)["state"] == "succeeded"
    _importing(rt, sid)
    assert detail(lab, sid)["session"]["documents"][0]["state"] == "importing"  # live: still running
    act(lab, "/stop", {"session_id": sid})
    assert settled(lab)["state"] == "succeeded"
    doc = detail(lab, sid)["session"]["documents"][0]
    assert doc["state"] == "interrupted" and doc["saved_state"] == "importing" and doc["error"]
