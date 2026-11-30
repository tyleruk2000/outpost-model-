"""Bounded real actions through the private service and the existing fixed Outpost shim."""
import contextlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import zipfile

from modellab.recorder.capture import CaptureStore
from modellab.recorder.runtime import REPO, RuntimeHandle
from .assets import save
from .parity import compare, digest, need

PASSAGE = "The lantern locker’s paint code is TURQUOISE-731."
QUESTION = "What is the lantern locker’s paint code? Cite the library passage."
ROOT = "/api/recorder"


class HTTPError(RuntimeError):
    def __init__(self, status, value):
        super().__init__(f"HTTP {status}: {value}")
        self.status = status


class Client:
    def __init__(self, port):
        self.port = port

    def call(self, suffix="", body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET" if body is None else "POST", ROOT + suffix,
                         None if body is None else json.dumps(body), {"Content-Type":"application/json"})
            reply = conn.getresponse()
            data = reply.read(12 * 1024 * 1024 + 1)
            need(len(data) <= 12 * 1024 * 1024, "Oversized local API response.")
            if reply.status >= 300:
                raise HTTPError(reply.status, data[:2048].decode(errors="replace"))
            return json.loads(data)
        finally:
            conn.close()


@contextlib.contextmanager
def lab(evidence, phase):
    with socket.socket() as listener, (evidence / (phase + "-lab.log")).open("w") as log:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        need(port != 8321, "Ephemeral port overlaps the owner lab.")
        proc = subprocess.Popen([sys.executable, "-m", "scripts.recorder_acceptance.private_lab", str(evidence),
                                 str(listener.fileno())], cwd=REPO, pass_fds=(listener.fileno(),), stdout=log, stderr=log)
        client = Client(port)
        try:
            deadline = time.monotonic() + 40
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    status = client.call()
                    need(status["runtime"]["state"] == "stopped", "Private lab did not start cleanly.")
                    break
                except (ConnectionError, TimeoutError):
                    time.sleep(.1)
            else:
                raise RuntimeError("Private lab failed to start. See its log.")
            save(evidence / (phase + "-process.json"), {"pid":proc.pid, "port":port})
            yield client
        finally:
            proc.terminate()
            try:
                proc.wait(35)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError("Private lab required forced shutdown. Check recovery evidence.")


def browser(mode, client, evidence, fields):
    save(evidence / (mode + "-input.json"), fields)
    proc = subprocess.Popen(["node", str(REPO / "e2e/recorder-acceptance.mjs"), mode, str(evidence),
                             f"http://127.0.0.1:{client.port}"], cwd=REPO, start_new_session=True)
    try:
        need(proc.wait(timeout=240) == 0, "The live browser " + mode + " check failed.")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


_SSE_DONE = object()


def _events(raw, protocol):
    """Yield complete JSON events, with None marking an unreadable suffix."""
    try:
        one = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        pass
    else:
        yield one
        return
    if protocol == "native":
        for line in raw.splitlines():
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, UnicodeError, RecursionError):
                    yield None
                    return
        return
    if raw.lstrip().startswith((b"{", b"[")):
        yield None  # Incomplete compatibility JSON reply.
        return
    raw = raw.removeprefix(b"\xef\xbb\xbf")
    # SSE dispatches on an empty line. A single trailing newline only ends a field.
    data = []
    start = 0
    for end in re.finditer(rb"\r\n|\r|\n", raw):
        line = raw[start:end.start()]
        start = end.end()
        if not line:
            if data:
                event = b"\n".join(data)
                data.clear()
                if event == b"[DONE]":
                    yield _SSE_DONE
                else:
                    try:
                        yield json.loads(event)
                    except (ValueError, UnicodeError, RecursionError):
                        yield None
                        return
        else:
            field, _, content = line.partition(b":")
            if field == b"data":
                data.append(content.removeprefix(b" "))
    if data or start < len(raw):
        yield None


def facts(raw, protocol):
    """Project the readable prefix. The separate body file retains all bytes."""
    pieces, tools = [], []
    unreadable = terminal = False
    single_compat = protocol == "compatibility" and raw.lstrip().startswith(b"{")
    for frame in _events(raw, protocol):
        if frame is _SSE_DONE:
            terminal = True
            continue
        if not isinstance(frame, dict):
            unreadable = True
            break
        try:
            if protocol == "native":
                messages = [frame.get("message", {})]
                terminal |= frame.get("done") is True
            else:
                choices = [c for c in frame.get("choices", []) if c.get("index", 0) == 0]
                messages = [c.get("delta", c.get("message", {})) for c in choices]
                terminal |= single_compat and any(isinstance(c.get("finish_reason"), str) and c["finish_reason"] for c in choices)
            for message in messages:
                content = message.get("content")
                calls = message.get("tool_calls") or []
                if (content is not None and not isinstance(content, str)) or not isinstance(calls, list):
                    raise ValueError("Unrecognised model event fields.")
                if content:
                    pieces.append(content)
                tools.extend(calls)
        except (TypeError, ValueError, AttributeError):
            unreadable = True
            break
    return {"visible_text":"".join(pieces), "tool_call_fields":tools, "unreadable_remainder":unreadable,
            "backend_terminal":terminal}


def _successful_post(exchange, tid):
    status = exchange.get("status")
    return (exchange.get("turn_id") == tid and exchange.get("method") == "POST"
            and exchange.get("path") in ("/api/chat", "/v1/chat/completions")
            and type(status) is int and 200 <= status < 300)


def writing_generation(exchange, tid):
    return exchange["state"] == "recording" and _successful_post(exchange, tid)


class Journey:
    def __init__(self, client, runtime, evidence, tag):
        self.client, self.rt, self.evidence, self.tag = client, runtime, evidence, tag
        self.sid = self.handle = None
        self.problems = []
        self.events = []

    def note(self, name, data):
        self.events.append({"event":name, "data":data})
        save(self.evidence / "events.json", self.events)

    def check(self, condition, reason):
        if not condition:
            self.problems.append(reason)
            self.note("unverified", reason)

    def admit(self, path, fields):
        return self.client.call(path, fields)["operation"]

    def settle(self, op, timeout=300):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = self.client.call()["operation"]
            need(current and current["id"] == op["id"], "The selected operation changed.")
            if current["state"] != "running":
                self.note("operation", current)
                if current["state"] != "succeeded" and op.get("turn_id"):
                    try:
                        self.note("terminal row after failed operation", self.result(op))
                    except HTTPError as error:
                        self.note("terminal row unavailable", str(error))
                need(current["state"] == "succeeded", current.get("error") or "Operation failed.")
                return current
            time.sleep(.15)
        raise TimeoutError("The admitted operation exceeded its acceptance deadline.")

    def session(self, tail=""):
        return "/sessions/" + self.sid + tail

    def result(self, op):
        return self.client.call(self.session("/turns/" + op["turn_id"] + "/result"))

    def outpost(self, op, **payload):
        return self.rt.outpost(self.handle, op, payload)

    def start(self, tools):
        op = self.admit("/start", {"model":self.tag, "tools_enabled":tools})
        self.sid = op["session_id"]
        self.settle(op)
        journal = self.rt._read_journal()
        need(journal["session_id"] == self.sid, "Mismatched owned runtime journal.")
        self.handle = RuntimeHandle(self.sid, journal["nonce"])
        self.settle(self.admit("/check", {"session_id":self.sid}))
        status = self.client.call()["runtime"]
        self.note("isolation", status)
        iso = status["isolation"]
        need(iso["model"] == self.tag and all(iso[r]["interfaces"] == ["lo"] and iso[r]["dns_blocked"]
             and iso[r]["http_blocked"] and not iso[r]["default_ipv4"] and not iso[r]["default_ipv6"]
             for r in ("outpost", "ollama")) and iso["outpost"]["raw_ollama_blocked"], "Unconfirmed offline checks.")
        models = self.outpost("models")
        detail = self.client.call(self.session())
        cap = detail["capture"]
        need(cap["metadata"]["settings"]["tools.enabled"] is tools and cap["metadata"]["model_digest"] == iso["digest"],
             "Setup identity or tools setting changed.")
        setup = [e for e in cap["exchanges"] if e["phase"] == "setup" and e["status"] == 200]
        need(any(e["path"] == "/v1/chat/completions" and e["state"] == "complete" for e in setup),
             "No completed independent compatibility setup exchange.")
        model = next((m for m in models["models"] if m["id"] == self.tag), {})
        native = []
        for row in setup:
            if row["path"] == "/api/tags":
                native.extend(m for m in json.loads(self.raw(row, "response"))["models"] if m.get("name") == self.tag)
        need(models["ollama"] and model and native, "Missing scoped model discovery.")
        self.note("setup", {"session":self.sid, "model":model, "native":native[-1], "metadata":cap["metadata"],
                            "archive":detail["session"]["source_archive_sha256"]})
        return model.get("tools") is True and "tools" in (native[-1].get("capabilities") or [])

    def raw(self, row, kind):
        return self.raw_for(self.sid, row, kind)

    def turn(self, op, name):
        self.settle(op)
        result = self.result(op)
        detail = self.client.call(self.session())
        tid = op["turn_id"]
        binding = detail["session"]["turns"][tid]
        row = result["message"]
        need(result["assistant_id"] == binding["assistant_id"] == row["id"]
             and result["conversation_id"] == binding["conversation_id"]
             and result["session_id"] == self.sid and result["turn_id"] == tid, "Saved turn identity differs.")
        saved = self.outpost("read", conversation_id=binding["conversation_id"])
        need([r for r in saved["messages"] if r["id"] == row["id"]] == [row], "Outpost row differs from saved receipt.")
        rounds = []
        for exchange in detail["capture"]["exchanges"]:
            if exchange["turn_id"] == tid:
                req = json.loads(self.raw(exchange, "request"))
                rounds.append({"exchange":exchange, "request":req,
                               **facts(self.raw(exchange, "response"), exchange["protocol"])})
        record = {"result":result, "turn":next(t for t in detail["capture"]["turns"] if t["id"] == tid),
                  "rounds":rounds}
        save(self.evidence / (name + ".json"), record)
        self.note(name, {"turn":tid, "session":self.sid, "state":row["state"], "generation_count":len(rounds)})
        return record

    def generation(self, record, name, require_tools=False):
        tid = record["turn"]["id"]
        rounds = record["rounds"]
        last = rounds[-1] if rounds else None
        self.check(record["turn"]["state"] == "complete" and record["result"]["state"] in ("complete", "cut-short")
                   and last is not None and _successful_post(last["exchange"], tid)
                   and last["exchange"]["state"] == "complete" and last["exchange"].get("terminal_observed") is True
                   and last["backend_terminal"] is True and not last.get("unreadable_remainder"),
                   f"{name} lacks a successful identified generation with terminal backend evidence.")
        if require_tools:
            self.check(any(_successful_post(r["exchange"], tid) and isinstance(r["request"].get("tools"), list)
                           and r["request"]["tools"] for r in rounds), f"{name} has no captured request offering tools.")

    def ask(self, question, library, conversation=None):
        return self.admit(self.session("/turns"), {"text":question, "use_library":library, "conversation_id":conversation})

    def cancel(self):
        stopped = None
        for attempt in range(1, 3):
            prompt = f"Attempt {attempt}. Write an extensive catalogue of 200 distinct lantern designs, with a descriptive paragraph about every design."
            op = self.ask(prompt, False)
            tid = op["turn_id"]
            deadline = time.monotonic() + 180
            writing = None
            while time.monotonic() < deadline:
                if self.client.call()["operation"]["state"] != "running":
                    break
                detail = self.client.call(self.session())
                binding = detail["session"]["turns"].get(tid, {})
                exchanges = [e for e in detail["capture"]["exchanges"] if writing_generation(e, tid)]
                if binding.get("assistant_id") and exchanges:
                    rows = self.outpost("read", conversation_id=binding["conversation_id"])["messages"]
                    writing = next((r for r in rows if r.get("id") == binding["assistant_id"] and r.get("state") == "writing"), None)
                    if writing:
                        self.note("cancel observation", {"id":writing["id"], "state":writing["state"], "exchanges":[e["id"] for e in exchanges]})
                        try:
                            self.admit(self.session("/turns/"+tid+"/cancel"), {})
                        except HTTPError as error:
                            if error.status != 409:
                                raise
                            self.note("cancel admission race", str(error))
                        break
                time.sleep(.1)
            rec = self.turn(op, f"cancel-{attempt}")
            if writing and rec["result"]["state"] == "stopped":
                stopped = rec
                break
        self.check(stopped is not None, "No exact writing reply was confirmed stopped in the two allowed attempts.")
        if stopped:
            previous = [(r["exchange"]["id"], digest(self.raw(r["exchange"], "response"))) for r in stopped["rounds"]]
            self.check(bool(previous) and stopped["turn"]["state"] in ("cancelled", "partial", "interrupted"),
                       "Stopped reply lacks its matching cancellation or incomplete capture state.")
            marker = "After cancellation, repeat the word HELIOTROPE exactly once."
            after = self.turn(self.ask(marker, False), "after-cancel")
            self.generation(after, "after-cancel")
            posts = after["rounds"]
            self.check(bool(posts) and all(any(m.get("role") == "user" and marker in str(m.get("content", ""))
                for m in r["request"].get("messages", [])) for r in posts), "A new turn has an unrecognised request.")
            self.check(all(digest(self.raw({"id":eid}, "response")) == before for eid, before in previous),
                       "Earlier response changed after cancellation.")
            final = self.client.call(self.session())["capture"]
            self.check([e["id"] for e in final["exchanges"] if e["turn_id"] == stopped["turn"]["id"]] ==
                       [eid for eid, _ in previous], "Earlier exchange membership changed after cancellation.")

    def stop(self):
        self.settle(self.admit("/stop", {"session_id":self.sid}), 120)
        detail = self.client.call(self.session())
        dest = self.evidence / self.sid
        save(dest / "detail.json", detail)
        parity = compare(detail["capture"], self.rt.capture_root / self.sid, dest)
        save(dest / "parity.json", parity)
        self.note("socket comparisons", {"session":self.sid, "exchanges":len(parity)})

    def verify_real_model(self, expected):
        meta = self.client.call(self.session())["capture"]["metadata"]
        need(meta["model_digest"] == expected and re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", meta["ollama_version"]),
             "Native model digest or Ollama release version did not match the selected installation.")

    def conduct(self, expected_model=None):
        tools = self.start(False)
        if expected_model:
            self.verify_real_model(expected_model)
        empty = self.turn(self.ask(QUESTION, True), "empty-library")
        self.check(empty["result"]["state"] == "nothing-found" and not empty["rounds"],
                   "Empty library returned a different state or generation count; see the observed row.")
        self.settle(self.admit(self.session("/documents"), {"name":"lantern-locker.txt", "text":PASSAGE}))
        doc, = self.client.call(self.session())["session"]["documents"]
        extracted = self.outpost("document_text", document_id=doc["document_id"])
        self.note("extraction", {"document":doc, "read_back":extracted})
        need(doc["state"] == "ready" and doc["text_chars"] > 0 and doc["extraction"] == extracted["extraction"] == "done"
             and doc["sha256"] == digest(PASSAGE.encode()) and doc["document_id"] == extracted["documentId"]
             and [s["text"] for s in extracted["sections"]] == [PASSAGE], "Imported text or document identity differs.")
        browser("ask", self.client, self.evidence, {"sid":self.sid, "question":QUESTION})
        admitted = json.loads((self.evidence / "ask-operation.json").read_text())
        need(admitted["session_id"] == self.sid and admitted["kind"] == "turn", "Wrong browser admission.")
        grounded = self.turn(admitted, "grounded")
        self.generation(grounded, "grounded")
        sid = self.sid
        cid = grounded["result"]["conversation_id"]
        rounds = grounded["rounds"]
        self.check(any(PASSAGE in m.get("content", "") for r in rounds for m in r["request"].get("messages", [])),
                   "The imported passage was absent from the real request.")
        q = "What was the paint code we just discussed? Spell it out once."
        follow = self.turn(self.ask(q, False, cid), "follow-up")
        self.generation(follow, "follow-up")
        self.check(follow["result"]["conversation_id"] == cid and
                   any(m.get("role") == "user" and QUESTION in m.get("content", "")
                       for r in follow["rounds"] for m in r["request"].get("messages", [])),
                   "The new request did not show the earlier user question in the same conversation.")
        self.cancel()
        self.stop()
        if tools:
            need(self.start(True), "Tool capability changed before the second session.")
            if expected_model:
                self.verify_real_model(expected_model)
            selected = self.turn(self.ask("Use a calculator to multiply 23 by 17 if you have one.", False), "tools-enabled")
            self.generation(selected, "tools-enabled", require_tools=True)
            self.stop()
        else:
            self.note("tools-enabled session", "Not started. Dual capability confirmation absent.")
        if not rounds:
            self.check(False, "Grounded turn had no model round for browser replay.")
            return None
        first = rounds[0]["exchange"]
        saved = grounded["result"]
        return {"sid":sid, "tid":grounded["turn"]["id"], "cid":cid, "aid":saved["assistant_id"],
                "text":saved["message"]["text"], "outcome":grounded["turn"]["state"].capitalize(),
                "request":digest(self.raw_for(sid, first, "request")), "response":digest(self.raw_for(sid, first, "response")),
                "timing":[["First response body byte", first["first_byte_ms"], "ms"],
                          ["Elapsed through body close", first["elapsed_ms"], "ms"],
                          ["Total", first["backend_timings_ns"].get("total_duration"), "ns"]]}

    def raw_for(self, sid, exchange, kind):
        with CaptureStore(self.rt.capture_root).open_body(sid, exchange["id"], kind) as stream:
            data = stream.read(4 * 1024 * 1024 + 1)
            need(len(data) <= 4 * 1024 * 1024, "The verified acceptance body limit was exceeded.")
            return data


def replay(client, runtime, evidence, entry):
    detail = client.call("/sessions/" + entry["sid"])
    before = json.loads((evidence / entry["sid"] / "detail.json").read_text())
    need(detail["capture"] == before["capture"] and detail["session"] == before["session"],
         "Saved evidence differs after private lab restart.")
    browser("replay", client, evidence, entry)
    files = {"manifest.json", "session.json"}
    for exchange in detail["capture"]["exchanges"]:
        files.update((exchange["request_file"], exchange["response_file"]))
    files.update(tid + ".outpost.json" for tid in detail["session"]["confirmed_turn_ids"])
    exports = list(evidence.glob("replay-*.zip"))
    need(len(exports) == 4, "Four browser archive downloads expected.")
    for export in exports:
        with zipfile.ZipFile(export) as archive:
            need(len(archive.namelist()) == len(files) and set(archive.namelist()) == files,
                 "Duplicate, extra or missing archive members.")
            for name in files:
                path = runtime.capture_root / entry["sid"] / name
                with archive.open(name) as downloaded, path.open("rb") as original:
                    while True:
                        data = original.read(65536)
                        need(downloaded.read(65536) == data, "Downloaded archive differs: " + name)
                        if not data:
                            break
