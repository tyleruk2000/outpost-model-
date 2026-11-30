"""Fixed helper commands. Runtime uses only local sockets and the Python standard library."""
import http.client
import json
import os
import re
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

from .capture import ID, CaptureSession, CaptureStore
from .proxy import RecorderServer
from .relay import RelayServer

CONTROL = Path("/run/recorder/control.sock")
EXCHANGE = Path("/exchange/model.sock")
LIMIT = 4 * 1024 * 1024
MODEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,180}:[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z")
CONTROL_FIELDS = {"status": (), "begin": ("turn_id", "question"), "finish": ("turn_id", "outcome"),
                  "cancel": ("turn_id",)}


def validate(operation, payload, fields, optional=()):
    if (not isinstance(operation, str) or operation not in fields or not isinstance(payload, dict)
            or not set(fields[operation]) <= payload.keys() <= set(fields[operation]) | set(optional)):
        raise ValueError("Invalid operation or fields.")
    for field in ("turn_id", "conversation_id", "document_id"):
        if field in payload and (not isinstance(payload[field], str) or not ID.fullmatch(payload[field])):
            raise ValueError("Invalid identifier.")
    for field in ("text", "question"):
        if field in payload and (not isinstance(payload[field], str) or not payload[field].strip()):
            raise ValueError("Text is required.")


def validate_control(operation, payload):
    validate(operation, payload, CONTROL_FIELDS, ("outpost_result",) if operation == "finish" else ())
    if "outpost_result" in payload and payload["outpost_result"] is not None and not isinstance(payload["outpost_result"], dict):
        raise ValueError("Expected an Outpost result object.")
    if "outcome" in payload and payload["outcome"] not in ("complete", "partial", "interrupted", "cancelled", "failed"):
        raise ValueError("Invalid outcome.")
    if "question" in payload and len(payload["question"].encode("utf-16-le")) > 32000:
        raise ValueError("The question exceeds Outpost's limit.")


def encode(value):
    raw = json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(raw) > LIMIT:
        raise ValueError("Control message exceeded its size limit.")
    return raw


def _message(raw):
    if len(raw) > LIMIT:
        raise ValueError("Control message exceeded its size limit.")
    message = json.loads(raw)
    if not isinstance(message, dict) or set(message) != {"operation", "payload"}:
        raise ValueError("Invalid control message.")
    return message["operation"], message["payload"]


def _read(sock):
    chunks = bytearray()
    deadline = time.monotonic() + 15
    while len(chunks) <= LIMIT:
        sock.settimeout(max(0.001, deadline - time.monotonic()))
        part = sock.recv(min(65536, LIMIT + 1 - len(chunks)))
        if not part:
            return bytes(chunks)
        chunks.extend(part)
        if time.monotonic() >= deadline:
            raise TimeoutError("Control message timed out.")
    raise ValueError("Control message exceeded its size limit.")


class _ControlHandler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            operation, payload = _message(_read(self.request))
            validate_control(operation, payload)
            record = getattr(self.server.session, operation)(**payload)
            reply = {"result": {"id": record["id"], "state": record["state"],
                      "active_turn_id": record["active_turn_id"],
                      "turn_state": record["turns"][-1]["state"] if record["turns"] else None}}
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            reply = {"error": str(exc)[:500]}
        try:
            self.request.sendall(encode(reply))
        except OSError:
            pass


class ControlServer(socketserver.UnixStreamServer):
    def __init__(self, path, session):
        self.session = session
        super().__init__(str(path), _ControlHandler)
        os.chmod(path, 0o600)

    # The socket lives on a private tmpfs that disappears with the container.


def control_client(path, operation, payload):
    validate_control(operation, payload)
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(15)
        sock.connect(str(path))
        sock.sendall(encode({"operation": operation, "payload": payload}))
        sock.shutdown(socket.SHUT_WR)
        reply = json.loads(_read(sock))
    if "error" in reply:
        raise ValueError(reply["error"])
    return reply["result"]


def _get(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        conn.request("GET", path)
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError("The local Ollama probe returned HTTP " + str(res.status))
        body = res.read(LIMIT + 1)
        if len(body) > LIMIT:
            raise ValueError("The local response exceeded its size limit.")
        return json.loads(body)
    finally:
        conn.close()


def model_probe(relayed):
    model = os.environ["RECORDER_MODEL"]
    prefix = "/capture/" + os.environ["RECORDER_SESSION"] if relayed else ""
    port = 11435 if relayed else 11434
    for attempt in range(25):
        try:
            tags = _get(port, prefix + "/api/tags")
            version = _get(port, prefix + "/api/version").get("version")
            break
        except (OSError, http.client.HTTPException):
            if attempt == 24:
                raise
            time.sleep(0.25)
    if not isinstance(version, str) or not version:
        raise ValueError("The local Ollama version is unavailable.")
    for tag in tags.get("models", []):
        if (tag.get("name") == model and isinstance(tag.get("size"), int) and tag["size"] > 0
                and isinstance(tag.get("digest"), str) and re.fullmatch(r"[a-fA-F0-9]{64}", tag["digest"])
                and not tag.get("remote_model") and not tag.get("remote_host")):
            return {"model": model, "digest": tag["digest"], "size": tag["size"], "version": version}
    raise ValueError("The selected local model is missing from Ollama's installed tags.")


def _inactive_tunnel(name, kind, flags, state):
    # Linux creates these IP-in-IP placeholders even in a fresh netns.
    types = {"tunl0": 768, "ip6tnl0": 769}
    return types.get(name) == kind and not flags & 1 and state == "down"


def _routes(routes4, routes6):
    if any(row[0] != "lo" or row[1] == "00000000" for row in routes4):
        raise ValueError("An IPv4 route leaves loopback or supplies a default route.")
    for row in routes6:
        # Linux represents an unusable default by a RTF_REJECT (0x200) on lo.
        reject = int(row[8], 16) & 0x200
        if row[-1] != "lo" or (row[:2] == ["0" * 32, "00"] and not reject):
            raise ValueError("An IPv6 route leaves loopback or supplies a usable default route.")


def topology():
    usable, inactive = [], {}
    for _, name in socket.if_nameindex():
        path = Path("/sys/class/net") / name
        kind = int((path / "type").read_text())
        flags = int((path / "flags").read_text(), 16)
        state = (path / "operstate").read_text().strip()
        if name == "lo" and kind == 772 and flags & 1:
            usable.append(name)
        elif _inactive_tunnel(name, kind, flags, state):
            inactive[name] = {"type": kind, "flags": hex(flags), "state": state}
        else:
            raise ValueError(f"Unexpected interface {name} with type {kind}, flags {flags:#x}, state {state}.")
    if usable != ["lo"]:
        raise ValueError("The offline namespace requires one usable loopback interface.")
    routes4 = [line.split() for line in Path("/proc/net/route").read_text().splitlines()[1:]]
    ipv6 = Path("/proc/net/ipv6_route")
    routes6 = [line.split() for line in ipv6.read_text().splitlines()] if ipv6.exists() else []
    _routes(routes4, routes6)
    return {"interfaces": usable, "inactive_tunnels": inactive, "default_ipv4": False, "default_ipv6": False,
            "ipv4_routes": len(routes4), "ipv6_reject_routes": sum(bool(int(row[8], 16) & 0x200) for row in routes6)}


def egress(outpost_side):
    report = topology()  # Check here as well as on the host before any public-address probe.
    for protocol in ("http", "dns"):
        try:
            if protocol == "http":
                with socket.create_connection(("1.1.1.1", 80), timeout=1) as sock:
                    sock.sendall(b"HEAD / HTTP/1.0\r\nHost: 1.1.1.1\r\n\r\n")
            else:
                query = struct.pack("!6H", 17, 0x100, 1, 0, 0, 0) + b"\x07example\x03com\x00\x00\x01\x00\x01"
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.settimeout(1)
                    sock.sendto(query, ("1.1.1.1", 53))
        except OSError as exc:
            if exc.errno not in (101, 113):  # Linux ENETUNREACH or EHOSTUNREACH.
                raise
            report[protocol + "_blocked"] = True
        else:
            raise ValueError("The offline boundary did not block the " + protocol + " probe.")
    if outpost_side:
        try:
            with socket.create_connection(("127.0.0.1", 11434), timeout=1):
                raise ValueError("Outpost can reach the raw Ollama port.")
        except ConnectionRefusedError:
            report["raw_ollama_blocked"] = True
        if CONTROL.exists():
            raise ValueError("The private recorder control socket is visible to the relay.")
    return report


def main(args):
    if args == ["serve"]:
        session = CaptureSession(CaptureStore(Path("/captures")), os.environ["RECORDER_SESSION"])
        with RecorderServer(EXCHANGE, session) as recorder, ControlServer(CONTROL, session) as control:
            threading.Thread(target=control.serve_forever, daemon=True).start()
            try:
                recorder.serve_forever()
            finally:
                control.shutdown()
    elif args == ["relay"]:
        with RelayServer(("127.0.0.1", 11435), EXCHANGE) as relay:
            relay.serve_forever()
    elif args == ["control"]:
        op, payload = _message(sys.stdin.buffer.read(LIMIT + 1))
        return control_client(CONTROL, op, payload)
    elif args == ["probe", "model"]:
        return model_probe(False)
    elif args == ["probe", "relay"]:
        return model_probe(True)
    elif args == ["probe", "topology"]:
        return topology()
    elif args in (["probe", "outpost"], ["probe", "ollama"]):
        return egress(args[-1] == "outpost")
    else:
        raise ValueError("Unknown recorder helper command.")


if __name__ == "__main__":
    try:
        print(json.dumps(main(sys.argv[1:])))
    except Exception as exc:
        print(json.dumps({"error": str(exc)[:500]}))
        sys.exit(1)
