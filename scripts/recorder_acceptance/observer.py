"""Acceptance-only socket observations inside the two existing offline helpers."""
import contextlib
import hashlib
import io
import json
import os
import re
import threading
import uuid
from pathlib import Path

DIRECTORY = Path("/tmp/recorder-observations")
LIMIT = 4 * 1024 * 1024
PREFIX = b"\0modellab-observe-"
budget_lock = threading.Lock()
retained_bytes = 0
connections = 0


class Body:
    """Consume HTTP/1 wire fragments and retain just this message's representation."""
    def __init__(self, kind, retain):
        self.kind = kind
        self.retain = retain
        self.buffer = bytearray()
        self.state = "start"
        self.headers = {}
        self.header_bytes = 0
        self.remaining = 0
        self.size = 0
        self.digest = hashlib.sha256()
        self.fields = {}
        self.error = None

    def _body(self, size):
        part = bytes(self.buffer[:size])
        del self.buffer[:size]
        if self.size + len(part) > LIMIT:
            raise ValueError("Observation reached its per-body limit.")
        self.retain(part)
        self.digest.update(part)
        self.size += len(part)

    def _line(self):
        end = self.buffer.find(b"\r\n")
        if end > 8192 or end < 0 and len(self.buffer) > 8192:
            raise ValueError("Oversized HTTP line.")
        if end == -1:
            return None
        line = bytes(self.buffer[:end])
        del self.buffer[:end + 2]
        return line

    def _framing(self):
        length = self.headers.get(b"content-length")
        transfer = self.headers.get(b"transfer-encoding")
        if transfer is not None and (length is not None or transfer.lower() != b"chunked"):
            raise ValueError("Unsupported or ambiguous transfer framing.")
        status = self.fields.get("status")
        if status is not None and 100 <= status < 200:
            if status == 101:
                raise ValueError("Unexpected protocol upgrade.")
            self.headers.clear()
            self.fields.clear()
            return "start"
        if status in (204, 304):
            return "done"
        if transfer:
            return "chunk-size"
        if length is not None:
            if not re.fullmatch(rb"[0-9]{1,19}", length):
                raise ValueError("Bad content length.")
            self.remaining = int(length)
            return "fixed" if self.remaining else "done"
        return "eof" if self.kind == "response" else "done"

    def _head_line(self, line):
        self.header_bytes += len(line) + 2
        if self.header_bytes > 65536:
            raise ValueError("Oversized HTTP headers.")
        if self.state == "start":
            if self.kind == "request":
                method, target, version = line.decode("ascii").split(" ")
                self.fields = {"method":method, "target":target}
            else:
                version, status, *_ = line.decode("latin-1").split(" ", 2)
                if not re.fullmatch(r"[1-5][0-9]{2}", status):
                    raise ValueError("Invalid HTTP status.")
                self.fields = {"status": int(status)}
            if version not in ("HTTP/1.0", "HTTP/1.1"):
                raise ValueError("Unsupported HTTP version.")
            self.state = "headers"
        elif not line:
            self.state = "done" if self.state == "trailers" else self._framing()
        else:
            name, sep, value = line.partition(b":")
            if not sep or not re.fullmatch(rb"[!#$%&'*+.^_`|~a-zA-Z0-9-]+", name):
                raise ValueError("Malformed HTTP header.")
            name = name.lower()
            if self.state == "headers" and name in (b"content-length", b"transfer-encoding"):
                if name in self.headers:
                    raise ValueError("Repeated HTTP framing header.")
                self.headers[name] = value.strip()

    def feed(self, data):
        if self.error:
            return
        self.buffer.extend(data)
        try:
            while self.buffer:
                if self.state == "done":
                    raise ValueError("Extra bytes after the HTTP message.")
                if self.state in ("fixed", "chunk-data", "eof"):
                    count = len(self.buffer) if self.state == "eof" else min(self.remaining, len(self.buffer))
                    self._body(count)
                    if self.state != "eof":
                        self.remaining -= count
                        if not self.remaining:
                            self.state = "done" if self.state == "fixed" else "chunk-end"
                    continue
                line = self._line()
                if line is None:
                    return
                if self.state == "chunk-size":
                    size = line.partition(b";")[0]
                    if not re.fullmatch(rb"[0-9a-fA-F]{1,16}", size):
                        raise ValueError("Invalid HTTP chunk size.")
                    self.remaining = int(size, 16)
                    self.state = "chunk-data" if self.remaining else "trailers"
                elif self.state == "chunk-end":
                    if line:
                        raise ValueError("Missing chunk terminator.")
                    self.state = "chunk-size"
                else:
                    self._head_line(line)
        except (ValueError, OSError) as exc:
            self.error = str(exc)
            self.buffer.clear()

    def eof(self, orderly):
        if orderly and self.state == "eof":
            self.state = "done"

    def result(self):
        return {**self.fields, "bytes": self.size, "sha256": self.digest.hexdigest(),
                "complete": self.state == "done" and not self.error, "error": self.error}


class _Input(io.RawIOBase):
    def __init__(self, observed):
        self.observed = observed

    def readable(self):
        return True

    def readinto(self, dest):
        count = self.observed.socket.recv_into(dest)
        if count:
            self.observed.received(memoryview(dest)[:count])
        else:
            self.observed.ended()
        return count


class ObservedSocket:
    def __init__(self, sock, sent, received, ended):
        self.socket, self.sent, self.received, self.ended = sock, sent, received, ended

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def recv(self, count):
        data = self.socket.recv(count)
        if data:
            self.received(data)
        else:
            self.ended()
        return data

    def send(self, data):
        count = self.socket.send(data)
        self.sent(memoryview(data)[:count])
        return count

    def sendall(self, data):
        remaining = memoryview(data)
        while remaining:
            size = self.send(remaining)
            if not size:
                raise ConnectionError("Socket write returned zero.")
            remaining = remaining[size:]

    def makefile(self, mode):
        if mode != "rb":
            raise ValueError("The acceptance observer expects a binary reader.")
        return io.BufferedReader(_Input(self))


def _retain(file, part):
    global retained_bytes
    with budget_lock:
        if retained_bytes + len(part) > 48 * 1024 * 1024:
            raise ValueError("Observation reached the per-helper retention limit.")
        file.write(part)
        retained_bytes += len(part)


@contextlib.contextmanager
def _record(key, exchange):
    global connections
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("Missing acceptance connection identity.")
    with budget_lock:
        if connections >= 256:
            raise ValueError("Acceptance connection limit.")
        connections += 1
    DIRECTORY.mkdir(mode=0o700, exist_ok=True)
    with contextlib.ExitStack() as files:
        bodies = {}
        for kind in ("request", "response"):
            file = files.enter_context((DIRECTORY / (key + "." + kind)).open("xb"))
            bodies[kind] = Body(kind, lambda part, file=file: _retain(file, part))
        try:
            yield bodies["request"], bodies["response"]
        finally:
            # Publish the summary only after both representation files close.
            files.close()
            meta = {"connection": key, "exchange": exchange,
                    **{kind: body.result() for kind, body in bodies.items()}}
            path = DIRECTORY / (key + ".tmp")
            path.write_text(json.dumps(meta))
            os.replace(path, path.with_suffix(".json"))


@contextlib.contextmanager
def relay_face(sock, connector):
    key = uuid.uuid4().hex
    connector.bind(PREFIX + key.encode("ascii"))
    with _record(key, None) as (request, response):
        yield ObservedSocket(sock, response.feed, request.feed, lambda: request.eof(True))


@contextlib.contextmanager
def backend_face(sock, peer, exchange, connection):
    with sock:
        if not isinstance(peer, bytes) or not peer.startswith(PREFIX):
            raise ValueError("Missing acceptance relay identity.")
        with _record(peer[len(PREFIX):].decode("ascii"), exchange) as (request, response):
            yield ObservedSocket(sock, request.feed, response.feed, lambda: response.eof(connection.reason is None))


SNAPSHOT = Path("/tmp/recorder-observations.zip")


def snapshot(root=DIRECTORY, dest=SNAPSHOT):
    """Freeze complete connection records. A missing summary remains an explicit failure."""
    import stat
    import time
    import zipfile

    def listing():
        result = {}
        for path in root.iterdir():
            info = path.lstat()
            if (not re.fullmatch(r"[a-f0-9]{32}\.(?:json|tmp|request|response)", path.name)
                    or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > LIMIT):
                raise ValueError("Unexpected observation entry.")
            result[path.name] = (info.st_size, info.st_mtime_ns, info.st_ino)
            if len(result) > 256 * 4:
                raise ValueError("Too many observation entries.")
        if sum(v[0] for v in result.values()) > 49 * 1024 * 1024:
            raise ValueError("Oversized observation snapshot.")
        return result

    deadline = time.monotonic() + 4
    while True:
        before = listing()
        grouped = {}
        for name in before:
            key, suffix = name.split(".")
            grouped.setdefault(key, set()).add(suffix)
        settled = all(v == {"json", "request", "response"} for v in grouped.values())
        if settled or time.monotonic() >= deadline:
            break
        time.sleep(.1)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(before):
            archive.write(root / name, name)
    if listing() != before:
        raise ValueError("Observation changed during snapshot.")
    with dest.open("rb") as file:
        return {"bytes":dest.stat().st_size, "sha256":hashlib.file_digest(file, "sha256").hexdigest(), "settled":settled}


if __name__ == "__main__":
    import base64
    import sys

    if sys.argv[1:] == ["snapshot"]:
        print(json.dumps(snapshot()))
    elif len(sys.argv) == 3 and sys.argv[1] == "block" and sys.argv[2].isdigit():
        with SNAPSHOT.open("rb") as saved:
            saved.seek(int(sys.argv[2]))
            print(json.dumps(base64.b64encode(saved.read(512 * 1024)).decode("ascii")))
    else:
        raise SystemExit("Unknown acceptance observation action.")
