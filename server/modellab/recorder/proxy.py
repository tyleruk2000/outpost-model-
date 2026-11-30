"""One restricted HTTP/1 request per Unix connection; no general URL forwarding."""
import http
import json
import re
import socket
import socketserver
import threading
from pathlib import Path

from .capture import CaptureLimit
from .protocol import Summary

MAX_REQUEST_BYTES = 8 * 1024 * 1024
CONNECT_SECONDS = 30
IDLE_SECONDS = 120
TOTAL_SECONDS = 20 * 60
BLOCK = 64 * 1024
HEADER_LIMIT = 64 * 1024
TOKEN = re.compile(rb"[!#$%&'*+.^_`|~a-zA-Z0-9-]+")
ROUTES = {"GET": {"/api/version", "/api/tags", "/api/ps", "/v1/models"},
          "POST": {"/api/chat", "/v1/chat/completions"}}


class Refused(Exception):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


def _line(reader, limit=8192):
    line = reader.readline(limit + 1)
    if len(line) > limit or not line.endswith(b"\r\n"):
        raise ValueError("Malformed or oversized HTTP line.")
    return line[:-2]


def _headers(reader):
    values = {}
    total = 0
    for _ in range(101):
        line = _line(reader)
        total += len(line) + 2
        if total > HEADER_LIMIT:
            break
        if not line:
            return values
        key, sep, value = line.partition(b":")
        if not TOKEN.fullmatch(key) or not sep or re.search(rb"[\x00-\x08\x0a-\x1f\x7f]", value):
            raise ValueError("Invalid HTTP header.")
        values.setdefault(key.decode("ascii").lower(), []).append(value.strip().decode("latin1"))
    raise ValueError("Too many or oversized HTTP headers.")


def _one(headers, name, default=""):
    values = headers.get(name, [default])
    if len(values) != 1:
        raise ValueError("Repeated HTTP framing or selection header.")
    return values[0]


def _framing(headers):
    length = _one(headers, "content-length")
    transfer = _one(headers, "transfer-encoding").lower()
    if "transfer-encoding" in headers:
        if transfer != "chunked" or "content-length" in headers:
            raise ValueError("Ambiguous HTTP body framing.")
        return "chunked", 0
    if "content-length" in headers:
        if not re.fullmatch("[0-9]{1,19}", length):
            raise ValueError("Invalid content length.")
        return "length", int(length)
    return "close", 0


def _fixed(reader, size):
    while size:
        data = reader.read1(min(size, BLOCK))
        if not data:
            raise ValueError("The HTTP body ended early.")
        yield data
        size -= len(data)


def _body(reader, frame, length):
    if frame == "chunked":
        while True:
            field = _line(reader).split(b";", 1)[0]
            if not re.fullmatch(rb"[0-9a-fA-F]{1,16}", field):
                raise ValueError("Invalid HTTP chunk size.")
            size = int(field, 16)
            if size == 0:
                _headers(reader)  # Consume bounded trailers. They are never forwarded.
                return
            yield from _fixed(reader, size)
            if reader.read(2) != b"\r\n":
                raise ValueError("Invalid HTTP chunk terminator.")
    elif frame == "length":
        yield from _fixed(reader, length)
    else:
        while data := reader.read1(BLOCK):
            yield data


def _model(body):
    # Validate the routing field at the top level. Tools may legitimately use
    # any JSON property name, including "Model", inside their own schemas.
    class ObjectPairs(list):
        pass
    try:
        data = json.loads(body.decode("utf-8"), object_pairs_hook=ObjectPairs)
    except (ValueError, UnicodeError, RecursionError):
        raise Refused(400, "The model request must contain unambiguous UTF-8 JSON.") from None
    if isinstance(data, ObjectPairs):
        selectors = [(k, v) for k, v in data if k.casefold() == "model"]
        if len(selectors) == 1 and selectors[0][0] == "model":
            return selectors[0][1]
    return None


class _Connection:
    """Shutdown wakes blocked reads on either side, including a quiet model."""
    def __init__(self, client):
        self.lock = threading.Lock()
        self.client = client
        self.sockets = [client]
        self.reason = None

    def add(self, sock):
        with self.lock:
            if self.reason:
                raise OSError("The connection has stopped.")
            self.sockets.append(sock)

    def stop(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
            for sock in self.sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                if sock is not self.client:
                    sock.close()


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.session = self.server.session
        self.conn = self.server.connections[self.request]
        self.owner = None
        self.exchange = None
        self.summary = None
        self.sent_headers = False
        self.request.settimeout(IDLE_SECONDS)
        timer = threading.Timer(TOTAL_SECONDS, self.conn.stop, args=("deadline",))
        timer.daemon = True
        timer.start()
        try:
            self._request()
        except (ValueError, OSError, Refused) as exc:
            self._failed(exc)
        finally:
            self.session.detach(self.conn)
            timer.cancel()

    def _failed(self, exc):
        reason = self.conn.reason
        status = exc.status if isinstance(exc, Refused) else 502 if self.exchange else 400
        if isinstance(exc, TimeoutError) or reason == "deadline":
            status, message = 504, "The recorder timed out."
        elif isinstance(exc, (Refused, CaptureLimit)):
            message = str(exc)
        else:
            message = "Invalid or interrupted HTTP exchange."
        if self.exchange:
            state = "cancelled" if reason == "cancelled" else "partial" if self.sent_headers else "failed"
            if not self.exchange.response.closed:
                try:
                    self.exchange.finish(state, message, self.summary.finish() if self.summary else {})
                except (ValueError, OSError):
                    self.session.capture_error(self.owner)
        self.session.detach(self.conn)
        if not self.sent_headers:
            body = (message + "\n").encode("utf-8")
            try:
                self.wfile.write(f"HTTP/1.1 {status} Recorder error\r\nConnection: close\r\n"
                                 f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            except OSError:
                pass

    def _request(self):
        method, target, version = _line(self.rfile).decode("ascii").split(" ")
        prefix = "/capture/" + self.session.id
        path = target.removeprefix(prefix)
        if (version not in ("HTTP/1.0", "HTTP/1.1") or not target.startswith(prefix + "/")
                or path not in ROUTES.get(method, ())):
            raise Refused(404, "Unknown recorder route.")
        self.owner = self.session.classify(self.conn, method)
        headers = _headers(self.rfile)
        host = _one(headers, "host")
        if ("@" in host or (version == "HTTP/1.1" and not host) or
                {"authorization", "proxy-authorization", "cookie"} & headers.keys()):
            raise Refused(400, "Invalid host or credentials on the recorder request.")
        if _one(headers, "content-encoding", "identity").lower() != "identity":
            raise Refused(415, "Encoded requests cannot be validated.")
        frame, length = _framing(headers)
        if method == "POST" and frame == "close":
            raise Refused(411, "The request needs explicit body framing.")
        if length > MAX_REQUEST_BYTES:
            raise Refused(413, "The model request exceeds the recorder limit.")
        if method == "GET" and (length or frame == "chunked"):
            raise Refused(400, "Discovery requests cannot contain a body.")
        content_type = _one(headers, "content-type", "application/json")
        if "expect" in headers:
            if _one(headers, "expect").lower() != "100-continue":
                raise Refused(417, "Unsupported request expectation.")
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        body = bytearray()
        if method == "POST":
            for part in _body(self.rfile, frame, length):
                if len(body) + len(part) > MAX_REQUEST_BYTES:
                    raise Refused(413, "The model request exceeds the recorder limit.")
                body.extend(part)
            if _model(body) != self.session.model:
                raise Refused(400, "The request must use this session's selected model.")
        try:
            self.exchange = self.session.start_exchange(self.conn, method, path, body)
        except (OSError, ValueError):
            self.session.capture_error(self.owner)
            raise Refused(507, "The request could not be saved before forwarding.") from None
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as upstream:
            self.conn.add(upstream)
            upstream.settimeout(CONNECT_SECONDS)
            upstream.connect(self.server.upstream)
            upstream.settimeout(IDLE_SECONDS)
            host, port = self.server.upstream
            upstream.sendall(f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                             f"Connection: close\r\nContent-Type: {content_type}\r\n"
                             f"Content-Length: {len(body)}\r\n\r\n".encode("latin1"))
            if body:
                upstream.sendall(body)
            with upstream.makefile("rb") as reader:
                status = self._response(reader, path)
        summary = self.summary.finish()
        state, message = self.summary.outcome(status)
        try:
            self.exchange.finish(state, message, summary)
        except (OSError, ValueError):
            self.session.capture_error(self.owner)
            raise
        self.session.detach(self.conn)
        if status != 204:
            self.wfile.write(b"0\r\n\r\n")

    def _response(self, reader, path):
        line = _line(reader)
        match = re.fullmatch(rb"HTTP/1\.[01] ([2-5][0-9]{2})(?: [^\r\n]*)?", line)
        if not match:
            raise ValueError("Invalid upstream response status.")
        status = int(match[1])
        try:
            self.exchange.headers(status)
        except (OSError, ValueError):
            self.session.capture_error(self.owner)
            raise Refused(507, "Could not record the upstream response status.") from None
        if 300 <= status < 400:
            raise Refused(502, "The recorder refused an upstream redirect.")
        headers = _headers(reader)
        frame, length = _framing(headers)
        mime = _one(headers, "content-type")
        encoding = _one(headers, "content-encoding")
        self.summary = Summary(path, mime, encoding)
        # Reframe every body so an early close is visibly incomplete even when
        # Ollama originally framed by connection close.
        reason = http.HTTPStatus(status).phrase if status in http.HTTPStatus else "Upstream"
        response = [f"HTTP/1.1 {status} {reason}", "Connection: close"]
        nominated = {name.strip().lower() for value in headers.get("connection", [])
                     for name in value.split(",")}
        for name, value in (("Content-Type", mime), ("Content-Encoding", encoding)):
            if value and name.lower() not in nominated:
                response.append(f"{name}: {value}")
        if status != 204:
            response.append("Transfer-Encoding: chunked")
        self.sent_headers = True
        self.wfile.write(("\r\n".join(response) + "\r\n\r\n").encode("latin1"))
        if status != 204:
            for data in _body(reader, frame, length):
                self.exchange.write(data)
                self.summary.feed(data)
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
        return status


class RecorderServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """Fixed loopback destination. Only protocol fixtures override its port."""
    daemon_threads = False
    allow_reuse_address = False

    def __init__(self, socket_path, session, upstream_host="127.0.0.1", upstream_port=11434):
        if upstream_host != "127.0.0.1" or type(upstream_port) is not int or not 1 <= upstream_port <= 65535:
            raise ValueError("The recorder requires an IPv4 loopback Ollama listener.")
        self.path = Path(socket_path)
        self.identity = None
        self.session = session
        self.upstream = (upstream_host, upstream_port)
        self.connections = {}
        self.connections_lock = threading.Lock()
        self.closing = False
        super().__init__(str(self.path), _Handler)

    def server_bind(self):
        super().server_bind()
        info = self.path.lstat()
        self.identity = (info.st_dev, info.st_ino)
        self.path.chmod(0o600)

    def process_request(self, request, client_address):
        with self.connections_lock:
            if self.closing or len(self.connections) >= 8:
                self.shutdown_request(request)
                return
            conn = _Connection(request)
            try:
                self.session.attach(conn)
            except ValueError:
                try:
                    request.sendall(b"HTTP/1.1 409 Turn closed\r\nContent-Length: 0\r\n"
                                    b"Connection: close\r\n\r\n")
                finally:
                    self.shutdown_request(request)
                return
            self.connections[request] = conn
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.session.detach(conn)
            with self.connections_lock:
                del self.connections[request]
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self.connections_lock:
                conn = self.connections.pop(request)
            self.session.detach(conn)

    def server_close(self):
        with self.connections_lock:
            self.closing = True
            for conn in self.connections.values():
                conn.stop("stopped")
        super().server_close()
        if self.identity:
            try:
                info = self.path.lstat()
                if (info.st_dev, info.st_ino) == self.identity:
                    self.path.unlink()
            except FileNotFoundError:
                pass
