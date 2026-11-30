"""A bounded byte relay between Outpost's loopback and the private model socket."""
import select
import socket
import socketserver
import threading
import time


def _bridge(left, right):
    sockets = (left, right)
    for stream in sockets:
        stream.setblocking(False)
    pending = {left: bytearray(), right: bytearray()}
    peer = {left: right, right: left}
    reading = set(sockets)
    writing = set(sockets)
    deadline = time.monotonic() + 20 * 60 + 5
    while reading or any(pending.values()):
        for dest in tuple(writing):
            if peer[dest] not in reading and not pending[dest]:
                dest.shutdown(socket.SHUT_WR)
                writing.remove(dest)
        timeout = min(125, deadline - time.monotonic())
        if timeout <= 0:
            break
        ready, writable, _ = select.select(
            [src for src in reading if not pending[peer[src]]],
            [dest for dest in writing if pending[dest]], [], timeout,
        )
        if not ready and not writable:
            break
        for src in ready:
            data = src.recv(65536)
            if data:
                pending[peer[src]].extend(data)
            else:
                reading.remove(src)
        for dest in writable:
            sent = dest.send(pending[dest])
            if not sent:
                return
            del pending[dest][:sent]


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            with socket.socket(socket.AF_UNIX) as upstream:
                upstream.settimeout(5)
                upstream.connect(str(self.server.model_socket))
                _bridge(self.request, upstream)
        except OSError:
            # EOF or a broken path is conveyed to the HTTP caller by closing.
            pass


class RelayServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, model_socket):
        if address[0] != "127.0.0.1":
            raise ValueError("The recorder relay requires IPv4 loopback.")
        self.model_socket = model_socket
        self._slots = threading.BoundedSemaphore(8)
        super().__init__(address, _Handler)

    def process_request(self, request, address):
        if self._slots.acquire(blocking=False):
            try:
                super().process_request(request, address)
            except BaseException:
                self._slots.release()
                raise
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self._slots.release()
