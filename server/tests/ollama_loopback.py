"""The scripted fake Ollama behind a real HTTP server on a loopback port, for child processes.

A child process cannot use an ``httpx.MockTransport``, so ``serve(fake)`` puts the same
fake (``tests/fakes/ollama.py``, or the agents tests' ``FakeOllama``) behind a
``ThreadingHTTPServer`` bound to 127.0.0.1 on a port the system chooses. Each HTTP
request becomes an ``httpx.Request`` for the fake, and its ``httpx.Response`` is written
back whole. A fake that is "not running" closes the connection without an answer.
Requests are handled in their own threads, so a script may block one call on an event
while others are answered. ``stop()`` shuts the server down; call it in teardown.
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

_HOP = {"content-length", "transfer-encoding", "connection", "keep-alive"}


def serve(fake):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            request = httpx.Request(self.command, f"http://{self.headers.get('Host', '127.0.0.1')}{self.path}",
                                    headers=[(k, v) for k, v in self.headers.items()], content=body)
            try:
                response = fake(request)
            except httpx.ConnectError:
                self.close_connection = True
                return
            content = response.read()
            self.send_response(response.status_code)
            for key, value in response.headers.items():
                if key.lower() not in _HOP:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        do_GET = do_POST = _answer

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, name="ollama-loopback",
                              daemon=True)
    thread.start()

    def stop():
        server.shutdown()
        server.server_close()
        thread.join(5)

    return f"http://127.0.0.1:{server.server_port}", stop
