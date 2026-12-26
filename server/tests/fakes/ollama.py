"""One configurable stand-in for the local Ollama daemon, for `httpx.MockTransport`.

It answers the routes the lab's synchronous clients ask for (`/api/version`, `/api/tags`,
`/api/show`, `/api/ps`, `/api/chat`), keeps every request it was sent, and can be told
to be not running, to list cloud aliases, or to answer a chat with any reply or error:

    fake = FakeOllama(models=["qwen3:0.6b"], script=lambda body: {"done": True, ...})
    service.transport = httpx.MockTransport(fake)

`script(body)` answers each chat. It may return an `httpx.Response` (sent as it is),
bytes (sent as NDJSON, as a streamed reply) or a dict (sent as one JSON object).
The knowledge-base tests use their own asynchronous `OllamaReply`, which streams
chunks and checks each request's body; see `test_knowledge_ollama.py`.
"""

import json

import httpx

DIGEST = "d" * 64


def tag(name, *, digest=DIGEST, size=1000, details=None, **extra) -> dict:
    """One `/api/tags` entry as Ollama lists an installed model."""
    return {"name": name, "model": name, "digest": digest, "size": size, "details": details or {}, **extra}


def cloud(name) -> dict:
    """A cloud alias: a local-looking tag that Ollama would run on its own servers."""
    return tag(name, remote_host="https://ollama.com:443", remote_model=name)


def ndjson(*frames) -> bytes:
    """A streamed chat reply: one JSON object per line."""
    return b"".join(json.dumps(frame).encode() + b"\n" for frame in frames)


class FakeOllama:
    """Answers like a local Ollama and keeps what it was sent.

    ``models`` holds tag names or whole entries; a name becomes ``entry(name)``, so a test
    can append to it later. ``show`` and ``ps`` are a dict or list, or a function of the
    model name (``show``) or of the listed names (``ps``). Every request is kept in
    ``sent`` (method, URL, raw headers, body bytes) and its path in ``requests``; every
    chat body, parsed, in ``chats``."""

    def __init__(self, models=("qwen3:0.6b",), *, script=None, version="0.40.16", running=True,
                 entry=tag, show=None, ps=None):
        self.models = list(models)
        self.script = script
        self.version = version
        self.running = running
        self.entry = entry
        self.show = {"capabilities": ["completion"]} if show is None else show
        self.ps = [] if ps is None else ps
        self.sent, self.requests, self.chats = [], [], []

    def listed(self) -> list[dict]:
        return [self.entry(m) if isinstance(m, str) else m for m in self.models]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if not self.running:
            raise httpx.ConnectError("refused", request=request)
        path = request.url.path
        self.sent.append((request.method, str(request.url), list(request.headers.raw), request.read()))
        self.requests.append(path)
        if path == "/api/version":
            return httpx.Response(200, json={"version": self.version})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.listed()})
        if path == "/api/show":
            name = json.loads(request.content).get("model")
            return httpx.Response(200, json=self.show(name) if callable(self.show) else self.show)
        if path == "/api/ps":
            names = [entry["name"] for entry in self.listed()]
            return httpx.Response(200, json={"models": self.ps(names) if callable(self.ps) else self.ps})
        if path == "/api/chat":
            body = json.loads(request.content)
            self.chats.append(body)
            answer = self.script(body)
            if isinstance(answer, httpx.Response):
                return answer
            if isinstance(answer, bytes):
                return httpx.Response(200, content=answer, headers={"Content-Type": "application/x-ndjson"})
            return httpx.Response(200, json=answer)
        return httpx.Response(404)
