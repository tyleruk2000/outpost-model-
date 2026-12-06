"""The agents lab's own path to the local Ollama: chat requests that carry tools.

The knowledge-base lab's client refuses any reply holding ``tool_calls``, on purpose.
This one expects them. It keeps the same guards:

- only a numeric loopback address (``endpoint`` refuses anything else), no proxy
  settings from the environment, and no following of redirects;
- generation only when the operator has said Ollama runs with cloud features off
  (``MODELLAB_OLLAMA_LOCAL_ONLY=1``), as for every other Ollama generation in the lab;
- nothing is sent unless the person pressed a button: this module is only called
  from a run they started.

Each chat is sent as one JSON body (``stream: false``) and its bytes are kept exactly
as sent; the reply's bytes are kept exactly as received, before any parsing.
"""

import json
import os
from time import perf_counter

import httpx

from modellab.errors import LabError
from modellab.knowledge.ollama import DEFAULT_URL, _local_tag, _remote_fields
from modellab.knowledge.ollama_transport import endpoint

CONNECT_SECONDS = 5
READ_SECONDS = 180
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_MODELS = 32


def not_running(address: str) -> LabError:
    return LabError("ollama_connection", f"Ollama is not answering at {address}.",
                    "Start Ollama on this computer (for example, open the Ollama app), then try again.", 502)


def local_only() -> None:
    """Refuse generation unless the operator attested that Ollama is local-only."""
    if os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY") != "1":
        raise LabError("ollama_local_only", "Ollama generation requires local-only configuration.",
                       "Disable cloud features in your Ollama and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab.",
                       403)


class AgentOllama:
    """Model discovery and tool-carrying chat calls against the one configured loopback Ollama."""

    def __init__(self, transport=None):
        self.transport = transport

    @property
    def address(self) -> str:
        return endpoint(os.environ.get("MODELLAB_OLLAMA_URL", DEFAULT_URL))

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.address, transport=self.transport, trust_env=False, follow_redirects=False,
                            timeout=httpx.Timeout(READ_SECONDS, connect=CONNECT_SECONDS),
                            headers={"Accept-Encoding": "identity"})

    def models(self) -> dict:
        """The installed local models with their capabilities (asked only when the person presses Connect)."""
        address = self.address
        try:
            with self._client() as client:
                version = client.get("/api/version").json().get("version")
                tags = client.get("/api/tags").json().get("models") or []
                found = []
                for item in tags[:MAX_MODELS]:
                    name = item.get("name") if isinstance(item, dict) else None
                    # A cloud alias looks like a local tag; leave it out, as the other labs do.
                    if not _local_tag(name) or _remote_fields(item):
                        continue
                    shown = client.post("/api/show", json={"model": name}).json()
                    if _remote_fields(shown):
                        continue
                    capabilities = [c for c in shown.get("capabilities") or [] if isinstance(c, str)]
                    details = item.get("details") or {}
                    found.append({"name": name, "digest": item.get("digest"), "size": item.get("size"),
                                  "parameter_size": details.get("parameter_size"),
                                  "quantization": details.get("quantization_level"),
                                  "capabilities": capabilities, "tools": "tools" in capabilities})
        except (httpx.HTTPError, ValueError, AttributeError):
            raise not_running(address) from None
        return {"address": address, "version": version if isinstance(version, str) else None,
                "local_only_attested": os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY") == "1",
                "models": sorted(found, key=lambda m: m["name"])}

    def digest(self, model: str) -> str | None:
        """The digest Ollama lists for a tag now, to check the model did not change during a run."""
        return next((m["digest"] for m in self.models()["models"] if m["name"] == model), None)

    # [excerpt: agents_chat_call]
    def chat(self, body: dict) -> dict:
        """Send one chat request and keep both sides exactly.

        Returns ``request`` and ``response`` (the bytes), ``status`` (the HTTP status),
        ``reply`` (the parsed JSON, or None), ``error`` (Ollama's error text, or None) and
        ``wall_ms`` (the lab's own clock from sending to the last byte). A refusal such
        as "request (1788 tokens) exceeds the available context size" comes back as a
        400 with an error and is kept like any other reply."""
        local_only()
        request = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        address = self.address
        started = perf_counter()
        try:
            with self._client() as client, client.stream(
                    "POST", "/api/chat", content=request, headers={"Content-Type": "application/json"}) as response:
                raw = bytearray()
                for chunk in response.iter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise LabError("ollama_reply_large", "Ollama returned more data than the lab keeps.",
                                       "Try a smaller output limit.", 502)
                status = response.status_code
        except httpx.HTTPError:
            raise not_running(address) from None
        wall_ms = round((perf_counter() - started) * 1000, 1)
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        error = parsed.get("error") if isinstance(parsed, dict) and parsed.get("error") else None
        if status != 200 and error is None:
            error = f"Ollama answered with HTTP status {status}."
        return {"request": request, "response": bytes(raw), "status": status,
                "reply": parsed if isinstance(parsed, dict) and error is None else None,
                "error": str(error)[:500] if error else None, "wall_ms": wall_ms}
    # [/excerpt: agents_chat_call]
