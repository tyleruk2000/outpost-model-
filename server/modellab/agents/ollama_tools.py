"""The agents lab's own path to the local Ollama: chat requests that carry tools.

The knowledge-base lab's client refuses any reply holding ``tool_calls``, on purpose.
This one expects them. It goes through the lab's one Ollama transport
(``knowledge/ollama_transport.py``), so it keeps the same guards:

- only a numeric loopback address (``endpoint`` refuses anything else), no proxy
  settings from the environment, and no following of redirects;
- generation only when the operator has said Ollama runs with cloud features off
  (``MODELLAB_OLLAMA_LOCAL_ONLY=1``), as for every other Ollama generation in the lab;
- nothing is sent unless the person pressed a button: this module is only called
  from a run they started.

Its wait and reply budget are the transport's ``AGENTS`` limits, with the reasons.

Each chat is sent as one JSON body (``stream: false``) and its bytes are kept exactly
as sent; the reply's bytes are kept exactly as received, before any parsing.
"""

import json
import re
from time import perf_counter

import httpx

from modellab.knowledge import ollama_transport as ollama
from modellab.knowledge.ollama_transport import AGENTS, not_running
from modellab.knowledge.ollama_transport import local_only_required as local_only

MAX_MODELS = 32
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _whole_characters(value):
    """The parsed reply with each lone surrogate escape (half of a UTF-16 pair, which JSON
    allows but no UTF-8 text can hold) read as U+FFFD, the replacement character, so the
    run can be saved and its next request written. The reply's bytes are kept as received."""
    if isinstance(value, str):
        return _LONE_SURROGATE.sub("�", value)
    if isinstance(value, list):
        return [_whole_characters(item) for item in value]
    if isinstance(value, dict):
        return {_whole_characters(key): _whole_characters(item) for key, item in value.items()}
    return value


class AgentOllama:
    """Model discovery and tool-carrying chat calls against the one configured loopback Ollama."""

    def __init__(self, transport=None):
        self.transport = transport

    @property
    def address(self) -> str:
        return ollama.configured_endpoint()

    def _client(self) -> httpx.Client:
        return ollama.client(AGENTS, self.transport)

    def models(self) -> dict:
        """The installed local models with their capabilities (asked only when the person presses Connect)."""
        address = self.address
        try:
            with self._client() as client:
                version = client.get("/api/version").json().get("version")
                tags = client.get("/api/tags").json().get("models") or []
                found = []
                # A cloud alias looks like a local tag; leave it out, as the other labs do.
                for item in ollama.installed_models(tags[:MAX_MODELS]):
                    name = item["name"]
                    shown = client.post("/api/show", json={"model": name}).json()
                    if ollama.remote_fields(shown):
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
                "local_only_attested": ollama.local_only_attested(),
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
        raw = bytearray()
        try:
            # The transport adds each chunk to raw as it arrives and refuses a reply over the budget.
            with self._client() as client, ollama.stream_chat(client, request, AGENTS, raw) as (status, chunks):
                for _ in chunks:
                    pass
        except httpx.HTTPError:
            raise not_running(address) from None
        wall_ms = round((perf_counter() - started) * 1000, 1)
        try:
            parsed = _whole_characters(json.loads(raw))
        except ValueError:
            parsed = None
        error = parsed.get("error") if isinstance(parsed, dict) and parsed.get("error") else None
        if status != 200 and error is None:
            error = f"Ollama answered with HTTP status {status}."
        return {"request": request, "response": bytes(raw), "status": status,
                "reply": parsed if isinstance(parsed, dict) and error is None else None,
                "error": str(error)[:500] if error else None, "wall_ms": wall_ms}
    # [/excerpt: agents_chat_call]
