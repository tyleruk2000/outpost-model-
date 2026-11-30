"""Extract reported measurements without retaining a whole response in memory."""
import json

MAX_EVENT_BYTES = 1024 * 1024


class Summary:
    def __init__(self, path, content_type, encoding):
        mime = content_type.split(";")[0].strip().lower()
        self.chat = path in ("/api/chat", "/v1/chat/completions")
        self.sse = mime == "text/event-stream"
        self.single = mime == "application/json" and not self.sse
        self.enabled = self.chat and encoding.lower() in ("", "identity")
        self.line = bytearray()
        self.skipping = False
        self.sse_data = bytearray()
        self.sse_oversize = False
        self.unavailable = self.chat and not self.enabled
        self.done = False
        self.error = False
        self.usage = {}
        self.timings = {}
        self.reason = None

    def feed(self, data):
        if not self.enabled:
            return
        if self.single:
            self._append(data)
            return
        parts = data.split(b"\n")
        for index, part in enumerate(parts):
            self._append(part)
            if index < len(parts) - 1:
                self._line()

    def _append(self, data):
        if len(self.line) + len(data) > MAX_EVENT_BYTES:
            self.skipping = self.unavailable = True
            self.line.clear()
        if not self.skipping:
            self.line.extend(data)

    def _line(self):
        line = bytes(self.line).rstrip(b"\r")
        self.line.clear()
        if self.skipping:
            self.skipping = False
            self.sse_oversize = self.sse
            return
        if not self.sse:
            if line.strip():
                self._event(line)
            return
        if line.startswith(b"data:"):
            part = line[5:].removeprefix(b" ")
            if len(self.sse_data) + len(part) + 1 > MAX_EVENT_BYTES:
                self.unavailable = self.sse_oversize = True
            if not self.sse_oversize:
                self.sse_data.extend(part + b"\n")
        elif not line:
            if self.sse_data and not self.sse_oversize:
                self._event(self.sse_data.strip())
            self.sse_data.clear()
            self.sse_oversize = False

    def _event(self, data):
        if self.sse and data == b"[DONE]":
            self.done = True
            return
        try:
            message = json.loads(data)
        except (ValueError, RecursionError, UnicodeError):
            self.unavailable = True
            return
        if not isinstance(message, dict):
            self.unavailable = True
            return
        if message.get("error"):
            self.error = True
        if message.get("done") is True:
            self.done = True
        reason = message.get("done_reason")
        choices = message.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
            if reason and not self.sse:
                self.done = True
        if isinstance(reason, str) and len(reason) <= 256:
            self.reason = reason
        usage = message.get("usage")
        for source, keys, dest in (
            (message, ("prompt_eval_count", "eval_count"), self.usage),
            (usage, ("prompt_tokens", "completion_tokens", "total_tokens"), self.usage),
            (message, ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"),
             self.timings),
        ):
            if isinstance(source, dict):
                for key in keys:
                    n = source.get(key)
                    if type(n) is int and 0 <= n <= 2**63 - 1:
                        dest[key] = n

    def finish(self):
        if self.line or self.skipping:
            self._line()
        # SSE requires a blank line to dispatch the final event.
        return {"usage": self.usage, "backend_timings_ns": self.timings,
                "stop_reason": self.reason, "summary_unavailable": self.unavailable,
                "terminal_observed": self.done if self.chat and self.enabled else None}

    def outcome(self, status):
        if status >= 400 or self.error:
            return "failed", "Ollama reported an error."
        if self.chat and not self.done:
            return "partial", "The recorder could not verify a terminal model event."
        return "complete", None
