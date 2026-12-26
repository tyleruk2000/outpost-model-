"""The request log: one JSON line per request the gateway received, whatever happened to it.

``<data>/agents/gateway/log.jsonl`` holds at most ``MAX_LINES`` lines. A line is appended;
when an append makes more than ``MAX_LINES``, the file is replaced whole (through
``safefs``) by its newest ``MAX_LINES - DROP + 1`` lines, so the oldest ``DROP`` go. A line
holds no message text and no reply text: only the caller's name, the models, the key,
counts, times, statuses and the SHA-256 and size of each attempt's bytes (``core`` builds
it; ``MAX_LINE_BYTES`` bounds it). A line that cannot be read (a crash mid-append, a
hand edit) is skipped and counted in ``damaged``; the next append starts on a new line.

The exact bytes of each attempt are kept in ``bodies/<id>-<n>-request.json`` and
``-response.json`` for the newest ``KEEP_BODIES`` requests that had attempts; older ones
are removed, and their lines keep the SHA-256 and sizes only.

Ids are ``g-<yyyymmdd>-<nnnn>``, counted per day of the line's ``at`` (UTC), carried on
from the log as read at start. Requests in flight at once append as they finish, so the
file's order need not be the ids' order: ``page`` goes by the ids.

A log or bodies folder that is not a plain file or folder (a link, a folder where the log
should be) is recorded in ``damage`` and read as empty, rather than stopping the gateway
from starting; an append then fails until it is removed.
"""

import json
import re
import threading

from .. import store

LOG = "log.jsonl"
MAX_LINES = 2000
DROP = 500
KEEP_BODIES = 200
MAX_LINE_BYTES = 16 * 1024
MAX_LOG_BYTES = MAX_LINES * MAX_LINE_BYTES + MAX_LINES
ID = re.compile(r"g-([0-9]{8})-([0-9]{4,9})\Z")
BODY = re.compile(r"(g-[0-9]{8}-[0-9]{4,9})-([12])-(request|response)\.json\Z")


def _order(request_id: str):
    match = ID.fullmatch(request_id)
    return (match.group(1), int(match.group(2))) if match else ("", -1)


class Log:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._lines: list[bytes] = []
        self.damaged = 0
        self.damage: str | None = None
        self._clean_end = True
        self._counters: dict[str, int] = {}
        self._read()
        self._trim_bodies(at_start=True)

    def _folder(self, *parts, create=False):
        return store.folder(self.data_dir, "gateway", *parts, create=create)

    def _read(self) -> None:
        try:
            with self._folder() as folder, folder.open(LOG, "rb") as stream:
                raw = stream.read(MAX_LOG_BYTES + 1)
        except FileNotFoundError:
            return
        except OSError:  # UnsafeFile included: a link, or a folder where the log should be
            self.damage = "The gateway's request log is not a plain file."
            return
        self._clean_end = raw.endswith(b"\n") or not raw
        self._lines, self.damaged = [], 0
        for line in raw.split(b"\n"):
            if not line:
                continue
            parsed = self._parse(line)
            if parsed is None:
                self.damaged += 1
                continue
            self._lines.append(line)
            day, number = _order(parsed["id"])
            self._counters[day] = max(self._counters.get(day, 0), number)
        if len(self._lines) > MAX_LINES:
            self._lines = self._lines[-MAX_LINES:]

    @staticmethod
    def _parse(line: bytes) -> dict | None:
        try:
            value = json.loads(line)
        except (ValueError, RecursionError):
            return None
        if not isinstance(value, dict) or value.get("v") != 1 or not isinstance(value.get("id"), str) \
                or not ID.fullmatch(value["id"]):
            return None
        return value

    def next_id(self, at: str) -> str:
        """A new id for a line whose ``at`` is the ISO time given."""
        day = at[:10].replace("-", "")
        with self._lock:
            number = self._counters.get(day, 0) + 1
            self._counters[day] = number
        return f"g-{day}-{number:04d}"

    def keep_bodies(self, request_id: str, n: int, request: bytes, response: bytes) -> None:
        with self._folder("bodies", create=True) as folder:
            folder.write(f"{request_id}-{n}-request.json", request)
            folder.write(f"{request_id}-{n}-response.json", response)

    def append(self, line: dict) -> None:
        raw = json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_LINE_BYTES or b"\n" in raw:
            raise ValueError("a gateway log line is larger than its bound")
        with self._lock:
            with self._folder(create=True) as folder:
                if len(self._lines) + 1 > MAX_LINES:
                    self._lines = self._lines[-(MAX_LINES - DROP):] + [raw]
                    folder.write(LOG, b"".join(item + b"\n" for item in self._lines), durable=True)
                    self.damaged = 0
                else:
                    folder.append(LOG, (b"" if self._clean_end else b"\n") + raw + b"\n")
                    self._lines.append(raw)
                self._clean_end = True
            self._trim_bodies()

    def _trim_bodies(self, at_start: bool = False) -> None:
        """Remove the bodies of all but the newest ``KEEP_BODIES`` requests; at start only,
        also the temporary files a crash left (later, another request may be writing one)."""
        try:
            with self._folder("bodies") as folder:
                names = folder.names()
                ids = sorted({m.group(1) for m in map(BODY.fullmatch, names) if m}, key=_order)
                old = set(ids[:-KEEP_BODIES]) if len(ids) > KEEP_BODIES else set()
                for name in names:
                    match = BODY.fullmatch(name)
                    if (match and match.group(1) in old) or (at_start and name.startswith(".") and name.endswith(".tmp")):
                        folder.unlink(name)
        except FileNotFoundError:
            pass
        except OSError:
            if not at_start:
                raise
            self.damage = "The gateway's folder of kept bodies is not a plain folder."

    def body(self, request_id: str, n: int, side: str) -> bytes | None:
        """One kept attempt's bytes, or None when they are no longer kept."""
        if not ID.fullmatch(request_id) or n not in (1, 2) or side not in ("request", "response"):
            return None
        try:
            with self._folder("bodies") as folder:
                return folder.read(f"{request_id}-{n}-{side}.json")
        except FileNotFoundError:
            return None

    def lines(self) -> list[dict]:
        """Every readable line, oldest first."""
        with self._lock:
            return [json.loads(line) for line in self._lines]

    def page(self, before: str | None = None, limit: int = 50, caller: str | None = None,
             outcome: str | None = None) -> list[dict]:
        """Newest first, at most ``limit``, older than ``before`` when given."""
        found = []
        for line in sorted(self.lines(), key=lambda item: _order(item["id"]), reverse=True):
            if before is not None and _order(line["id"]) >= _order(before):
                continue
            if (caller is None or line.get("caller") == caller) and (outcome is None or line.get("outcome") == outcome):
                found.append(line)
                if len(found) >= limit:
                    break
        return found

    def one(self, request_id: str) -> dict | None:
        return next((line for line in self.lines() if line["id"] == request_id), None)
