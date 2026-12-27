"""The exact-match cache: kept replies on disk under ``<data>/agents/gateway/cache/``.

``index.json`` lists the entries, least recently used first::

    {"v": 1, "entries": [{"key", "model", "digest", "request_sha256", "reply_sha256",
                          "size", "created", "expires", "hits", "last_hit"}]}

(times are seconds since 1970 on the wall clock, because entries outlast a restart;
``last_hit`` is null until the first hit). ``<key>.json`` holds the reply's bytes exactly as
Ollama sent them. Every file is written whole through ``safefs`` (a temporary name, then a
rename), the reply before the index, so a crash leaves at worst a reply file no index
names, which the next start removes.

Bounds: at most ``MAX_ENTRIES`` entries; a reply over ``MAX_REPLY_BYTES`` is not kept;
when full, the least recently used entry goes (an expired one first). An entry whose
time to live has passed (``now >= expires``) is removed when next looked up, and by
``empty``. An entry is also expired when the wall clock reads earlier than its
``created`` (a clock set back, or one that was ahead when the entry was made), so no
clock change stretches an entry past its time to live. A hit moves its entry to the most
recently used end.

Damage. An index that cannot be read (not JSON, the wrong shape, over its byte bound, a
link) makes the cache read as empty and keep nothing (``damage`` says what), and its files
are left for the person to see until ``empty`` removes them. A reply file that is missing,
changed (its SHA-256 or size differs from the index) or unsafe is a miss: the entry is
dropped and the drop recorded in ``dropped``.

A hit writes nothing (phase 2). Its count, its time and its move to the most recently used
end are kept in memory and reach the index with the next change that writes it (a reply
kept, an entry removed or expired) or with ``flush``, which the lab calls when it stops. A
hit therefore costs opening and reading the reply file and checking its SHA-256. Measured on
the owner's Mac on 26 December 2026 (60 hits on a small reply, the Mac busy with other
work): the lookup's median was 0.3 and 0.4 ms in two runs, and the whole hit's
(``gateway_ms``) 0.45 and 0.65 ms, where writing the index durably on every hit had made
them 0.95 and 1.1 ms. A lab that stops without ``flush`` (a
crash, a power cut) loses only the hit counts and order since the last write; every kept
reply and its expiry were written durably when it was kept.

The cache holds a lock around every operation; two identical requests at once are both
misses and both go to the model (no request waits for another's reply), and the later
reply replaces the earlier entry.
"""

import hashlib
import json
import re
import threading

from modellab.downloads.safefs import UnsafeFile

from .. import store

MAX_ENTRIES = 64
MAX_REPLY_BYTES = 256 * 1024
MAX_INDEX_BYTES = 1024 * 1024
INDEX = "index.json"
KEY = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = {"key", "model", "digest", "request_sha256", "reply_sha256", "size", "created", "expires", "hits", "last_hit"}


def _expired(entry: dict, now: float) -> bool:
    return now >= entry["expires"] or now < entry["created"]


def _valid(entry) -> bool:
    return (isinstance(entry, dict) and set(entry) == FIELDS and isinstance(entry["key"], str)
            and KEY.fullmatch(entry["key"]) is not None and isinstance(entry["model"], str)
            and (entry["digest"] is None or isinstance(entry["digest"], str))
            and isinstance(entry["reply_sha256"], str) and isinstance(entry["request_sha256"], str)
            and isinstance(entry["size"], int) and 0 <= entry["size"] <= MAX_REPLY_BYTES
            and all(isinstance(entry[n], (int, float)) and not isinstance(entry[n], bool) for n in ("created", "expires"))
            and isinstance(entry["hits"], int) and not isinstance(entry["hits"], bool)
            and (entry["last_hit"] is None or isinstance(entry["last_hit"], (int, float))))


class Cache:
    def __init__(self, data_dir, wall):
        self.data_dir, self.wall = data_dir, wall
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}  # insertion order is least recently used first
        self.damage: str | None = None
        self.dropped: list[str] = []
        self._unsaved_hits = False
        self._load()

    # ---- files ----

    def _folder(self, create=False):
        return store.folder(self.data_dir, "gateway", "cache", create=create)

    def _load(self) -> None:
        try:
            with self._folder() as folder, folder.open(INDEX, "rb") as stream:
                raw = stream.read(MAX_INDEX_BYTES + 1)
        except FileNotFoundError:
            self._remove_orphans()
            return
        except OSError:  # UnsafeFile included: a link or a folder where the index should be
            self.damage = "The cache's index is not a plain file."
            return
        try:
            if len(raw) > MAX_INDEX_BYTES:
                raise ValueError
            index = json.loads(raw)
            entries = index["entries"] if isinstance(index, dict) and index.get("v") == 1 else None
            if not isinstance(entries, list) or len(entries) > MAX_ENTRIES or not all(map(_valid, entries)) \
                    or len({e["key"] for e in entries}) != len(entries):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            self.damage = "The cache's index could not be read; it may have been changed outside the lab."
            return
        self._entries = {entry["key"]: entry for entry in entries}
        self._remove_orphans()

    def _remove_orphans(self) -> None:
        """Remove reply files no index names, and temporary files a crash left."""
        try:
            with self._folder() as folder:
                for name in folder.names():
                    stem = name[:-5] if name.endswith(".json") else None
                    if (stem is not None and KEY.fullmatch(stem) and stem not in self._entries) \
                            or (name.startswith(".") and name.endswith(".tmp")):
                        folder.unlink(name)
        except FileNotFoundError:
            pass

    def _save_index(self) -> None:
        raw = json.dumps({"v": 1, "entries": list(self._entries.values())}, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        with self._folder(create=True) as folder:
            folder.write(INDEX, raw, durable=True)
        self._unsaved_hits = False

    def _drop(self, key: str, why: str | None = None) -> None:
        self._entries.pop(key, None)
        with self._folder(create=True) as folder:
            folder.unlink(f"{key}.json")
        if why:
            self.dropped = (self.dropped + [why])[-20:]

    # ---- the cache ----

    def get(self, key: str) -> bytes | None:
        """The kept reply for ``key``, counted as a hit, or None (a miss)."""
        with self._lock:
            if self.damage is not None:
                return None
            entry = self._entries.get(key)
            if entry is None:
                return None
            now = self.wall()
            if _expired(entry, now):
                self._drop(key)
                self._save_index()
                return None
            try:
                with self._folder() as folder, folder.open(f"{key}.json", "rb") as stream:
                    raw = stream.read(MAX_REPLY_BYTES + 1)
            except (FileNotFoundError, UnsafeFile, OSError):
                raw = None
            if raw is None or len(raw) != entry["size"] or hashlib.sha256(raw).hexdigest() != entry["reply_sha256"]:
                self._drop(key, f"The kept reply for {key[:12]}… was missing or changed, so it was removed.")
                self._save_index()
                return None
            entry["hits"] += 1
            entry["last_hit"] = now
            self._entries[key] = self._entries.pop(key)  # now the most recently used
            self._unsaved_hits = True  # written with the next change, or by flush
            return raw

    def flush(self) -> None:
        """Write the hit counts and order a hit kept in memory only."""
        with self._lock:
            if self._unsaved_hits and self.damage is None:
                self._save_index()

    def put(self, key: str, meta: dict, reply: bytes, ttl_seconds: float) -> bool:
        """Keep ``reply`` under ``key`` for ``ttl_seconds``; False when it is not kept (too
        large, or the index is damaged). ``meta`` gives ``model``, ``digest`` and ``request_sha256``."""
        if not KEY.fullmatch(key):
            raise ValueError("not a cache key")
        if len(reply) > MAX_REPLY_BYTES:
            return False
        with self._lock:
            if self.damage is not None:
                return False
            now = self.wall()
            self._entries.pop(key, None)
            for old in [k for k, e in self._entries.items() if _expired(e, now)]:
                self._drop(old)
            while len(self._entries) >= MAX_ENTRIES:
                self._drop(next(iter(self._entries)))
            with self._folder(create=True) as folder:
                folder.write(f"{key}.json", reply, durable=True)
            self._entries[key] = {"key": key, "model": meta["model"], "digest": meta.get("digest"),
                                  "request_sha256": meta["request_sha256"],
                                  "reply_sha256": hashlib.sha256(reply).hexdigest(), "size": len(reply),
                                  "created": now, "expires": now + ttl_seconds, "hits": 0, "last_hit": None}
            self._save_index()
            return True

    def entries(self) -> list[dict]:
        """The entries, most recently used first, each with ``expired`` as of now."""
        with self._lock:
            now = self.wall()
            return [dict(e, expired=_expired(e, now)) for e in reversed(self._entries.values())]

    def remove(self, key: str) -> bool:
        with self._lock:
            if self.damage is not None or key not in self._entries:
                return False
            self._drop(key)
            self._save_index()
            return True

    def empty(self) -> None:
        """Remove every entry and file, a damaged index included."""
        with self._lock:
            with store.folder(self.data_dir, "gateway", create=True) as gateway:
                gateway.remove_folder("cache")
            self._entries.clear()
            self.damage = None
            self.dropped = []
            self._unsaved_hits = False
