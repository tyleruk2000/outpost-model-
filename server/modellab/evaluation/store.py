"""The reply store: every evaluation reply, kept under its request's key, as the run's record.

`<data>/evaluation/replies/<first 2 hex of the key>/<key>.json` holds one reply:
`{v, key, model, digest, reply, reply_sha256, fields, wall_ms, at, record_sha256}`, where
`key` is the SHA-256 of the request's canonical bytes (`evaluation/request.py`), `reply` the
text the model wrote, `fields` Ollama's own counts and durations, `wall_ms` the lab's time
from sending to the last byte, and `record_sha256` the SHA-256 of the canonical JSON of
every other field, so an edit to any part of the record (not only its text) is noticed.

**Not an expiring cache.** A planned call whose key is kept is not sent again; its saved
reply is the record of what the model replied. The model might reply differently if
asked again (the design's spike saw one of three seeded repeats differ), so nothing here
says a seed fixes the reply.

**Written whole.** Each file goes through `safefs` (a temporary name, then a rename, made
durable), so a reader sees the old file or the new, never half of one. A crash mid-write
leaves only `.<key>.json.tmp`, which is not a reply and is removed when the store next
counts itself. Nothing follows a link. A file that is not a reply (not JSON, the wrong
shape, named for another key, or whose text or any other field no longer matches its
SHA-256) is not used:
the call is sent again and its reply replaces the file.

**Bounds.** At most `MAX_REPLIES` replies and `MAX_BYTES` in all, each file at most
`MAX_ENTRY_BYTES`. `put` refuses a reply over its own bound ("too-large") or one that would
pass a total ("full"); the plan refuses a run the store has no room for.
"""

import hashlib
import json
import re
import threading
from datetime import UTC, datetime

from modellab.downloads.safefs import Folder, UnsafeFile

ROOT = "evaluation"
FOLDER = "replies"
MAX_REPLIES = 20_000
MAX_BYTES = 200 * 1024 * 1024
MAX_ENTRY_BYTES = 64 * 1024
VERSION = 2  # 2: the whole record is covered by `record_sha256` (phase 3)
KEY = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = ("done_reason", "prompt_eval_count", "eval_count", "total_duration", "load_duration",
          "prompt_eval_duration", "eval_duration")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def folder(data_dir, *parts: str, create: bool = False) -> Folder:
    """Open (and optionally make) a folder below `<data>/evaluation`, following no link.

    The caller closes it. `UnsafeFile` when a part is a link or not a folder;
    `FileNotFoundError` when a part is missing and `create` is false."""
    current = Folder.registered(data_dir)
    for name in (ROOT, *parts):
        try:
            child = current.folder(name, create=create)
        finally:
            current.close()
        current = child
    return current


def reply_text(reply: dict) -> str | None:
    """The text of an Ollama chat reply (`message.content`), or None when it has none."""
    message = reply.get("message") if isinstance(reply, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else None


def reply_fields(reply: dict) -> dict:
    """Ollama's counts and durations from a chat reply, each None when it did not send it."""
    def field(name):
        value = reply.get(name) if isinstance(reply, dict) else None
        if name == "done_reason":
            return value if isinstance(value, str) else None
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    return {name: field(name) for name in FIELDS}


def _record_sha256(entry: dict) -> str:
    """The SHA-256 of the canonical JSON of every field of a record but `record_sha256`."""
    rest = {name: value for name, value in entry.items() if name != "record_sha256"}
    return hashlib.sha256(json.dumps(rest, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _valid(entry: object, key: str) -> bool:
    return (isinstance(entry, dict) and entry.get("v") == VERSION and entry.get("key") == key
            and isinstance(entry.get("reply"), str) and entry.get("reply_sha256") == _sha256(entry["reply"])
            and isinstance(entry.get("fields"), dict) and isinstance(entry.get("model"), str)
            and entry.get("record_sha256") == _record_sha256(entry))


class ReplyStore:
    """The saved replies of every evaluation run, by key. Safe to use from several threads."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self._lock = threading.Lock()
        self._sizes: dict[str, int] | None = None  # key -> file size, counted on first use

    # ---- counting ----

    def _count(self) -> dict[str, int]:
        if self._sizes is not None:
            return self._sizes
        sizes: dict[str, int] = {}
        try:
            with folder(self.data_dir, FOLDER) as replies:
                for prefix in replies.names():
                    if len(prefix) != 2:
                        continue
                    try:
                        with replies.folder(prefix) as inner:
                            for name in inner.names():
                                if name.startswith("."):  # a write a crash cut short
                                    inner.unlink(name)
                                    continue
                                stem = name[:-5] if name.endswith(".json") else ""
                                if KEY.fullmatch(stem) and stem.startswith(prefix):
                                    try:
                                        size = inner.size(name)
                                    except OSError:
                                        continue
                                    if size is not None:
                                        sizes[stem] = size
                    except OSError:
                        continue
        except (FileNotFoundError, UnsafeFile, NotADirectoryError):
            pass
        self._sizes = sizes
        return sizes

    def sizes(self) -> dict:
        """How many replies are kept and their bytes, with the two limits."""
        with self._lock:
            sizes = self._count()
            return {"replies": len(sizes), "bytes": sum(sizes.values()), "max_replies": MAX_REPLIES,
                    "max_bytes": MAX_BYTES}

    def keys(self) -> set[str]:
        """Every key kept now."""
        with self._lock:
            return set(self._count())

    def room(self, new: int) -> bool:
        """Whether `new` more replies fit under the count limit, with the store below its byte limit."""
        with self._lock:
            sizes = self._count()
            return len(sizes) + new <= MAX_REPLIES and (new == 0 or sum(sizes.values()) < MAX_BYTES)

    # ---- reading and writing ----

    def get(self, key: str) -> dict | None:
        """The saved reply for `key`, or None when there is none or the file is not a reply."""
        if not isinstance(key, str) or not KEY.fullmatch(key):
            return None
        try:
            with folder(self.data_dir, FOLDER, key[:2]) as inner, inner.open(f"{key}.json", "rb") as stream:
                raw = stream.read(MAX_ENTRY_BYTES + 1)
        except OSError:  # missing, a link, not a plain file
            return None
        if len(raw) > MAX_ENTRY_BYTES:
            return None
        try:
            entry = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        return entry if _valid(entry, key) else None

    def put(self, key: str, reply: dict, *, wall_ms: float, model: str, digest: str | None) -> str:
        """Keep Ollama's `reply` under `key`: "kept", "too-large" (over `MAX_ENTRY_BYTES`) or
        "full" (it would pass `MAX_REPLIES` or `MAX_BYTES`). A reply already kept is replaced."""
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError("a key is a SHA-256 in hex")
        text = reply_text(reply) or ""
        entry = {"v": VERSION, "key": key, "model": model, "digest": digest, "reply": text,
                 "reply_sha256": _sha256(text), "fields": reply_fields(reply), "wall_ms": wall_ms, "at": _now()}
        entry["record_sha256"] = _record_sha256(entry)
        raw = json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_ENTRY_BYTES:
            return "too-large"
        with self._lock:
            sizes = self._count()
            count = len(sizes) + (0 if key in sizes else 1)
            total = sum(sizes.values()) - sizes.get(key, 0) + len(raw)
            if count > MAX_REPLIES or total > MAX_BYTES:
                return "full"
            with folder(self.data_dir, FOLDER, key[:2], create=True) as inner:
                inner.write(f"{key}.json", raw, durable=True, strict=True)
            sizes[key] = len(raw)
        return "kept"

    def delete(self, keys) -> int:
        """Remove the replies kept under `keys`; how many were removed."""
        removed = 0
        with self._lock:
            sizes = self._count()
            for key in set(keys):
                if not isinstance(key, str) or not KEY.fullmatch(key):
                    continue
                try:
                    with folder(self.data_dir, FOLDER, key[:2]) as inner:
                        if inner.lstat(f"{key}.json") is None:
                            continue
                        inner.unlink(f"{key}.json")
                except (FileNotFoundError, UnsafeFile, NotADirectoryError):
                    continue
                sizes.pop(key, None)
                removed += 1
        return removed

    def forget(self) -> None:
        """Count the store again from disk at its next use (after the data folder was reset)."""
        with self._lock:
            self._sizes = None

    def clear(self) -> None:
        """Remove every saved reply (the whole `replies` folder)."""
        with self._lock:
            try:
                with folder(self.data_dir) as root:
                    root.remove_folder(FOLDER)
            except (FileNotFoundError, UnsafeFile, NotADirectoryError):
                pass
            self._sizes = {}
