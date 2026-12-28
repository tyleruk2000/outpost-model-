"""An append-only journal of model calls, one JSON object a line, written and flushed after each call.

The record of a generation job: an entry is appended, flushed and synced to the disk
before the next call is sent, so a job that is stopped, or a lab that stops, loses at
most the call in flight. Reading back stops at the journal's byte limit; a line a crash
cut short (no newline after it), or one that is not a JSON object, is not read, and is
counted (`unreadable`). The next entry after a line cut short starts on a new line, so
the two are never glued together.

Bounded: each line at most `max_line_bytes`, the whole journal at most `max_bytes`; an
entry over either is refused (`EntryTooLarge`, `JournalFull`) and nothing is written.

The file is reached only through `downloads/safefs.Folder` (the folder is given as a
function that opens it), so it is never a link and never outside the folder. What an
entry holds is the caller's: this module names no task.
"""

import json
import os
from collections.abc import Callable


class JournalFull(Exception):
    """The entry would take the journal past its byte limit."""


class EntryTooLarge(Exception):
    """The entry is longer than one line may be."""


def encode(entry: dict) -> bytes:
    """The entry as compact JSON in UTF-8, without a newline."""
    return json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class Journal:
    """One journal file in a folder; `open_folder()` returns the folder, opened, as a context manager."""

    def __init__(self, open_folder: Callable, name: str, *, max_bytes: int, max_line_bytes: int):
        self.open_folder = open_folder
        self.name = name
        self.max_bytes = max_bytes
        self.max_line_bytes = max_line_bytes

    def size(self) -> int:
        """The journal file's size in bytes, 0 if it does not exist."""
        try:
            with self.open_folder() as folder:
                return folder.size(self.name) or 0
        except FileNotFoundError:
            return 0

    def append(self, entry: dict) -> int:
        """Write one entry, flushed and synced; returns its bytes with the newline."""
        raw = encode(entry) + b"\n"
        if len(raw) > self.max_line_bytes:
            raise EntryTooLarge(f"an entry of {len(raw)} bytes is over the line limit of {self.max_line_bytes}")
        with self.open_folder() as folder:
            size = folder.size(self.name) or 0
            lead = b""
            if size:
                with folder.open(self.name, "rb") as stream:
                    stream.seek(size - 1)
                    if stream.read(1) != b"\n":
                        lead = b"\n"  # the last line was cut short: begin a new one
            if size + len(lead) + len(raw) > self.max_bytes:
                raise JournalFull(f"the journal holds {size} bytes and its limit is {self.max_bytes}")
            with folder.open(self.name, "ab") as stream:
                stream.write(lead + raw)
                stream.flush()
                os.fsync(stream.fileno())
        return len(raw)

    def _lines(self) -> list[bytes]:
        try:
            with self.open_folder() as folder, folder.open(self.name, "rb") as stream:
                raw = stream.read(self.max_bytes)
        except FileNotFoundError:
            return []
        pieces = raw.split(b"\n")
        return pieces[:-1]  # the piece after the last newline is a line cut short, or nothing

    def _read(self) -> tuple[list[dict], int]:
        entries, unreadable = [], 0
        for piece in self._lines():
            if not piece:
                continue
            try:
                entry = json.loads(piece)
            except (ValueError, RecursionError, UnicodeDecodeError):
                unreadable += 1
                continue
            if isinstance(entry, dict):
                entries.append(entry)
            else:
                unreadable += 1
        return entries, unreadable

    def entries(self) -> list[dict]:
        """Every whole entry, in the order written, up to the byte limit."""
        return self._read()[0]

    def unreadable(self) -> int:
        """How many lines were not read: cut short by a crash and followed by another, or not a JSON object."""
        return self._read()[1]
