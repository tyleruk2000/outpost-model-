"""Bringing one file to a `.part` file over HTTP, resumably: the download's fetcher.

Ported from Outpost's `apps/server/src/modules/downloads/http-fetcher.ts` (MIT, the same
owner), onto the lab's defensive fetcher: every attempt and every resumed range goes
through `fetch.open_stream`, so the address and each redirect are looked up and checked
again each time, and the connection goes to the address that was checked.

Whatever is already in the partial file is kept, trusted by its size, and the server is
asked for the rest with a `Range` request, with `If-Range` naming the validator the
first part came with (a strong ETag, else its Last-Modified date). Servers answer in
three ways and each is handled:

    206  here is the rest            → append
    200  here is the whole file      → the server ignored the range, or the file has
                                       changed since (If-Range): start again from byte 0,
                                       and say which
    416  that range does not exist   → the partial file is already whole, or belongs to
                                       a different file: finish, or start again

A tail is used only if it starts where the partial file ends, and (when the same host
answers as before) its validators are the ones the first part came with: a server that
sends a tail without honouring If-Range is caught here. Across hosts (the Hub hands its
files from a CDN that may differ between attempts) the checksum, checked after the
download (`service.py`), is what decides.

Failures are sorted for the download manager: `Retry` (the connection dropped, a stall,
the server busy: it tries again by itself after a wait), `Attention` (the person must
act: the file has gone, the server refuses, it is not the size expected, the disk is
nearly full) and `fetch.FetchStopped` (paused, cancelled, or the lab is stopping).
"""

import errno
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from modellab.datasets import fetch as fe
from modellab.errors import LabError

# How often in one attempt a partial file that turned out stale may be thrown away.
MAX_RESTARTS = 2
# How much is let through the speed limit at a time: a low limit is a steady trickle,
# not a burst every few seconds.
THROTTLE_SLICE_BYTES = 16 * 1024
# How often, in bytes written, the free disk is looked at.
DISK_CHECK_BYTES = 8 * 1024**2

# A download's time rules: the first byte within 30 seconds, then no stretch of a minute
# below 1 kB a second (a stall: ended, and tried again by the manager), and no ceiling on
# the whole, since a large file over a slow line takes as long as it takes.
DOWNLOAD_RULES = fe.TimeRules(first_byte_seconds=30.0, min_bytes_per_second=1_000, speed_window_seconds=60.0, longest_seconds=None)


class Retry(Exception):
    """A failure that trying again may cure; the message says what happened."""


class Attention(Exception):
    """A failure only the person can resolve: `code`, the message, and what to do (`hint`)."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


class DiskLow(Attention):
    """The disk the download is written to is (nearly) full."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__("disk_low", message, hint or "Free some space, then choose Retry; the part already downloaded is kept.")


def is_disk_full(error: BaseException) -> bool:
    """True for the operating system's "no space left" and "quota exceeded"."""
    return isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)


@dataclass
class Transfer:
    """What the download manager gives the fetcher for one run, and how it is told back.

    `expected_bytes` is the size the download was started with (the size the person
    confirmed, or the Hub's listing): exact, so a server that states another is refused.
    With no size known, at most `max_bytes` is taken.
    """

    url: str
    part: Path
    expected_bytes: int | None
    max_bytes: int
    should_stop: Callable[[], bool]
    # Seconds to wait before passing `n` more bytes (the shared speed limit); 0 when unlimited.
    throttle: Callable[[int], float]
    progress: Callable[[int, int | None], None]  # (bytes in the partial file, the file's size if known)
    remember: Callable[[dict], None]  # validators and where the bytes came from, kept for the next attempt
    note: Callable[[str], None]  # a line for the download's history
    check_disk: Callable[[], None]  # raises `DiskLow` when the disk is nearly full
    discard: Callable[[], None] = lambda: None  # delete the partial file (the manager's own, checked, deletion)
    # Open the partial file to append (True) or write afresh, and say its size: the
    # manager's own, which refuse a link or anything but a plain file in its folder.
    open_part: Callable[[bool], object] | None = None
    part_size: Callable[[], int] | None = None
    limit_generation: Callable[[], int] = lambda: 0  # changes when the speed limit is changed
    etag: str | None = None
    last_modified: str | None = None
    served_by: str | None = None
    served_bytes: int | None = None
    rules: fe.TimeRules = field(default_factory=lambda: DOWNLOAD_RULES)


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def parse_content_range(value: str | None) -> tuple[int | None, int | None] | None:
    """`bytes 100-199/1000` → (100, 1000), `bytes */1000` → (None, 1000); a total of `*` is None."""
    import re

    match = re.fullmatch(r"bytes\s+(?:(\d+)-\d+|\*)/(\d+|\*)", (value or "").strip(), re.IGNORECASE)
    if not match:
        return None
    start = None if match.group(1) is None else int(match.group(1))
    total = None if match.group(2) == "*" else int(match.group(2))
    return start, total


def _length(headers: dict[str, str]) -> int | None:
    value = headers.get("content-length", "")
    return int(value) if value.isdecimal() else None


def _validator(etag: str | None, last_modified: str | None) -> str | None:
    """What If-Range may name: a strong ETag, or failing that the modification date."""
    if etag and not etag.startswith("W/"):
        return etag
    return last_modified


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def run(transfer: Transfer) -> None:
    """Bring the file to `transfer.part`, whole. Raises `Retry`, `Attention`, or
    `fetch.FetchStopped`; returns once the partial file holds the whole file."""
    for _ in range(MAX_RESTARTS + 1):
        if _attempt(transfer) == "done":
            return
    raise Retry("The server kept refusing to continue this download from where it stopped. The lab will try again.")


def _changed(transfer: Transfer, headers: dict[str, str], host: str, total: int | None) -> str | None:
    """Why a tail (206) is not of the file the partial file holds the start of, or None.

    The validators are compared only when the same host answers as before: a mirror's
    ETag says nothing about another mirror's copy."""
    if transfer.served_bytes is not None and total is not None and transfer.served_bytes != total:
        return f"its size changed (from {transfer.served_bytes:,} to {total:,} bytes)"
    if transfer.served_by and host != transfer.served_by:
        return None
    etag = headers.get("etag")
    if transfer.etag and etag and transfer.etag != etag:
        return "its ETag changed"
    modified = headers.get("last-modified")
    if transfer.last_modified and modified and transfer.last_modified != modified:
        return "its modification date changed"
    return None


def _restart(transfer: Transfer, why: str) -> str:
    transfer.discard()
    transfer.note(why)
    transfer.etag = transfer.last_modified = transfer.served_by = None
    transfer.served_bytes = None
    return "restart"


def _attempt(transfer: Transfer) -> str:
    """One request: "done", or "restart" once a stale partial file has been removed."""
    if transfer.should_stop():
        raise fe.FetchStopped  # paused or cancelled: no request after that
    have = transfer.part_size() if transfer.part_size else _size(transfer.part)
    transfer.progress(have, transfer.served_bytes or transfer.expected_bytes)
    headers: dict[str, str] = {}
    if have > 0:
        headers["Range"] = f"bytes={have}-"
        # If the file changed since the first part was fetched, If-Range makes the
        # server send the whole new file (200) instead of a tail that would not fit.
        validator = _validator(transfer.etag, transfer.last_modified)
        if validator:
            headers["If-Range"] = validator
    try:
        with fe.open_stream(transfer.url, headers, transfer.rules, transfer.should_stop) as answer:
            return _receive(transfer, answer, have)
    except LabError as error:
        if getattr(error, "retryable", False):
            raise Retry(error.message) from None
        raise Attention("refused", error.message, error.hint) from None


def _receive(transfer: Transfer, answer: fe.Stream, have: int) -> str:
    status = answer.status
    host = _host(answer.final_url)
    if status == 416:
        _, total = parse_content_range(answer.headers.get("content-range")) or (None, None)
        total = total if total is not None else transfer.expected_bytes
        if have > 0 and total is not None and total == have:
            transfer.progress(have, total)  # it was all here: an earlier attempt stopped just before checking
            return "done"
        if have == 0:
            raise Retry("The server would not send this file (HTTP 416). The lab will try again.")
        return _restart(transfer, "The server said the part already downloaded does not fit the file it has, so the download started again from the beginning.")
    if status in (404, 410):
        raise Attention("not_found", f"The file is no longer at this address (HTTP {status}).", "Check the address, or make the dataset from another source.")
    if status in (408, 425, 429) or status >= 500:
        raise Retry(f"The server is busy or having trouble (HTTP {status}). The lab will try again.")
    if status not in (200, 206):
        raise Attention("upstream", f"The server refused this download (HTTP {status} {answer.reason}).".replace(" .", "."), "Check the address in a browser.")
    encoding = answer.headers.get("content-encoding", "identity").strip().lower()
    if encoding != "identity":
        raise Attention("upstream", f"The server sent the file compressed ({encoding}), which the lab does not unpack.")

    if status == 206:
        start, total = parse_content_range(answer.headers.get("content-range")) or (None, None)
        if have == 0 or start != have:
            # A tail that does not start where the partial file ends cannot be used.
            return _restart(transfer, "The server sent a part of the file that does not follow on from the part already downloaded, so the download started again from the beginning.")
        rest = _length(answer.headers)
        total = total if total is not None else (None if rest is None else have + rest)
        why = _changed(transfer, answer.headers, host, total)
        if why is not None:
            return _restart(transfer, f"The file changed at its source since the first part was fetched ({why}), so it is downloaded again from the start.")
        append = True
    else:
        total = _length(answer.headers)
        append = False
        if have > 0:
            why = _changed(transfer, answer.headers, host, total)
            if why is not None:
                transfer.note(f"The file changed at its source since the first part was fetched ({why}), so it is downloaded again from the start.")
            else:
                transfer.note("The server would not continue from where the download stopped (it sent the whole file), so it started again from the beginning.")

    if total is not None and total > transfer.max_bytes:
        transfer.discard()
        raise Attention(
            "too_large",
            f"The server says the file is {total:,} bytes, more than the {transfer.max_bytes:,} this download may take. "
            "None of it was taken.",
            "Make the dataset from a smaller file, or from fewer sources.",
        )
    if transfer.expected_bytes is not None and total is not None and total != transfer.expected_bytes:
        transfer.discard()
        raise Attention(
            "size_changed",
            f"The server says the file is {total:,} bytes, not the {transfer.expected_bytes:,} bytes this download was started for: "
            "it has changed at its source. Nothing was kept.",
            "Check the source again and start the dataset afresh.",
        )
    transfer.etag, transfer.last_modified = answer.headers.get("etag"), answer.headers.get("last-modified")
    transfer.served_by, transfer.served_bytes = host, total
    transfer.remember({
        "etag": transfer.etag, "last_modified": transfer.last_modified, "served_by": host,
        "served_bytes": total, "resumed_at": have if append else 0,
        "final_url": answer.final_url, "content_type": answer.headers.get("content-type"),
    })  # fmt: skip

    received = have if append else 0
    # What the server says is exact; with no size from either, there is still a ceiling.
    stated = total if total is not None else transfer.expected_bytes
    # Never past this download's limit, whatever the server says: counted as the bytes arrive.
    limit = transfer.max_bytes if stated is None else min(stated, transfer.max_bytes)
    transfer.progress(received, total)
    checked_at = received
    with (transfer.open_part(append) if transfer.open_part else open(transfer.part, "ab" if append else "wb")) as file:
        for chunk in answer.chunks():
            for offset in range(0, len(chunk), THROTTLE_SLICE_BYTES):
                piece = chunk[offset : offset + THROTTLE_SLICE_BYTES]
                if received + len(piece) > limit:
                    if received + len(piece) > transfer.max_bytes:
                        file.close()
                        transfer.discard()
                        raise Attention(
                            "too_large",
                            f"This file has gone past {transfer.max_bytes:,} bytes, the most this download may take. "
                            "It was stopped and nothing was kept.",
                            "Make the dataset from a smaller file, or from fewer sources.",
                        )
                    if total is None and transfer.expected_bytes is not None:
                        file.close()
                        transfer.discard()
                        raise Attention(
                            "size_changed",
                            f"More than the {transfer.expected_bytes:,} bytes this download was started for arrived: "
                            "the file has changed at its source. Nothing was kept.",
                            "Check the source again and start the dataset afresh.",
                        )
                    if total is None:
                        file.close()
                        transfer.discard()
                        raise Attention(
                            "too_large",
                            f"This file states no size and has gone past {limit:,} bytes, the most a dataset may take. It was stopped and nothing was kept.",
                            "Make the dataset from a smaller file.",
                        )
                    file.close()
                    transfer.discard()
                    raise Retry("More data arrived than the server said the file holds. The lab will start this download again.")
                wait = transfer.throttle(len(piece))
                if wait > 0:
                    _wait(answer, wait, transfer.should_stop, transfer.limit_generation)
                try:
                    file.write(piece)
                except OSError as error:
                    if is_disk_full(error):
                        raise DiskLow("The disk is full, so the download was stopped. The part already downloaded is kept.") from None
                    raise
                received += len(piece)
                transfer.progress(received, total)
                if received - checked_at >= DISK_CHECK_BYTES:
                    checked_at = received
                    file.flush()
                    transfer.check_disk()
    on_disk = transfer.part_size() if transfer.part_size else _size(transfer.part)
    if total is not None and on_disk > total:
        transfer.discard()
        raise Retry("More data arrived than the server said the file holds. The lab will start this download again.")
    if total is not None and on_disk < total:
        raise Retry("The connection closed before the file was complete. The lab will continue from where it stopped.")
    transfer.progress(on_disk, total if total is not None else on_disk)
    return "done"


def _wait(answer: fe.Stream, seconds: float, should_stop: Callable[[], bool], generation: Callable[[], int] = lambda: 0) -> None:
    """Wait for the speed limit, with the stall rule paused (the lab chose this slowness),
    looking at the stop flag often enough that pausing stays quick. A change of the limit
    ends the wait at once: the next slice asks the limiter again, so a raised limit takes
    effect within a twentieth of a second."""
    deadline = time.monotonic() + seconds
    began = generation()
    with answer.held():
        while (left := deadline - time.monotonic()) > 0:
            if should_stop():
                raise fe.FetchStopped
            if generation() != began:
                return
            time.sleep(min(left, 0.05))


def probe(url: str, rules: fe.TimeRules | None = None) -> dict:
    """What a server says about the file at `url`, without downloading it: its size, its
    type, whether it can resume (it answers a range), and where it is after redirects.

    One request, for the first byte only (`Range: bytes=0-0`), through every check a
    download makes; made only because the person asked to see the size before choosing.
    `fetch_failed` if the server will not say, or answers with something other than the file.
    """
    with fe.open_stream(url, {"Range": "bytes=0-0"}, rules or DOWNLOAD_RULES) as answer:
        if answer.status == 206:
            _, total = parse_content_range(answer.headers.get("content-range")) or (None, None)
            resumable = True
        elif answer.status == 200:
            total = _length(answer.headers)
            resumable = answer.headers.get("accept-ranges", "").strip().lower() == "bytes"
        else:
            raise fe.ServerAnswered(
                answer.status,
                fe._fetch_failed(url, f"the server answered {answer.status} {answer.reason}".rstrip()),
                answer.body_start(),
                answer.headers.get("retry-after"),
            )
        media_type = answer.headers.get("content-type", "").partition(";")[0].strip().lower()
        return {
            "url": url,
            "final_url": answer.final_url,
            "bytes": total,
            "content_type": media_type or None,
            "resumable": resumable,
            "etag": answer.headers.get("etag"),
        }
