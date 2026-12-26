"""The mark on a tokeniser a control lab sent to this machine: `tokenisers/<id>/received.json`.

`{"controller", "controller_name", "at", "tokeniser", "train", "validation"}`: the control
lab's fleet identity and name, when it arrived, the SHA-256 of its `tokeniser.json` and
the split text hashes of the dataset it was sent for (`fleet/peer_receive.py`). Only
`store.receive_tokeniser` writes it, into the tokeniser's hidden staging folder before its
`info.json` and before the folder is renamed into place, so a received tokeniser is never
listed without it.

It lives beside `info.json`, never in it, as the dataset's mark does
(`datasets/received_mark.py`): `TokeniserInfo` is read with `TokeniserInfo(**record)`, by
this lab and by the source-locked training worker through `get_tokeniser`, so a key that
is not a field refuses the tokeniser there, and a new field would change the record every
stored tokeniser has (`tests/test_tokeniser_record_shape.py`).

What depends on it: the Tokenisers screen's "Received from …" (the tokeniser routes add it
to what they return as `received_from`), Storage's line for the tokeniser, and the
machine's count of received tokenisers per control lab and in all
(`peer_receive.MAX_RECEIVED_TOKENISERS_PER_LAB`, `MAX_RECEIVED_TOKENISERS`). Being a file
in the tokeniser's folder, it goes when the tokeniser is deleted (which frees its place in
the count), is counted in its Storage size and is cleared with Tokenisers by Delete lab
data. A person cannot set it through any route, and a tokeniser this lab fitted itself is
never marked: a control lab that sends a tokeniser the machine already holds is given
that tokeniser, unchanged and unmarked.
"""

import json
import re
from pathlib import Path

from modellab.datasets.received_mark import UNREADABLE, read_bounded
from modellab.downloads.safefs import Folder

MARK_FILE = "received.json"
MARK_LIMIT = 4096
"""Far larger than any mark this module writes; a bigger file is not one of ours."""
KEYS = ("controller", "controller_name", "at", "tokeniser", "train", "validation")
_ID = re.compile(r"[0-9a-f]{12}")
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_HASH = re.compile(r"[0-9a-f]{64}")


def valid(mark: object) -> bool:
    """Whether `mark` is exactly a mark this lab writes."""
    return (type(mark) is dict and tuple(sorted(mark)) == tuple(sorted(KEYS))
            and all(type(mark[key]) is str for key in KEYS)
            and _IDENTITY.fullmatch(mark["controller"]) is not None and len(mark["controller_name"]) <= 80
            and 0 < len(mark["at"]) <= 64
            and all(_HASH.fullmatch(mark[key]) is not None for key in ("tokeniser", "train", "validation")))


def encoded(mark: dict) -> bytes:
    """The bytes of `received.json` for `mark`; `ValueError` unless it is a whole mark."""
    if not valid(mark):
        raise ValueError("not a received mark")
    return json.dumps({key: mark[key] for key in KEYS}, indent=2).encode()


def _stored(data_dir: Path, tokeniser_id: str):
    """The bytes of `received.json` as `read_bounded` gives them (None if there is none)."""
    from modellab.catalogue import runtime as catalogue_runtime

    if _ID.fullmatch(tokeniser_id) is None:
        return None
    folder = Path(data_dir).resolve() / "tokenisers" / tokeniser_id
    try:
        if catalogue_runtime.reading(data_dir):
            opened = catalogue_runtime.reader_folder(data_dir, "tokenisers", tokeniser_id)
        else:
            opened = Folder.registered(folder)
        with opened as held:
            return read_bounded(held, MARK_FILE, MARK_LIMIT)
    except FileNotFoundError:
        return None
    except OSError:
        if folder.is_symlink():
            # A tokeniser folder that is a link was not made by this lab (Storage and the
            # deletion refuse it as not ours), and a received tokeniser's folder is one
            # this lab has just made and renamed into place: no control lab sent it.
            return None
        return UNREADABLE


def state(data_dir: Path, tokeniser_id: str) -> tuple[bool, dict | None]:
    """(whether the tokeniser was received, its mark if that is readable and whole).

    A mark that is there but unreadable (a link, a FIFO, too large, not JSON, not whole)
    still says "received", so it still takes a place in the count, and gives no mark, so
    no control lab is named as its sender.
    """
    raw = _stored(data_dir, tokeniser_id)
    if raw is None:
        return False, None
    if raw is UNREADABLE:
        return True, None
    try:
        mark = json.loads(raw)
    except (ValueError, RecursionError):
        return True, None
    return True, mark if valid(mark) else None


def mark(data_dir: Path, tokeniser_id: str) -> dict | None:
    """The tokeniser's received mark, or None if it was not received (or its mark is unreadable)."""
    return state(data_dir, tokeniser_id)[1]


def counts(data_dir: Path) -> tuple[dict[str, int], int]:
    """({control lab identity: received tokenisers it sent}, received tokenisers in all).

    Every listed tokeniser folder with a mark counts in all, readable or not; one counts
    for a control lab only when its mark is whole and names that lab.
    """
    folder = Path(data_dir) / "tokenisers"
    if folder.is_symlink() or not folder.is_dir():
        return {}, 0
    by_lab: dict[str, int] = {}
    total = 0
    for path in folder.iterdir():
        if _ID.fullmatch(path.name) is None:
            continue
        received, found = state(data_dir, path.name)
        if not received:
            continue
        total += 1
        if found is not None:
            by_lab[found["controller"]] = by_lab.get(found["controller"], 0) + 1
    return by_lab, total
