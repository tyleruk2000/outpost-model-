"""The lab's canonical JSON and the SHA-256 digests taken over it.

A digest written by one module and checked by another only matches when both encode the
value the same way, so the lab has one canonical form and names its one variant:

- `canonical_bytes`: keys sorted, no spaces, text as UTF-8 (`ensure_ascii=False`). Use it
  for anything new.
- `canonical_ascii`: the same, but every character past ASCII written as a `\\uXXXX`
  escape. Records that were first hashed or written this way (a tokeniser's fitting
  input, a native tuning receipt, the N-gram artefact, the fleet's remote-run copies)
  keep it, because their stored digests and bytes must not change. The two forms agree on ASCII text and differ on any other.

Both refuse NaN and infinity, which are not JSON. A tokeniser's fitting input was first
hashed without that check, and the source fields it hashes are kept as a dataset's export
had them, so it passes `allow_nan=True` to `canonical_ascii` and `digest_ascii`. Code under a source lock keeps its own
copy until that lock is accepted again (see docs/architecture.md, "Source locks").
"""
import hashlib
import json
from os import PathLike


def canonical_bytes(value) -> bytes:
    """`value` as canonical JSON: keys sorted, no spaces, UTF-8."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def canonical_ascii(value, *, allow_nan: bool = False) -> bytes:
    """`value` as canonical JSON with every character past ASCII escaped. `allow_nan`
    writes NaN and infinity as `NaN` and `Infinity` instead of refusing them."""
    return json.dumps(value, ensure_ascii=True, allow_nan=allow_nan, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def digest(value) -> str:
    """The SHA-256 (hex) of `value`'s canonical bytes."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def digest_ascii(value, *, allow_nan: bool = False) -> str:
    """The SHA-256 (hex) of `value`'s canonical ASCII bytes."""
    return hashlib.sha256(canonical_ascii(value, allow_nan=allow_nan)).hexdigest()


def file_sha256(path: str | PathLike) -> str:
    """The SHA-256 (hex) of a file's bytes, read through a reusable buffer."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
