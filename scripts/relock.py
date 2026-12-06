"""Regenerate source locks after an approved change to a locked file.

Each `runtime/<lock>/source-hashes.json` names files (relative to the repository) and
their SHA-256. A lock's identity is the SHA-256 of that list in canonical JSON, the way
the runtime checks it (`chat_lesson_contract.digest`, `gpt2_assets.digest`). Changing a
locked file is a decision the owner makes, because every identity a recorded acceptance,
measurement or review names stops matching: see docs/architecture.md ("Source locks").

    python scripts/relock.py --check            # every lock: report, write nothing
    python scripts/relock.py gpt2_product       # rewrite that lock from the files it names

For each lock it prints the identity before and after and the members that changed. It
never adds or removes a member; a new file is added to a lock by hand. `--check` exits
with status 1 when any lock differs from its files.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def identity(manifest: dict) -> str:
    """The lock's identity: SHA-256 of its canonical JSON (sorted keys, no spaces)."""
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def relock(root: Path, name: str, *, write: bool) -> tuple[str, str, list[str]]:
    """(old identity, new identity, changed members) of `runtime/<name>/source-hashes.json`."""
    path = root / "runtime" / name / "source-hashes.json"
    old = json.loads(path.read_bytes())
    new = {}
    for member in old:
        file = root / member
        if Path(member).is_absolute() or ".." in Path(member).parts or file.is_symlink():
            raise ValueError(f"{name}: {member} is not a plain file inside the repository")
        new[member] = hashlib.sha256(file.read_bytes()).hexdigest()
    if write:
        path.write_text(json.dumps(new, indent=2) + "\n")
    return identity(old), identity(new), [member for member in old if old[member] != new[member]]


def locks(root: Path) -> list[str]:
    return sorted(path.parent.name for path in (root / "runtime").glob("*/source-hashes.json"))


def main(argv: list[str], root: Path = ROOT) -> int:
    check = "--check" in argv
    names = [arg for arg in argv if arg != "--check"] or (locks(root) if check else [])
    if not names:
        print(__doc__)
        return 2
    differs = False
    for name in names:
        old, new, changed = relock(root, name, write=not check)
        differs |= bool(changed)
        state = ("differs: " + ", ".join(changed) if check else "changed: " + ", ".join(changed)) if changed else "unchanged"
        print(f"{name} {old} -> {new} {state}")
    return 1 if check and differs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
