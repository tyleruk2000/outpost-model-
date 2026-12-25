"""Hand-over evidence in `docs/superpowers` stays small enough to keep in Git (lab-hhq.23).

A file there over 1 MB fails unless it is in `ALLOWED`, which holds the files that were
already in the repository on 25 December 2026 with their exact sizes. Reports, locks and
tests name those files, so they stay as they are; new multi-megabyte raw evidence is
stored compressed (`.json.gz`) or outside Git with its SHA-256 in the report instead
(CONTRIBUTING.md, "The three test suites").

The repository's `.ignore` lists the largest raw JSON evidence so that default searches
(ripgrep and the tools built on it) skip it; `git grep` and `rg --no-ignore` still read it.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = REPO_ROOT / "docs" / "superpowers"
LIMIT_BYTES = 1_000_000

# The files over the limit before the check existed, each with its size in bytes. An entry
# is never added for new evidence: compress it or keep it outside Git.
ALLOWED = {
    "handoff/2026-12-03-local-gpt2/product-fault-acceptance/successor/gpt2-successor-final-audit.json": 2_563_008,
    "handoff/2026-12-03-local-gpt2/product-acceptance-round8/numerical-audit.json": 1_698_090,
    "handoff/2026-12-03-local-gpt2/product-fault-acceptance/original-standard-40/"
    "process-resources-123b5dd030f34202bfda249c18c5af3a.jsonl": 1_219_059,
}


def _oversized(root: Path, limit: int) -> dict[str, int]:
    """Every file under `root` larger than `limit` bytes, by its path relative to `root`."""
    return {
        path.relative_to(root).as_posix(): size
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and (size := path.stat().st_size) > limit
    }


def _unexpected(found: dict[str, int], allowed: dict[str, int]) -> list[str]:
    """The oversized files that are not allowed at exactly the size they were allowed at."""
    return sorted(f"{name} ({size:,} bytes)" for name, size in found.items() if allowed.get(name) != size)


def test_no_new_evidence_file_is_over_one_megabyte():
    unexpected = _unexpected(_oversized(EVIDENCE, LIMIT_BYTES), ALLOWED)
    assert not unexpected, (
        "Evidence over 1 MB in docs/superpowers: store it compressed (.json.gz) or outside Git "
        f"with its SHA-256 in the report: {unexpected}"
    )


def test_every_allowed_file_is_still_there_at_its_recorded_size():
    # A stale entry would let a different file of the same name in later; a changed size
    # means recorded evidence was rewritten.
    found = _oversized(EVIDENCE, LIMIT_BYTES)
    assert {name: found.get(name) for name in ALLOWED} == ALLOWED


def test_the_check_refuses_a_new_large_file_and_a_grown_allowed_one(tmp_path):
    (tmp_path / "small.json").write_bytes(b"x" * 10)
    (tmp_path / "kept.json").write_bytes(b"x" * 30)
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "new.jsonl").write_bytes(b"x" * 21)
    found = _oversized(tmp_path, 20)
    assert found == {"kept.json": 30, "deep/new.jsonl": 21}
    assert _unexpected(found, {"kept.json": 30}) == ["deep/new.jsonl (21 bytes)"]
    assert _unexpected(found, {"kept.json": 29, "deep/new.jsonl": 21}) == ["kept.json (30 bytes)"]


def test_the_ignore_file_hides_only_existing_raw_evidence_never_a_lock_or_a_report():
    lines = [line.strip() for line in (REPO_ROOT / ".ignore").read_text(encoding="utf-8").splitlines()]
    patterns = [line for line in lines if line and not line.startswith("#")]
    assert patterns
    for pattern in patterns:
        assert pattern.startswith("/docs/superpowers/handoff/"), pattern
        assert not any(character in pattern for character in "*?[!"), pattern
        assert pattern.endswith((".json", ".jsonl")) and not pattern.endswith("source-hashes.json"), pattern
        assert (REPO_ROOT / pattern.lstrip("/")).is_file(), pattern
