"""The version of the lab that is running: the installed package and the commit it was made from."""

import os
import re
import subprocess
from functools import cache
from importlib import metadata

from modellab.config import REPO_ROOT

ARCHIVE_COMMIT = "server/modellab/_archive_commit.txt"
"""Holds `$Format:%H$` in the repository. `git archive` writes the archived commit in its
place (`export-subst` in `.gitattributes`), and the container build writes the commit it
was given (`LAB_COMMIT`), so a copy without `.git` can still say which code it runs."""

_COMMIT = re.compile(r"[0-9a-f]{40}")


def _archived_commit() -> str | None:
    """The 40-hex commit in the archive file, or None: a placeholder git did not fill
    in, anything malformed, a file that is not plain or cannot be read."""
    try:
        descriptor = os.open(REPO_ROOT / ARCHIVE_COMMIT, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        text = os.read(descriptor, 128)
    except OSError:
        return None
    finally:
        os.close(descriptor)
    if len(text) >= 128:
        return None
    try:
        commit = text.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    return commit if _COMMIT.fullmatch(commit) else None


@cache
def software_version():
    """The installed package version and the commit running here: in a checkout, git's
    short form of HEAD; in a copy made with `git archive` or the container, the first 12
    hex of the commit written into `_archive_commit.txt`; otherwise the package alone."""
    version = metadata.version("modellab")
    # Only the lab's own checkout: a copy without `.git` (made with `git archive`, or in a
    # container) inside another repository would otherwise report that one's commit.
    # The commit says nothing about changes not yet committed.
    if not (REPO_ROOT / ".git").exists():
        commit = _archived_commit()
        return version + "+" + commit[:12] if commit else version
    try:
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=1, check=True)
        return version + "+" + result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return version
