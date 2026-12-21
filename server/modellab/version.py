"""The version of the lab that is running: the installed package and, in a checkout, its commit."""

import subprocess
from functools import cache
from importlib import metadata

from modellab.config import REPO_ROOT


@cache
def software_version():
    """The installed package version and, in a checkout, the commit running here."""
    version = metadata.version("modellab")
    # Only the lab's own checkout: a copy without `.git` (made with `git archive`, or in a
    # container) inside another repository would otherwise report that one's commit.
    # The commit says nothing about changes not yet committed.
    if not (REPO_ROOT / ".git").exists():
        return version
    try:
        result = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=1, check=True)
        return version + "+" + result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return version
