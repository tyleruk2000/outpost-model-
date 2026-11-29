"""Readers for the dataset-building child, for tests (module-level, so a spawned child
can import them by name)."""

import time


def sleeping_read(manifest, out, progress):
    """A reader that never finishes in time."""
    time.sleep(60)


def failing_read(manifest, out, progress):
    """A reader that fails."""
    raise RuntimeError("the test's reader fails")
