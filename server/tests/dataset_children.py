"""Readers for the dataset-building child, for tests (module-level, so a spawned child
can import them by name)."""

import time


def sleeping_read(manifest, out, progress):
    """A reader that never finishes in time."""
    time.sleep(60)


def failing_read(manifest, out, progress):
    """A reader that fails."""
    raise RuntimeError("the test's reader fails")


def sleeping_decode(manifest, out, progress):
    """A Parquet decoder that says it has started, then never finishes in time."""
    progress(0, 1, manifest[0]["label"])
    time.sleep(60)
