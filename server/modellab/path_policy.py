"""Startup folder permissions shared by request handlers and local worker processes."""
import os
import stat
import threading
from pathlib import Path
from typing import NamedTuple
from weakref import WeakKeyDictionary

from modellab.errors import LabError

_policies = WeakKeyDictionary()
_lock = threading.RLock()


class Binding(NamedTuple):
    data_dir: Path
    sets: tuple[tuple[Path, ...], ...]
    identity: tuple[int, int]
    canonical_dir: Path


def identity(path):
    try:
        node = path.lstat()
        if stat.S_ISDIR(node.st_mode):
            return node.st_dev, node.st_ino
    except OSError:
        pass
    return None


def verify(binding):
    if (identity(binding.data_dir) != binding.identity
            or (binding.canonical_dir != binding.data_dir and identity(binding.canonical_dir) != binding.identity)):
        raise LabError("path_not_allowed", "The lab's data folder has moved or changed.",
                       "Restore the original data folder and restart the lab.", 403)


def configure_policy(owner, data_dir, allowed_folders):
    """Bind the already canonical startup roots once, alongside the local directory identity."""
    if allowed_folders is not None:
        key = Path(os.path.abspath(data_dir))
        node = identity(key)
        if node is None:
            raise path_not_allowed()
        # Older stores may carry the canonical spelling instead of the operator's
        # spelling. Record it now, while both names refer to the same directory.
        binding = Binding(key, (tuple(allowed_folders),), node, key.resolve())
        verify(binding)
        with _lock:
            _policies[owner] = binding
        return binding
    return None


def snapshot(data_dir):
    """Copy the immutable permissions and original identity into a spawned worker."""
    if data_dir is None:
        return None
    with _lock:
        if not _policies:
            return None
        key = Path(os.path.abspath(data_dir))
        bindings = list(_policies.values())
        matches = [binding for binding in bindings if key in (binding.data_dir, binding.canonical_dir)]
        if not matches:
            # Some older stores keep a canonical spelling of the data path. An
            # alias can match its original inode, but losing the original binding
            # must never turn a worker's resolved path into unrestricted access.
            found = identity(key)
            matches = [binding for binding in bindings if binding.identity == found]
        if matches:
            for binding in matches:
                verify(binding)
            return matches[0]._replace(sets=tuple(roots for binding in matches for roots in binding.sets))
        return None


def policies_for(data_dir):
    policy = snapshot(data_dir)
    return policy.sets if policy else ()


class WorkerPolicy:
    """Keep the same data identity and exact canonical roots throughout a spawned job."""

    def __init__(self, snapshot):
        if snapshot:
            verify(snapshot)
            with _lock:
                _policies[self] = snapshot


def path_not_allowed():
    return LabError("path_not_allowed", "This path is outside the folders shared by the lab.",
                    "Choose a folder allowed by the person who started the lab.", 403)


def check_allowed(data_dir, canonical):
    """Validate a previously saved canonical path. Its consumer opens it without following links."""
    for roots in policies_for(data_dir):
        if not canonical.is_absolute() or ".." in canonical.parts or not any(canonical.is_relative_to(root) for root in roots):
            raise path_not_allowed()


def confined_path(data_dir, path):
    """Resolve a new selection before looking at whether it exists or using it."""
    sets = policies_for(data_dir)
    try:
        path = Path(path).expanduser()
        if sets and (not path.is_absolute() or ".." in path.parts):
            raise path_not_allowed()
        canonical = path.resolve()
    except (OSError, ValueError, RuntimeError) as error:
        if sets:
            raise path_not_allowed() from error
        raise
    if any(not any(canonical.is_relative_to(root) for root in roots) for roots in sets):
        raise path_not_allowed()
    return canonical
