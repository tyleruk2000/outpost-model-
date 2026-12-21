"""The fleet key and the machine identity: two small files in the lab's data folder.

`fleet-key` holds the secret a control lab must hold to use this lab as a machine: 32
random bytes written as 64 lowercase hex characters and a newline. `fleet-machine-id`
holds this lab's identity: 16 random bytes as 32 lowercase hex characters and a
newline. A machine makes both at its first start with fleet access on
(`MODELLAB_FLEET_PEER=1`); a control lab makes only its identity, when it first adds a
machine. Delete lab data keeps both, as it keeps `access-token`, so a reset does not
cut off the control labs using this machine.

Both files are made and read as `access.load_token` makes and reads the access token:

- the data folder is opened one component at a time without following a link, and
  must be owned by this user and writable by nobody else;
- a new file is written under a fresh temporary name created exclusively with
  permissions 0600 (never readable by anyone else, at no moment), flushed to disk,
  then published by an exclusive rename, so two starts at once end with one file and
  a reader never sees half of one;
- an existing file is opened without following a link and must be a plain file with
  one name, owned by this user, with permissions exactly 0600 and the exact size and
  alphabet. Anything else stops the lab with a plain message: it is never repaired,
  replaced or chmodded, because a wrong file is a sign someone else touched it.

The key is never printed, logged, returned by a route, published on the event stream
or put into an error message; `FleetPeer`'s repr leaves it out.
"""

import os
import re
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet.protocol import short_key_id

KEY_FILE = "fleet-key"
MACHINE_FILE = "fleet-machine-id"

_KEY_BYTES = 32  # 256 bits
_MACHINE_BYTES = 16  # 128 bits


def _key_error() -> LabError:
    return LabError(
        "unsafe_fleet_key",
        "The lab could not safely open fleet-key in its data folder.",
        "Use a plain data folder you own that other users cannot write to. Its fleet-key must be a private file with permissions 0600 "
        "holding 64 lowercase hex characters. To make a new key, delete the file and start the lab again; "
        "every control lab using the old key must then be given the new one.",
    )


def _machine_error() -> LabError:
    return LabError(
        "unsafe_fleet_machine_id",
        "The lab could not safely open fleet-machine-id in its data folder.",
        "Use a plain data folder you own that other users cannot write to. Its fleet-machine-id must be a private file with permissions 0600 "
        "holding 32 lowercase hex characters. To make a new identity, delete the file and start the lab again; "
        "control labs that added this machine must then remove it and add it again.",
    )


def check_private_folder(folder: Folder) -> None:
    """Raise ValueError unless the open folder is owned by this user and writable by
    nobody else (the access token's folder rule)."""
    directory = folder.stat()
    if directory.st_uid != os.geteuid() or directory.st_mode & 0o022:
        raise ValueError("the folder is not this user's alone to write")


def publish_private(folder: Folder, name: str, text: str) -> bool:
    """Write `text` and a newline as `name` in the open folder, permissions exactly 0600
    from before the first byte, flushed to disk, published by an exclusive rename.
    Returns False, writing nothing, when `name` already exists (another writer won)."""
    stage = f".{name}-" + secrets.token_hex(16)
    with folder.open(stage, "xb", permissions=0o600) as target:
        try:
            # Created with at most 0600 (the umask can only take bits away); set exactly
            # 0600 before a byte is written, so the read checks pass whatever the umask,
            # and nobody else could ever read it.
            os.fchmod(target.fileno(), 0o600)
            target.write((text + "\n").encode("ascii"))
            target.flush()
            os.fsync(target.fileno())
            folder.rename_exclusive(stage, folder, name)
            folder.fsync(strict=True)
            return True
        except FileExistsError:
            return False  # another writer published its complete file first
        finally:
            leftover = folder.lstat(stage)
            if leftover is not None and os.path.samestat(leftover, os.fstat(target.fileno())):
                folder.unlink(stage)


def read_private(folder: Folder, name: str, length: int) -> str:
    """The `length` lowercase hex characters in `name`, opened without following a link.

    Raises FileNotFoundError when it is absent, and ValueError (or `UnsafeFile`, an
    OSError) unless it is a plain single-link file owned by this user, permissions
    exactly 0600, of exactly that text with or without its newline. Never repaired.
    """
    pattern = re.compile(rb"[0-9a-f]{%d}" % length)
    with folder.open(name, "rb") as source:
        node = os.fstat(source.fileno())
        if (node.st_uid != os.geteuid() or stat.S_IMODE(node.st_mode) != 0o600
                or node.st_size not in (length, length + 1)):
            raise ValueError(f"{name} is not as the lab makes it")
        # With or without its newline; anything else fails the full match below.
        content = source.read(length + 2).removesuffix(b"\n")
        if pattern.fullmatch(content) is None:
            raise ValueError(f"{name} is not as the lab makes it")
        return content.decode("ascii")


def open_data_folder(data_dir: Path) -> Folder:
    """The data folder, opened one component at a time without following a link."""
    path = Path(data_dir).absolute()
    return Folder.anchored(path.parent.resolve() / path.name)


def _load_or_create(data_dir: Path, name: str, size: int, error: LabError, *, create: bool = True
                    ) -> tuple[str | None, bool]:
    """The checked text of `name` (`size` random bytes as hex) and whether it was made now.
    Without `create`, an absent file gives None and nothing is made."""
    try:
        with open_data_folder(data_dir) as folder:
            check_private_folder(folder)
            created = False
            if folder.lstat(name) is None:
                if not create:
                    return None, False
                created = publish_private(folder, name, secrets.token_hex(size))
            return read_private(folder, name, 2 * size), created
    except (OSError, ValueError, RuntimeError) as exc:
        raise error from exc


def load_fleet_key(data_dir: Path) -> tuple[str, bool]:
    """This lab's fleet key as 64 lowercase hex, and whether it was made by this call.

    Made (from `secrets`, 256 bits) when the data folder has none. Raises `LabError`
    `unsafe_fleet_key` for a file that is not as this module makes it.
    """
    return _load_or_create(data_dir, KEY_FILE, _KEY_BYTES, _key_error())


def machine_identity(data_dir: Path) -> str:
    """This lab's identity as 32 lowercase hex, made (from `secrets`) on the first call.

    Used by a machine at start-up and by a control lab when it first adds a machine.
    Raises `LabError` `unsafe_fleet_machine_id` for a file that is not as made here.
    """
    return _load_or_create(data_dir, MACHINE_FILE, _MACHINE_BYTES, _machine_error())[0]


def existing_machine_identity(data_dir: Path) -> str | None:
    """This lab's identity if it has one, else None; never makes the file (for
    `/api/system`, which a lab answers before it has ever added a machine)."""
    return _load_or_create(data_dir, MACHINE_FILE, _MACHINE_BYTES, _machine_error(), create=False)[0]


@dataclass(frozen=True)
class FleetPeer:
    """What a lab with fleet access on holds: its key and its identity.

    The key is left out of the repr (and so of any log line or traceback that
    formats this object).
    """

    key: str = field(repr=False)
    machine: str
    created: bool = False
    """Whether this start made the key."""

    @property
    def short_key_id(self) -> str:
        return short_key_id(self.key)


def load_fleet_peer(data_dir: Path) -> FleetPeer:
    """The key and identity for a lab started with `MODELLAB_FLEET_PEER=1`, made if absent."""
    key, created = load_fleet_key(data_dir)
    return FleetPeer(key=key, machine=machine_identity(data_dir), created=created)
