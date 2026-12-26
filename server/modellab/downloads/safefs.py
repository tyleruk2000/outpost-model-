"""The only way the download manager touches its folder: reading, writing, creating,
renaming and deleting without ever following a link.

**Why this care.** The downloads folder (`<data>/downloads/`) is the person's own, in
their own data folder. These checks are not against the person; they stop a damaged,
hand-edited or deliberately prepared data folder (one copied from elsewhere, say) from
making the lab read, write or delete anything outside it. A record is only a file, and a
file there could be a link to `~/.ssh/authorized_keys` or a hard link to a file the
person cares about: following either would let a crafted folder have the lab overwrite,
append to, truncate, hash and report, or delete it.

**And never stop the lab.** Files are opened with `O_NONBLOCK` (cleared once the file is
known to be plain), so a FIFO named like a record cannot hold start-up or a request.

**How.** A `Folder` is a directory opened with `O_DIRECTORY | O_NOFOLLOW`, relative to
the descriptor of the folder it is in. The two folders the lab chooses, the downloads
folder and `files` in it, are opened by their paths resolved first (`Folder.at`): the
person may keep them elsewhere with a link; everything inside them is checked. Every operation names one entry of it, by a
plain name with no separator, through that descriptor (`dir_fd`), never by a path:

- a file is opened with `O_NOFOLLOW`, and the open file is checked (`fstat`) to be a plain
  file with exactly one link (`st_nlink == 1`), so neither a symbolic nor a hard link to
  something else is ever read or written; an open refused because the name is a link
  (`ELOOP`, or `EMLINK` on BSD) is `UnsafeFile`, as is anything not a plain file. A file
  opened for reading may also have no link left (renamed over or removed just after it
  was opened): with no name anywhere it is no other file's, and it is what was at the
  name when opened. Opened to write, it must still have exactly one;
- a file written whole is written to a fresh temporary name, created with `O_EXCL` after
  any stale entry of that name is removed (removing a link removes the link, never what
  it leads to), then renamed into place by descriptor;
- a rename is made by descriptor, and its result looked at again (`lstat`): anything but
  a plain single-link file is removed and refused;
- a folder is removed with `shutil.rmtree(..., dir_fd=)`, which does not follow links
  where the system has the descriptor functions it needs (`rmtree.avoids_symlink_attacks`).

**Platforms.** The lab supports macOS and Linux, which have all of the above. On
Windows, which has no `O_NOFOLLOW` and no `dir_fd`, the helpers fall back to paths: an
entry is looked at with `lstat` (refusing a link or anything but a plain single-link
file), then opened, then checked again on the open file; a link swapped in between those
two steps, or a junction in place of `files/<id>`, is followed there. That is the
protection that remains on Windows; it is not a supported platform.
"""

import contextlib
import ctypes
import errno
import hashlib
import json
import os
import select
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Self

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_BINARY = getattr(os, "O_BINARY", 0)
# Opened without waiting: a FIFO (or a device) named like a record would otherwise hold the
# open, and the lab's start-up with it. Cleared again once the file is known to be plain.
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# The descriptor functions every operation needs; without them (Windows) paths are used.
BY_DESCRIPTOR = bool(_NOFOLLOW) and all(
    call in os.supports_dir_fd for call in (os.open, os.stat, os.unlink, os.rename, os.mkdir, os.rmdir)
)
_MODES = {
    "rb": os.O_RDONLY,
    "xb": os.O_WRONLY | os.O_CREAT | os.O_EXCL,
    "ab": os.O_WRONLY | os.O_APPEND | os.O_CREAT,
    "r+b": os.O_RDWR,
}
# How many times an open that makes a file is tried when answered "no such file" (Folder._open).
_CREATE_TRIES = 3


class UnsafeFile(OSError):
    """An entry of the downloads folder is a link, a hard-linked file, or not what it
    should be: it is never followed, read or written."""


def _plain_name(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\0" in name:
        raise UnsafeFile(f"{name!r} is not a plain name of an entry")
    return name


def _check_file(found: os.stat_result, name: str, *, replaced: bool = False) -> None:
    """`replaced`: also accept a file open for reading that was renamed over or removed
    after it was opened. It has no name left (no links), so it is not a hard link, and
    reading it is reading the old file that `Folder.write` promises a reader."""
    if stat.S_ISLNK(found.st_mode):
        raise UnsafeFile(f"{name} is a link")
    if not stat.S_ISREG(found.st_mode):
        raise UnsafeFile(f"{name} is not a plain file")
    if found.st_nlink != 1 and not (replaced and found.st_nlink == 0):
        raise UnsafeFile(f"{name} has another name elsewhere (a hard link)")


def _refused_link(error: OSError) -> bool:
    return error.errno in (errno.ELOOP, errno.EMLINK)


@dataclass(frozen=True)
class CompletedFile:
    """Identity captured by the manager when handing a finished file to a dataset.

    Only metadata crosses the process boundary. The child opens the canonical
    directory by descriptor and checks the actual open file before reading it.
    """

    directory: Path
    name: str
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def capture(cls, directory: "Folder", name: str, *, renamed_from: Self | None = None) -> Self:
        with directory.open(name, "rb") as stream:
            node = os.fstat(stream.fileno())
            if renamed_from is not None:
                renamed_from.check(node, renamed=True)
        return cls(directory.path, name, node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns)

    @property
    def identity(self) -> list[int]:
        """Persistable metadata for the exact version whose digest was checked."""
        return [self.device, self.inode, self.size, self.modified_ns, self.changed_ns]

    def sha256(self, block_size: int, on_block) -> str:
        """Hash this single-link file in place, reporting after every bounded read."""
        digest = hashlib.sha256()
        with self.open() as stream:
            left = self.size
            while left:
                block = stream.read(min(block_size, left))
                if not block:
                    raise UnsafeFile(f"{self.name} shrank during verification")
                digest.update(block)
                left -= len(block)
                on_block(len(block))
            if stream.read(1):
                raise UnsafeFile(f"{self.name} grew during verification")
        return digest.hexdigest()

    def check(self, node: os.stat_result | None, *, renamed: bool = False) -> None:
        if node is None:
            raise FileNotFoundError(self.name)
        _check_file(node, self.name)
        if ((node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns) != (self.device, self.inode, self.size, self.modified_ns)
                or (not renamed and node.st_ctime_ns != self.changed_ns)):
            raise UnsafeFile(f"{self.name} changed after the download was handed to the dataset")

    @contextlib.contextmanager
    def open(self):
        """Keep one checked file open for the entire read, including seeks."""
        with Folder.registered(self.directory) as directory, directory.open(self.name, "rb") as stream:
            self.check(os.fstat(stream.fileno()))
            yield stream
            self.check(os.fstat(stream.fileno()))


class Folder:
    """One directory of the downloads folder, opened without following a link; every
    operation names one of its entries. Use as a context manager (it holds a descriptor)."""

    def __init__(self, path: Path, fd: int | None) -> None:
        self.path = Path(path)
        self._fd = fd

    @classmethod
    def at(cls, path: Path, create: bool = False) -> "Folder":
        """A folder the lab chose (the downloads folder, or `files` in it), by its path,
        made if `create`. The path is resolved first: the person may have put their
        downloads folder elsewhere with a link, which is theirs to do; the checks are for
        the entries inside it."""
        path = Path(path)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        path = path.resolve()
        if not BY_DESCRIPTOR:
            if path.is_symlink() or not path.is_dir():
                raise UnsafeFile(f"{path.name} is not a folder")
            return cls(path, None)
        try:
            return cls(path, os.open(path, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC))
        except OSError as error:
            if _refused_link(error) or error.errno == errno.ENOTDIR:
                raise UnsafeFile(f"{path.name} is not a folder (it is a link, or a file)") from None
            raise

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _at(self, name: str) -> dict:
        return {"dir_fd": self._fd} if self._fd is not None else {}

    def _name(self, name: str) -> str | Path:
        _plain_name(name)
        return name if self._fd is not None else self.path / name

    # ------------------------------------------------------------ folders

    def folder(self, name: str, create: bool = False) -> "Folder":
        """The folder `name` in this one, opened without following a link (made if `create`)."""
        target = self._name(name)
        if create:
            try:
                os.mkdir(target, 0o755, **self._at(name))
            except FileExistsError:
                pass
        if self._fd is None:
            if Path(target).is_symlink() or not Path(target).is_dir():
                raise UnsafeFile(f"{name} is not a folder")
            return Folder(Path(target), None)
        try:
            return Folder(self.path / name, os.open(name, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC, dir_fd=self._fd))
        except OSError as error:
            if _refused_link(error) or error.errno == errno.ENOTDIR:
                raise UnsafeFile(f"{name} is not a folder (it is a link, or a file)") from None
            raise

    @classmethod
    def anchored(cls, path: Path) -> "Folder":
        """Open an absolute, canonical directory one component at a time, refusing links."""
        if not path.is_absolute() or ".." in path.parts or not BY_DESCRIPTOR:
            raise UnsafeFile("An absolute directory with descriptor support is required")
        directory = cls.at(Path(path.anchor))
        try:
            for name in path.parts[1:]:
                child = directory.folder(name)
                directory.close()
                directory = child
            return directory
        except BaseException:
            directory.close()
            raise

    @staticmethod
    def configured_path(path: Path) -> Path:
        """Resolve an operator-configured downloads symlink even while its target is offline."""
        return path.resolve()

    @classmethod
    def registered(cls, path: Path) -> "Folder":
        """Reopen a canonical directory chosen at registration without resolving it again."""
        return cls.anchored(path) if BY_DESCRIPTOR else cls.at(path)

    def stat(self) -> os.stat_result:
        """The open directory's identity, even if its pathname has moved."""
        return os.fstat(self._fd) if self._fd is not None else self.path.stat()

    def free_bytes(self) -> int:
        """Space available on the open directory's filesystem."""
        space = os.fstatvfs(self._fd) if self._fd is not None else os.statvfs(self.path)
        return space.f_bavail * space.f_frsize

    def capacity(self) -> tuple[int, int]:
        """Available and total bytes on the filesystem of this pinned folder."""
        space = os.fstatvfs(self._fd) if self._fd is not None else os.statvfs(self.path)
        return space.f_bavail * space.f_frsize, space.f_blocks * space.f_frsize

    def mkdir(self, name: str) -> None:
        """Create an empty directory exclusively."""
        os.mkdir(self._name(name), 0o700, **self._at(name))

    def rmdir(self, name: str) -> None:
        """Remove an empty directory, reporting failures."""
        os.rmdir(self._name(name), **self._at(name))

    def rmdir_opened(self, name: str, opened: "Folder") -> bool:
        """Remove an empty entry and verify that the open directory itself was unlinked."""
        if opened._fd is None or self._fd is None:
            raise OSError(errno.ENOTSUP, "Verifying removal requires directory descriptors")
        if sys.platform != "darwin":
            self.rmdir(name)
            return opened.stat().st_nlink == 0
        # APFS can report two links even after rmdir. Watch this vnode before
        # removing the name. A rename alone cannot produce a deletion notification.
        with contextlib.closing(select.kqueue()) as queue:
            watch = select.kevent(opened._fd, filter=select.KQ_FILTER_VNODE,
                                  flags=select.KQ_EV_ADD, fflags=select.KQ_NOTE_DELETE)
            queue.control([watch], 0, 0)
            self.rmdir(name)
            events = queue.control([], 1, 0)
            return any(event.fflags & select.KQ_NOTE_DELETE and not event.flags & select.KQ_EV_ERROR
                       for event in events)

    def rename_into_private(self, name: str, destination: "Folder", target: str) -> None:
        """Rename into a fresh private directory held by the caller, relative to both descriptors."""
        if self._fd is None or destination._fd is None:
            raise OSError(errno.ENOTSUP, "Directory descriptors are required for staged deletion")
        os.rename(_plain_name(name), _plain_name(target), src_dir_fd=self._fd, dst_dir_fd=destination._fd)

    def rename_exclusive(self, name: str, destination: "Folder", target: str) -> None:
        """Publish a file or directory atomically, preserving any existing destination."""
        # POSIX rename can overwrite even an existing empty directory. Both supported
        # operating systems offer an exclusive form that also works between dir_fds.
        names = os.fsencode(_plain_name(name)), os.fsencode(_plain_name(target))
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform.startswith("linux"):
            rename, flag = getattr(libc, "renameat2", None), 1  # RENAME_NOREPLACE
        elif sys.platform == "darwin":
            rename, flag = getattr(libc, "renameatx_np", None), 4  # RENAME_EXCL
        else:
            rename, flag = None, 0
        if rename is None or self._fd is None or destination._fd is None:
            raise OSError(errno.ENOTSUP, "Exclusive rename is unavailable")
        if rename(self._fd, names[0], destination._fd, names[1], flag):
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number), target)

    def scan(self):
        """Iterate directory entries without first materialising the entire listing."""
        return os.scandir(self._fd if self._fd is not None else self.path)

    def names(self) -> list[str]:
        """The entries of this folder, sorted."""
        return sorted(os.listdir(self._fd if self._fd is not None else self.path))

    def remove_folder(self, name: str) -> None:
        """Remove the folder `name` and all in it, following no link (a link in its place
        is removed as a link); nothing if it is not there."""
        found = self.lstat(name)
        if found is None:
            return
        if not stat.S_ISDIR(found.st_mode):
            self.unlink(name)
            return
        if self._fd is not None:
            shutil.rmtree(name, dir_fd=self._fd)
        else:
            shutil.rmtree(self.path / name)

    def remove_folder_if_empty(self, name: str) -> None:
        with contextlib.suppress(OSError):
            os.rmdir(self._name(name), **self._at(name))

    def fsync(self, strict: bool = False) -> None:
        """Flush directory entries. With strict, report I/O failures before retiring a
        source copy. Some file systems do not support directory fsync (EINVAL/ENOTSUP)."""
        if self._fd is None:
            return
        try:
            os.fsync(self._fd)
        except OSError as error:
            if strict and error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise

    # ------------------------------------------------------------ files

    def lstat(self, name: str) -> os.stat_result | None:
        """The entry `name` as it is (a link as a link), or None if there is none."""
        try:
            return os.stat(self._name(name), follow_symlinks=False, **self._at(name))
        except FileNotFoundError:
            return None

    def size(self, name: str) -> int | None:
        """The size of the plain file `name`, or None if there is none; `UnsafeFile` for a
        link, a hard-linked file or anything else."""
        found = self.lstat(name)
        if found is None:
            return None
        _check_file(found, name)
        return found.st_size

    def open(self, name: str, mode: str, *, permissions: int = 0o644):
        """Open the plain file `name`: "rb", "ab" (made if missing), "r+b", or "wb" (made
        afresh: any entry of that name is removed first and the file created exclusively).
        Never follows a link; the open file is checked to be a plain single-link file."""
        target = self._name(name)
        if mode == "wb":
            self.unlink(name)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        else:
            flags = _MODES[mode]
        if self._fd is None:  # no descriptors (Windows): looked at first, then opened
            found = self.lstat(name)
            if found is not None:
                _check_file(found, name)
        try:
            handle = self._open(target, flags | _NOFOLLOW | _NONBLOCK | _CLOEXEC | _BINARY, permissions, name)
        except OSError as error:
            if _refused_link(error):
                raise UnsafeFile(f"{name} is a link") from None
            if error.errno in (errno.ENXIO, errno.EISDIR):  # a FIFO with no writer, or a folder
                raise UnsafeFile(f"{name} is not a plain file") from None
            raise
        try:
            _check_file(os.fstat(handle), name, replaced=mode == "rb")
            if _NONBLOCK:
                import fcntl  # POSIX only, as `_NONBLOCK` is

                fcntl.fcntl(handle, fcntl.F_SETFL, fcntl.fcntl(handle, fcntl.F_GETFL) & ~_NONBLOCK)
        except BaseException:
            os.close(handle)
            raise
        return os.fdopen(handle, mode)

    def _open(self, target, flags: int, permissions: int, name: str) -> int:
        """``os.open`` in this folder. An open that makes a missing file (O_CREAT without
        O_EXCL) and is answered "no such file" is tried again, at most ``_CREATE_TRIES``
        times: on macOS, when two processes make the same new name at once by a folder's
        descriptor, the kernel can answer one of them so although the file is there
        (measured 26 December 2026, about one open in three; the second open finds it).
        A folder that is really gone keeps answering so and the last answer is raised."""
        tries = _CREATE_TRIES if flags & os.O_CREAT and not flags & os.O_EXCL else 1
        for attempt in range(tries):
            try:
                return os.open(target, flags, permissions, **self._at(name))
            except FileNotFoundError:
                if attempt == tries - 1:
                    raise
        raise AssertionError("unreachable")

    def read(self, name: str) -> bytes | None:
        """The whole of the plain file `name`, or None if there is none."""
        try:
            with self.open(name, "rb") as file:
                return file.read()
        except FileNotFoundError:
            return None

    def write(self, name: str, data: bytes, durable: bool = False, *, strict: bool = False) -> None:
        """Replace the file `name` with `data`, whole: written to a fresh temporary name
        and renamed into place, so a reader sees the old file or the new. `durable` also
        has the file and the rename reach the disk itself (fsync)."""
        temporary = f".{_plain_name(name)}.tmp"
        with self.open(temporary, "wb") as file:
            file.write(data)
            if durable:
                file.flush()
                os.fsync(file.fileno())
        self.rename(temporary, name)
        if durable:
            self.fsync(strict=strict)

    def append(self, name: str, data: bytes) -> None:
        """Add `data` to the end of the plain file `name` (made if missing)."""
        with self.open(name, "ab") as file:
            file.write(data)

    def unlink(self, name: str) -> None:
        """Remove the entry `name` (a link is removed as a link); nothing if there is none."""
        try:
            os.unlink(self._name(name), **self._at(name))
        except FileNotFoundError:
            pass

    def rename(self, source: str, target: str) -> None:
        """Give the plain file `source` the name `target`, both in this folder, by
        descriptor; then look at the result, and remove and refuse anything that is not a
        plain single-link file (something swapped in between the two)."""
        found = self.lstat(source)
        if found is None:
            raise FileNotFoundError(errno.ENOENT, "no such file", source)
        _check_file(found, source)
        if self._fd is not None:
            os.rename(source, _plain_name(target), src_dir_fd=self._fd, dst_dir_fd=self._fd)
        else:
            os.replace(self._name(source), self._name(target))
        try:
            _check_file(self.lstat(target), target)
        except (UnsafeFile, TypeError):
            self.unlink(target)
            raise UnsafeFile(f"{target} was not a plain file once renamed, so it was removed") from None

    def move_out(self, name: str, target: Path, completed: CompletedFile) -> None:
        """Move the verified file into a dataset and check what was actually renamed."""
        with Folder.registered(target.parent) as destination:
            completed.check(self.lstat(name))
            self.rename_exclusive(name, destination, target.name)
            # A rename changes ctime. If the entry was replaced during the move,
            # preserve it: it is no longer known to be the verified file.
            completed.check(destination.lstat(target.name), renamed=True)
            destination.fsync(strict=True)
            self.fsync(strict=True)


# ---------------------------------------------------------------- whole files by path


def write_atomic(path: Path, data: bytes, *, durable: bool = True, strict: bool = False) -> None:
    """Replace the file at `path` with `data`, whole, as `Folder.write` does in the folder
    that holds it: a reader sees the old file or the new, never half of one, and nothing
    is written through a link. `durable` (the default) also has the file and the rename
    reach the disk (fsync of the file, then of its folder), so a power cut cannot lose a
    record the lab already reported as saved. The folder must exist.

    The temporary name is fixed (`.<name>.tmp`), so two writers of one file at once must
    be kept apart by their caller; start-up clean-ups look for that name."""
    path = Path(path)
    with Folder.at(path.parent) as folder:
        folder.write(path.name, data, durable=durable, strict=strict)


def write_json_atomic(path: Path, value, *, durable: bool = True, strict: bool = False) -> None:
    """`value` as indented JSON (`indent=2`, non-ASCII escaped), written by `write_atomic`."""
    write_atomic(path, json.dumps(value, indent=2).encode("utf-8"), durable=durable, strict=strict)
