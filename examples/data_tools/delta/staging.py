"""Publish a completed directory under a new name on macOS or Linux."""

import ctypes
import errno
import os
import sys
import uuid
from pathlib import Path


class LessonError(Exception):
    """An expected lesson or setup failure."""


def rename_exclusive(source_fd, source, target_fd, target):
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename, flag = getattr(libc, "renameat2", None), 1  # RENAME_NOREPLACE
    else:
        rename, flag = None, 0
    if rename is None:
        raise LessonError("This filesystem must support exclusive directory publication.")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(source_fd, os.fsencode(source), target_fd, os.fsencode(target), flag) == 0:
        return
    failure = ctypes.get_errno()
    if failure in (errno.EEXIST, errno.ENOTEMPTY):
        raise LessonError("The output directory already exists. Choose a new name.")
    if failure in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
        raise LessonError("This filesystem must support exclusive directory publication.")
    raise OSError(failure, os.strerror(failure))


class StagedOutput:
    """Hold the staging and destination parents open through publication."""

    def __init__(self, destination):
        self.destination = Path(destination).absolute()
        self.name = f".delta-staging-{uuid.uuid4().hex}"
        self.path = self.destination.parent / self.name
        self.directories = {}

    def __enter__(self):
        self.parent = os.open(self.destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            parent = os.fstat(self.parent)
            if parent.st_uid != os.geteuid() or parent.st_mode & 0o022:
                raise LessonError("Choose an output parent you own that other users cannot write to.")
            try:
                os.stat(self.destination.name, dir_fd=self.parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise LessonError("The output directory already exists. Choose a new name.")
            os.mkdir(self.name, mode=0o700, dir_fd=self.parent)
            self.stage = os.open(self.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                 dir_fd=self.parent)
        except BaseException:
            os.close(self.parent)
            raise
        return self

    def __exit__(self, *exception):
        # A path that has moved could now name someone else's directory.
        # Leave the disposable staging tree for the person who made its parent.
        for fd in self.directories.values():
            os.close(fd)
        os.close(self.stage)
        os.close(self.parent)

    def directory(self, name):
        os.mkdir(name, mode=0o700, dir_fd=self.stage)
        self.directories[name] = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                         dir_fd=self.stage)
        return self.path / name

    def write_file(self, directory, name, content):
        """Write a file under the held staging directory."""
        parent = self.directories[directory]
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        with os.fdopen(fd, "wb") as file:
            file.write(content)

    def publish(self, directory=None):
        try:
            parent = self.destination.parent.stat()
            stage = self.path.lstat()
            if not (os.path.samestat(parent, os.fstat(self.parent))
                    and os.path.samestat(stage, os.fstat(self.stage))):
                raise LessonError("The staging location changed. The output was left unpublished.")
            if directory is None:
                source_fd, source = self.parent, self.name
                expected = os.fstat(self.stage)
            else:
                source_fd, source = self.stage, directory
                expected = os.fstat(self.directories[directory])
                observed = os.stat(source, dir_fd=source_fd, follow_symlinks=False)
                if not os.path.samestat(observed, expected):
                    raise LessonError("The staged output changed. It was left unpublished.")
        except FileNotFoundError:
            raise LessonError("The staging location changed. The output was left unpublished.") from None
        rename_exclusive(source_fd, source, self.parent, self.destination.name)
        try:
            published = self.destination.lstat()
            still_visible = self.destination.parent.stat()
            if os.path.samestat(published, expected) and os.path.samestat(still_visible, parent):
                return
        except FileNotFoundError:
            pass
        raise LessonError("The published name changed. Its contents were left for inspection.")
