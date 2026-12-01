"""Local paths, ownership and environment shared by the two lesson commands."""

import argparse
import fcntl
import os
import sqlite3
import stat
import sys
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


HOST = "127.0.0.1"
MARKER_NAME = ".modellab-mlflow"
MARKER = b"modellab-mlflow:1\n"
DATABASE_NAME = "tracking.sqlite3"


class LessonError(Exception):
    """A command failure that can be shown without printing input data."""


def port_number(value):
    """Accept just a numeric TCP port, never a host name or URL."""
    if not value.isascii() or not value.isdecimal() or len(value) > 5 or not 1 <= int(value) <= 65535:
        raise argparse.ArgumentTypeError("Choose a TCP port from 1 to 65535.")
    return int(value)


def absolute_folder(value, *, existing=False):
    """Resolve an explicit absolute folder, allowing a new final component."""
    path = Path(value)
    if not path.is_absolute():
        raise LessonError("Use an absolute folder path beginning with /.")
    if path.is_symlink() and not existing:
        raise LessonError("Choose the tracking folder itself instead of a symbolic link.")
    try:
        resolved = path.resolve(strict=existing)
    except (OSError, RuntimeError, ValueError):
        raise LessonError("That folder path could not be resolved.") from None
    if existing and not resolved.is_dir():
        raise LessonError("The practice folder must already exist.")
    return resolved


@dataclass(frozen=True)
class LocalStore:
    """The fixed database and artifact directory inside an owned folder."""

    folder: Path

    @property
    def database(self):
        return self.folder / DATABASE_NAME

    @property
    def artifacts(self):
        return self.folder / "artifacts"

    @property
    def sqlite_uri(self):
        # The pinned SQLAlchemy version handles spaces, percent signs and other path characters.
        from sqlalchemy.engine import URL

        return URL.create("sqlite", database=str(self.database)).render_as_string()

    def clean_environment(self):
        """Build a local environment before loading or starting MLflow."""
        environment = {key: os.environ[key] for key in ("LANG", "LC_ALL", "LC_CTYPE") if key in os.environ}
        return {
            **environment,
            "PATH": os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "DO_NOT_TRACK": "1",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "MLFLOW_ENABLE_ASYNC_LOGGING": "false",
            "MLFLOW_ENABLE_AI_GATEWAY": "false",
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false",
            # In 3.18.0 the SQL tracking client uses this to initialise the Default experiment.
            "_MLFLOW_SERVER_ARTIFACT_ROOT": self.artifacts.as_uri(),
        }

    def _check_database(self):
        """Refuse unrelated databases and databases copied from another artifact root."""
        invalid = LessonError("The tracking database does not match this lesson folder. Choose a new tracking folder.")
        try:
            with closing(sqlite3.connect(f"{self.database.as_uri()}?mode=ro", uri=True, timeout=2)) as database:
                default = database.execute(
                    "SELECT name, artifact_location FROM experiments WHERE experiment_id = 0"
                ).fetchone()
                migration = database.execute("SELECT version_num FROM alembic_version").fetchone()
        except sqlite3.Error:
            raise invalid from None
        if default != ("Default", f"{self.artifacts.as_uri()}/0") or migration is None:
            raise invalid

    def _admit(self, initialise):
        files = {file.name: file for file in self.folder.iterdir()}
        marker = self.folder / MARKER_NAME
        if not files and initialise:
            # Commit the small ownership marker before any MLflow database operations.
            with marker.open("xb") as stream:
                stream.write(MARKER)
                stream.flush()
                os.fsync(stream.fileno())
        elif MARKER_NAME not in files:
            raise LessonError("Choose an empty folder or an existing tracking folder made by this lesson.")

        allowed_files = {MARKER_NAME, DATABASE_NAME, *(f"{DATABASE_NAME}-{s}" for s in ("journal", "wal", "shm"))}
        for name, path in files.items():
            info = path.lstat()
            if name == "artifacts" and stat.S_ISDIR(info.st_mode):
                continue
            if name not in allowed_files or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise LessonError("The tracking folder contains unexpected files or links. Choose an empty folder.")

        with marker.open("rb") as stream:
            if stream.read(len(MARKER) + 1) != MARKER:
                raise LessonError("This tracking folder belongs to an unrecognised lesson version.")
        if DATABASE_NAME in files:
            self._check_database()
        elif not initialise:
            raise LessonError("Record at least one run in this tracking folder before starting MLflow.")
        elif files.keys() - {MARKER_NAME, "artifacts"}:
            raise LessonError("The tracking folder is missing its database. Choose a new tracking folder.")
        if initialise:
            self.artifacts.mkdir(mode=0o700, exist_ok=True)

    @contextmanager
    def lease(self, *, initialise=False):
        """Lock the directory while recording or serving to avoid concurrent writes."""
        if initialise:
            self.folder.mkdir(mode=0o700, exist_ok=True)
        try:
            fd = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            raise LessonError("Open an existing tracking folder made by this lesson.") from None
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise LessonError("This tracking folder is in use. Stop its viewer or wait for its recorder.") from None
            self._admit(initialise)
            yield
        finally:
            os.close(fd)
