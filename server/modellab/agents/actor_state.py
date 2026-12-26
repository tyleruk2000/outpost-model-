"""An agent that sleeps: the actor's whole state, as a folder of small files.

An *actor* is one named agent with its own state and a mailbox, handling one message at
a time. Everything it keeps between wakes is in ``agents/actors/<name>/``:

- ``actor.json``: its name, the model it uses and when it was made;
- ``conversation.json``: the messages so far (the person's and its replies);
- ``memory.json``: a small key-value memory it writes with ``remember``;
- ``timers.json``: the times it asked to be woken, each with a note;
- ``deliveries.json``: when each due timer was put in the mailbox;
- ``mailbox/NNNNNN.json``: the messages sent to it, one file each, handled in order;
- ``board.txt``: the noticeboard it posts lines to;
- ``turns.json``: one entry per message handled (its run, attempt and state);
- ``wakes.json``: one entry per wake (its process and what was measured).

Every write replaces the whole file (written to a new name, flushed and synced, then
renamed into place), so a reader finds the old file or the new one, never half of one.
Each file has a bound; a write over it is refused and leaves the file as it was. A file
that cannot be read back as its shape (changed outside the lab, or cut short) is named
in a ``StateDamaged`` error, and nothing is guessed from it.

**One writer per file.** The lab's server writes ``SERVER_FILES``; the process that runs
a wake writes ``WAKE_FILES``. So two writers never replace the same file.
"""

import json
import os
import re
from datetime import datetime, timedelta

from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError

from . import store

NAME = re.compile(r"[a-z][a-z0-9-]{1,31}\Z")
MEMORY_KEY = re.compile(r"[a-z0-9-]{1,40}\Z")
MAILBOX_ID = re.compile(r"[0-9]{6}\Z")
FILES = ("actor.json", "conversation.json", "memory.json", "timers.json", "deliveries.json", "board.txt",
         "turns.json", "wakes.json")
SERVER_FILES = ("actor.json", "mailbox", "deliveries.json", "wakes.json")
WAKE_FILES = ("conversation.json", "memory.json", "timers.json", "board.txt", "turns.json")
ROOT = "actors"
MAILBOX = "mailbox"

MAX_ACTORS = 8
MAX_MESSAGE_CHARS = 500
MAX_WAITING = 32
MAX_MEMORY = 32
MAX_MEMORY_CHARS = 200
MAX_TIMERS = 16
MAX_DELIVERIES = 64
MAX_NOTE_CHARS = 200
MINUTES = ("1", "2", "5", "15", "60")
TURN_STATES = ("open", "handled", "failed", "discarded")
# Bytes each file may hold. A file read back over its bound is damaged; a write over it is refused.
MAX_BYTES = {"actor.json": 4 * 1024, "conversation.json": 64 * 1024, "memory.json": 48 * 1024,
             "timers.json": 16 * 1024, "deliveries.json": 16 * 1024, "board.txt": 16 * 1024,
             "turns.json": 256 * 1024, "wakes.json": 256 * 1024, MAILBOX: 4 * 1024}
EMPTY = {"memory.json": dict}


class StateDamaged(LabError):
    """One of the actor's files could not be read as its shape; the message names the file."""

    def __init__(self, file: str):
        super().__init__("actor_state_damaged", f"This agent's {file} could not be read.",
                         "It may have been changed outside the lab or cut short. Delete the agent or put the file right.", 409)
        self.file = file


class _Bad(ValueError):
    """A value outside a file's shape (``full`` when it is over a count)."""

    def __init__(self, detail: str, *, full: bool = False):
        super().__init__(detail)
        self.full = full


def missing() -> LabError:
    return LabError("actor_missing", "There is no agent with this name.", status=404)


def check_name(name) -> str:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise LabError("actor_name", "An agent's name is 2 to 32 lower-case letters, digits and hyphens, starting with a letter.",
                       status=422)
    return name


def actor_folder(data_dir, name, *parts, create=False):
    check_name(name)
    try:
        return store.folder(data_dir, ROOT, name, *parts, create=create)
    except FileNotFoundError:
        raise missing() from None


def _text(value, limit: int, what: str, *, empty=False) -> str:
    if not isinstance(value, str) or (not value and not empty) or len(value) > limit:
        raise _Bad(f"{what} is text of at most {limit} characters.")
    return value


def _when(value, what: str) -> datetime:
    try:
        return datetime.fromisoformat(_text(value, 40, what))
    except ValueError:
        raise _Bad(f"{what} is not a time.") from None


def _list(value, what: str, limit: int | None = None) -> list:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise _Bad(f"{what} is a list of entries.")
    if limit is not None and len(value) > limit:
        raise _Bad(f"{what} holds at most {limit} entries.", full=True)
    return value


def _check_actor(value) -> None:
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("name"), str) \
            or not isinstance(value.get("model"), dict) or not isinstance(value.get("created_at"), str):
        raise _Bad("actor.json names the agent, its model and when it was made.")


def _check_conversation(value) -> None:
    for item in _list(value, "The conversation"):
        if item.get("role") not in ("user", "assistant") or not isinstance(item.get("content"), str):
            raise _Bad("Each conversation message has the role user or assistant and its text.")


def _check_memory(value) -> None:
    if not isinstance(value, dict):
        raise _Bad("The memory is an object of keys and entries.")
    if len(value) > MAX_MEMORY:
        raise _Bad(f"The memory holds at most {MAX_MEMORY} entries.", full=True)
    for key, item in value.items():
        if not MEMORY_KEY.fullmatch(key) or not isinstance(item, dict):
            raise _Bad("A memory key is 1 to 40 lower-case letters, digits and hyphens.")
        _text(item.get("text"), MAX_MEMORY_CHARS, "A memory entry")
        if item.get("set_by") is not None and not isinstance(item["set_by"], str):
            raise _Bad("A memory entry's set_by is the key of the step that wrote it.")
        replaced = item.get("replaced")
        if replaced is not None and (not isinstance(replaced, dict) or set(replaced) - {"text", "set_by", "at"}):
            raise _Bad("A memory entry's replaced is the entry it replaced.")
        if replaced is not None:
            _text(replaced.get("text"), MAX_MEMORY_CHARS, "A replaced memory entry")


def _check_timers(value) -> None:
    for item in _list(value, "The timers", MAX_TIMERS):
        _text(item.get("id"), 120, "A timer's id")
        if item.get("minutes") not in MINUTES:
            raise _Bad(f"A timer's minutes are one of {', '.join(MINUTES)}.")
        _text(item.get("note"), MAX_NOTE_CHARS, "A timer's note")
        _when(item.get("set_at"), "A timer's set_at")
        _when(item.get("due_at"), "A timer's due_at")


def _check_deliveries(value) -> None:
    for item in _list(value, "The deliveries", MAX_DELIVERIES):
        if not isinstance(item.get("timer"), str) or not isinstance(item.get("message"), str) or not isinstance(item.get("at"), str):
            raise _Bad("A delivery names its timer, its mailbox message and when.")


def _check_board(value) -> None:
    if not isinstance(value, list) or not all(isinstance(line, str) and "\n" not in line and "\r" not in line for line in value):
        raise _Bad("The board is a list of lines.")


def _check_turns(value) -> None:
    for item in _list(value, "The turns"):
        if not isinstance(item.get("message"), str) or not isinstance(item.get("run_id"), str) \
                or not store.ID.fullmatch(item["run_id"]) \
                or not isinstance(item.get("turn"), int) or not isinstance(item.get("attempt"), int) \
                or item.get("state") not in TURN_STATES:
            raise _Bad("A turn names its message, its run, its number, its attempt and its state.")


def _check_wakes(value) -> None:
    _list(value, "The wakes")


CHECKS = {"actor.json": _check_actor, "conversation.json": _check_conversation, "memory.json": _check_memory,
          "timers.json": _check_timers, "deliveries.json": _check_deliveries, "board.txt": _check_board,
          "turns.json": _check_turns, "wakes.json": _check_wakes}


def _encode(file: str, value) -> bytes:
    if file == "board.txt":
        return "".join(f"{line}\n" for line in value).encode("utf-8")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _decode(file: str, raw: bytes):
    if file == "board.txt":
        # Every line the lab writes ends with a newline, so a board that does not was cut
        # short. Split on newlines only: a line may hold other line separators (U+2028).
        text = raw.decode("utf-8")
        if text and not text.endswith("\n"):
            raise ValueError("board.txt was cut short")
        return text.split("\n")[:-1]
    return json.loads(raw)


def _check_file(file: str) -> str:
    if file not in FILES:
        raise LabError("actor_file", "An agent keeps no file of this name.", status=404)
    return file


def read(data_dir, name: str, file: str):
    """One file, parsed and checked: JSON, or ``board.txt``'s lines. A missing file is its empty value."""
    _check_file(file)
    with actor_folder(data_dir, name) as source:
        try:
            if (source.size(file) or 0) > MAX_BYTES[file]:
                raise StateDamaged(file)
            raw = source.read(file)
        except UnsafeFile:  # a link or not a plain file: never followed
            raise StateDamaged(file) from None
    if raw is None:
        if file == "actor.json":
            raise StateDamaged(file)
        return EMPTY.get(file, list)()
    try:
        value = _decode(file, raw)
        CHECKS[file](value)
    except (ValueError, UnicodeDecodeError):
        raise StateDamaged(file) from None
    if file == "actor.json" and value["name"] != name:
        raise StateDamaged(file)
    return value


def damaged_files(data_dir, name: str) -> list[str]:
    """The files that cannot be read as their shape, so a wake can refuse before it sends anything."""
    out = []
    for file in FILES:
        try:
            read(data_dir, name, file)
        except StateDamaged:
            out.append(file)
    return out


def write(data_dir, name: str, file: str, value) -> None:
    """Replace one file whole, after checking its shape and its bounds."""
    _check_file(file)
    try:
        CHECKS[file](value)
    except _Bad as bad:
        if bad.full:
            raise LabError("actor_full", f"This agent's {file} is full. {bad}", status=413) from None
        raise LabError("actor_value", f"This does not fit {file}. {bad}", status=422) from None
    raw = _encode(file, value)
    if len(raw) > MAX_BYTES[file]:
        raise LabError("actor_full", f"This agent's {file} would be larger than the lab keeps ({MAX_BYTES[file]} bytes).",
                       status=413)
    with actor_folder(data_dir, name) as target:
        target.write(file, raw, durable=True, strict=True)


def names(data_dir) -> list[str]:
    try:
        with store.folder(data_dir, ROOT) as source:
            return [n for n in source.names() if NAME.fullmatch(n)]
    except FileNotFoundError:
        return []


def create(data_dir, name: str, model: dict, now: str) -> dict:
    """Make the actor's folder, its mailbox and ``actor.json``. Nothing is sent to Ollama."""
    check_name(name)
    existing = names(data_dir)
    if name in existing:
        raise LabError("actor_exists", "There is an agent with this name already.", status=409)
    if len(existing) >= MAX_ACTORS:
        raise LabError("actor_limit", f"The lab keeps at most {MAX_ACTORS} agents that sleep.",
                       "Delete one to make another.", 409)
    actor = {"version": 1, "name": name, "model": model, "created_at": now}
    with store.folder(data_dir, ROOT, create=True) as root:
        root.folder(name, create=True).close()
    with actor_folder(data_dir, name, MAILBOX, create=True):
        pass
    write(data_dir, name, "actor.json", actor)
    return actor


def _mailbox(data_dir, name: str) -> list[dict]:
    """Every mailbox message, in id order."""
    out = []
    try:
        source = actor_folder(data_dir, name, MAILBOX)
    except LabError:
        actor_folder(data_dir, name).close()  # the actor is missing, or only its mailbox is
        return out
    with source:
        for file in source.names():
            if not (file.endswith(".json") and MAILBOX_ID.fullmatch(file[:-5])):
                continue
            try:
                if (source.size(file) or 0) > MAX_BYTES[MAILBOX]:
                    raise StateDamaged(f"{MAILBOX}/{file}")
                message = json.loads(source.read(file) or b"")
            except (ValueError, UnsafeFile):
                raise StateDamaged(f"{MAILBOX}/{file}") from None
            if not isinstance(message, dict) or message.get("id") != file[:-5] or not isinstance(message.get("text"), str):
                raise StateDamaged(f"{MAILBOX}/{file}")
            out.append(message)
    return out


def mailbox(data_dir, name: str) -> list[dict]:
    return _mailbox(data_dir, name)


def pending(data_dir, name: str) -> list[dict]:
    """Mailbox messages not yet handled, oldest first. A turn that ended (handled, failed or
    discarded) takes its message out; an open turn (interrupted) leaves it waiting."""
    ended = {t["message"] for t in read(data_dir, name, "turns.json") if t["state"] != "open"}
    return [m for m in _mailbox(data_dir, name) if m["id"] not in ended]


def post(data_dir, name: str, message: dict) -> str:
    """Put one message in the mailbox as the next ``NNNNNN.json``; returns its id."""
    text = message.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_MESSAGE_CHARS:
        raise LabError("actor_message", f"A message is text of 1 to {MAX_MESSAGE_CHARS} characters.", status=422)
    if len(pending(data_dir, name)) >= MAX_WAITING:
        raise LabError("actor_full", f"This agent's mailbox already holds {MAX_WAITING} waiting messages.",
                       "Wake it to handle them first.", 413)
    every = _mailbox(data_dir, name)
    number = int(every[-1]["id"]) + 1 if every else 1
    if number > 999_999:
        raise LabError("actor_full", "This agent's mailbox has used every number it has.", status=413)
    ident = f"{number:06d}"
    raw = json.dumps({**message, "id": ident}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_BYTES[MAILBOX]:
        raise LabError("actor_message", "This message is larger than the lab keeps.", status=422)
    with actor_folder(data_dir, name, MAILBOX, create=True) as target:
        target.write(f"{ident}.json", raw, durable=True, strict=True)
    return ident


def due(data_dir, name: str, now: datetime) -> list[dict]:
    """Timers whose time has passed and that have not been put in the mailbox, oldest first."""
    delivered = {d["timer"] for d in read(data_dir, name, "deliveries.json")}
    found = [t for t in read(data_dir, name, "timers.json")
             if t["id"] not in delivered and datetime.fromisoformat(t["due_at"]) <= now]
    return sorted(found, key=lambda t: (datetime.fromisoformat(t["due_at"]), t["id"]))


def deliver(data_dir, name: str, now: datetime) -> list[str]:
    """Put one mailbox message per due timer, oldest first, and record each delivery. Wakes nothing.

    The message is written before the delivery is recorded. If the lab stopped between the
    two, the timer's message is in the mailbox already: it is recorded, not posted again."""
    ids = []
    posted = {m.get("timer"): m["id"] for m in _mailbox(data_dir, name) if m.get("kind") == "timer"}
    for item in due(data_dir, name, now):
        ident = posted.get(item["id"]) or post(
            data_dir, name, {"kind": "timer", "text": item["note"], "timer": item["id"], "due_at": item["due_at"],
                             "at": now.isoformat(timespec="milliseconds")})
        deliveries = read(data_dir, name, "deliveries.json")
        write(data_dir, name, "deliveries.json",
              [*deliveries, {"timer": item["id"], "message": ident, "at": now.isoformat(timespec="milliseconds")}])
        ids.append(ident)
    return ids


def delivered_timers(data_dir, name: str) -> dict[str, str]:
    """Every timer put in the mailbox, by id, with the time it was due. The mailbox keeps
    them all (its files are never removed), so a timer dropped from ``timers.json`` after
    its delivery is still known here."""
    out = {d["timer"]: "" for d in read(data_dir, name, "deliveries.json")}
    for message in _mailbox(data_dir, name):
        if message.get("kind") == "timer" and isinstance(message.get("timer"), str):
            out[message["timer"]] = str(message.get("due_at") or "")
    return out


def due_at(set_at: datetime, minutes: str) -> datetime:
    return set_at + timedelta(minutes=int(minutes))


def sizes(data_dir, name: str) -> dict[str, int]:
    """Bytes of every file in the folder (each mailbox file as ``mailbox/NNNNNN.json``), and their sum.
    The lock file and any half-written temporary file (names starting with a dot) are left out."""
    out: dict[str, int] = {}
    with actor_folder(data_dir, name) as source:
        for file in source.names():
            if file.startswith(".") or file == MAILBOX:
                continue
            found = _size(source, file)
            if found is not None:
                out[file] = found
    try:
        source = actor_folder(data_dir, name, MAILBOX)
    except LabError:
        source = None
    if source is not None:
        with source:
            for file in source.names():
                if not file.startswith("."):
                    found = _size(source, file)
                    if found is not None:
                        out[f"{MAILBOX}/{file}"] = found
    out["total"] = sum(out.values())
    return out


def _size(source, file: str) -> int | None:
    """A plain file's bytes; None for a link or anything else, which the lab never follows."""
    try:
        return source.size(file)
    except UnsafeFile:
        return None


# ---- the lock: one process writes the wake's files at a time ----
#
# ``.lock`` in the actor's folder carries an exclusive ``flock``. A wake's process takes it
# before it reads anything and holds it until it exits; the lab's server takes it for the
# few wake files it changes itself while no wake runs (discarding an unfinished turn,
# closing a wake a stopped lab left open). The operating system releases a ``flock`` when
# the process holding it ends, however it ends, so a lock left by a killed process is
# simply free: it is found free by trying it, never guessed from a process id. The file
# itself stays; it holds the last holder's process id, for the page only.

LOCK = ".lock"


def lock_refused(error: OSError) -> LabError:
    """The lock could not be tried at all, so the lab cannot be sure one process writes the
    agent at a time: it refuses (fails closed) rather than carry on without the lock."""
    if isinstance(error, UnsafeFile):
        return LabError("actor_lock_unsupported", "This agent's .lock is a link or not a plain file, so the lab cannot lock the agent.",
                        "Delete the agent, or remove that file yourself.", 409)
    return LabError("actor_lock_unsupported",
                    "The lab could not lock this agent's folder, so it cannot make sure only one process writes it at a time. Nothing was changed.",
                    "Keep the lab's data folder on this computer's own disk: a network drive, and some external ones, may not support file locks.",
                    409)


def take_lock(data_dir, name: str):
    """Take the actor's lock without waiting: the open lock file (closing it releases the
    lock), or None while another process holds it. A folder where the lock cannot be tried
    is refused with ``lock_refused``."""
    import fcntl

    with actor_folder(data_dir, name) as folder:
        try:
            handle = folder.open(LOCK, "ab")
        except OSError as error:
            raise lock_refused(error) from None
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    except OSError as error:
        handle.close()
        raise lock_refused(error) from None
    except BaseException:
        handle.close()
        raise
    return handle


def note_holder(handle, holder: dict) -> None:
    """Write who holds the lock into the lock file (for the page; the lock itself is the ``flock``)."""
    os.ftruncate(handle.fileno(), 0)
    handle.write(json.dumps(holder, separators=(",", ":")).encode("utf-8"))
    handle.flush()


def lock_holder(data_dir, name: str) -> dict | None:
    """Who holds the actor's lock now: what the holder wrote (``{"pid": ...}``, or ``{}`` if
    unreadable), or None when no process holds it. Tried, never guessed. A missing lock
    file is not made (reading the state writes nothing)."""
    import fcntl

    with actor_folder(data_dir, name) as folder:
        if folder.lstat(LOCK) is None:
            return None
        try:
            handle = folder.open(LOCK, "r+b")
        except OSError as error:
            raise lock_refused(error) from None
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                found = json.loads(handle.read(4096) or b"{}")
            except ValueError:
                found = {}
            return found if isinstance(found, dict) else {}
        except OSError as error:
            raise lock_refused(error) from None
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return None
