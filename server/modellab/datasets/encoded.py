"""A dataset's splits as token ids, encoded once per tokeniser and kept as shards.

Training, One step and the neuron index all need a dataset split as the token ids a
tokeniser cuts it into. Encoding is plain Python: a byte-pair tokeniser takes about a
second per megabyte, and on a thread of the server that second holds Python's lock, so
a training run on another thread all but stops. So the ids are kept, in flat binary
shards (`shards.py`), and made away from the server:

- `token_source` opens `datasets/<id>/encoded/<tokeniser_id>/`'s shards of the split
  when they are there and still match (the manifest names the tokeniser and the hash of
  its file, the hash of the split's text, and the size and modification time of each
  file the text was read from; shards made from other files holding the same text, as
  after a conversion to records, still match once the text is checked); otherwise it
  makes them. `encoded_split` is the same ids as
  one tensor in memory, for callers that want that (a small split, or a test).
- A byte-pair tokeniser encodes in a child process (`tokenisers/encode_process.py`),
  which has its own interpreter, so the server keeps its speed meanwhile. A character
  tokeniser is a dictionary lookup per character, quick enough to do here, in slices.
  Either way the shards are written one at a time, and an encode that is stopped
  carries on from its last finished shard next time.
- Two callers asking for the same split share one encode: the first starts it, the
  others wait for the same result. A caller may stop waiting (`should_stop`); the encode
  is stopped only once nobody is waiting for it.
- Progress is published as `{"type": "encoding.progress", "dataset_id", "tokeniser_id",
  "split", "done", "total"}`, in characters, on the bus the app registered for its data
  folder (`publish_to`).

Datasets and tokenisers never change once made; the manifest catches a file edited by
hand. Deleting a dataset (`store.delete_dataset`) removes its whole folder, the shards
with it. Files are written under a temporary name and renamed into place; temporary
files left by a stop are cleared at start-up (`clear_temporary_files`).

Before shards, the ids were kept as one tensor per split
(`encoded/<tokeniser_id>.<split>.pt`). Such a file is a cache like this one: it is not
read any more, the split is encoded again into shards the first time it is asked for,
and the old file is then deleted. Nothing else of an older dataset is changed.
"""

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty
from typing import Literal

from torch import Tensor

from modellab.catalogue import runtime as catalogue_runtime
from modellab.catalogue import owner as catalogue_owner
from modellab.datasets import shards as sh
from modellab.datasets import token_location
from modellab.datasets.store import CheckedText, DatasetInfo, dataset_dir, get_dataset, iter_source, split_source, split_text_sha256, using_dataset
from modellab.errors import LabError
from modellab.tokenisers import encode_process
from modellab.tokenisers.store import Publisher, ReadyTokeniser, get_tokeniser, read_ready_tokeniser

logger = logging.getLogger(__name__)

CACHE_VERSION = 2  # 1 was a tensor per split in a .pt file
CHAR_SLICE = 1_000_000  # characters a character tokeniser encodes between looks at the stop flag
_POLL_SECONDS = 0.1  # how often a waiter looks at its stop flag, and the encoder at the child
SPLIT_NAMES = {"train": "train", "val": "validation"}  # as in the shards' file names

Split = Literal["train", "val"]


class EncodeStopped(Exception):
    """An encode was stopped before it finished, because nobody was waiting for it."""


@dataclass
class _Job:
    """One encode in progress, shared by everyone waiting for it."""

    key: tuple[Path, str, str, str, str]
    folder: Path  # where the shards go
    tokeniser: dict  # the manifest's description of the tokeniser (`_tokeniser_entry`)
    made_from: dict  # what the split's text is and was read from (`_made_from`)
    source: dict | None = None  # where to read the text (`store.split_source`)
    placement: dict | None = None
    waiters: int = 0
    done: int = 0  # characters encoded so far
    total: int = 0  # characters in the text
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    result: list[dict] | None = None  # the split's shards, once made (each waiter opens its own source)
    error: BaseException | None = None
    child_started: bool = False  # a child process has loaded the text and is encoding it

    @property
    def split_name(self) -> str:
        return SPLIT_NAMES[self.key[3]]

    def identify(self, reader: sh.TokenSource) -> sh.TokenSource:
        _, dataset, tokeniser, split, location = self.key
        reader.identity = sh.SourceIdentity(dataset, tokeniser, self.tokeniser["sha256"], split,
                                            self.made_from["text_sha256"], location)
        return reader

    def writer(self) -> encode_process.ShardWriter:
        """A writer for this split's shards, carrying on from any it finished before."""
        dtype = self.tokeniser["dtype"]
        return encode_process.ShardWriter(self.folder, self.split_name, dtype, sh.shard_tokens(dtype), self._progress_key(), self.placement)

    def _progress_key(self) -> dict:
        return {"tokeniser": self.tokeniser, "text": self.made_from}


_jobs: dict[tuple[Path, str, str, str, str], _Job] = {}
# Waiters open their own files after the writer finishes. Keep a different encode
# from replacing those names between its publication and the last waiter's open.
_opening: dict[tuple, tuple[tuple[str, str], int]] = {}
_jobs_lock = threading.Lock()
_manifest_lock = threading.Lock()  # one manifest is shared by a tokeniser's two splits
_publishers: dict[Path, Publisher] = {}

# How many encodes have been made (for the tests, which check the cache is shared).
encodes = 0


def running_jobs(data_dir: Path) -> list[_Job]:
    """The encodes of `data_dir` running now."""
    with _jobs_lock:
        return [job for key, job in _jobs.items() if Path(key[0]) == data_dir]


def is_encoding(data_dir: Path, dataset_id: str) -> bool:
    with _jobs_lock:
        return any(key[:2] == (data_dir, dataset_id) for key in _jobs)


def publish_to(data_dir: Path, bus: Publisher) -> None:
    """Publish the progress of encodes for `data_dir` on `bus` (the app does this)."""
    with _jobs_lock:
        _publishers[Path(data_dir)] = bus


def release_publisher(data_dir: Path, bus: Publisher) -> None:
    """Release the closing app while a newer app on the same path keeps its bus."""
    with _jobs_lock:
        if _publishers.get(Path(data_dir)) is bus:
            del _publishers[Path(data_dir)]


def shard_folder(data_dir: Path, dataset_id: str, tokeniser_id: str) -> Path:
    """Where the shards of a dataset's splits under one tokeniser are kept."""
    return Path(data_dir) / "datasets" / dataset_id / "encoded" / tokeniser_id


def old_cache_path(data_dir: Path, dataset_id: str, tokeniser_id: str, split: Split) -> Path:
    """Where the lab kept a split's ids before shards (one tensor, now superseded)."""
    return Path(data_dir) / "datasets" / dataset_id / "encoded" / f"{tokeniser_id}.{split}.pt"


def clear_temporary_files(data_dir: Path) -> list[Path]:
    """Delete the temporary files an encode cut short left behind; for when the lab starts.
    (A finished shard and its progress record are kept, for the encode to resume from.)"""
    removed = []
    datasets = Path(data_dir) / "datasets"
    for path in [*datasets.glob("*/encoded/*.tmp"), *datasets.glob("*/encoded/*/.*.tmp")]:
        if path.is_file():
            path.unlink(missing_ok=True)
            removed.append(path)
    return removed


def _made_from(data_dir: Path, info: DatasetInfo, source: dict, split: Split, *, text_sha256=None, held_dataset=None) -> dict:
    """What a split's text is, as it is now: the SHA-256 of its text (from the manifest,
    or of the text file an older dataset keeps) and each file it is read from, with its
    size and modification time."""
    if text_sha256 is None:
        text_sha256 = split_text_sha256(data_dir, info, split)
    directory = dataset_dir(data_dir, info.id)
    if source["kind"] == "linked":
        return {"text_sha256": text_sha256, "originals": source["documents"]}
    paths = [Path(path) for path in source["files"]] if source["kind"] == "records" else [Path(source["path"])]
    files = []
    for path in paths:
        relative = path.relative_to(directory)
        if held_dataset is None:
            node = path.stat()
        else:
            with ExitStack() as children:
                folder = held_dataset
                for part in relative.parts[:-1]:
                    folder = children.enter_context(folder.folder(part))
                node = folder.lstat(relative.name)
                if node is None:
                    raise FileNotFoundError(relative.name)
        files.append([relative.as_posix(), node.st_size, node.st_mtime_ns])
    return {"text_sha256": text_sha256, "files": files}


def _same_text(job: _Job, entry: dict, *, refresh: bool) -> bool:
    """Whether shards recorded as made from other files were made from this same text:
    the files differ (a dataset converted to records, say) but the text's hash is the
    one recorded, and the text read now really has that hash (so a file edited by hand
    is not mistaken for the text it was). A writer can also refresh the record."""
    recorded = entry.get("made_from")
    if not isinstance(recorded, dict) or recorded.get("text_sha256") != job.made_from["text_sha256"]:
        return False
    if job.source is None:
        return False
    digest = hashlib.sha256()
    for piece in iter_source(job.source):  # a piece at a time: a large split is never held whole
        digest.update(piece.encode("utf-8"))
    if digest.hexdigest() != job.made_from["text_sha256"]:
        return False
    if refresh:
        with _manifest_lock:
            manifest = sh.read_manifest(job.folder)
            if manifest is not None and job.split_name in manifest.get("splits", {}):
                manifest["splits"][job.split_name]["made_from"] = job.made_from
                _write_manifest(job.folder, manifest, external=bool(job.placement))
    return True


def _kept(job: _Job, map_above: int | None, *, refresh=True, held_folder=None) -> sh.TokenSource | None:
    """The split's shards, if the manifest says they are complete and were made from
    this text by this tokeniser, and every shard is there at its size; else None."""
    if held_folder is not None:
        try:
            manifest = catalogue_runtime.read_record(held_folder, sh.MANIFEST, 4 * 1024**2)
        except FileNotFoundError:
            return None
    elif job.placement:
        from modellab.downloads.safefs import Folder
        with Folder.registered(job.folder) as local:
            raw = local.read(sh.MANIFEST)
            try:
                manifest = json.loads(raw) if raw is not None else None
            except ValueError as exc:
                raise token_location.unavailable() from exc
            if not (manifest or {}).get("splits", {}).get(job.split_name):
                with token_location.opened(job.placement) as placed:
                    if (placed.lstat(encode_process.shard_name(job.split_name, 0)) is not None
                            and local.read(f".{job.split_name}.progress.json") is None
                            and local.read(f".{job.split_name}.pending.json") is None):
                        raise token_location.unavailable()
            if manifest is not None and (manifest.get("version") != CACHE_VERSION or manifest.get("tokeniser") != job.tokeniser):
                raise token_location.unavailable()
    else:
        manifest = sh.read_manifest(job.folder)
    if manifest is None or manifest.get("version") != CACHE_VERSION or manifest.get("tokeniser") != job.tokeniser:
        return None
    entry = manifest.get("splits", {}).get(job.split_name)
    if not isinstance(entry, dict):
        return None
    if entry.get("made_from") != job.made_from and not _same_text(job, entry, refresh=refresh):
        if job.placement:
            raise token_location.unavailable()
        return None
    if job.placement:
        with token_location.opened(job.placement) as folder:
            token_location.check_split(job.split_name, entry, job.tokeniser["dtype"], folder, expected_chars=job.source["chars"])
            return sh.TokenSource.open(folder, entry["shards"], job.tokeniser["dtype"], map_above=map_above)
    try:
        token_location.check_split(job.split_name, entry, job.tokeniser["dtype"])
        if held_folder is not None:
            return sh.TokenSource.open(held_folder, entry["shards"], job.tokeniser["dtype"],
                                       map_above=map_above, require_identity=False)
        size = encode_process.ITEM_BYTES[job.tokeniser["dtype"]]
        for shard in entry["shards"]:
            if (job.folder / shard["file"]).stat().st_size != shard["tokens"] * size:
                return None
        if sum(shard["tokens"] for shard in entry["shards"]) != entry["tokens"]:
            return None
        return sh.TokenSource.open(job.folder, entry["shards"], job.tokeniser["dtype"], map_above=map_above)
    except (OSError, KeyError, TypeError, ValueError, LabError):
        logger.warning("The shards in %s cannot be read; they are made again", job.folder, exc_info=True)
        return None


@contextmanager
def _opening_split(key, identity):
    with _jobs_lock:
        current, count = _opening.get(key, (identity, 0))
        job = _jobs.get(key)
        if current != identity or (job and (job.tokeniser["sha256"], job.made_from["text_sha256"]) != identity):
            raise LabError("input_evidence_mismatch", "Different inputs are being opened for the same encoded split.",
                           "Try again with the intended dataset and tokeniser.", status=409)
        _opening[key] = (identity, count + 1)
    try:
        yield
    finally:
        with _jobs_lock:
            _, remaining = _opening[key]
            if remaining == 1:
                del _opening[key]
            else:
                _opening[key] = (identity, remaining - 1)


def open_saved_split(data_dir, dataset, ready, split, *, location_id, expected, checked_text, check_stop, pin_versions=None):
    """Reopen an admitted split without creating a cache or writing its manifest.

    Copy bounded reads into immutable byte buffers. The evidence digest and every
    later scoring window then see the same IDs, including on a mutable volume.
    The caller has already bounded the expected token count and logical text.
    A capture may also retain a recheck of the exact file versions it verified.
    """
    import numpy as np

    from modellab.downloads.safefs import Folder

    def file_version(node):
        return (*token_location.version(node), node.st_size)

    records, files = [], []
    placement = None

    def read_record(folder, name, limit):
        with folder.open(name, "rb") as source:
            before = file_version(os.fstat(source.fileno())) if pin_versions is not None else None
            raw = source.read(limit + 1)
            if before is not None:
                if before != file_version(os.fstat(source.fileno())):
                    raise token_location.unavailable()
                records.append((name, before))
        if len(raw) > limit:
            hint = ("Choose a model fitted to a smaller dataset or one with fewer source files."
                    if name == sh.MANIFEST else "Choose another saved model or fit a new one using local token storage.")
            raise LabError("ngram_evaluation_budget", f"The token record {name} exceeds the {limit:,}-byte "
                           "evaluation limit.", hint, 413)
        return json.loads(raw)

    dtype = sh.dtype_for(ready.tokeniser.vocab_size)
    kind = np.dtype("<u2" if dtype == "uint16" else "<u4")
    split_name = SPLIT_NAMES[split]
    root = Path(data_dir).resolve() / "datasets" / dataset.id
    path = (root / "encoded" / ready.id if location_id == "local" else
            root / "token-locations" / location_id / ready.id)
    try:
        with ExitStack() as stack:
            local = stack.enter_context(Folder.registered(path))
            manifest = read_record(local, sh.MANIFEST, 4 * 1024**2)
            if (manifest["version"] != CACHE_VERSION or manifest["dataset_id"] != dataset.id
                    or manifest.get("location_id", "local") != location_id
                    or manifest["tokeniser"] != {"id": ready.id, "sha256": ready.sha256,
                                                 "vocab_size": ready.tokeniser.vocab_size, "dtype": dtype}):
                raise token_location.unavailable()
            entry = manifest["splits"][split_name]
            if entry["tokens"] != expected["tokens"] or entry["made_from"]["text_sha256"] != checked_text.sha256:
                raise token_location.unavailable()
            if pin_versions is not None:
                inventory = entry.get("shards")
                if not isinstance(inventory, list) or len(inventory) > 128:
                    raise token_location.unavailable()
            folder = local
            if location_id != "local":
                placement = {"data_dir": data_dir, "dataset_id": dataset.id, "tokeniser_id": ready.id,
                             "location_id": location_id, "identity": read_record(local, "placement.json", 256)}
                folder = stack.enter_context(token_location.opened(placement))
            token_location.check_split(split_name, entry, dtype, folder if location_id != "local" else None,
                                       expected_chars=checked_text.chars)
            chunks = []
            for shard in entry["shards"]:
                check_stop()
                with folder.open(shard["file"], "rb") as source:
                    before = os.fstat(source.fileno())
                    version = token_location.version(before)
                    remaining = shard["tokens"] * kind.itemsize
                    if before.st_size != remaining or (location_id != "local" and version != shard["identity"]):
                        raise token_location.unavailable()
                    while remaining:
                        check_stop()
                        chunk = source.read(min(remaining, 64 * 1024))
                        if not chunk or len(chunk) % kind.itemsize:
                            raise token_location.unavailable()
                        chunks.append(np.frombuffer(chunk, dtype=kind))
                        remaining -= len(chunk)
                    if version != token_location.version(os.fstat(source.fileno())):
                        raise token_location.unavailable()
                    if pin_versions is not None:
                        files.append((shard["file"], file_version(before)))
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise token_location.unavailable() from exc
    reader = sh.TokenSource(chunks, shards=entry["shards"])
    reader.identity = sh.SourceIdentity(dataset.id, ready.id, ready.sha256, split, checked_text.sha256, location_id)
    if pin_versions is not None:
        def recheck() -> None:
            def check_files(folder, entries):
                for leaf, expected_version in entries:
                    with folder.open(leaf, "rb") as stream:
                        if file_version(os.fstat(stream.fileno())) != expected_version:
                            raise token_location.unavailable()

            try:
                with ExitStack() as stack:
                    local = stack.enter_context(Folder.registered(path))
                    check_files(local, records)
                    folder = local if placement is None else stack.enter_context(token_location.opened(placement))
                    check_files(folder, files)
            except OSError as error:
                raise token_location.unavailable() from error

        pin_versions.append(recheck)
    return reader


def token_source(
    data_dir: Path,
    dataset_id: str,
    tokeniser_id: str,
    split: Split,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    *, location_id: str = "local", frozen: ReadyTokeniser | None = None, checked_text: CheckedText | None = None,
    map_above: int | None = None, prepared_only: bool = False,
) -> sh.TokenSource:
    """The token ids of a dataset's `split` under a tokeniser, from its shards, kept or made now.

    With `checked_text`, an encoder reads only the caller's captured logical text.
    Without it, the shared encoder reads the ordinary live split.
    `map_above` sets this reader's byte threshold for read-only mapping and does not
    change the files an encoder builds or other readers' thresholds.

    While they are being made, `on_progress(done, total)` is called about ten times a
    second (characters) and `should_stop()` asked as often; when it is true this caller
    stops waiting and `EncodeStopped` is raised. Raises `dataset_not_found`,
    `tokeniser_not_found`, `tokeniser_not_ready`, or `encoding_failed`.
    """
    data_dir = Path(data_dir)
    catalogue = catalogue_runtime.reader_identity(data_dir) if prepared_only else None
    selected = catalogue_runtime.reader_folder(data_dir, "datasets", dataset_id) if catalogue else nullcontext()
    with selected as held_dataset, using_dataset(data_dir, dataset_id) as dataset:
        ready = frozen or read_ready_tokeniser(data_dir, tokeniser_id)
        if ready.id != tokeniser_id:
            raise LabError("input_evidence_mismatch", "The opened tokeniser has a different ID.", status=409)
        key = (data_dir, dataset_id, tokeniser_id, split, location_id)
        # Legacy splits have no manifest digest. A bounded caller already hashed
        # their actual bytes; hashing the mutable pathname again could exceed its limit.
        digest = (checked_text.sha256 if checked_text and dataset.format_version < 2
                  else split_text_sha256(data_dir, dataset, split))
        if checked_text and checked_text.sha256 != digest:
            raise LabError("input_evidence_mismatch", f"The {split} text differs from its recorded hash.", status=409)
        identity = (ready.sha256, digest)
        with _opening_split(key, identity):
            source = _open_or_encode(data_dir, dataset, ready, split, should_stop, on_progress, location_id, checked_text,
                                     map_above=map_above, prepared_only=prepared_only, held_dataset=held_dataset)
            source.catalogue_identity = catalogue
            return source


def _open_or_encode(data_dir: Path, dataset: DatasetInfo, ready: ReadyTokeniser, split: Split, should_stop, on_progress, location_id: str,
                    checked_text: CheckedText | None = None, *, map_above: int | None = None,
                    prepared_only: bool = False, held_dataset=None) -> sh.TokenSource:
    from modellab.datasets.builds import builds_lock

    dataset_id = dataset.id
    tokeniser_id, tokeniser = ready.id, ready.tokeniser
    identity = {"id": ready.id, "vocab_size": tokeniser.vocab_size, "sha256": ready.sha256,
                "dtype": sh.dtype_for(tokeniser.vocab_size)}
    backing = split_source(data_dir, dataset, split)
    source = checked_text.source() if checked_text else backing
    if held_dataset is not None and not checked_text and backing["kind"] != "linked":
        source = {**split_source(data_dir, dataset, split, stored=True), "opened_folder": held_dataset}
    key = (data_dir, dataset_id, tokeniser_id, split, location_id)
    folder = shard_folder(data_dir, dataset_id, tokeniser_id)
    placement = None
    if location_id != "local":
        # Validate the registered ID before using it as a component of the metadata folder.
        from modellab.locations import location_name
        location_name(data_dir, location_id)
        with builds_lock:
            dataset_dir(data_dir, dataset_id)
            folder, placement = token_location.prepare(data_dir, dataset_id, tokeniser_id, location_id,
                                                        existing_only=prepared_only, held_dataset=held_dataset)
    while True:
        probe = _Job(
            key,
            folder,
            identity,
            _made_from(data_dir, dataset, backing, split, text_sha256=checked_text.sha256 if checked_text else None,
                       held_dataset=held_dataset),
            source=source, placement=placement,
        )
        if held_dataset is None:
            found = _kept(probe, map_above, refresh=not prepared_only)
        else:
            parts = ("encoded", tokeniser_id) if not placement else ("token-locations", location_id, tokeniser_id)
            try:
                with ExitStack() as directories:
                    held_folder = held_dataset
                    for part in parts:
                        held_folder = directories.enter_context(held_folder.folder(part))
                    found = _kept(probe, map_above, refresh=False, held_folder=held_folder)
            except FileNotFoundError:
                found = None
        if found is not None:
            return probe.identify(found)
        if prepared_only:
            raise LabError("retention_read_only", "The saved token files are unavailable for this read.",
                           "Prepare the split in the running lab before opening it externally.", status=409)
        with builds_lock, _jobs_lock:
            # Dataset deletion shares the build lock and refuses a registered writer.
            dataset_dir(data_dir, dataset_id)
            job = _jobs.get(key)
            if job is not None and checked_text and job.source["kind"] != "snapshot":
                raise LabError("encoding_busy", "The chosen split is already being encoded from live files.",
                               "Wait for its encoder to finish and try the lesson again.", status=409)
            if job is not None and (job.tokeniser != identity or job.made_from != probe.made_from):
                raise LabError("input_evidence_mismatch", "The inputs changed during encoding.",
                               "Try again with the intended dataset and tokeniser.", status=409)
            if job is None:
                job = probe
                try:
                    thread = threading.Thread(target=_make, args=(job, tokeniser, tokeniser.type, source),
                                              name="encode", daemon=True)
                    catalogue_owner.start_thread(thread, host=catalogue_owner.current(data_dir))
                except Exception as error:
                    raise LabError("encoding_failed", "The lab could not start the token encoder.",
                                   "Check that the machine can start another thread, then try again.", status=503) from error
                _jobs[key] = job  # _make needs the same lock to retire it
            job.waiters += 1
            job.cancel.clear()  # someone wants it again, if it was about to be stopped
        stopped = False
        try:
            while not job.finished.wait(_POLL_SECONDS):
                if on_progress is not None:
                    on_progress(job.done, job.total)
                if should_stop is not None and should_stop():
                    stopped = True
                    raise EncodeStopped
        finally:
            with _jobs_lock:
                job.waiters -= 1
                if stopped and job.waiters == 0:
                    job.cancel.set()
        if isinstance(job.error, EncodeStopped):
            continue  # stopped for its last waiter just as this one joined: start again
        if job.error is not None:
            raise job.error
        # Each caller opens its own source, so closing one (a run that ended) leaves
        # the others' maps alone.
        if placement:
            with token_location.opened(placement) as external:
                return job.identify(sh.TokenSource.open(external, job.result, job.tokeniser["dtype"], map_above=map_above))
        return job.identify(sh.TokenSource.open(job.folder, job.result, job.tokeniser["dtype"], map_above=map_above))


def known_tokens(data_dir: Path, dataset_id: str, tokeniser_id: str, split: Split = "train", *, location_id: str = "local") -> int | None:
    """How many tokens a split has under a tokeniser, if that is known without encoding
    it: from its shards' manifest, or, for a character tokeniser, its number of
    characters (one token each). None otherwise, or if the dataset or tokeniser is not
    usable. Nothing is encoded or read but the manifests."""
    try:
        dataset = get_dataset(data_dir, dataset_id)
        info = get_tokeniser(data_dir, tokeniser_id)
    except (LabError, OSError):
        return None
    try:
        if location_id == "local":
            manifest = sh.read_manifest(shard_folder(data_dir, dataset_id, tokeniser_id))
            entry = (manifest or {}).get("splits", {}).get(SPLIT_NAMES[split])
        else:
            entry = token_location.split_inventory(data_dir, dataset_id, tokeniser_id, location_id, SPLIT_NAMES[split])
        if isinstance(entry, dict) and entry.get("made_from", {}).get("text_sha256") == split_text_sha256(data_dir, dataset, split):
            return int(entry["tokens"])
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if info.type == "char":
        return dataset.train_chars if split == "train" else dataset.val_chars
    return None


def encoded_split(
    data_dir: Path,
    dataset_id: str,
    tokeniser_id: str,
    split: Split,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Tensor:
    """The token ids (N,) of a dataset's `split` under a tokeniser, as one int64 tensor
    in memory: `token_source`'s ids, read whole. For a large split prefer
    `token_source`, which reads only the windows asked for."""
    return token_source(data_dir, dataset_id, tokeniser_id, split, should_stop, on_progress).tensor()


def _publish(job: _Job) -> None:
    data_dir, dataset_id, tokeniser_id, split, location_id = job.key
    bus = _publishers.get(data_dir)
    if bus is not None:
        bus.publish({
            "type": "encoding.progress",
            "dataset_id": dataset_id,
            "tokeniser_id": tokeniser_id,
            "split": split,
            **({"location_id": location_id} if location_id != "local" else {}),
            "done": job.done,
            "total": job.total,
        })


def _slices(pieces, step: int, skip: int):
    """The text the `pieces` make, from character `skip` on, in slices of exactly `step`
    characters (the last may be shorter), with where each ends: the slices a character
    encode always cut, however the text arrives."""
    held, at = "", 0  # `at`: where `held` starts in the text
    for piece in pieces:
        if at + len(piece) <= skip:
            at += len(piece)
            continue
        if at < skip:
            piece, at = piece[skip - at :], skip
        held += piece
        while len(held) >= step:
            yield at + step, held[:step]
            held, at = held[step:], at + step
    if held:
        yield at + len(held), held


def _encode_here(job: _Job, tokeniser, pieces) -> list[dict]:
    """A character tokeniser's ids for the text `pieces` make, into shards, in slices,
    looking at `job.cancel` between them; returns the split's shards."""
    with job.writer() as writer:
        job.done = writer.resume_char
        # Characters are encoded one by one, so slices join up exactly, wherever they start.
        step = min(CHAR_SLICE, sh.shard_tokens(job.tokeniser["dtype"]))
        for end, text in _slices(pieces, step, writer.resume_char):
            if job.cancel.is_set():
                raise EncodeStopped
            writer.add(end, tokeniser.encode(text))
            job.done = end
            _publish(job)
        return writer.close()


def _encode_in_child(job: _Job, tokeniser, source: dict) -> list[dict]:
    """A byte-pair or whole-word tokeniser's ids for the split `source` describes, into shards, from
    a child process; the child is ended if `job.cancel` is set meanwhile. Returns the
    split's shards."""
    dtype = job.tokeniser["dtype"]
    instructions = {
        "placement": job.placement, "folder": str(job.folder), "split_name": job.split_name, "dtype": dtype,
        "shard_tokens": sh.shard_tokens(dtype), "made_from": job._progress_key(),
    }  # fmt: skip
    from modellab.path_policy import snapshot
    if policy := snapshot(job.key[0]):
        instructions["folder_policy"] = policy
    process, queue = encode_process.start(tokeniser.to_json(), source, instructions)
    try:
        while True:
            if job.cancel.is_set():
                raise EncodeStopped
            try:
                message = queue.get(timeout=_POLL_SECONDS)
            except Empty:
                if not process.is_alive() and queue.empty():
                    raise LabError(
                        "encoding_failed",
                        f"The process encoding the text stopped unexpectedly (exit code {process.exitcode}).",
                        "Try again; a very large dataset can run the machine out of memory.",
                        status=500,
                    ) from None
                continue
            if message[0] == "progress":
                job.done, job.total = message[1], message[2]
                job.child_started = True
                _publish(job)
            elif message[0] == "ready":
                # The child wrote the shards and its progress record; read them back from there.
                shards = job.writer().shards
                if sum(shard["tokens"] for shard in shards) != message[1]:
                    raise LabError("encoding_failed", "The encoded text was cut short.", "Try again.", status=500)
                return shards
            else:
                raise LabError("encoding_failed", f"Encoding the text failed: {message[1]}", "Try again.", status=500)
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        catalogue_owner.retain_child(process)
        queue.close()


def _record(job: _Job, shards: list[dict]) -> None:
    """Write the split into the manifest, then clear its progress record and any
    superseded `.pt` file of the split."""
    with _manifest_lock:
        manifest = sh.read_manifest(job.folder)
        if manifest is None or manifest.get("version") != CACHE_VERSION or manifest.get("tokeniser") != job.tokeniser:
            manifest = {"version": CACHE_VERSION, "dataset_id": job.key[1], "tokeniser": job.tokeniser, "splits": {}}
        if job.placement:
            from modellab.locations import location_name
            manifest.update(location_id=job.key[4], location_name=location_name(job.key[0], job.key[4]))
        manifest["splits"][job.split_name] = {
            "tokens": sum(shard["tokens"] for shard in shards),
            "shards": shards,
            "made_from": job.made_from,
        }
        _write_manifest(job.folder, manifest, external=bool(job.placement))
    if job.placement:
        from modellab.downloads.safefs import Folder
        with Folder.registered(job.folder) as local:
            local.unlink(f".{job.split_name}.progress.json")
        return
    encode_process.progress_path(job.folder, job.split_name).unlink(missing_ok=True)
    # A split encoded again into fewer shards leaves no higher-numbered ones behind.
    for path in job.folder.glob(f"{job.split_name}-*.bin"):
        if path.name not in {shard["file"] for shard in shards}:
            path.unlink(missing_ok=True)
    old_cache_path(*job.key[:4]).unlink(missing_ok=True)


def _write_manifest(folder: Path, manifest: dict, *, external: bool = False) -> None:
    """Save the complete shard inventory under the manifest lock."""
    if external:
        from modellab.downloads.safefs import Folder
        with Folder.registered(folder) as local:
            local.write(sh.MANIFEST, json.dumps(manifest, indent=2).encode(), durable=True, strict=True)
    else:
        from modellab.downloads.safefs import write_json_atomic
        write_json_atomic(folder / sh.MANIFEST, manifest)


def _make(job: _Job, tokeniser, tokeniser_type: str, source: dict) -> None:
    """Encode the split into shards and record them: runs on its own thread for `job`'s waiters."""
    global encodes
    try:
        job.folder.mkdir(parents=True, exist_ok=True)
        encodes += 1
        started = time.monotonic()
        if tokeniser_type in ("bpe", "word"):
            # The child reads the text and reports its length; it is not held here as well.
            shards = _encode_in_child(job, tokeniser, source)
        else:
            # Read a piece at a time, so a large split is never held whole here.
            job.total = source["chars"]
            _publish(job)
            shards = _encode_here(job, tokeniser, iter_source(source))
        _record(job, shards)
        job.result = shards
        tokens = sum(shard["tokens"] for shard in shards)
        logger.info("Encoded %s into %d shards (%d tokens) in %.1f s", job.folder, len(shards), tokens, time.monotonic() - started)
    except BaseException as error:  # noqa: BLE001 - handed to every waiter, who raises it
        job.error = error
    finally:
        with _jobs_lock:
            _jobs.pop(job.key, None)
        job.finished.set()
