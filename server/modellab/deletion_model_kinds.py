"""Deleting the lab's model copies and the work made from them, one at a time.

Registered with `modellab.deletion` like every other kind (imported at the end of
`deletion_kinds.py`), so each is previewed with its files and bytes, confirmed with the
preview's token and removed under the shared lock:

- `gpt2-copy`: an admitted GPT-2 copy, `gpt2-assets/asset_<32 hex>/` (fine_tuning/gpt2_assets.py).
- `gpt2-preparation`: a GPT-2 preparation, `gpt2-preparations/<32 hex>/` (gpt2_preparation.py).
- `qwen-copy`: the verified Qwen copy, `chat-tuning-assets/<asset revision>/` (tuning/chat_assets.py).
  The chat lesson's prepared inputs beside it (`chat-tuning-assets/preparations/`) stay.
- `qwen-preparation`: an own-examples preparation, its record in `qwen-preparations/<id>/`
  and its job folder in `qwen-prepare-archive/<id>/` or `qwen-prepare-work/<id>/` (qwen_store.py).
- `qwen-training-run`: an own-examples training run, its record in `qwen-training-runs/<id>/`
  and its job folder, which holds the saves, in `qwen-train-archive/<id>/` or `qwen-train-work/<id>/`.

What uses each (`used_by`, read from the saved records; an unreadable record counts as a
user, so evidence is never removed on a guess):

- A GPT-2 copy: every GPT-2 preparation made from it (its `info.json` names the copy) and
  every GPT-2 run whose lineage names it (`config.gpt2_product.identity.asset_id`).
- A GPT-2 preparation: every GPT-2 run whose lineage names its revision
  (`identity.preparation_revision`).
- The Qwen copy: every chat lesson run (`config.chat_tuning_inputs.identity.asset_revision`)
  and every own-examples preparation and training run whose identity names it.
- An own-examples preparation: every own-examples training run whose record names it
  (`preparation_id`).
- An own-examples training run: nothing in the lab reads one but its own screen.

In use: while any of these could be reading the files, the preview says so and the
deletion is refused (`_model_work`). The custody lock (`_custody`) then makes that hold
for the removal itself: it takes the lab's one heavy model slot, the same reservation
every GPT-2 job, own-examples job, chat lesson run and queued training run needs
(`training/auxiliary.py`), which also checks that every earlier native job's child is
recorded as ended. Nothing that reads these folders can start while it is held.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError

_ASSET = re.compile(r"asset_[0-9a-f]{32}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# The operation id the custody lock reserves the model slot under; `_model_work` does not
# count this lab's own deletion reservation as work on the files.
_OWN = "deletion-custody-"
_RECORD_LIMIT = 1024 * 1024
# What this thread's deletion holds, so its own hold is not reported as work.
_HELD = threading.local()


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _plain_dir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def _read_json(path: Path) -> object:
    """A small JSON record, read without following a link; raises on anything else."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _RECORD_LIMIT:
        raise ValueError("not a plain record")
    return json.loads(path.read_text(encoding="utf-8"))


def _dig(value: object, *keys: str) -> object:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _children(root: Path, pattern: re.Pattern) -> list[Path]:
    if not _plain_dir(root):
        return []
    return [path for path in sorted(root.iterdir()) if pattern.fullmatch(path.name)]


def _runs_where(data_dir: Path, *keys: str, value: str) -> list[str]:
    """Saved runs whose config holds `value` at `keys`, in words; an unreadable record counts."""
    users = []
    for folder in _children(data_dir / "runs", re.compile(r"[^.].*")):
        path = folder / "config.json"
        if not path.exists() and not path.is_symlink():
            continue
        try:
            config = _dig(_read_json(path), "config")
        except (OSError, ValueError):
            users.append(f"run {folder.name} (its record could not be read)")
            continue
        if _dig(config, *keys) == value:
            users.append(f"run {folder.name}")
    return users


# ---------------------------------------------------------------- in use, and the custody lock


def _slot_taken(worker, *, scans: bool = True) -> bool:
    """Whether a run, a queued run or a model job other than this lab's deletion holds or
    waits for the training worker's slot; with `scans`, also whether any scan lease (a read
    of own Qwen examples) is held."""
    with worker._changed:
        own = worker._auxiliary is not None and str(worker._auxiliary.operation_id).startswith(_OWN)
        return (worker._run_id is not None or worker._starting is not None or bool(worker.store.queue())
                or (worker._auxiliary is not None and not own) or (scans and bool(worker._auxiliary_scans))
                or bool(worker._pending_custody))


def _model_work(state, item_id: str, *, scans: bool = True) -> str | None:
    """What could be reading a model copy or the work made from it now, or None."""
    worker = getattr(state, "worker", None)
    if worker is not None and _slot_taken(worker, scans=scans):
        return "A training run or another model job is using the lab's model slot"
    gpt2_jobs = getattr(state, "gpt2_jobs", None)
    if gpt2_jobs is not None and gpt2_jobs.active():
        return "A GPT-2 job is running"
    preparation = getattr(state, "qwen_preparation", None)
    if preparation is not None and (preparation.active() or (
            getattr(preparation, "training", None) is not None and preparation.active(preparation.training))):
        return "An own-examples preparation or training job is running"
    chat_assets = getattr(state, "chat_assets", None)
    chat_runs = getattr(state, "chat_runs", None)
    # This thread's own hold on the chat assets (`_chat_assets_held`) is not work on the copy.
    assets_busy = chat_assets is not None and chat_assets.busy() and not getattr(_HELD, "chat_assets", False)
    if assets_busy or (chat_runs is not None and chat_runs.busy):
        return "The chat lesson is working (checking the model, training or comparing)"
    lookup = getattr(state, "learn_lookup_runs", None)
    if lookup is not None and lookup.active() is not None:
        return "A learn-or-look-up comparison is running"
    return None


@contextmanager
def _custody(state, *extra):
    """Hold the lab's heavy model slot (and any feature lock in `extra`) while the
    listing is read again and the files are removed. Refused, with the slot's own
    reason, when a run or model job holds it or an earlier job's end is not recorded."""
    from modellab.training.auxiliary import operation

    with operation(state.worker, _OWN + uuid.uuid4().hex, lambda: False, heavy=True) as lease:
        try:
            with ExitStack() as held:
                for lock in extra:
                    held.enter_context(lock)
                yield
        finally:
            # This reservation starts no child, so there is nothing to wait for.
            lease.confirm_teardown()


# ---------------------------------------------------------------- GPT-2 copies


def _gpt2_copy_record(data_dir: Path, asset_id: str) -> dict:
    return _read_json(data_dir / "gpt2-assets" / asset_id / "receipt.json")


def current_gpt2_source_revision() -> str | None:
    """The identity of the GPT-2 code the lab has now (runtime/gpt2_product/source-hashes.json)."""
    from modellab.fine_tuning.gpt2_assets import digest
    from modellab.paths import REPOSITORY as root

    try:
        return digest(_read_json(root / "runtime" / "gpt2_product" / "source-hashes.json"))
    except (OSError, ValueError):
        return None


def gpt2_copy_is_older(record: object) -> bool:
    """Whether a copy's receipt names GPT-2 code other than the lab's current code, so it
    can no longer be opened (`GuardedExecutor.catalogue_ready`)."""
    made_by = _dig(record, "execution", "worker_source_revision")
    current = current_gpt2_source_revision()
    return isinstance(made_by, str) and current is not None and made_by != current


OLDER_COPY = ("This copy was made by other GPT-2 code than the lab has now, so it can no longer be opened. "
              "You can delete it here, then admit the model again.")


def _gpt2_copy_name(asset_id: str, record: object) -> str:
    source = _dig(record, "info", "source_id")
    words = f"GPT-2 copy {asset_id[6:18]}" + (f" of source {source}" if isinstance(source, str) else "")
    return words + (" (made by earlier code)" if gpt2_copy_is_older(record) else "")


def _gpt2_copy_users(data_dir: Path, asset_id: str) -> tuple[str, ...]:
    users = []
    for folder in _children(data_dir / "gpt2-preparations", _HEX32):
        try:
            named = _dig(_read_json(folder / "info.json"), "asset", "asset_id")
        except (OSError, ValueError):
            users.append(f"GPT-2 preparation {folder.name[:12]} (its record could not be read)")
            continue
        if named == asset_id:
            users.append(f"GPT-2 preparation {folder.name[:12]}")
    users += _runs_where(data_dir, "gpt2_product", "identity", "asset_id", value=asset_id)
    return tuple(users)


def _gpt2_copy_listing(state, asset_id: str) -> list[Item]:
    if not _ASSET.fullmatch(asset_id) or not _plain_dir(state.data_dir / "gpt2-assets" / asset_id):
        raise _unknown("GPT-2 copy", asset_id)
    try:
        record = _gpt2_copy_record(state.data_dir, asset_id)
    except (OSError, ValueError):
        record = None
    return [Item("GPT-2 copy", asset_id, _gpt2_copy_name(asset_id, record), ("gpt2-assets", asset_id),
                 used_by=_gpt2_copy_users(state.data_dir, asset_id))]


def _gpt2_copy_lock(state, asset_id: str):
    assets = getattr(state, "gpt2_assets", None)
    return _custody(state, *([assets._lock] if assets is not None else []))


def _gpt2_copy_removed(state, items: list[Item]) -> None:
    assets = getattr(state, "gpt2_assets", None)
    if assets is not None:
        for item in items:
            assets.forget(item.id)


def _catalogue(state, listing, ids, notes=lambda item_id: None) -> list[dict]:
    from modellab import deletion

    rows = []
    for item_id in ids:
        try:
            # Every item one deletion removes (a record and its job folder), measured now.
            items = [found for item in listing(state, item_id) if (found := deletion.measure(state.data_dir, item)) is not None]
        except LabError:
            continue
        if items:
            first = items[0]
            row = {"id": first.id, "name": first.name, "bytes": sum(item.bytes for item in items),
                   "used_by": list(dict.fromkeys(user for item in items for user in item.used_by))}
            if (note := notes(item_id)) is not None:
                row["note"] = note
            rows.append(row)
    return rows


def _older_note(state, asset_id: str) -> str | None:
    try:
        return OLDER_COPY if gpt2_copy_is_older(_gpt2_copy_record(state.data_dir, asset_id)) else None
    except (OSError, ValueError):
        return None


def _gpt2_copy_catalogue(state) -> list[dict]:
    ids = [path.name for path in _children(state.data_dir / "gpt2-assets", _ASSET)]
    return _catalogue(state, _gpt2_copy_listing, ids, lambda asset_id: _older_note(state, asset_id))


register(Kind("gpt2-copy", "GPT-2 copy", _gpt2_copy_listing, working=_model_work, lock=_gpt2_copy_lock,
              catalogue=_gpt2_copy_catalogue, removed=_gpt2_copy_removed, staging=(("gpt2-assets",),)))


# ---------------------------------------------------------------- GPT-2 preparations


def _gpt2_preparation_listing(state, preparation_id: str) -> list[Item]:
    folder = state.data_dir / "gpt2-preparations" / preparation_id
    if not _HEX32.fullmatch(preparation_id) or not _plain_dir(folder):
        raise _unknown("GPT-2 preparation", preparation_id)
    try:
        marker = _read_json(folder / "info.json")
        revision, dataset = _dig(marker, "revision"), _dig(marker, "dataset_id")
    except (OSError, ValueError):
        revision = dataset = None
    name = f"GPT-2 preparation {preparation_id[:12]}" + (f" of dataset {dataset}" if isinstance(dataset, str) else "")
    if isinstance(revision, str):
        users = tuple(_runs_where(state.data_dir, "gpt2_product", "identity", "preparation_revision", value=revision))
    else:
        # Without its revision no run can be ruled out, so the record is kept.
        users = ("its own record, which could not be read (so the runs made from it cannot be ruled out)",)
    return [Item("GPT-2 preparation", preparation_id, name, ("gpt2-preparations", preparation_id), used_by=users)]


def _gpt2_preparation_lock(state, preparation_id: str):
    # Preparations are published under the storage transfer lock (gpt2_preparation.py).
    from modellab.storage import transfer_lock

    return _custody(state, transfer_lock)


def _gpt2_preparation_catalogue(state) -> list[dict]:
    ids = [path.name for path in _children(state.data_dir / "gpt2-preparations", _HEX32)]
    return _catalogue(state, _gpt2_preparation_listing, ids)


register(Kind("gpt2-preparation", "GPT-2 preparation", _gpt2_preparation_listing, working=_model_work,
              lock=_gpt2_preparation_lock, catalogue=_gpt2_preparation_catalogue, staging=(("gpt2-preparations",),)))


# ---------------------------------------------------------------- the Qwen copy


def _own_records(data_dir: Path, root: str) -> list[tuple[str, object]]:
    """(id, record or None if unreadable) of every own-examples record in `root`."""
    found = []
    for folder in _children(data_dir / root, _UUID):
        try:
            found.append((folder.name, _read_json(folder / "preparation.json")))
        except (OSError, ValueError):
            found.append((folder.name, None))
    return found


def _qwen_copy_users(data_dir: Path, revision: str) -> tuple[str, ...]:
    users = _runs_where(data_dir, "chat_tuning_inputs", "identity", "asset_revision", value=revision)
    for root, words in (("qwen-preparations", "own-examples preparation"), ("qwen-training-runs", "own-examples training run")):
        for record_id, record in _own_records(data_dir, root):
            if record is None:
                users.append(f"{words} {record_id[:8]} (its record could not be read)")
            elif _dig(record, "identity", "asset_revision") == revision:
                users.append(f"{words} {record_id[:8]}")
    for record_id, record in _own_records(data_dir, "qwen-evaluations"):
        if record is None:
            users.append(f"own-examples comparison {record_id[:8]} (its record could not be read)")
        elif _dig(record, "run_identity", "asset_revision") == revision:
            users.append(f"own-examples comparison {record_id[:8]}")
    return tuple(users)


def _qwen_copy_listing(state, revision: str) -> list[Item]:
    from modellab.tuning.chat_assets import COLLECTION
    from modellab.tuning.chat_lesson_contract import ASSET_REVISION

    if revision != ASSET_REVISION or not _plain_dir(state.data_dir / COLLECTION / revision):
        raise _unknown("Qwen copy", revision)
    return [Item("Qwen copy", revision, f"Qwen3-0.6B copy {revision[:12]}", (COLLECTION, revision),
                 used_by=_qwen_copy_users(state.data_dir, revision))]


@contextmanager
def _chat_assets_held(state):
    assets = getattr(state, "chat_assets", None)
    if assets is None:
        yield
        return
    # Refuses at once (chat_assets_busy) while the copy is being checked or prepared from.
    with assets._operation():
        _HELD.chat_assets = True
        try:
            yield
        finally:
            _HELD.chat_assets = False


def _qwen_copy_lock(state, revision: str):
    return _custody(state, _chat_assets_held(state))


def _qwen_copy_catalogue(state) -> list[dict]:
    from modellab.tuning.chat_lesson_contract import ASSET_REVISION

    return _catalogue(state, _qwen_copy_listing, [ASSET_REVISION])


register(Kind("qwen-copy", "Qwen copy", _qwen_copy_listing, working=_model_work, lock=_qwen_copy_lock,
              catalogue=_qwen_copy_catalogue, staging=(("chat-tuning-assets",),)))


# ---------------------------------------------------------------- own-examples preparations and training runs


def _job_folder(data_dir: Path, roots: tuple[str, ...], operation_id: str) -> list[tuple[str, str]]:
    return [(root, operation_id) for root in roots
            if (data_dir / root / operation_id).exists() or (data_dir / root / operation_id).is_symlink()]


def _own_listing(state, operation_id: str, *, root: str, ledgers: tuple[str, ...], noun: str, users) -> list[Item]:
    if not _UUID.fullmatch(operation_id) or not _plain_dir(state.data_dir / root / operation_id):
        raise _unknown(noun, operation_id)
    try:
        record = _read_json(state.data_dir / root / operation_id / "preparation.json")
    except (OSError, ValueError):
        record = None
    name = f"{noun[0].upper()}{noun[1:]} {operation_id[:8]}" + ("" if record is not None else " (its record could not be read)")
    # The record goes first, so a removal cut short never leaves it listed without its job folder.
    items = [Item(noun, operation_id, name, (root, operation_id), used_by=users(state.data_dir, operation_id))]
    items += [Item(noun, operation_id, f"Job folder of {name[0].lower()}{name[1:]}", place)
              for place in _job_folder(state.data_dir, ledgers, operation_id)]
    return items


def _preparation_users(data_dir: Path, operation_id: str) -> tuple[str, ...]:
    users = []
    for run_id, record in _own_records(data_dir, "qwen-training-runs"):
        if record is None:
            users.append(f"own-examples training run {run_id[:8]} (its record could not be read)")
        elif _dig(record, "preparation_id") == operation_id:
            users.append(f"own-examples training run {run_id[:8]}")
    for evaluation_id, record in _own_records(data_dir, "qwen-evaluations"):
        if record is None:
            users.append(f"own-examples comparison {evaluation_id[:8]} (its record could not be read)")
        elif _dig(record, "preparation_id") == operation_id:
            users.append(f"own-examples comparison {evaluation_id[:8]}")
    return tuple(users)


def _training_users(data_dir: Path, operation_id: str) -> tuple[str, ...]:
    users = []
    for evaluation_id, record in _own_records(data_dir, "qwen-evaluations"):
        if record is None:
            users.append(f"own-examples comparison {evaluation_id[:8]} (its record could not be read)")
        elif _dig(record, "training_run_id") == operation_id:
            users.append(f"own-examples comparison {evaluation_id[:8]}")
    return tuple(users)


def _qwen_preparation_listing(state, operation_id: str) -> list[Item]:
    from modellab.fine_tuning.qwen_store import PREPARATIONS

    return _own_listing(state, operation_id, root=PREPARATIONS.root, ledgers=PREPARATIONS.ledgers,
                        noun="own-examples preparation", users=_preparation_users)


def _qwen_training_listing(state, operation_id: str) -> list[Item]:
    from modellab.fine_tuning.qwen_store import TRAINING

    return _own_listing(state, operation_id, root=TRAINING.root, ledgers=TRAINING.ledgers,
                        noun="own-examples training run", users=_training_users)


def _qwen_evaluation_listing(state, operation_id: str) -> list[Item]:
    from modellab.fine_tuning.qwen_evaluation import EVALUATIONS

    return _own_listing(state, operation_id, root=EVALUATIONS.root, ledgers=EVALUATIONS.ledgers,
                        noun="own-examples comparison", users=lambda data_dir, operation_id: ())


def _own_lock(state, operation_id: str):
    return _custody(state)


def _own_catalogue(listing, root: str):
    def catalogue(state) -> list[dict]:
        ids = [path.name for path in _children(state.data_dir / root, _UUID)]
        return _catalogue(state, listing, ids)
    return catalogue


register(Kind("qwen-preparation", "own-examples preparation", _qwen_preparation_listing, working=_model_work,
              lock=_own_lock, catalogue=_own_catalogue(_qwen_preparation_listing, "qwen-preparations"),
              staging=(("qwen-preparations",), ("qwen-prepare-archive",), ("qwen-prepare-work",))))
register(Kind("qwen-training-run", "own-examples training run", _qwen_training_listing, working=_model_work,
              lock=_own_lock, catalogue=_own_catalogue(_qwen_training_listing, "qwen-training-runs"),
              staging=(("qwen-training-runs",), ("qwen-train-archive",), ("qwen-train-work",))))
register(Kind("qwen-evaluation", "own-examples comparison", _qwen_evaluation_listing, working=_model_work,
              lock=_own_lock, catalogue=_own_catalogue(_qwen_evaluation_listing, "qwen-evaluations"),
              staging=(("qwen-evaluations",), ("qwen-evaluate-archive",), ("qwen-evaluate-work",))))


# ---------------------------------------------------------------- one own example set
# qwen-examples/examples_<32 hex>/ (fine_tuning/qwen_data.py): the uploaded bytes, the
# checked rows, the manifest and the permission record of one import. Its users are the
# own-examples preparations, training runs and comparisons whose identity names the set's
# revision (`identity.examples_revision`, qwen_store.BOUND); an unreadable record counts, and
# while the set's own manifest cannot be read every own-examples record counts, since none
# can be ruled out.
#
# In use: reading the examples (a template, a preparation, training or a comparison, and the
# Qwen page's own reads) counts the set as read (`qwen_data.reading`) from when it opens the
# files until it ends; the custody lock adds `qwen_data.DATA_LOCK`, under which every read opens
# the files and every import, listing and permission change works. So a read of this set
# that started first makes the deletion refuse, one that starts during the removal waits for
# the lock and then finds the set gone, and a read of another set does not refuse it
# (test_deletion_qwen_examples.py; before lab-cr4 any scan lease refused every set).

_EXAMPLES = re.compile(r"examples_[0-9a-f]{32}")


def _example_manifest(data_dir: Path, examples_id: str) -> dict | None:
    try:
        manifest = _read_json(data_dir / "qwen-examples" / examples_id / "manifest.json")
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) and isinstance(manifest.get("revision"), str) else None


def _example_users(data_dir: Path, revision: str | None) -> tuple[str, ...]:
    users = []
    for root, words in (("qwen-preparations", "own-examples preparation"), ("qwen-training-runs", "own-examples training run"),
                        ("qwen-evaluations", "own-examples comparison")):
        for record_id, record in _own_records(data_dir, root):
            if record is None:
                users.append(f"{words} {record_id[:8]} (its record could not be read)")
            elif revision is None:
                users.append(f"{words} {record_id[:8]} (this set's manifest could not be read, so it cannot be ruled out)")
            elif _dig(record, "identity", "examples_revision") == revision:
                users.append(f"{words} {record_id[:8]}")
    return tuple(users)


def _example_set_listing(state, examples_id: str) -> list[Item]:
    if not _EXAMPLES.fullmatch(examples_id) or not _plain_dir(state.data_dir / "qwen-examples" / examples_id):
        raise _unknown("own example set", examples_id)
    manifest = _example_manifest(state.data_dir, examples_id)
    if manifest is None:
        name = f"Own example set {examples_id[9:21]} (its manifest could not be read)"
    else:
        total = manifest.get("total")
        size = f" ({total:,} {'row' if total == 1 else 'rows'})" if type(total) is int else ""
        name = f"Own example set “{manifest.get('display_name') or 'Private examples'}”{size}"
    users = _example_users(state.data_dir, None if manifest is None else manifest["revision"])
    return [Item("own example set", examples_id, name, ("qwen-examples", examples_id), used_by=users)]


def _example_set_lock(state, examples_id: str):
    from modellab.fine_tuning import qwen_data

    return _custody(state, qwen_data.DATA_LOCK)


def _example_set_catalogue(state) -> list[dict]:
    ids = [path.name for path in _children(state.data_dir / "qwen-examples", _EXAMPLES)]
    return _catalogue(state, _example_set_listing, ids)


def _example_set_work(state, examples_id: str) -> str | None:
    from modellab.fine_tuning import qwen_data

    if qwen_data.reading(examples_id):
        return "This set's examples are being read"
    # Other scan leases read other sets, list them or change a permission under the lock.
    return _model_work(state, examples_id, scans=False)


register(Kind("qwen-example-set", "own example set", _example_set_listing, working=_example_set_work, lock=_example_set_lock,
              catalogue=_example_set_catalogue, staging=(("qwen-examples",),)))


# ---------------------------------------------------------------- the Hub lesson's downloads
# hub-models/clipseg-rd64-refined-999e0328/ (CLIPSeg's 8 files and their receipt) and
# hub-models/examples/ (the example picture and its receipt), published read-only by
# hub_lesson/assets.py. Nothing saved names them, so nothing blocks their removal but work:
# a run holds the model slot while it reads them (`_model_work`, and `_custody` takes the
# slot), and the lesson's own download holds its locks while it publishes (`HubAssets.held`).
# The folders are 0500, so the removal makes each writable before renaming it away.


def _hub_names() -> dict[str, str]:
    from modellab.hub_lesson.assets import EXAMPLES, model_folder_name
    from modellab.hub_lesson.catalogue import manifest

    picture = manifest().picture
    return {model_folder_name(): f"CLIPSeg model files ({model_folder_name()})",
            EXAMPLES: f"Example picture: “{picture.title}” by {picture.author} ({picture.licence})"}


def _hub_listing(state, item_id: str) -> list[Item]:
    from modellab.hub_lesson.assets import COLLECTION

    names = _hub_names()
    if item_id not in names or not _plain_dir(state.data_dir / COLLECTION / item_id):
        raise _unknown("Hub lesson download", item_id)
    return [Item("Hub lesson download", item_id, names[item_id], (COLLECTION, item_id))]


def _hub_work(state, item_id: str) -> str | None:
    hub = getattr(state, "hub_assets", None)
    if hub is not None and hub.busy() and not hub.held_here():
        return "Use a model from the Hub is downloading or checking its files"
    return _model_work(state, item_id)


def _hub_lock(state, item_id: str):
    hub = getattr(state, "hub_assets", None)
    return _custody(state, *([hub.held()] if hub is not None else []))


def _hub_delete(state, item_id: str, items: list[Item]) -> None:
    from modellab import deletion
    from modellab.hub_lesson.assets import make_removable

    make_removable(state.data_dir)
    deletion.remove(state.data_dir, items)


def _hub_catalogue(state) -> list[dict]:
    from modellab.hub_lesson.assets import COLLECTION

    present = [name for name in _hub_names() if _plain_dir(state.data_dir / COLLECTION / name)]
    return _catalogue(state, _hub_listing, present)


register(Kind("hub-lesson-download", "Hub lesson download", _hub_listing, working=_hub_work, lock=_hub_lock,
              catalogue=_hub_catalogue, delete=_hub_delete, staging=(("hub-models",),)))
