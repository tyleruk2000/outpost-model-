"""A location's token data, with a small local identity record for reconnecting."""
import json
import re
import stat
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError


_WIDTH = {"uint16": 2, "uint32": 4}


def unavailable():
    return LabError("token_files_unavailable", "The saved token files are missing or have changed.",
                    "Reconnect the original location or choose another token location for a new run.", 409)


def prepare(data_dir, dataset_id, tokeniser_id, location_id, *, existing_only=False, held_dataset=None):
    """Create a placement only once. The local record pins the exact external directory."""
    from modellab.locations import location_root, owned_folder, transfer_lock

    with transfer_lock, location_root(data_dir, location_id), ExitStack() as stack:
        context = nullcontext(held_dataset) if held_dataset is not None else Folder.registered(Path(data_dir).resolve() / "datasets" / dataset_id)
        dataset = stack.enter_context(context)
        parts = ("token-locations", location_id, tokeniser_id)
        spec = {"data_dir": str(data_dir), "dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "location_id": location_id}
        try:
            if held_dataset is None:
                root = stack.enter_context(Folder.registered(dataset.path.joinpath(*parts)))
            else:
                root = dataset
                for part in parts:
                    root = stack.enter_context(root.folder(part))
        except FileNotFoundError:
            if existing_only:
                raise unavailable() from None
            # A refusal on a new drive must not leave an apparent local placement.
            parent = stack.enter_context(owned_folder(data_dir, location_id, "tokens", dataset_id, create=True))
            try:
                parent.mkdir(tokeniser_id)
            except FileExistsError as error:
                raise unavailable() from error
            except OSError as error:
                raise LabError("location_write_failed", "Could not create the token folder on the selected drive.",
                               "Choose a writable location with free space.", 409) from error
            external = stack.enter_context(parent.folder(tokeniser_id))
            node = external.stat()
            identity = [node.st_dev, node.st_ino]
            parent.fsync(strict=True)
            root = dataset
            for part in parts:
                root = stack.enter_context(root.folder(part, create=True))
            root.write("placement.json", json.dumps(identity).encode(), durable=True, strict=True)
        else:
            raw = root.read("placement.json")
            if raw is None:
                raise unavailable()  # a known placement lost its receipt
            identity = json.loads(raw)
        spec["identity"] = identity
        with opened(spec):
            return root.path, spec


@contextmanager
def opened(spec):
    """Open the previously selected token directory by its registered location and identity."""
    from modellab.locations import owned_folder

    try:
        with owned_folder(spec["data_dir"], spec["location_id"], "tokens", spec["dataset_id"], spec["tokeniser_id"]) as folder:
            node = folder.stat()
            if [node.st_dev, node.st_ino] != spec["identity"]:
                raise unavailable()
            yield folder
    except OSError as error:
        raise unavailable() from error


def validate_shards(split, rows, *, total=None, dtype=None, folder=None, expected_chars=None):
    """Check an ordered split inventory and, when accessible, its exact files and byte sizes."""
    if split not in ("train", "validation") or not isinstance(rows, list):
        raise unavailable()
    names = set()
    tokens = end = 0
    width = _WIDTH.get(dtype)
    if dtype is not None and width is None:
        raise unavailable()
    for index, row in enumerate(rows):
        name = f"{split}-{index:05d}.bin"
        if (not isinstance(row, dict) or row.get("file") != name or type(row.get("tokens")) is not int
                or row["tokens"] <= 0 or type(row.get("end_char")) is not int or row["end_char"] <= end
                or not isinstance(row.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", row["sha256"])):
            raise unavailable()
        names.add(name)
        tokens += row["tokens"]
        end = row["end_char"]
        if folder is not None:
            node = folder.lstat(name)
            if (node is None or not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or version(node) != row.get("identity")
                    or width is not None and node.st_size != width * row["tokens"]):
                raise unavailable()
    if total is not None and (type(total) is not int or total != tokens):
        raise unavailable()
    if expected_chars is not None and end != expected_chars:
        raise unavailable()
    if folder is not None:
        published = {name for name in folder.names() if re.fullmatch(rf"{split}-[0-9]+\.bin", name)}
        if published != names:
            raise unavailable()


def check_split(split, entry, dtype, folder=None, *, expected_chars=None):
    """Validate a completed entry using its own saved total and, optionally, the dataset length."""
    if not isinstance(entry, dict) or type(entry.get("tokens")) is not int or dtype not in _WIDTH:
        raise unavailable()
    validate_shards(split, entry.get("shards"), total=entry["tokens"], dtype=dtype, folder=folder, expected_chars=expected_chars)


def split_inventory(data_dir, dataset_id, tokeniser_id, location_id, split):
    """Read an existing placement for an estimate. Never create a directory or an encoding."""
    from modellab.locations import location_root

    with location_root(data_dir, location_id):
        # IDs of the dataset and tokeniser have already been validated by their stores.
        path = Path(data_dir).resolve() / "datasets" / dataset_id / "token-locations" / location_id / tokeniser_id
        try:
            with Folder.registered(path) as local:
                identity = local.read("placement.json")
                saved = local.read("manifest.json")
        except FileNotFoundError:
            return None
        if identity is None or saved is None:
            return None
        manifest = json.loads(saved)
        spec = {"data_dir": data_dir, "dataset_id": dataset_id, "tokeniser_id": tokeniser_id,
                "location_id": location_id, "identity": json.loads(identity)}
        if (manifest.get("location_id") != location_id or manifest.get("dataset_id") != dataset_id
                or manifest.get("tokeniser", {}).get("id") != tokeniser_id):
            raise unavailable()
        entry = manifest.get("splits", {}).get(split)
        with opened(spec) as placed:
            if entry is not None:
                check_split(split, entry, manifest["tokeniser"]["dtype"], placed)
        return entry


def placements(data_dir, dataset_id):
    """Read the local list of placements, including those whose drive is disconnected."""
    base = Path(data_dir).resolve() / "datasets" / dataset_id
    with ExitStack() as stack:
        dataset = stack.enter_context(Folder.registered(base))
        if dataset.lstat("token-locations") is None:
            return
        locations = stack.enter_context(dataset.folder("token-locations"))
        for location_id in locations.names():
            if not re.fullmatch(r"[a-f0-9]{32}", location_id):
                continue
            with locations.folder(location_id) as location:
                for tid in location.names():
                    if not re.fullmatch(r"[a-f0-9]{12}", tid):
                        continue
                    with location.folder(tid) as local:
                        raw = local.read("placement.json")
                        if raw is None:
                            raise unavailable()
                        yield local, {"data_dir": str(data_dir), "location_id": location_id, "dataset_id": dataset_id,
                                      "tokeniser_id": tid, "identity": json.loads(raw)}


def version(node):
    return [node.st_dev, node.st_ino, node.st_mtime_ns, node.st_ctime_ns] if node else None


def clear_partial(local, spec, split):
    """Remove only this writer's own interrupted and unpublished temporary file."""
    receipt = f".{split}.partial.json"
    raw = local.read(receipt)
    if raw is None:
        return
    partial = json.loads(raw)
    name = partial["name"]
    if not re.fullmatch(rf"\.{split}-[0-9]+\.bin\.[a-f0-9]{{32}}\.tmp", name):
        raise unavailable()
    with opened(spec) as folder:
        node = folder.lstat(name)
        if node is not None:
            if [node.st_dev, node.st_ino] != partial["identity"]:
                raise unavailable()
            folder.unlink(name)
            folder.fsync(strict=True)
    local.unlink(receipt)


def restore_publication(local, spec, split, made_from=None):
    """Finish a shard rename interrupted between writing the bytes and recording progress."""
    pending_name = f".{split}.pending.json"
    raw = local.read(pending_name)
    if raw is None:
        return
    pending = json.loads(raw)
    record = pending["progress"]
    if made_from is not None and record["made_from"] != made_from:
        raise unavailable()
    shard = record["shards"][-1]
    validate_shards(split, record["shards"])
    name = f"{split}-{len(record['shards']) - 1:05d}.bin"
    temp = pending["temporary"]
    if not isinstance(temp, str) or not re.fullmatch(rf"\.{re.escape(name)}\.[a-f0-9]{{32}}\.tmp", temp):
        raise unavailable()
    with opened(spec) as folder:
        found = folder.lstat(name)
        if found is None:
            node = folder.lstat(temp)
            if version(node) != pending["identity"]:
                raise unavailable()
            folder.rename_exclusive(temp, folder, name)
            found = folder.lstat(name)
        if found is None or version(found)[:3] != pending["identity"][:3]:
            raise unavailable()
        shard["identity"] = version(found)
        folder.fsync(strict=True)
    local.write(f".{split}.progress.json", json.dumps(record).encode(), durable=True, strict=True)
    local.unlink(pending_name)


def _deletion_inventory(local, external, spec):
    """Reconcile interrupted publications; require a complete account of every reserved shard name."""
    manifest = json.loads(local.read("manifest.json") or b"{}")
    if manifest and (manifest.get("dataset_id") != spec["dataset_id"] or manifest.get("location_id") != spec["location_id"]
                     or manifest.get("tokeniser", {}).get("id") != spec["tokeniser_id"]):
        raise unavailable()
    entries = {}
    expected_sizes = {}
    for split in ("train", "validation"):
        restore_publication(local, spec, split)
        clear_partial(local, spec, split)
        progress = json.loads(local.read(f".{split}.progress.json") or b"{}")
        complete = manifest.get("splits", {}).get(split)
        dtype = manifest.get("tokeniser", {}).get("dtype") or progress.get("dtype") or progress.get("made_from", {}).get("tokeniser", {}).get("dtype")
        if progress.get("dtype", dtype) != dtype:
            raise unavailable()
        if complete is not None:
            check_split(split, complete, dtype)
            rows = complete["shards"]
            if progress and progress.get("shards") != rows:
                raise unavailable()
        else:
            rows = progress.get("shards", [])
            validate_shards(split, rows, dtype=dtype)
        for row in rows:
            entries[row["file"]] = row
            if dtype is not None:
                expected_sizes[row["file"]] = row["tokens"] * _WIDTH[dtype]
    saved = local.read("deleting-shards.json")
    versions = {name: row["identity"] for name, row in entries.items()}
    if saved is not None and json.loads(saved) != versions:
        raise unavailable()
    for name in external.names():
        if re.fullmatch(r"(train|validation)-[0-9]+\.bin", name) and name not in versions:
            raise unavailable()
        if re.fullmatch(r"\.(train|validation)-[0-9]+\.bin\.[a-f0-9]{32}\.tmp", name):
            raise unavailable()  # an unrecorded temporary file must remain attributable
    for name, identity in versions.items():
        node = external.lstat(name)
        if node is None and saved is not None:
            continue  # this authorised deletion already completed part of its work
        if (node is None or not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or version(node) != identity
                or name in expected_sizes and node.st_size != expected_sizes[name]):
            raise unavailable()
    return versions


def remove_dataset_files(data_dir, dataset_id):
    """Settle interrupted encodes, then remove recorded shard versions under a retryable local receipt."""
    from modellab.storage import transfer_lock

    with transfer_lock, ExitStack() as stack:
        targets = []
        for local, spec in placements(data_dir, dataset_id):
            directory = stack.enter_context(opened(spec))
            # The placement iterator closes its local descriptor as it advances.
            catalogue = stack.enter_context(Folder.registered(local.path))
            try:
                versions = _deletion_inventory(catalogue, directory, spec)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                raise unavailable() from exc
            targets.append((catalogue, directory, versions))
        for catalogue, directory, versions in targets:
            catalogue.write("deleting-shards.json", json.dumps(versions).encode(), durable=True, strict=True)
            for name, identity in versions.items():
                node = directory.lstat(name)
                if node is not None:
                    if version(node) != identity:
                        raise unavailable()
                    directory.unlink(name)
            directory.fsync(strict=True)
