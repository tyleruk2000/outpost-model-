"""Export an adapter the lab trained as exactly the two files Workers AI's recorded rules ask
for, checked before and after writing (lab-4gh.10, phase 2). Local only: nothing here
connects out.

**What is written.** `<data>/remote-run/exports/<id>/files/` holds `adapter_config.json`
and `adapter_model.safetensors` and nothing else, so that folder is what a person would
upload; the export's own report, `export.json`, is beside it in `<id>/`. The tensor names,
number type and config come from `peft_format.py`, the one place that decides them.

**Checked before writing:** the base is an accepted base and gives an allowed `model_type`,
the rank is within the recorded limit and every tensor's shape agrees with it, each adapted
layer has both halves, the values fit float16, the worked-out file sizes are under the
recorded limit, the two names are the recorded names, and the exports folder has room
(`MAX_EXPORTS`, `MAX_EXPORT_BYTES`). Anything that fails refuses the export and nothing is
written. **Checked after writing**, from the files read back: exactly the two names, each
under the limit, the safetensors file parses and holds exactly the expected tensors in
float16 whose bytes are the float16 rounding of the lab's own, the config is what was
planned, and the round trip (`roundtrip.py`) holds.

**Never half-made, never overwriting.** Everything is written into a hidden
`.staging-<id>` folder; only when every check has passed is it renamed to `<id>` with an
exclusive rename, which refuses to replace anything. A crash leaves only the hidden folder,
which is never listed and is removed before the next export. Every file is reached through
`downloads/safefs.py` (no link is followed).
"""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
import secrets
import threading

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

from . import peft_format
from .rules import Rules

ROOT = ("remote-run", "exports")
FILES = "files"
REPORT = "export.json"
ID = re.compile(r"[0-9a-f]{32}")
STAGING = re.compile(r"\.staging-[0-9a-f]{32}")
# Bounds on the exports folder: how many, and their bytes together. A Mistral adapter of
# the design's recipe is 6,815,744 bytes of numbers (worked out), so these leave room for
# many; one near Cloudflare's 300,000,000-byte limit still fits three times over.
MAX_EXPORTS = 20
MAX_EXPORT_BYTES = 1_000_000_000
MAX_REPORT_BYTES = 1024 * 1024
# The lab's float32 numbers read in: twice the largest float16 file the rules allow, a
# bound on what one export holds in memory.
MAX_SOURCE_BYTES = 600_000_000
REPORT_VERSION = 1
# The two files written, by the names the recorded rules require (checked against them).
NAMES = ("adapter_config.json", "adapter_model.safetensors")

# Held by an export while it writes, and by a deletion while it removes one; `_ACTIVE` says
# an export (not a deletion) holds it.
_WRITING = threading.Lock()
_ACTIVE = threading.Event()


@dataclass(frozen=True)
class LabAdapter:
    """One saved adapter, as the lab trained it: float32 tensors under the lab's names
    (`peft_format.LAB_NAME`), with the recipe that made it."""

    source: dict                    # kind, id, step and the saved file's SHA-256
    base: str                       # the base model's name as the lab shows it
    base_repository: str | None
    rank: int
    alpha: int | float
    dropout: float
    target_modules: tuple[str, ...]
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]]


def read_lab_save(raw: bytes) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """The adapter tensors of a saved step in the lab's own format (`adapter.<name>`, as
    `tuning/chat_saved.py` reads them); the optimiser's state and the random-number state
    beside them are left. Refuses a file whose adapter tensors are not float32."""
    tensors, _ = peft_format.read_safetensors(raw)
    found = {}
    for name, (dtype, shape, data) in tensors.items():
        if not name.startswith("adapter."):
            continue
        if dtype != "F32":
            raise ValueError(f"{name} is {dtype}, not F32")
        found[name.removeprefix("adapter.")] = (dtype, shape, data)
    if not found:
        raise ValueError("the file holds no adapter tensors")
    return found


def _check(id_, label, value, outcome, rule, facts=(), detail=""):
    return dict(id=id_, label=label, value=value, outcome=outcome, rule=rule, facts=list(facts), detail=detail)


def _bytes(n: int) -> str:
    return f"{n:,} bytes"


def _layers(tensors) -> tuple[dict, list[str]]:
    """Group lab tensors by (layer, module); returns the groups and any names that do not fit."""
    groups, strangers = {}, []
    for name in tensors:
        found = peft_format.LAB_NAME.fullmatch(name)
        if found is None:
            strangers.append(name)
            continue
        groups.setdefault((int(found[1]), found[3]), {})[found[4]] = name
    return groups, strangers


def plan_files(adapter: LabAdapter, rules: Rules):
    """The two files' contents if every check passes, and the checks made before writing."""
    checks = []
    accepted = rules.accepted(adapter.base_repository)
    checks.append(_check("base", "Accepted base", adapter.base if accepted is None else
                         f"{adapter.base}, served as {accepted['model_id']}",
                         "fail" if accepted is None else "pass",
                         f"One of the {len(rules.accepted_bases)} Workers AI models whose page shows LoRA: Yes",
                         ["lora_models"], "" if accepted else
                         f"Workers AI does not offer {adapter.base}, so it cannot apply an adapter trained on it."))
    model_type = accepted["model_type"] if accepted else None
    checks.append(_check("model_type", "model_type in adapter_config.json", model_type or "none for this base",
                         "pass" if model_type in rules.model_types else "fail",
                         f"One of {', '.join(rules.model_types)}", ["lora_model_type", "lora_config_example"]))
    rank_ok = type(adapter.rank) is int and 1 <= adapter.rank <= rules.max_rank
    checks.append(_check("rank", "Rank", str(adapter.rank), "pass" if rank_ok else "fail",
                         f"Up to {rules.max_rank}", ["lora_rank", "lora_rank_changelog"]))
    groups, strangers = _layers(adapter.tensors)
    modules = sorted({module for _, module in groups})
    layer_ids = sorted({layer for layer, _ in groups})
    shapes_ok = bool(groups) and not strangers and modules == sorted(adapter.target_modules) \
        and layer_ids == list(range(len(layer_ids))) and len(groups) == len(layer_ids) * len(modules) \
        and sum(len(data) for _, _, data in adapter.tensors.values()) <= MAX_SOURCE_BYTES
    for (layer, module), halves in groups.items():
        if set(halves) != {"A", "B"}:
            shapes_ok = False
            continue
        a, b = adapter.tensors[halves["A"]], adapter.tensors[halves["B"]]
        if a[0] != "F32" or b[0] != "F32" or len(a[1]) != 2 or len(b[1]) != 2 \
                or a[1][0] != adapter.rank or b[1][1] != adapter.rank or min(a[1] + b[1]) <= 0:
            shapes_ok = False
    checks.append(_check("tensors", "Adapter tensors",
                         f"{len(adapter.tensors)} tensors: {len(layer_ids)} layers × {', '.join(modules) or 'no modules'} × A and B",
                         "pass" if shapes_ok else "fail",
                         "Every adapted layer has A (rank × inputs) and B (outputs × rank), in float32, for exactly the recipe's modules",
                         detail="" if not strangers else f"Not an adapter tensor the lab writes: {', '.join(sorted(strangers)[:3])}"))
    converted, values_ok = {}, shapes_ok
    if shapes_ok:
        for name, (_, shape, data) in adapter.tensors.items():
            try:
                converted[peft_format.exported_name(name)] = (peft_format.NUMBER_TYPE, shape,
                                                              peft_format.float32_to_float16(data))
            except ValueError:
                values_ok = False
                break
    checks.append(_check("values", "Values in float16", "every value finite and within ±65,504" if values_ok else
                         "a value is not finite or does not fit float16" if shapes_ok else "not checked: the tensors are wrong",
                         "pass" if values_ok else "fail" if shapes_ok else "not_checked",
                         "Each number must be representable in float16"))
    model_file = peft_format.write_safetensors(converted, peft_format.METADATA) if values_ok else b""
    config = peft_format.adapter_config(base_repository=adapter.base_repository or "", model_type=model_type or "",
                                        rank=adapter.rank, alpha=adapter.alpha, dropout=adapter.dropout,
                                        target_modules=list(adapter.target_modules))
    config_file = peft_format.config_bytes(config)
    limit = rules.max_file_bytes_exclusive
    size_ok = values_ok and len(model_file) < limit and len(config_file) < limit
    checks.append(_check("size", "File size", f"{_bytes(len(model_file))} and {_bytes(len(config_file))}" if values_ok
                         else "not worked out: an earlier check failed",
                         "pass" if size_ok else "fail" if values_ok else "not_checked",
                         f"Each file under {_bytes(limit)}", ["lora_file_size"],
                         "Worked out from the bytes to be written, header included."))
    checks.append(_check("file_names", "File names", ", ".join(NAMES),
                         "pass" if tuple(sorted(rules.file_names)) == NAMES else "fail",
                         "Exactly " + " and ".join(rules.file_names), ["lora_file_names"]))
    checks.append(_check("number_type", "Number type", "float16 (F16)", "not_stated", "Not stated by Cloudflare",
                         ["lora_file_types"], peft_format.UNVERIFIED))
    checks.append(_check("tensor_names", "Tensor names", "PEFT's own names: " + peft_format.NAMING_RULE, "not_stated",
                         "Not stated by Cloudflare", ["lora_file_types"], peft_format.UNVERIFIED))
    files = {NAMES[0]: config_file, NAMES[1]: model_file}
    return files, config, converted, checks


def _folder(data_dir, create=False) -> Folder:
    root = Folder.at(data_dir, create=create)
    try:
        for name in ROOT:
            child = root.folder(name, create=create)
            root.close()
            root = child
        return root
    except BaseException:
        root.close()
        raise


def _walk_bytes(folder: Folder) -> int:
    total = 0
    for entry in folder.scan():
        found = folder.lstat(entry.name)
        if found is None:
            continue
        if entry.is_dir(follow_symlinks=False):
            with folder.folder(entry.name) as child:
                total += _walk_bytes(child)
        else:
            total += found.st_size
    return total


def usage(data_dir) -> dict:
    """How many exports there are and their bytes together, against the bounds."""
    try:
        with _folder(data_dir) as root:
            ids = [name for name in root.names() if ID.fullmatch(name)]
            used = 0
            for name in ids:
                # A link or a file under an export's name is damage: it holds a place, and
                # is never followed, so it adds no bytes and hides no other export.
                try:
                    with root.folder(name) as one:
                        used += _walk_bytes(one)
                except (UnsafeFile, NotADirectoryError, FileNotFoundError):
                    continue
    except FileNotFoundError:
        ids, used = [], 0
    return dict(count=len(ids), bytes=used, max_count=MAX_EXPORTS, max_bytes=MAX_EXPORT_BYTES)


def _read_bounded(folder: Folder, name: str, limit: int) -> bytes:
    with folder.open(name, "rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{name} is larger than {limit} bytes")
    return raw


def _after(root: Folder, staging: str, planned_files: dict, config: dict, converted: dict, adapter: LabAdapter,
           rules: Rules) -> tuple[list, dict, list]:
    """Read back what was written and check it; returns the checks, the round trip and the files' identities."""
    from . import roundtrip

    checks = []
    with root.folder(staging) as export, export.folder(FILES) as files:
        names = tuple(files.names())
        checks.append(_check("written_names", "Files in the folder", ", ".join(names) or "none",
                             "pass" if names == tuple(sorted(rules.file_names)) else "fail",
                             "Exactly " + " and ".join(rules.file_names) + ", nothing else", ["lora_file_names"]))
        limit = rules.max_file_bytes_exclusive
        raw = {name: _read_bounded(files, name, limit) for name in planned_files}
    sizes = {name: len(data) for name, data in raw.items()}
    checks.append(_check("written_size", "Written sizes", " and ".join(f"{_bytes(n)} ({name})" for name, n in sizes.items()),
                         "pass" if all(n < rules.max_file_bytes_exclusive for n in sizes.values()) else "fail",
                         f"Each file under {_bytes(rules.max_file_bytes_exclusive)}", ["lora_file_size"]))
    try:
        tensors, metadata = peft_format.read_safetensors(raw["adapter_model.safetensors"])
        parsed = True
    except ValueError:
        tensors, metadata, parsed = {}, {}, False
    same = parsed and metadata == peft_format.METADATA and tensors == converted \
        and all(dtype == peft_format.NUMBER_TYPE for dtype, _, _ in tensors.values())
    checks.append(_check("written_tensors", "adapter_model.safetensors read back",
                         f"{len(tensors)} tensors, all {peft_format.NUMBER_TYPE}" if parsed else "could not be read",
                         "pass" if same else "fail",
                         "Exactly the planned names and shapes, each value the float16 rounding of the lab's float32 value"))
    try:
        written_config = json.loads(raw["adapter_config.json"])
    except ValueError:
        written_config = None
    config_ok = written_config == config and written_config["model_type"] in rules.model_types \
        and type(written_config["r"]) is int and written_config["r"] <= rules.max_rank \
        and rules.accepted(written_config["base_model_name_or_path"]) is not None
    checks.append(_check("written_config", "adapter_config.json read back",
                         f"model_type {written_config.get('model_type')}, r {written_config.get('r')}" if isinstance(written_config, dict)
                         else "could not be read", "pass" if config_ok else "fail",
                         "As planned: an allowed model_type, a rank within the limit, an accepted base",
                         ["lora_model_type", "lora_rank"]))
    readable_scale = isinstance(written_config, dict) and type(written_config.get("r")) is int \
        and written_config["r"] > 0 and type(written_config.get("lora_alpha")) in (int, float)
    if same and readable_scale:
        lab = {peft_format.exported_name(name): value for name, value in adapter.tensors.items()}
        # The lab's side from the lab's own recipe; the exported side as the written config states it.
        trip = roundtrip.compare(lab, tensors, scale=adapter.alpha / adapter.rank,
                                 exported_scale=written_config["lora_alpha"] / written_config["r"])
    else:
        trip = dict(holds=False, not_run="The files read back are not what was planned, so the round trip was not run.")
    checks.append(_check("round_trip", "Round trip", f"largest difference {trip.get('largest_difference', 0):.3g}, "
                         f"tolerance up to {trip.get('largest_bound', 0):.3g}" if same else "not run",
                         "pass" if trip["holds"] else "fail",
                         "Every layer's change from the exported adapter within the float16 rounding bound of the lab's own"))
    identities = [dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in raw.items()]
    return checks, trip, identities


def _sweep(root: Folder) -> None:
    """Remove what an export cut short left: hidden `.staging-<id>` folders, never listed."""
    for name in root.names():
        if STAGING.fullmatch(name):
            root.remove_folder(name)


class ExportRefused(LabError):
    def __init__(self, message: str, checks: list[dict]):
        super().__init__("remote_run_export_refused", message,
                         "Nothing was written. Each check below says which rule it failed.", status=409)
        self.checks = checks


def export(data_dir, adapter: LabAdapter, rules: Rules, *, now=None, new_id=None) -> dict:
    """Write one export and return its report, or raise `ExportRefused` having written nothing."""
    if not _WRITING.acquire(blocking=False):
        raise LabError("remote_run_export_busy", "Another export is being written.",
                       "Wait for it to finish, then try again.", status=409)
    _ACTIVE.set()
    try:
        return _export(data_dir, adapter, rules, now or datetime.now(timezone.utc), new_id or secrets.token_hex(16))
    finally:
        _ACTIVE.clear()
        _WRITING.release()


def _export(data_dir, adapter, rules, now, export_id) -> dict:
    files, config, converted, before = plan_files(adapter, rules)
    failed = [check for check in before if check["outcome"] == "fail"]
    planned_bytes = sum(len(data) for data in files.values())
    room = usage(data_dir)
    room_ok = room["count"] < MAX_EXPORTS and room["bytes"] + planned_bytes <= MAX_EXPORT_BYTES
    before.append(_check("room", "Room in the exports folder",
                         f"{room['count']} of {MAX_EXPORTS} exports, {_bytes(room['bytes'])} of {_bytes(MAX_EXPORT_BYTES)} used; "
                         f"this one adds about {_bytes(planned_bytes)}", "pass" if room_ok else "fail",
                         f"At most {MAX_EXPORTS} exports and {_bytes(MAX_EXPORT_BYTES)} together",
                         detail="" if room_ok else "Delete an export in Storage, under Other saved records, to make room."))
    if failed or not room_ok:
        names = ", ".join(check["label"].lower() for check in before if check["outcome"] == "fail")
        raise ExportRefused(f"This adapter was not exported: it fails {names}.", before)
    staging = f".staging-{export_id}"
    with _folder(data_dir, create=True) as root:
        _sweep(root)
        if root.lstat(export_id) is not None:
            raise LabError("remote_run_export_exists", "An export with this id already exists.", "Try again.", status=409)
        root.mkdir(staging)
        try:
            with root.folder(staging) as folder:
                folder.mkdir(FILES)
                with folder.folder(FILES) as written:
                    for name, data in files.items():
                        written.write(name, data, durable=True)
            after, trip, identities = _after(root, staging, files, config, converted, adapter, rules)
            if any(check["outcome"] == "fail" for check in after):
                names = ", ".join(check["label"].lower() for check in after if check["outcome"] == "fail")
                raise ExportRefused(f"The written files failed {names}, so the export was removed.", before + after)
            report = dict(
                version=REPORT_VERSION, id=export_id, created_at=now.isoformat(timespec="seconds"),
                source=adapter.source, base=dict(name=adapter.base, repository=adapter.base_repository,
                                                 model_id=rules.accepted(adapter.base_repository)["model_id"],
                                                 model_type=config["model_type"]),
                rules=dict(read=rules.record["read"], version=rules.record["version"]),
                format=dict(number_type=peft_format.NUMBER_TYPE, naming=peft_format.NAMING_RULE,
                            unverified=peft_format.UNVERIFIED, metadata=peft_format.METADATA),
                folder="/".join((*ROOT, export_id, FILES)),
                files=identities, config=config,
                tensors=[dict(name=name, dtype=dtype, shape=list(shape)) for name, (dtype, shape, _) in sorted(converted.items())],
                checks_before=before, checks_after=after, round_trip=trip,
                whole_model_round_trip=dict(run=False, why=(
                    "Not run by the export: on the real base it loads Mistral 7B (about 14.5 GB) on the GPU, so it is its "
                    "own step, examples/standard_tools/remote_run/roundtrip.py with --base and the downloaded folder. The "
                    "standard-tools tests run it on a tiny randomly initialised Mistral model and on a tiny saved one.")),
                sent_anywhere=False)
            raw = json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(raw) > MAX_REPORT_BYTES:
                raise ExportRefused("The export's report would be too large.", before + after)
            with root.folder(staging) as folder:
                folder.write(REPORT, raw, durable=True)
                folder.fsync()
            root.rename_exclusive(staging, root, export_id)
            root.fsync()
        except BaseException:
            root.remove_folder(staging)
            raise
    return report


def folder_ids(data_dir) -> list[str]:
    """The id of every export folder, whether or not its report can be read, in name order."""
    try:
        with _folder(data_dir) as root:
            return sorted(name for name in root.names() if ID.fullmatch(name))
    except FileNotFoundError:
        return []


def list_exports(data_dir) -> list[dict]:
    """Every readable export's report, newest first; a damaged one is left out and hides no other."""
    found = []
    try:
        with _folder(data_dir) as root:
            for name in root.names():
                if not ID.fullmatch(name):
                    continue
                try:
                    found.append(_report(root, name))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
    except FileNotFoundError:
        return []
    return sorted(found, key=lambda report: report["created_at"], reverse=True)[:MAX_EXPORTS]


def _report(root: Folder, export_id: str) -> dict:
    with root.folder(export_id) as folder:
        raw = _read_bounded(folder, REPORT, MAX_REPORT_BYTES)
    try:
        report = json.loads(raw)
    except RecursionError:
        raise ValueError("an export report nested too deep to read") from None
    if not isinstance(report, dict) or report.get("version") != REPORT_VERSION or report.get("id") != export_id:
        raise ValueError("not an export report")
    # The fields the list, Storage's names and the screen read: a report that parses but
    # lacks one is damaged, and is listed by Storage as one whose report cannot be read.
    files = report.get("files")
    if (not isinstance(report.get("source"), dict) or not isinstance(report.get("created_at"), str)
            or not isinstance(files, list) or not all(isinstance(item, dict) for item in files)):
        raise ValueError("a damaged export report")
    return report


def read_export(data_dir, export_id: str) -> dict:
    """One export's report, and whether its two files still have the size and SHA-256 it recorded."""
    if not ID.fullmatch(export_id):
        raise _unknown(export_id)
    try:
        with _folder(data_dir) as root:
            report = _report(root, export_id)
            changed, recorded = [], [item["name"] for item in report["files"]]
            with root.folder(export_id) as folder:
                extra = sorted(set(folder.names()) - {REPORT, FILES})
                try:
                    files = folder.folder(FILES)
                except (FileNotFoundError, NotADirectoryError, UnsafeFile):
                    files = None
                    changed = list(recorded)
                if files is not None:
                    with files:
                        names = files.names()
                        for item in report["files"]:
                            try:
                                data = _read_bounded(files, item["name"], item["bytes"])
                            except (OSError, ValueError):
                                changed.append(item["name"])
                                continue
                            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                                changed.append(item["name"])
                        extra += sorted(set(names) - set(recorded))
    except (FileNotFoundError, ValueError, KeyError, TypeError, UnsafeFile):
        raise _unknown(export_id) from None
    return {**report, "intact": not changed and not extra, "changed": changed, "extra": extra}


def read_files(data_dir, export_id: str) -> tuple[dict, dict[str, bytes]]:
    """An intact export's report and its two files' bytes, each checked against the size and
    SHA-256 it recorded; refused when anything differs (`read_export`'s `intact`)."""
    report = read_export(data_dir, export_id)
    if not report["intact"]:
        raise LabError("remote_run_export_changed", "The export's files are not the ones it recorded.",
                       "Make a new export. Nothing was sent.", status=409)
    found = {}
    with _folder(data_dir) as root, root.folder(export_id) as one, one.folder(FILES) as files:
        for item in report["files"]:
            data = _read_bounded(files, item["name"], item["bytes"])
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise LabError("remote_run_export_changed", f"{item['name']} changed while it was read.",
                               "Make a new export. Nothing was sent.", status=409)
            found[item["name"]] = data
    return report, found


def _unknown(export_id: str) -> LabError:
    return LabError("remote_run_export_not_found", f"There is no export {export_id!r}.",
                    "Refresh the page to see the exports saved now.", status=404)


def writing() -> bool:
    """Whether an export is being written now."""
    return _ACTIVE.is_set()


def holding():
    """The export lock, held while a deletion removes an export, so none is written meanwhile."""
    return _WRITING

