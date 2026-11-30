"""A dataset's pipeline, stage by stage, as the Pipeline view shows it.

Sources, cleaning (`cleaning.py`), records (`records.py`), token shards (`shards.py`)
and the loader, each with the dataset's own counts and sizes and one example from each
file format.
"""


SHOWN_TOKENS = 16  # ids of a shard shown beside their bytes
SHOWN_CHARS = 300  # characters of a record shown


def describe(data_dir, dataset_id: str) -> dict:
    """The dataset's pipeline, stage by stage, with its own counts and sizes and one
    example from each file format: its sources, cleaning (the funnel), records (Parquet
    files and a row of each split) and token shards (for each tokeniser that encoded it,
    the start of its first shard: the bytes beside the ids and their text)."""
    from pathlib import Path

    from modellab.datasets import records, shards
    from modellab.datasets.store import dataset_dir, get_dataset
    from modellab.datasets.store import conversion_state

    info = get_dataset(data_dir, dataset_id)
    directory = dataset_dir(data_dir, dataset_id)
    stages: list[dict] = [{
        "stage": "sources", "sources": info.sources, "documents": len(info.files), "skipped": len(info.skipped),
    }]  # fmt: skip
    stages.append({"stage": "cleaning", **(info.cleaning or {"steps": [], "passages_in": None, "passages_out": None})})
    if info.format_version >= 2:
        examples = {}
        for split, name in records.FILE_SPLITS.items():
            paths = records.split_files(directory, info.data_files, split)
            if paths:
                [row] = records.first_rows(paths[0], 1) or [None]
                if row is not None:
                    row = {**row, "text": _example_of(row["text"], SHOWN_CHARS)}
                examples[name] = {"file": paths[0].relative_to(directory).as_posix(), "row": row}
        stages.append({
            "stage": "records", "format": "parquet", "files": info.data_files, "splits": info.splits,
            "bytes": sum(entry["bytes"] for entry in info.data_files), "split_rule": info.split_rule,
            "fingerprint": info.fingerprint, "examples": examples,
        })  # fmt: skip
    else:
        files = [directory / f"{split}.txt" for split in records.FILE_SPLITS]
        stages.append({
            "stage": "records", "format": "text", "convertible": True,
            "conversion": conversion_state(data_dir, dataset_id),
            "files": [{"path": path.name, "bytes": path.stat().st_size} for path in files if path.is_file()],
            "example": _example_of(_start_of(files[0], SHOWN_CHARS * 4).decode("utf-8", "ignore"), SHOWN_CHARS),
        })  # fmt: skip
    encodings = []
    for folder in sorted(path for path in (directory / "encoded").glob("*") if path.is_dir()):
        manifest = shards.read_manifest(folder)
        if manifest is not None:
            encodings.append(_encoding(data_dir, folder, manifest))
    from modellab.datasets import token_location
    from modellab.errors import LabError
    from modellab.locations import location_name
    for local, spec in token_location.placements(data_dir, dataset_id):
        import json
        manifest = json.loads(local.read("manifest.json") or b"{}")
        if not manifest.get("splits"):
            continue
        try:
            label = location_name(data_dir, spec["location_id"])
            with token_location.opened(spec) as external:
                entry = _encoding(data_dir, local.path, manifest, external)
            connected = True
        except (OSError, LabError):
            label = manifest.get("location_name") or spec["location_id"]
            entry = _encoding(data_dir, local.path, manifest, offline=True)
            connected = False
        encodings.append({**entry, "location_id": spec["location_id"], "location_name": label, "connected": connected})
    stages.append({"stage": "shards", "encodings": encodings})
    stages.append({"stage": "loader", "modes": list(shards.SAMPLING_MODES), "map_above_bytes": shards.MAP_ABOVE_BYTES})
    return {"dataset_id": info.id, "format_version": info.format_version, "fingerprint": info.fingerprint,
            "data_folder": str(Path(directory)), "stages": stages}  # fmt: skip


def _example_of(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _start_of(path, count: int) -> bytes:
    """The first `count` bytes of a file, without reading the rest."""
    with open(path, "rb") as file:
        return file.read(count)


def _encoding(data_dir, folder, manifest: dict, external=None, *, offline=False) -> dict:
    """One tokeniser's shards of the dataset: dtype, each split's tokens, shards and
    bytes, and the start of its first shard (its bytes beside the ids and their text).
    `shards_unreadable` (500) if the manifest is not of the shape the lab writes."""
    from modellab.errors import LabError
    from modellab.tokenisers.store import load_tokeniser

    try:
        dtype = manifest["tokeniser"]["dtype"]
        item = {"uint16": 2, "uint32": 4}[dtype]
        entry = {"tokeniser_id": folder.name, "dtype": dtype, "splits": {}}
        first = None
        for name, split in manifest.get("splits", {}).items():
            if external is not None or offline:
                from modellab.datasets import token_location
                shards = split["shards"]
                token_location.check_split(name, split, dtype, external)
                entry["splits"][name] = {"tokens": split["tokens"], "shards": len(shards), "bytes": split["tokens"] * item}
                if first is None and shards and external is not None:
                    first = folder / shards[0]["file"]
                continue
            files = [folder / shard["file"] for shard in split["shards"]]
            entry["splits"][name] = {"tokens": int(split["tokens"]), "shards": len(files),
                                     "bytes": sum(path.stat().st_size for path in files if path.is_file())}  # fmt: skip
            if first is None and files and files[0].is_file():
                first = files[0]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise LabError(
            "shards_unreadable",
            f"The manifest of the token shards in {folder} is not one the lab wrote ({type(error).__name__}).",
            f"Delete the folder {folder}; the shards are made again when they are next needed.",
            status=500,
        ) from error
    if first is not None:
        if external is not None:
            with external.open(first.name, "rb") as stream:
                raw = stream.read(SHOWN_TOKENS * item)
        else:
            raw = _start_of(first, SHOWN_TOKENS * item)
        ids = [int.from_bytes(raw[i : i + item], "little") for i in range(0, len(raw) - item + 1, item)]
        try:
            tokeniser = load_tokeniser(data_dir, folder.name)
            texts = [tokeniser.token_text(token) for token in ids]
        except LabError:
            texts = None  # the tokeniser has gone; the ids are still shown
        entry["example"] = {"file": first.name, "bytes": [raw[i : i + item].hex(" ") for i in range(0, len(ids) * item, item)],
                            "ids": ids, "texts": texts}  # fmt: skip
    return entry
