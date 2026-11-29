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
    from modellab.errors import LabError
    from modellab.tokenisers.store import load_tokeniser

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
            "files": [{"path": path.name, "bytes": path.stat().st_size} for path in files if path.is_file()],
            "example": _example_of(files[0].read_bytes()[: SHOWN_CHARS * 4].decode("utf-8", "ignore"), SHOWN_CHARS),
        })  # fmt: skip
    encodings = []
    for folder in sorted(path for path in (directory / "encoded").glob("*") if path.is_dir()):
        manifest = shards.read_manifest(folder)
        if manifest is None:
            continue
        entry = {"tokeniser_id": folder.name, "dtype": manifest["tokeniser"]["dtype"], "splits": {}}
        for name, split in manifest.get("splits", {}).items():
            entry["splits"][name] = {"tokens": split["tokens"], "shards": len(split["shards"]),
                                     "bytes": sum((folder / shard["file"]).stat().st_size for shard in split["shards"]
                                                  if (folder / shard["file"]).is_file())}  # fmt: skip
        first = next((split["shards"][0] for split in manifest.get("splits", {}).values() if split["shards"]), None)
        if first is not None:
            item = {"uint16": 2, "uint32": 4}[entry["dtype"]]
            raw = (folder / first["file"]).read_bytes()[: SHOWN_TOKENS * item]
            ids = [int.from_bytes(raw[i : i + item], "little") for i in range(0, len(raw), item)]
            try:
                tokeniser = load_tokeniser(data_dir, folder.name)
                texts = [tokeniser.token_text(token) for token in ids]
            except LabError:
                texts = None  # the tokeniser has gone; the ids are still shown
            entry["example"] = {"file": first["file"], "bytes": [raw[i : i + item].hex(" ") for i in range(0, len(raw), item)],
                                "ids": ids, "texts": texts}  # fmt: skip
        encodings.append(entry)
    stages.append({"stage": "shards", "encodings": encodings})
    stages.append({"stage": "loader", "modes": list(shards.SAMPLING_MODES), "map_above_bytes": shards.MAP_ABOVE_BYTES})
    return {"dataset_id": info.id, "format_version": info.format_version, "fingerprint": info.fingerprint,
            "data_folder": str(Path(directory)), "stages": stages}  # fmt: skip


def _example_of(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
