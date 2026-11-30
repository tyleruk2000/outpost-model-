"""Read a registered folder through its directory identity and saved document versions."""
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

from modellab.datasets import extract
from modellab.errors import LabError


@contextmanager
def source_folder(data_dir, location_id, relative):
    """Open a folder relative to the registered drive, without following directory links."""
    from modellab.locations import location_root

    path = Path(relative)
    if location_id == "local" or path.is_absolute() or ".." in path.parts or any(p.startswith(".modellab-") for p in path.parts):
        raise LabError("bad_source_folder", "Choose a source folder inside the registered location.",
                       "Use a relative path such as books, or a dot for the location itself.")
    try:
        with ExitStack() as opened:
            folder = opened.enter_context(location_root(data_dir, location_id))
            for part in path.parts:
                folder = opened.enter_context(folder.folder(part))
            yield folder
    except OSError as error:
        raise LabError("source_offline", "The selected source folder or file is unavailable or has changed.",
                       "Reconnect the original drive and restore the original files.", 409) from error


def version(node):
    """Identify the exact plain file version used to prepare the training text."""
    return [node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns]


@contextmanager
def original(data_dir, source, document):
    """Keep the same source file open and check its version before and after reading."""
    with source_folder(data_dir, source["location_id"], source["relative_path"]) as root:
        entry = {"root": str(root.path), "relative": document["relative"], "root_identity": source["root_identity"],
                 "identity": document["version"][:2]}
        with extract.open_discovered(entry) as stream:
            def check():
                if version(os.fstat(stream.fileno())) != document["version"]:
                    raise LabError("source_changed", f"The original file {document['path']!r} has changed.",
                                   "Restore the original file or create a new dataset for the revised text.", 409)
            check()
            yield stream
            check()


def check_originals(data_dir, info, *, documents=True):
    """A saved link stays in the catalogue when the original folder or a document is absent."""
    for source in info.sources:
        if source.get("storage_mode") != "in_place":
            continue
        with source_folder(data_dir, source["location_id"], source["relative_path"]) as root:
            node = root.stat()
            if [node.st_dev, node.st_ino] != source["root_identity"]:
                raise LabError("source_changed", "The linked source folder has changed.", "Reconnect its original folder.", 409)
            if not documents:
                continue
            for document in source.get("documents", []):
                with original(data_dir, source, document):
                    pass


def availability(data_dir, info, *, documents=True):
    """Describe a disconnected source without changing the dataset’s recorded build status."""
    if not any(s.get("storage_mode") == "in_place" for s in info.sources):
        return None
    try:
        check_originals(data_dir, info, documents=documents)
        return {"connected": True}
    except LabError as error:
        return {"connected": False, "message": error.message, "hint": error.hint}


def direct_source(data_dir, info, split, chars):
    """Plain documents with no cleaning can supply the split from their original bytes."""
    if not info.sources or not all(s.get("storage_mode") == "in_place" for s in info.sources):
        return None
    if (info.cleaning or {}).get("steps"):
        return None
    documents = []
    for source in info.sources:
        for doc in source["documents"]:
            if doc["kind"] != "text":
                return None
            documents.append({"source": {k: source[k] for k in ("location_id", "relative_path", "root_identity")}, "document": doc})
    return {"kind": "linked", "data_dir": str(data_dir), "documents": documents, "chars": chars, "split": split}


def pieces(source, piece_chars):
    """Decode each original with the same codec and per-document cut as the record builder."""
    from modellab.datasets.store import SEPARATOR, VALIDATION_FRACTION

    for index, item in enumerate(source["documents"]):
        if index:
            yield SEPARATOR
        doc = item["document"]
        end = doc["chars"] - int(doc["chars"] * VALIDATION_FRACTION)
        with original(source["data_dir"], item["source"], doc) as stream:
            at = 0
            for block in extract.decode_stream(stream, block_bytes=max(4, piece_chars), size=doc["version"][2]):
                take = max(0, min(len(block), end - at))
                part = block[:take] if source["split"] == "train" else block[take:]
                if part:
                    yield part
                at += len(block)
