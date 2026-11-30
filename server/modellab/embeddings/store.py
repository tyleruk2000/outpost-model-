"""Descriptor-safe publication and verified JSONL for immutable pair bundles."""

import heapq
import json
import math
import os
import re
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from modellab.downloads.safefs import Folder, UnsafeFile

from .corpus import (
    MAX_JSONL_BYTES, MAX_JSONL_LINE_BYTES, MAX_JUDGEMENTS, MAX_PASSAGES, MAX_QUERIES,
    MAX_SOURCES, MAX_TOTAL_SOURCE_BYTES, SHA, BundleHeader, Family, Judgement, LabelHeader,
    NearMatch, Passage, Query, Source, attach, canonical, invalid, read_record, row, settings_from,
)

COLLECTION = "embedding_corpora"
BUNDLE_PATTERN = re.compile(f"pair_{SHA}")
RECORDS = {
    "family": (Family, MAX_SOURCES),
    "source": (Source, MAX_SOURCES),
    "passage": (Passage, MAX_PASSAGES),
    "near_match": (NearMatch, MAX_SOURCES * (MAX_SOURCES - 1) // 2),
    "query": (Query, MAX_QUERIES),
    "judgement": (Judgement, MAX_JUDGEMENTS),
}


def corpus_changed(actual, *, labels=False):
    hint = ("Use grades bound to this exact corpus ID and re-grade any changed passages."
            if labels else "Preview the selected sources again before saving.")
    return invalid("corpus_changed", f"The current corpus ID is {actual}.", hint, 409)


def _bad_json():
    return invalid("invalid_embedding_jsonl", "This file is not valid version 1 UTF-8 JSONL.",
                   "Use one JSON object per line, starting with a bundle or labels header.")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _nonfinite(_):
    raise ValueError("nonfinite JSON number")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def strict_json(raw):
    """Load a strict UTF-8 record with unique keys and no nonfinite values."""
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                           parse_constant=_nonfinite, parse_float=_finite_float)
        if type(value) is not dict:
            raise ValueError()
        return value
    except (ValueError, RecursionError):
        raise _bad_json() from None


def _lines(raw):
    # byte strings split on LF only; Unicode line separators inside source JSON are data.
    if len(raw) > MAX_JSONL_BYTES:
        raise invalid("embedding_jsonl_limit", "A corpus JSONL file must be at most 8 MiB.", status=413)
    if not raw:
        raise _bad_json()
    start = 0
    while start < len(raw):
        stop = raw.find(b"\n", start)
        stop = len(raw) if stop < 0 else stop
        if stop - start > MAX_JSONL_LINE_BYTES:
            raise invalid("embedding_jsonl_limit", "A corpus JSONL line must be at most 512 KiB.", status=413)
        yield strict_json(raw[start:stop])
        start = stop + 1


def canonical_jsonl(bundle):
    """Write the full format in identity order, within the same bounds as import."""
    result = bytearray()
    for record in bundle.records():
        encoded = canonical(row(record))
        if len(encoded) > MAX_JSONL_LINE_BYTES or len(result) + len(encoded) + 1 > MAX_JSONL_BYTES:
            raise invalid("embedding_jsonl_limit", "The canonical corpus would exceed the JSONL size limit.",
                          "Choose fewer sources or submit fewer grades.", 413)
        result.extend(encoded)
        result.append(10)
    return bytes(result)


def approved_corpus(header, records):
    """Recreate the selected extraction from the original sources and provenance."""
    if header.source_kind == "authored":
        from .authored import authored_bundle
        return authored_bundle()
    if header.source_kind == "outpost_docs":
        from .outpost_docs import build_pinned_bundle
        return build_pinned_bundle(records["source"], header.extraction)
    from .local import reconstruct_local
    return reconstruct_local(settings_from(header), records["family"], records["source"], records["near_match"])


def _relabel_versions(base, queries, judgements):
    base_queries = {q.id: q for q in base.queries}

    def evidence(labels):
        grouped = defaultdict(dict)
        for label in labels:
            grouped[label.query_id][label.passage_id] = (label.grade, label.source)
        return grouped

    old_grades, new_grades = evidence(base.judgements), evidence(judgements)
    for query in queries:
        old = base_queries.get(query.id)
        if old is None:
            continue
        changed = (old.model_copy(update={"version": query.version}) != query
                   or old_grades.get(query.id, {}) != new_grades.get(query.id, {}))
        if query.version < old.version or (changed and query.version <= old.version):
            raise invalid("embedding_query_version", "A changed question or its grades need a newer question version.",
                          "Increase its version and use that version on all of its grade rows.")


def decode_jsonl(raw, *, data_dir=None):
    """Validate a full snapshot or replace the labels on one exact stored corpus."""
    lines = _lines(raw)
    first = next(lines)
    labels_only = first.get("type") == "labels"
    if labels_only:
        if data_dir is None:
            raise _bad_json()
        header = read_record(LabelHeader, first)
        base = load_pair_bundle(data_dir, header.base_bundle_id)
        if base.corpus_id != header.corpus_id:
            raise corpus_changed(base.corpus_id, labels=True)
    else:
        header = read_record(BundleHeader, first)
    records = defaultdict(list)
    source_bytes = 0
    for item in lines:
        key = item.get("type")
        if type(key) is not str or key not in RECORDS or (labels_only and key not in ("query", "judgement")):
            raise _bad_json()
        model, limit = RECORDS[key]
        if len(records[key]) >= limit:
            raise invalid("embedding_record_limit", f"The file contains too many {key} records.", status=413)
        record = read_record(model, item)
        if key == "source":
            source_bytes += len(record.text.encode("utf-8"))
            if source_bytes > MAX_TOTAL_SOURCE_BYTES:
                raise invalid("embedding_source_limit", "The selected source files exceed 512 KiB.", status=413)
        records[key].append(record)
    if labels_only:
        _relabel_versions(base, records["query"], records["judgement"])
        return attach(settings_from(base.header), base.header.label, True, base.corpus_id, base.families,
                      base.sources, base.passages, base.near_matches, records["query"], records["judgement"])

    expected = approved_corpus(header, records)
    comparisons = (
        ("family", expected.families, lambda f: f.id),
        ("source", expected.sources, lambda s: s.id),
        ("passage", expected.passages, lambda p: p.id),
        ("near_match", expected.near_matches, lambda n: (n.family_a, n.family_b)),
    )
    if (header.corpus_id != expected.corpus_id or settings_from(header) != settings_from(expected.header)
            or any(tuple(sorted(records[k], key=order)) != values for k, values, order in comparisons)):
        raise invalid("invalid_embedding_identity", "The sources, passages or provenance do not match the claimed corpus.",
                      "Use original source bytes, verified SHA-256 values and the recorded extraction settings.")
    bundle = attach(settings_from(expected.header), header.label, header.private, expected.corpus_id,
                    expected.families, expected.sources, expected.passages, expected.near_matches,
                    records["query"], records["judgement"])
    if bundle.header != header:
        raise invalid("invalid_embedding_identity", "The bundle ID does not match its checked records.")
    if not header.private and (header.source_kind == "local" or bundle.bundle_id != expected.bundle_id):
        raise invalid("embedding_private_required", "This copied corpus or its attached labels must stay private.",
                      "Export it with its recorded private setting, or reattach the labels from a label-only file.")
    return bundle


def require_bundle_id(bundle_id):
    if not BUNDLE_PATTERN.fullmatch(bundle_id):
        raise invalid("invalid_embedding_bundle_id", "This is not a valid corpus bundle ID.", status=404)
    return bundle_id


def _storage_error():
    return invalid("embedding_storage_unavailable", "The lab corpus storage could not be opened safely.",
                   "Use a plain local data folder and inspect its embedding_corpora collection.", 409)


def _folder(parent, name, create=False):
    if create:
        try:
            parent.mkdir(name)
        except FileExistsError:
            pass
    return parent.folder(name)


@contextmanager
def collection(data_dir, create=False):
    """Open the lab-owned collection without following nested directory links."""
    data_dir = Path(data_dir)
    try:
        # Permit the operator's configured root, as for other lab stores. Once
        # opened, every collection entry is relative to that pinned descriptor.
        with Folder.registered(data_dir.resolve()) as root, _folder(root, COLLECTION, create) as owned:
            yield owned
    except FileNotFoundError:
        raise
    except (OSError, ValueError, RuntimeError):
        raise _storage_error() from None


@contextmanager
def bundles_dir(data_dir, create=False):
    with collection(data_dir, create) as owned, _folder(owned, "bundles", create) as entries:
        yield entries


def read_bounded(folder, name, limit):
    """Read a regular single-link file once, with a size and identity check."""
    with folder.open(name, "rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > limit:
            raise invalid("embedding_input_limit", "A selected file exceeds its allowed size.",
                          "Choose a smaller input or split it into eligible files.", 413)
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        now = folder.lstat(name)
        if len(raw) > limit:
            raise invalid("embedding_input_limit", "A selected file exceeds its allowed size.", status=413)
        def identity(node):
            return (node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns, node.st_nlink)

        if now is None or identity(before) != identity(after) or identity(before) != identity(now):
            raise UnsafeFile("An input changed during the read.")
        return raw


def _read_existing(folder, name):
    return read_bounded(folder, name, MAX_JSONL_BYTES)


def load_pair_bundle(data_dir: Path, bundle_id: str):
    """Open and verify an immutable lab-owned pair bundle, including source extraction."""
    require_bundle_id(bundle_id)
    try:
        with bundles_dir(data_dir) as folder:
            snapshot = decode_jsonl(_read_existing(folder, f"{bundle_id}.jsonl"))
    except FileNotFoundError:
        raise invalid("embedding_bundle_missing", "The saved corpus bundle could not be found.",
                      "Choose another saved bundle or import its JSONL again.", 404) from None
    if snapshot.bundle_id != bundle_id:
        raise invalid("invalid_embedding_identity", "The saved bundle ID does not match its filename.", status=409)
    return snapshot


def publish(data_dir, bundle):
    """Publish one checked bundle atomically, reusing identical concurrent saves."""
    raw = canonical_jsonl(bundle)
    filename = f"{require_bundle_id(bundle.bundle_id)}.jsonl"
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    with bundles_dir(data_dir, create=True) as folder:
        temporary = f".publish-{uuid4().hex}"
        try:
            with folder.open(temporary, "xb", permissions=0o600) as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                folder.rename_exclusive(temporary, folder, filename)
            except FileExistsError:
                if _read_existing(folder, filename) != raw:
                    raise invalid("embedding_bundle_collision", "An existing file does not match the verified bundle.",
                                  "Inspect the lab's corpus storage before trying again.", 409) from None
            folder.fsync()
        finally:
            folder.unlink(temporary)
    return bundle


def import_jsonl(data_dir, raw):
    return publish(data_dir, decode_jsonl(raw, data_dir=data_dir))


def export_jsonl(data_dir, bundle_id, confirm_private=False):
    bundle = load_pair_bundle(data_dir, bundle_id)
    if bundle.header.private and confirm_private is not True:
        raise invalid("embedding_export_confirmation", "This export includes private source text, questions and grades.",
                      "Confirm the private export before downloading the complete bundle.", 409)
    return canonical_jsonl(bundle)


def list_bundle_ids(data_dir, after=None, limit=50):
    """Page through saved filenames, including entries that may fail verification."""
    if after is not None:
        require_bundle_id(after)
    try:
        with bundles_dir(data_dir) as folder, folder.scan() as entries:
            visible = (entry.name[:-6] for entry in entries
                       if entry.name.endswith(".jsonl") and BUNDLE_PATTERN.fullmatch(entry.name[:-6])
                       and (after is None or entry.name[:-6] > after))
            identifiers = heapq.nsmallest(limit + 1, visible)
    except FileNotFoundError:
        return (), None
    return identifiers[:limit], identifiers[limit - 1] if len(identifiers) > limit else None


def prepare(data_dir, kind, extraction, *, root=None, expected_corpus_id=None):
    """Read the current selection, optionally require a preview ID and commit it."""
    if kind == "local":
        from .local import build_local
        bundle = build_local(data_dir, root, extraction)
    else:
        from .outpost_docs import build_staged_bundle
        bundle = build_staged_bundle(data_dir, extraction)
    if expected_corpus_id is not None:
        if bundle.corpus_id != expected_corpus_id:
            raise corpus_changed(bundle.corpus_id)
        return publish(data_dir, bundle)
    canonical_jsonl(bundle)  # An unpublishable corpus must not advertise a usable preview.
    return bundle
