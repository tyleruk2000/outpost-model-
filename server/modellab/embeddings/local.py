"""Prepare local Markdown and text without traversing nested links."""

import os
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, Field, ValidationError

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.path_policy import confined_path

from .corpus import (
    MAX_PASSAGES, MAX_SOURCES, MAX_SOURCE_BYTES, MAX_TOTAL_SOURCE_BYTES, SPLITS,
    CorpusSettings, Family, FamilyId, Frozen, NearMatch, Notice, SelectionPolicy, Short,
    SourcePath, Split, Version, _as_tuple, component, extract_section, freeze,
    invalid, sections, source_record, utf8,
)
from .store import read_bounded, strict_json

LABEL = "Local Markdown and text"
MANIFEST = "sources.json"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_SCAN_ENTRIES = 4096
CONVENTIONAL = "local-layout-v1"
EXPLICIT = "local-manifest-v1"
RESERVED_NAMESPACES = frozenset(("outpost-docs", "modellab-field-station"))


class LocalSource(Frozen):
    path: SourcePath
    family_id: FamilyId
    split: Split
    revision: Short | None = None
    licence: Notice | None = None


class LocalOverlap(Frozen):
    family_a: FamilyId
    family_b: FamilyId
    reason: Short


class LocalManifest(Frozen):
    version: Version
    source_namespace: FamilyId = "local"
    source_revision: Short | None = None
    licence_notice: Notice | None = None
    sources: Annotated[tuple[LocalSource, ...], BeforeValidator(_as_tuple),
                       Field(min_length=1, max_length=MAX_SOURCES)]
    near_matches: Annotated[tuple[LocalOverlap, ...], BeforeValidator(_as_tuple),
                            Field(max_length=MAX_SOURCES * (MAX_SOURCES - 1) // 2)] = ()


def _settings(extraction, *, manifest=None):
    namespace = "local" if manifest is None else manifest.source_namespace
    if namespace in RESERVED_NAMESPACES:
        raise invalid("embedding_reserved_namespace", "This source namespace belongs to a built-in corpus.")
    return CorpusSettings(source_kind="local", source_namespace=namespace,
                          source_revision=None if manifest is None else manifest.source_revision,
                          licence_notice=None if manifest is None else manifest.licence_notice,
                          extraction=extraction, selection_policy=SelectionPolicy(
                              version=CONVENTIONAL if manifest is None else EXPLICIT,
                              review_version=None, weak_signal=None, exclusions=(),
                          ))


def _layout_error():
    return invalid("invalid_embedding_layout", "The folder does not match a supported layout.",
                   "Use root Markdown/text files or train, validation and final folders with one family level.")


def _is_document(name):
    return name.lower().endswith((".md", ".txt"))


def _scan(folder, budget):
    with folder.scan() as entries:
        for entry in entries:
            budget[0] -= 1
            if budget[0] < 0:
                raise invalid("embedding_scan_limit", "There are too many entries in the selected folders.",
                              "Use a sources.json manifest to name only the eligible files.", 413)
            yield entry


def _discover(root):
    budget = [MAX_SCAN_ENTRIES]
    flat, splits = [], []
    for entry in _scan(root, budget):
        if entry.name in SPLITS:
            splits.append(entry.name)
        elif _is_document(entry.name):
            flat.append(LocalSource(path=entry.name, family_id="local", split="train"))
            if len(flat) > MAX_SOURCES:
                raise invalid("embedding_source_limit", "Select at most 32 source files.", status=413)
    if flat and splits:
        raise _layout_error()
    if not splits:
        return flat

    selected = []
    for split in sorted(splits):
        with root.folder(split) as split_folder:
            for family in _scan(split_folder, budget):
                if not family.is_dir(follow_symlinks=False):
                    if family.is_symlink() or _is_document(family.name):
                        raise _layout_error()
                    continue
                component(family.name)
                with split_folder.folder(family.name) as family_folder:
                    for entry in _scan(family_folder, budget):
                        if entry.is_dir(follow_symlinks=False):
                            raise _layout_error()
                        if _is_document(entry.name):
                            selected.append(LocalSource(path=f"{split}/{family.name}/{entry.name}",
                                                        family_id=family.name, split=split))
                            if len(selected) > MAX_SOURCES:
                                raise invalid("embedding_source_limit", "Select at most 32 source files.", status=413)
    return selected


def _read_path(root, components, limit):
    if len(components) == 1:
        return read_bounded(root, components[0], limit)
    with root.folder(components[0]) as child:
        return _read_path(child, components[1:], limit)


def _lexical_absolute(root):
    root = Path(root).expanduser()
    if ".." in root.parts:
        raise _layout_error()
    root = Path(os.path.abspath(root))
    # macOS has these two system-managed aliases, common in explicitly selected data paths.
    if os.uname().sysname == "Darwin" and len(root.parts) > 1 and root.parts[1] in ("tmp", "var"):
        root = Path("/private") / root.relative_to("/")
    return root


def build_local(data_dir, root, extraction):
    """Read only regular single-link files named by the selected local layout."""
    try:
        lexical = _lexical_absolute(root)
        selected = confined_path(data_dir, root)
        if selected != lexical:
            raise UnsafeFile("The selected directory traverses a symbolic link.")
        with Folder.registered(selected) as directory:
            if directory.lstat(MANIFEST) is None:
                manifest, specs = None, _discover(directory)
            else:
                manifest = LocalManifest.model_validate(strict_json(read_bounded(directory, MANIFEST, MAX_MANIFEST_BYTES)))
                specs = manifest.sources
            settings = _settings(extraction, manifest=manifest)
            if not specs:
                raise invalid("embedding_no_sources", "The selected folder contains no eligible sources.",
                              "Add UTF-8 .md or .txt files in a supported layout or list them in sources.json.")
            if len({spec.path for spec in specs}) != len(specs):
                raise invalid("duplicate_embedding_record", "The source list repeats a path.")
            families = {}
            for spec in specs:
                family = families.setdefault(spec.family_id, Family(id=spec.family_id, split=spec.split))
                if family.split != spec.split:
                    raise invalid("embedding_split_overlap", f"Family {family.id!r} is assigned to more than one split.",
                                  "Name related material with one family ID in one split.")
            sources, remaining = [], MAX_TOTAL_SOURCE_BYTES
            for spec in sorted(specs, key=lambda s: s.path):
                raw = _read_path(directory, spec.path.split("/"), min(MAX_SOURCE_BYTES, remaining))
                remaining -= len(raw)
                sources.append(source_record(settings.source_namespace, spec.family_id, spec.path, utf8(raw),
                                             spec.revision if "revision" in spec.model_fields_set else settings.source_revision,
                                             spec.licence if "licence" in spec.model_fields_set else settings.licence_notice))
            notes = tuple(NearMatch(**item.model_dump()) for item in manifest.near_matches) if manifest else ()
    except ValidationError:
        raise invalid("invalid_embedding_manifest", "The local source paths or manifest fields are invalid.",
                      "Use version 1 source fields, simple relative paths and the supported split names.") from None
    except (OSError, ValueError, RuntimeError):
        raise invalid("embedding_source_unavailable", "The selected local files could not be read safely.",
                      "Choose a plain local directory with single-link UTF-8 Markdown or text files.") from None
    return reconstruct_local(settings, families.values(), sources, notes)


def reconstruct_local(settings, families, sources, notes):
    """Recompute local source identities and extraction from supplied original text."""
    policy = settings.selection_policy
    version = policy.version
    if (version not in (CONVENTIONAL, EXPLICIT)
            or settings.source_namespace in RESERVED_NAMESPACES
            or policy.review_version is not None or policy.weak_signal is not None):
        raise invalid("invalid_embedding_identity", "The local origin or selection policy is invalid.")
    family_by_id = {family.id: family for family in families}
    if version == CONVENTIONAL and (
        settings.source_namespace != "local" or settings.source_revision is not None
        or settings.licence_notice is not None or notes
        or len(family_by_id) != len(families)
    ):
        raise invalid("invalid_embedding_identity", "The conventional folder origin or selection policy is invalid.")
    flat = False
    split_layout = False
    passages = []
    for source in sources:
        family = family_by_id.get(source.family_id)
        if family is None or source_record(settings.source_namespace, source.family_id, source.path,
                                           source.text, source.revision, source.licence) != source:
            raise invalid("invalid_embedding_identity", "A local source ID, digest or family is invalid.")
        if version == CONVENTIONAL:
            parts = source.path.split("/")
            if (len(parts) == 1 and (family.id, family.split) == ("local", "train")):
                flat = True
            elif len(parts) == 3 and parts[:2] == [family.split, family.id]:
                split_layout = True
            else:
                raise _layout_error()
            if (flat and split_layout) or source.revision is not None or source.licence is not None:
                raise _layout_error()
        try:
            for section in sections(source):
                for passage in extract_section(source, family, section, settings.extraction):
                    if len(passages) == MAX_PASSAGES:
                        raise invalid("embedding_passage_limit", "The corpus would contain more than 512 passages.",
                                      "Select fewer sources or choose a larger chunk size.", 413)
                    passages.append(passage)
        except ValidationError:
            raise invalid("embedding_metadata_limit", "A source heading exceeds the corpus heading limit.",
                          "Shorten headings to at most 240 UTF-8 bytes or choose another source.") from None
    policy = policy.model_copy(update={"exclusions": ()})
    return freeze(settings.model_copy(update={"selection_policy": policy}), LABEL, True, families,
                  sources, passages, notes)
