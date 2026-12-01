"""Prepare, inspect or move a Model lab embedding corpus offline."""

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.embeddings import store, views
from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import Extraction, MAX_JSONL_BYTES, SPLITS, _utf8_text, exact_matches, invalid, sha
from modellab.embeddings.outpost_docs import stage_outpost
from modellab.errors import LabError


class _MinilmPublicationError(UnsafeFile):
    """A private staging folder may remain after unconfirmed publication."""


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Lab data folder")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("authored", help="Save the field-station teaching example")
    for action in ("preview-local", "prepare-local", "preview-outpost", "prepare-outpost"):
        select = actions.add_parser(action)
        select.add_argument("--max-chunk-bytes", type=int, choices=(512, 768, 1024, 1536), default=768)
        select.add_argument("--previous-bundle-id")
        if action.endswith("-local"):
            select.add_argument("--root", required=True, help="Selected local source folder")
        if action.startswith("prepare-"):
            select.add_argument("--expected-corpus-id", required=True, help="Corpus ID printed by preview")
    actions.add_parser("stage-outpost").add_argument("--repo", type=Path, required=True)
    actions.add_parser("import-jsonl").add_argument("file", type=Path)
    send = actions.add_parser("export")
    send.add_argument("id")
    send.add_argument("file", type=Path)
    send.add_argument("--confirm-private", action="store_true")
    minilm = actions.add_parser("minilm-input", help="Export verified evidence for the offline MiniLM tools")
    minilm.add_argument("bundle_id")
    minilm.add_argument("output", type=Path, help="Fresh directory in an existing local folder")
    minilm.add_argument("--confirm-private", action="store_true")
    lookup = actions.add_parser("lookup")
    lookup.add_argument("id")
    lookup.add_argument("code")
    lookup.add_argument("--split", choices=SPLITS)
    return parser


def _export(path, raw):
    with Folder.registered(path.parent.expanduser().resolve()) as folder:
        # Hold a fresh private file until all bytes are ready. Exclusive rename
        # publishes only if another file has not already claimed the destination.
        temporary = f".export-{uuid4().hex}"
        try:
            with folder.open(temporary, "xb", permissions=0o600) as file:
                file.write(raw)
                file.flush()
                os.fsync(file.fileno())
            folder.rename_exclusive(temporary, folder, path.name)
            folder.fsync()
        finally:
            folder.unlink(temporary)


def _check_minilm_files(folder, files):
    with folder.scan() as entries:
        remaining = {name for name, _, _ in files}
        for entry in entries:
            if entry.name not in remaining:
                raise UnsafeFile("The MiniLM input folder has unexpected files.")
            remaining.remove(entry.name)
    if remaining:
        raise UnsafeFile("The MiniLM input folder is incomplete.")
    for name, raw, limit in files:
        member = folder.lstat(name)
        if member is None or member.st_mode & 0o077 or store.read_bounded(folder, name, limit) != raw:
            raise UnsafeFile("The staged MiniLM evidence changed.")


def _check_minilm_directory(folder, identity):
    opened = folder.stat()
    if not os.path.samestat(identity, opened) or opened.st_mode & 0o077:
        raise UnsafeFile("The MiniLM input folder changed.")


def _publish_minilm_input(output, files):
    output = output.expanduser().absolute()
    with Folder.registered(output.parent) as parent:
        if parent.lstat(output.name) is not None:
            raise FileExistsError(output)
        temporary = f".minilm-input-{uuid4().hex}"
        parent.mkdir(temporary)
        try:
            identity = parent.lstat(temporary)
            if identity is None:
                raise UnsafeFile("The private staging folder disappeared.")
            with parent.folder(temporary) as holding:
                _check_minilm_directory(holding, identity)
                for name, raw, _ in files:
                    with holding.open(name, "xb", permissions=0o600) as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                holding.fsync(strict=True)
                _check_minilm_files(holding, files)
                with Folder.registered(output.parent) as current, current.folder(temporary) as staged:
                    if not os.path.samestat(parent.stat(), current.stat()):
                        raise UnsafeFile("The MiniLM output parent changed.")
                    _check_minilm_directory(staged, identity)
                parent.rename_exclusive(temporary, parent, output.name)
                parent.fsync(strict=True)
                with Folder.registered(output) as published:
                    _check_minilm_directory(published, identity)
                    _check_minilm_files(published, files)
                # Payload reads use a pinned directory and can succeed after it moves.
                # Recheck the caller's path after those reads, before acknowledging publication.
                with Folder.registered(output.parent) as current, Folder.registered(output) as published:
                    if not os.path.samestat(parent.stat(), current.stat()):
                        raise UnsafeFile("The MiniLM output parent changed.")
                    _check_minilm_directory(published, identity)
        except OSError as error:
            # An unchecked name may belong to a competing directory. Leave any
            # owner-only staged or published copy available for local inspection.
            raise _MinilmPublicationError(
                "The MiniLM output could not be verified. A private staged or published copy may remain."
            ) from error


def _minilm_input(data_dir, bundle_id, output, confirm_private):
    from modellab.embeddings.minilm_inputs import MAX_SELECTION_BYTES, project_minilm_input

    bundle = store.load_pair_bundle(data_dir, bundle_id)
    if bundle.header.private and confirm_private is not True:
        raise invalid("embedding_export_confirmation", "This export includes private source text, questions and grades.",
                      "Confirm the private export before writing the complete bundle.", 409)
    bundle_jsonl, selection_json = project_minilm_input(bundle)
    files = (("bundle.jsonl", bundle_jsonl, MAX_JSONL_BYTES),
             ("selection.json", selection_json, MAX_SELECTION_BYTES))
    selection = json.loads(selection_json)
    receipt = {
        "bundle_id": bundle.bundle_id, "corpus_id": bundle.corpus_id,
        "bundle_sha256": selection["bundle_sha256"], "selection_sha256": sha(selection_json),
        "private": selection["private"],
        "training_queries": len(selection["training"]["queries"]),
        "training_passages": len(selection["training"]["passages"]),
        "evaluation_queries": len(selection["evaluation"]["queries"]),
        "evaluation_passages": len(selection["evaluation"]["passages"]),
    }
    _publish_minilm_input(output, files)
    return receipt


def _dispatch(args):
    data_dir = args.data_dir.expanduser()
    if args.action == "authored":
        return views.summary(store.publish(data_dir, authored_bundle()))
    if args.action == "stage-outpost":
        return stage_outpost(data_dir, args.repo)
    if args.action == "import-jsonl":
        with Folder.registered(args.file.parent.expanduser().resolve()) as folder:
            raw = store.read_bounded(folder, args.file.name, MAX_JSONL_BYTES)
        return views.summary(store.import_jsonl(data_dir, raw))
    if args.action == "export":
        raw = store.export_jsonl(data_dir, args.id, args.confirm_private)
        _export(args.file, raw)
        return {"bundle_id": args.id, "bytes": len(raw)}
    if args.action == "minilm-input":
        return _minilm_input(data_dir, args.bundle_id, args.output, args.confirm_private)
    if args.action == "lookup":
        _utf8_text(args.code, 128)
        bundle = store.load_pair_bundle(data_dir, args.id)
        return views.lookup(bundle, exact_matches(bundle, args.code, args.split))
    previous = store.load_pair_bundle(data_dir, args.previous_bundle_id) if args.previous_bundle_id else None
    kind = "local" if args.action.endswith("-local") else "outpost_docs"
    expected = getattr(args, "expected_corpus_id", None)
    bundle = store.prepare(data_dir, kind, Extraction(max_chunk_bytes=args.max_chunk_bytes),
                           root=getattr(args, "root", None), expected_corpus_id=expected)
    return views.summary(bundle) if expected is not None else views.preview(bundle, previous)


def main():
    """Print one JSON result or return a nonzero exit code with a recovery hint."""
    try:
        result = _dispatch(_parser().parse_args())
    except LabError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        if error.hint:
            print(error.hint, file=sys.stderr)
        return 1
    except _MinilmPublicationError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"The requested local input or output is unavailable ({type(error).__name__}).", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
