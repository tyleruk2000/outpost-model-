"""Prepare, inspect or move a Model lab embedding corpus offline."""

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

from modellab.downloads.safefs import Folder
from modellab.embeddings import store, views
from modellab.embeddings.authored import authored_bundle
from modellab.embeddings.corpus import Extraction, MAX_JSONL_BYTES, SPLITS, _utf8_text, exact_matches
from modellab.embeddings.outpost_docs import stage_outpost
from modellab.errors import LabError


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
    except (ValueError, OSError) as error:
        print(f"The requested local input or output is unavailable ({type(error).__name__}).", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
