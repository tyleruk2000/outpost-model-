"""Stage the pinned fixture and checked offline Outpost dependencies in new local folders."""
import argparse
from collections import deque
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


_SOURCE = Path(__file__).with_name("fixtures") / "development-sources.json"
_STAGE_SHA = "29c31c1e5d81d415b427cd1ef20bcf1708dc473feaab4dc9f3e0b614ac9d0eb9"
_PATHS = (
    "package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml", "LICENSE", "tsconfig.base.json",
    "apps/server/package.json", "apps/server/src", "packages/shared", "scripts/search-eval/library.mjs",
    "scripts/search-eval/metrics.mjs", "engines/voacap/coefficients.json",
)
_EXCLUDED = {"held-out-28-nov", "retired-blind-28-nov"}
_STORE = Path("node_modules/.pnpm")


def _shims(path):
    """pnpm's ``node_modules/.bin`` shell shims embed the absolute install path and the rerun never runs them."""
    parts = Path(path).parts
    return any(parts[i] == "node_modules" and parts[i + 1] == ".bin" for i in range(len(parts) - 1))


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def _pinned_bytes(repo, revision, path, digest):
    raw = _git(repo, "show", f"{revision}:{path}")
    _check(sha256(raw).hexdigest() == digest, "A pinned Outpost source changed.")
    return raw


def _save_frozen(directory, name, payload, digest):
    raw = _canonical(payload) + b"\n"
    _check(sha256(raw).hexdigest() == digest, "Recreating the development inputs changed their identity.")
    (directory / name).write_bytes(raw)


def _inputs(args, sources):
    spec = sources["hybrid"]
    revision = sources["outpost_pin"]
    mixed = _pinned_bytes(args.outpost, revision, "scripts/search-eval/queries.json", spec["mixed_query_source_sha256"])
    ordinary = [
        {"id": f"outpost-development-{ordinal:03}", "version": f"{revision}:search-eval-query-v1", "record": record}
        for ordinal, record in enumerate(json.loads(mixed)["queries"], 1)
        if not _EXCLUDED.intersection(record.get("sets", []))
    ]
    factory = _pinned_bytes(args.outpost, revision, "scripts/search-eval/library.mjs",
                           sources["source_file_sha256"]["scripts/search-eval/library.mjs"])
    with TemporaryDirectory() as work:
        (Path(work) / "library.mjs").write_bytes(factory)
        entities = json.loads(subprocess.check_output(
            [str(args.node), "--input-type=module", "-e",
             'import { library } from "./library.mjs"; process.stdout.write(JSON.stringify(library()));'], cwd=work,
        ))
    _save_frozen(args.output, "hybrid-ordinary-queries.json", ordinary, spec["frozen_rows_sha256"])
    _save_frozen(args.output, "hybrid-own-entities.json", entities, spec["frozen_entities_sha256"])
    for name, selection_arg in (("outpost", args.docs_selection), ("authored", args.authored_selection)):
        script = selection_arg.read_bytes()
        definition = sources["encoder"][name]
        _check(sha256(script).hexdigest() == definition["selection_sha256"], "A source selection changed.")
        selection = json.loads(script)
        projection = selection["evaluation"]
        questions = [row for row in projection["queries"] if row["split"] == "validation"]
        visible = {pid for row in questions for pid in row["inventory_ids"]}
        passages = [row for row in projection["passages"] if row["id"] in visible]
        _save_frozen(args.output, f"{name}-encoder-validation.json",
                     {"bundle_id": selection["bundle_id"], "passages": passages, "queries": questions},
                     definition["frozen_evaluation_sha256"])


def _packages(repo, output):
    copied = set()
    pending = deque()

    def enqueue_link(relative):
        path = repo / relative
        target = path.resolve(strict=True).relative_to(repo)
        if target.is_relative_to(_STORE):
            package = Path(*target.parts[:3])
            if package not in copied:
                copied.add(package)
                pending.append(package)
        elif target != Path("packages/shared"):
            raise ValueError("An Outpost dependency points outside the pinned package set.")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        link = os.readlink(path)
        _check(not os.path.isabs(link), "A staged dependency uses an absolute link.")
        if not destination.is_symlink():
            destination.symlink_to(link)

    package = json.loads((output / "apps/server/package.json").read_bytes())
    for name in package["dependencies"]:
        enqueue_link(Path("apps/server/node_modules") / name)
    while pending:
        relative = pending.popleft()
        source = repo / relative
        shutil.copytree(source, output / relative, symlinks=True,
                        ignore=lambda directory, names: [n for n in names if _shims(Path(directory, n).relative_to(repo))])
        for directory, folders, files in os.walk(source, followlinks=False):
            folders[:] = [name for name in folders if not _shims(Path(directory, name).relative_to(repo))]
            for item in folders + files:
                path = Path(directory) / item
                if path.is_symlink():
                    enqueue_link(path.relative_to(repo))


def _members(root):
    evidence = []
    for directory, folders, files in os.walk(root, followlinks=False):
        folders[:] = [name for name in folders if not _shims(Path(directory, name).relative_to(root))]
        for name in folders + files:
            node = Path(directory) / name
            relative = node.relative_to(root).as_posix()
            if node.is_symlink():
                _check(node.resolve(strict=True).is_relative_to(root), "A copied package escapes the private stage.")
                evidence.append([relative, "symlink", os.readlink(node)])
            elif node.is_file():
                with node.open("rb") as file:
                    digest = file_digest(file, "sha256").hexdigest()
                evidence.append([relative, "file", node.stat().st_size, digest])
    return sorted(evidence)


def _outpost(args, sources):
    revision = sources["outpost_pin"]
    archive = _git(args.outpost, "archive", revision, *_PATHS)
    subprocess.run(["tar", "-xf", "-", "-C", str(args.output)], input=archive, check=True)
    _packages(args.outpost, args.output)
    receipt = json.dumps({"revision": revision, "entries": _members(args.output)}, ensure_ascii=True,
                         separators=(",", ":"), sort_keys=True).encode()
    _check(sha256(receipt).hexdigest() == _STAGE_SHA, "The saved Outpost source and native package closure differ.")
    (args.output / "stage-receipt.json").write_bytes(receipt)


def main():
    """Create either the frozen development inputs or the pinned private Outpost app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outpost", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("outpost-app")
    inputs = commands.add_parser("inputs")
    for name in ("node", "docs-selection", "authored-selection"):
        inputs.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.outpost = args.outpost.resolve(strict=True)
    args.output = args.output.resolve()
    _check(not args.output.is_relative_to(args.outpost), "Stage the evidence outside the sibling Outpost checkout.")
    args.output.mkdir(mode=0o700)
    sources = json.loads(_SOURCE.read_bytes())
    (_outpost if args.action == "outpost-app" else _inputs)(args, sources)


if __name__ == "__main__":
    main()
