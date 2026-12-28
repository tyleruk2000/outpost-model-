"""The lab's deletable record kinds, registered with `modellab.deletion`.

Each kind says what one deletion removes, what still uses it and what may be working
on it; `modellab.deletion` does the preview, the token, the checks and the removal.
"""

import re

from contextlib import contextmanager
from dataclasses import replace

from modellab.deletion import KINDS, Item, Kind, register
from modellab.errors import LabError

_HEX32 = re.compile(r"[0-9a-f]{32}")


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


# ---------------------------------------------------------------- knowledge practice attempts
# knowledge_bases/practice/<id>.json (knowledge/practice_routes.py). An answer attempt keeps
# its own copy of the search it answered, so no saved record points at another attempt.

def _practice_listing(state, item_id: str) -> list[Item]:
    from modellab.knowledge.practice_routes import saved_attempts

    if not _HEX32.fullmatch(item_id):
        raise _unknown("practice attempt", item_id)
    row = next((row for row in saved_attempts(state.knowledge.data_dir) if row["id"] == item_id), None)
    if row is None:
        raise _unknown("practice attempt", item_id)
    words = {"search": "Practice search", "answers": "Practice answers"}.get(row["kind"], "Practice attempt (damaged)")
    name = f"{words} for “{row['question']}”" if row["question"] else words
    return [Item("practice attempt", item_id, name, ("knowledge_bases", "practice", item_id + ".json"))]


def _practice_working(state, item_id: str) -> str | None:
    return "The knowledge-base lab is working (a practice search or answer may be reading it)" if state.knowledge.busy() else None


register(Kind("practice-attempt", "practice attempt", _practice_listing, working=_practice_working,
              staging=(("knowledge_bases", "practice"),)))


# ---------------------------------------------------------------- temporary uploads
# uploads/<id>/ (datasets/uploads.py). A finished dataset keeps its own copy, so no saved
# record depends on an upload; a dataset being made from one holds it (builds.unused_upload).
# This is the only way to delete one: the direct DELETE /api/uploads/<id>, which skipped the
# preview, was removed on 6 December 2026 (security review 5, P2-1).

def _upload_in_use(state, upload_id: str) -> str | None:
    from modellab.datasets import builds

    try:
        with builds.unused_upload(state.data_dir, upload_id):
            return None
    except LabError:
        return "A dataset is being made from this upload"


def _upload_listing(state, upload_id: str) -> list[Item]:
    from modellab.datasets.uploads import get_upload

    try:
        info = get_upload(state.data_dir, upload_id)
    except LabError:
        raise _unknown("temporary upload", upload_id) from None
    return [Item("temporary upload", upload_id, f"Temporary upload “{info.name}”", ("uploads", upload_id))]


def _upload_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.datasets.uploads import UPLOAD_KEEP, UPLOAD_ID, get_upload

    root = state.data_dir / "uploads"
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if not UPLOAD_ID.fullmatch(path.name):
            continue
        try:
            info = get_upload(state.data_dir, path.name)
            measured = deletion.measure(state.data_dir, Item("temporary upload", path.name, info.name, ("uploads", path.name)))
        except LabError:
            continue
        if measured is None:
            continue
        rows.append({"id": path.name, "name": info.name, "bytes": measured.bytes, "created_at": info.created_at,
                     "last_used_at": info.last_used_at, "keep_hours": int(UPLOAD_KEEP.total_seconds() // 3600),
                     "in_use": _upload_in_use(state, path.name)})
    return sorted(rows, key=lambda row: row["last_used_at"], reverse=True)


def _upload_lock(state, upload_id: str):
    # Refuses (409 upload_in_use) and holds off new builds while the upload is removed.
    from modellab.datasets import builds

    return builds.unused_upload(state.data_dir, upload_id)


def _upload_delete(state, upload_id: str, items: list[Item]) -> None:
    # The uploads' own receipted removal, finished at start-up (storage_routes.clear_interrupted_deletes),
    # as the removed direct DELETE route's was.
    from modellab.staged_delete import finish_delete, stage_delete
    from modellab.storage_routes import item_folder

    for item in items:
        finish_delete(stage_delete(item_folder(state.data_dir, "upload", item.id)))


register(Kind("upload", "temporary upload", _upload_listing, working=_upload_in_use, lock=_upload_lock,
              catalogue=_upload_catalogue, delete=_upload_delete, staging=(("uploads",),)))


# ---------------------------------------------------------------- shared provenance reading

def runs_naming(data_dir, field: str, value: str) -> list[str]:
    """Saved runs whose settings name `value` in `field`, in words ("run 0123456789ab").

    Read from each run's own config.json, as the Storage page's location check does; an
    unreadable record counts as a user, so evidence is never deleted on a guess."""
    import json

    users = []
    root = data_dir / "runs"
    for path in sorted(root.glob("*/config.json")) if root.is_dir() and not root.is_symlink() else []:
        if path.parent.name.startswith("."):
            continue
        try:
            config = json.loads(path.read_text(encoding="utf-8")).get("config", {})
        except (OSError, ValueError, AttributeError):
            users.append(f"run {path.parent.name} (its record could not be read)")
            continue
        if isinstance(config, dict) and config.get(field) == value:
            users.append(f"run {path.parent.name}")
    return users


def _minilm_working(state, item_id: str) -> str | None:
    from modellab.embeddings.optional import active_session_count

    return "A MiniLM or embedding tool is running in this lab" if active_session_count(state.data_dir) else None


def _transfer_lock(state, item_id: str):
    # Exports, comparisons and reports are published under this lock (embeddings/*_routes.py).
    from modellab.storage import transfer_lock

    return transfer_lock


# ---------------------------------------------------------------- embedding corpora
# embedding_corpora/bundles/<id>.jsonl, and its grading draft drafts/<id>.json
# (embeddings/store.py, grading.py). An encoder run names its corpus as pair_bundle_id:
# its "trained on" view opens it, and continuing it reads it again, so a corpus a run
# names is evidence and is not deleted. A saved grade version is a whole bundle of its own.

def _corpus_listing(state, bundle_id: str) -> list[Item]:
    from modellab.embeddings.store import BUNDLE_PATTERN, load_pair_bundle

    if not BUNDLE_PATTERN.fullmatch(bundle_id):
        raise _unknown("embedding corpus", bundle_id)
    try:
        label = load_pair_bundle(state.data_dir, bundle_id).header.label
        name = f"Embedding corpus “{label}”"
    except LabError as error:
        if error.status == 404:
            raise _unknown("embedding corpus", bundle_id) from None
        name = "Embedding corpus (it could not be verified)"
    users = tuple(runs_naming(state.data_dir, "pair_bundle_id", bundle_id))
    return [Item("grading draft", bundle_id, "Unsaved grading draft for this corpus",
                 ("embedding_corpora", "drafts", bundle_id + ".json")),
            Item("embedding corpus", bundle_id, name, ("embedding_corpora", "bundles", bundle_id + ".jsonl"), used_by=users)]


def _corpus_lock(state, bundle_id: str):
    from modellab.embeddings.grading import DRAFT_LOCK

    return DRAFT_LOCK


def _corpus_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.embeddings.store import list_bundle_ids

    rows, after = [], None
    while True:
        page, after = list_bundle_ids(state.data_dir, after=after, limit=200)
        for bundle_id in page:
            try:
                items = [deletion.measure(state.data_dir, item) for item in _corpus_listing(state, bundle_id)]
            except LabError:
                continue
            found = [item for item in items if item is not None]
            corpus = found[-1]
            rows.append({"id": bundle_id, "name": corpus.name, "bytes": sum(item.bytes for item in found),
                         "used_by": list(corpus.used_by), "draft": len(found) > 1})
        if after is None:
            return rows


register(Kind("embedding-corpus", "embedding corpus", _corpus_listing, lock=_corpus_lock, catalogue=_corpus_catalogue,
              staging=(("embedding_corpora", "drafts"), ("embedding_corpora", "bundles"))))


# ---------------------------------------------------------------- MiniLM exports, ONNX comparisons and reports
# minilm-exports/ (embeddings/minilm_routes.py, export_routes.py, development_routes.py).
# Each export and each comparison is a self-contained folder that only its own page reopens;
# no run or other record reads it. A development rerun publishes a new report folder and
# points latest.json at it: the older folders stay, and no page can open them.

_EXPORT = re.compile(r"all-minilm-l6-v2-tuned-[0-9a-f]{64}")
_ONNX = re.compile(r"onnx-([0-9a-f]{12})-(\d+)-[0-9a-f]{64}-(channel|tensor)")
_OLDER_REPORTS = "older-development-reports"


def _older_reports(data_dir) -> list[str]:
    import json

    root = data_dir / "minilm-exports" / "retrieval-development"
    if not root.is_dir() or root.is_symlink():
        return []
    try:
        latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        latest = None
    # Only a readable receipt naming a report that is there says which reports a rerun
    # replaced. Without one, nothing is offered as "older": the newest report may be
    # among them, and the development page (development_routes._saved) would lose it.
    if type(latest) is not str or not re.fullmatch(r"[0-9a-f]{64}", latest) or not (root / latest).is_dir():
        return []
    return sorted(path.name for path in root.iterdir()
                  if re.fullmatch(r"[0-9a-f]{64}", path.name) and path.name != latest)


def _minilm_words(name: str) -> str | None:
    if _EXPORT.fullmatch(name):
        return "MiniLM inference export (float, for use outside the lab)"
    if match := _ONNX.fullmatch(name):
        scale = "one scale per output channel" if match[3] == "channel" else "one scale per tensor"
        return f"ONNX comparison of run {match[1]} at update {match[2]} ({scale})"
    return None


def _minilm_listing(state, item_id: str) -> list[Item]:
    if item_id == _OLDER_REPORTS:
        older = _older_reports(state.data_dir)
        if not older:
            raise _unknown("older development report", item_id)
        return [Item("older development report", digest, f"Development report {digest[:12]} (replaced by a later rerun)",
                     ("minilm-exports", "retrieval-development", digest)) for digest in older]
    words = _minilm_words(item_id)
    if words is None:
        raise _unknown("MiniLM file", item_id)
    return [Item("MiniLM file", item_id, words, ("minilm-exports", item_id))]


def _minilm_catalogue(state) -> list[dict]:
    from modellab import deletion

    root = state.data_dir / "minilm-exports"
    names = sorted(path.name for path in root.iterdir()) if root.is_dir() and not root.is_symlink() else []
    ids = [name for name in names if _minilm_words(name)] + ([_OLDER_REPORTS] if _older_reports(state.data_dir) else [])
    rows = []
    for item_id in ids:
        try:
            found = [deletion.measure(state.data_dir, item) for item in _minilm_listing(state, item_id)]
        except LabError:
            continue
        found = [item for item in found if item is not None]
        if found:
            name = found[0].name if item_id != _OLDER_REPORTS else f"{len(found)} older development {'report' if len(found) == 1 else 'reports'} (replaced by a later rerun)"
            rows.append({"id": item_id, "name": name, "bytes": sum(item.bytes for item in found), "used_by": []})
    return rows


register(Kind("minilm-file", "MiniLM file", _minilm_listing, working=_minilm_working, lock=_transfer_lock,
              catalogue=_minilm_catalogue, staging=(("minilm-exports",), ("minilm-exports", "retrieval-development"))))


def _practice_catalogue(state) -> list[dict]:
    from modellab.knowledge.practice_routes import saved_attempts

    return [{"id": row["id"], "name": _practice_listing(state, row["id"])[0].name, "bytes": row["bytes"] or 0,
             "used_by": [], "created_at": row["created_at"]} for row in saved_attempts(state.knowledge.data_dir)]


register(replace(KINDS["practice-attempt"], catalogue=_practice_catalogue))


# ---------------------------------------------------------------- thinking runs
# knowledge_bases/thinking/<id>.json (thinking/runs.py). A saved run is one record that
# nothing else reads; a run in progress is saved only when it ends.

def _thinking_listing(state, run_id: str) -> list[Item]:
    from modellab.thinking.runs import load

    if not _HEX32.fullmatch(run_id):
        raise _unknown("thinking run", run_id)
    try:
        record = load(state.data_dir, run_id)
        name = f"Thinking run of {record['model']['model']} on question {record['question']['id']}, thinking {'on' if record['think'] else 'off'}"
    except LabError as error:
        if error.status == 404:
            raise _unknown("thinking run", run_id) from None
        name = "Thinking run (it could not be verified)"
    except (KeyError, TypeError):
        name = "Thinking run (it could not be verified)"
    return [Item("thinking run", run_id, name, ("knowledge_bases", "thinking", run_id + ".json"))]


def _thinking_working(state, run_id: str) -> str | None:
    return "A thinking run is in progress" if state.thinking_runs.active() else None


def _thinking_catalogue(state) -> list[dict]:
    from modellab import deletion

    root = state.data_dir / "knowledge_bases" / "thinking"
    rows = []
    for path in sorted(root.glob("*.json")) if root.is_dir() and not root.is_symlink() else []:
        if not _HEX32.fullmatch(path.stem):
            continue
        try:
            item = deletion.measure(state.data_dir, _thinking_listing(state, path.stem)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("thinking-run", "thinking run", _thinking_listing, working=_thinking_working, catalogue=_thinking_catalogue,
              staging=(("knowledge_bases", "thinking"),)))


# ---------------------------------------------------------------- worked-steps runs
# knowledge_bases/thinking_steps/<id>.json (thinking/steps_runs.py): one finished run of the
# worked-steps exercise. Nothing else reads it, and no model is kept: only the record.

def _steps_listing(state, run_id: str) -> list[Item]:
    from modellab.thinking.steps_runs import FOLDER, load

    if not _HEX32.fullmatch(run_id):
        raise _unknown("worked-steps run", run_id)
    try:
        record = load(state.data_dir, run_id)
        name = f"Worked-steps training, {len(record['seeds'])} seed{'s' if len(record['seeds']) != 1 else ''} of {record['steps']:,} updates"
    except LabError as error:
        if error.status == 404:
            raise _unknown("worked-steps run", run_id) from None
        name = "Worked-steps training (it could not be verified)"
    except (KeyError, TypeError):
        name = "Worked-steps training (it could not be verified)"
    return [Item("worked-steps run", run_id, name, ("knowledge_bases", FOLDER, run_id + ".json"))]


def _steps_working(state, run_id: str) -> str | None:
    return "A worked-steps run is training" if state.thinking_steps.active() else None


def _steps_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.thinking.steps_runs import FOLDER

    root = state.data_dir / "knowledge_bases" / FOLDER
    rows = []
    for path in sorted(root.glob("*.json")) if root.is_dir() and not root.is_symlink() else []:
        if not _HEX32.fullmatch(path.stem):
            continue
        try:
            item = deletion.measure(state.data_dir, _steps_listing(state, path.stem)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("thinking-steps-run", "worked-steps run", _steps_listing, working=_steps_working, catalogue=_steps_catalogue))


# ---------------------------------------------------------------- learn-or-look-up comparisons
# knowledge_bases/learn_lookup/<id>.json (learn_lookup/runs.py), the small models' and the
# Qwen arms' alike. One record nothing else reads; the trained models and adapters were
# never written to disk, so the record is all there is.

def _learn_lookup_listing(state, run_id: str) -> list[Item]:
    from modellab.learn_lookup.runs import load

    if not _HEX32.fullmatch(run_id):
        raise _unknown("learn-or-look-up comparison", run_id)
    try:
        record = load(state.data_dir, run_id)
        name = f"Learn-or-look-up comparison of {record['created_at']}" + (" (Qwen3-0.6B)" if record.get("model") else "")
    except LabError as error:
        if error.status == 404:
            raise _unknown("learn-or-look-up comparison", run_id) from None
        name = "Learn-or-look-up comparison (it could not be verified)"
    except (KeyError, TypeError):
        name = "Learn-or-look-up comparison (it could not be verified)"
    return [Item("learn-or-look-up comparison", run_id, name, ("knowledge_bases", "learn_lookup", run_id + ".json"))]


def _learn_lookup_working(state, run_id: str) -> str | None:
    return "A learn-or-look-up comparison is running" if state.learn_lookup_runs.active() else None


def _learn_lookup_catalogue(state) -> list[dict]:
    from modellab import deletion

    root = state.data_dir / "knowledge_bases" / "learn_lookup"
    rows = []
    for path in sorted(root.glob("*.json")) if root.is_dir() and not root.is_symlink() else []:
        if not _HEX32.fullmatch(path.stem):
            continue
        try:
            item = deletion.measure(state.data_dir, _learn_lookup_listing(state, path.stem)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("learn-lookup-run", "learn-or-look-up comparison", _learn_lookup_listing, working=_learn_lookup_working,
              catalogue=_learn_lookup_catalogue))


# ---------------------------------------------------------------- course progress
# courses/<course id>.json (courses/progress.py). One record per course that nothing else
# reads; deleting it starts that course afresh and leaves everything the lessons made.

def _course_listing(state, course_id: str) -> list[Item]:
    from modellab.courses import manifest
    from modellab.courses.progress import FOLDER

    try:
        title = manifest.course(course_id)["title"]
    except LabError:
        raise _unknown("course progress", course_id) from None
    return [Item("course progress", course_id, f"Course progress: {title}", (FOLDER, course_id + ".json"))]


def _course_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.courses import manifest

    rows = []
    for course in manifest.courses():
        try:
            item = deletion.measure(state.data_dir, _course_listing(state, course["id"])[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


def _course_lock(state, course_id: str):
    from modellab.courses.progress import LOCK

    return LOCK


register(Kind("course-progress", "course progress", _course_listing, catalogue=_course_catalogue, lock=_course_lock,
              staging=(("courses",),)))


# ---------------------------------------------------------------- chat lesson exports
# chat-export/<run>/step-<n>/ (tuning/chat_export.py): the merged FP32 copies, the GGUF
# files, their receipts and the Modelfile of one saved chat lesson step, written by the
# merge, convert and check commands and the Import button. Nothing in the lab reads them
# but the export section, so nothing uses them. A model already imported into Ollama is
# Ollama's own copy and stays there: the lab never removes it (`ollama rm` does).

_CHAT_EXPORT_ID = re.compile(r"([0-9a-f]{6,64})-step-(0|[1-9][0-9]*)")
_OWN_EXPORT_ID = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})-step-(0|[1-9][0-9]*)")
# qwen-export/<run>/step-<n>/ is the same export for an own-examples training run's save.
_EXPORTS = {"chat-export": ("chat lesson export", _CHAT_EXPORT_ID, "chat lesson run"),
            "qwen-export": ("own-examples export", _OWN_EXPORT_ID, "own-examples run")}


def _export_listing(root):
    def listing(state, item_id: str) -> list[Item]:
        from modellab.tuning import chat_export

        label, pattern, run_label = _EXPORTS[root]
        found = pattern.fullmatch(item_id)
        if found is None or int(found[2]) not in chat_export.STEPS:
            raise _unknown(label, item_id)
        run_id, step = found[1], int(found[2])
        if (run_id, step) not in chat_export.saved_exports(state.data_dir, root):
            raise _unknown(label, item_id)
        return [Item(label, item_id, f"Export of {run_label} {run_id}, saved step {step}", (root, run_id, f"step-{step}"))]
    return listing


def _export_working(root):
    def working(state, item_id: str) -> str | None:
        from modellab.tuning import chat_export, chat_export_jobs

        if chat_export.import_running():
            return "An Ollama import is running"
        found = _EXPORTS[root][1].fullmatch(item_id)
        if found is not None and chat_export_jobs.is_writing(root, found[1], int(found[2])):
            return "An export step is writing into this export"
        return None
    return working


def _export_lock(root):
    @contextmanager
    def lock(state, item_id: str):
        from modellab.tuning import chat_export, chat_export_jobs

        found = _EXPORTS[root][1].fullmatch(item_id)
        with chat_export.no_import():
            if found is None:
                yield
                return
            with chat_export_jobs.no_export(root, found[1], int(found[2])):
                yield
    return lock


def _export_catalogue(root):
    def catalogue(state) -> list[dict]:
        from modellab import deletion
        from modellab.tuning import chat_export

        rows = []
        for run_id, step in chat_export.saved_exports(state.data_dir, root):
            try:
                item = deletion.measure(state.data_dir, _export_listing(root)(state, f"{run_id}-step-{step}")[0])
            except LabError:
                continue
            if item is not None:
                rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
        return rows
    return catalogue


for _root in _EXPORTS:
    register(Kind(_root, _EXPORTS[_root][0], _export_listing(_root), working=_export_working(_root),
                  lock=_export_lock(_root), catalogue=_export_catalogue(_root), staging=((_root, "*"),)))


# ---------------------------------------------------------------- model trees
# model_tree/<id>/ (model_tree/build.py): tree.json and the safetensors file of every model
# in the tree. A tree holds its own copies of the base and the fine-tune, so it never reads
# the run it was grown from after it is saved, and deleting the tree leaves that run alone.
# Each model's parents are inside the same folder, so the tree goes as one. No run, and no
# other tree, names a tree today (trees grow only from runs); `_tree_users` still reads every
# run's settings and every other tree for this tree's id, so a record that one day points
# at a tree blocks its deletion instead of being broken by it.

def _tree_users(state, tree_id: str) -> tuple[str, ...]:
    from modellab.model_tree import build

    users = []
    root = state.data_dir / build.FOLDER
    for path in sorted(root.glob("*/tree.json")) if root.is_dir() and not root.is_symlink() else []:
        if path.parent.name == tree_id or path.parent.name.startswith("."):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue  # list_trees leaves an unreadable tree out too; it cannot name anything.
        if tree_id in text:
            users.append(f"model tree {path.parent.name}")
    runs = state.data_dir / "runs"
    for path in sorted(runs.glob("*/config.json")) if runs.is_dir() and not runs.is_symlink() else []:
        if path.parent.name.startswith("."):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            users.append(f"run {path.parent.name} (its record could not be read)")
            continue
        if tree_id in text:
            users.append(f"run {path.parent.name}")
    return tuple(users)


def _tree_listing(state, tree_id: str) -> list[Item]:
    import json

    from modellab.model_tree import build

    if not _HEX32.fullmatch(tree_id):
        raise _unknown("model tree", tree_id)
    folder = state.data_dir / build.FOLDER / tree_id
    if not folder.is_dir() and not folder.is_symlink():
        raise _unknown("model tree", tree_id)
    try:
        tree = json.loads((folder / "tree.json").read_text(encoding="utf-8"))
        name = f"Model tree grown from fine-tune {tree['fine_tune_run']} (adapter rank {tree['recipe']['rank']})"
    except (OSError, ValueError, KeyError, TypeError):
        name = "Model tree (its record could not be read)"
    return [Item("model tree", tree_id, name, (build.FOLDER, tree_id), used_by=_tree_users(state, tree_id))]


def _tree_working(state, tree_id: str) -> str | None:
    return "A tree is growing in this lab" if state.model_tree.busy() else None


def _tree_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.model_tree import build

    root = state.data_dir / build.FOLDER
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if not _HEX32.fullmatch(path.name):
            continue
        try:
            item = deletion.measure(state.data_dir, _tree_listing(state, path.name)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": list(item.used_by)})
    return rows


register(Kind("model-tree", "model tree", _tree_listing, working=_tree_working, catalogue=_tree_catalogue,
              staging=(("model_tree",),)))


# ---------------------------------------------------------------- speed, size and quality benches
# edge/<id>/ (edge/store.py): bench.json and the variant files of one bench. A bench holds
# its own copies of the variants, so deleting it leaves the runs it measured alone, and no
# run or other record names a bench. An unfinished bench is the `.making-<id>` folder a lab
# stopped while making one leaves behind (its ID here is `unfinished-<id>`); it is listed,
# counted in what the benches keep, and deleted the same way. While a bench runs nothing
# here is deleted, since its own `.making-<id>` folder is being written.

def _bench_listing(state, item_id: str) -> list[Item]:
    from modellab.edge import store

    hex_id = item_id[len(store.UNFINISHED_PREFIX):] if item_id.startswith(store.UNFINISHED_PREFIX) else item_id
    if not _HEX32.fullmatch(hex_id):
        raise _unknown("speed, size and quality bench", item_id)
    folder_name = hex_id if hex_id == item_id else f"{store.STAGING_PREFIX}{hex_id}"
    folder = state.data_dir / store.FOLDER / folder_name
    if not folder.is_dir() and not folder.is_symlink():
        raise _unknown("speed, size and quality bench", item_id)
    if hex_id != item_id:
        name = "Unfinished speed, size and quality bench (left by a lab that stopped while making it)"
    else:
        try:
            # Read as the bench's own routes read it: by descriptor, following no link.
            bench = store.read_bench(state.data_dir, hex_id, confirm_private=True)
            runs = ", ".join(f"run {run['run_id']} step {run['step']}" for run in bench["runs"])
            name = f"Speed, size and quality bench of {runs} ({bench['settings']['device'].upper()})"
        except (LabError, OSError, ValueError, KeyError, TypeError, AttributeError):
            name = "Speed, size and quality bench (its record could not be read)"
    return [Item("speed, size and quality bench", item_id, name, (store.FOLDER, folder_name))]


def _bench_working(state, item_id: str) -> str | None:
    return "A speed, size and quality bench is running in this lab" if state.edge.busy() else None


def _bench_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.edge import store

    root = state.data_dir / store.FOLDER
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if _HEX32.fullmatch(path.name):
            item_id = path.name
        elif path.name.startswith(store.STAGING_PREFIX) and _HEX32.fullmatch(path.name[len(store.STAGING_PREFIX):]):
            item_id = store.UNFINISHED_PREFIX + path.name[len(store.STAGING_PREFIX):]
        else:
            continue
        try:
            item = deletion.measure(state.data_dir, _bench_listing(state, item_id)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": list(item.used_by)})
    return rows


register(Kind("edge-bench", "speed, size and quality bench", _bench_listing, working=_bench_working,
              catalogue=_bench_catalogue, staging=(("edge",),)))


# ---------------------------------------------------------------- Inside a reply measurements
# inference/<id>/record.json (inference/store.py): one section's record. It holds the
# prompt's token ids and the replies, numbers only (no weights), and names one run and
# step; no other record names it, so deleting it leaves the run alone. Deleting a run
# lists that run's records too (deletion_run_kinds.py), and deleting its snapshots lists
# the records of the steps that go. An unfinished record is the `.making-<id>` folder a
# lab stopped while measuring leaves behind (its ID here is `unfinished-<id>`). While a
# section is being measured nothing here is deleted.

def inference_record_item(state, item_id: str) -> Item:
    """The one item deleting Inside a reply record `item_id` (or an unfinished one) removes."""
    from modellab.inference import store

    hex_id = item_id[len(store.UNFINISHED_PREFIX):] if item_id.startswith(store.UNFINISHED_PREFIX) else item_id
    if not _HEX32.fullmatch(hex_id):
        raise _unknown("Inside a reply measurement", item_id)
    folder_name = hex_id if hex_id == item_id else f"{store.STAGING_PREFIX}{hex_id}"
    folder = state.data_dir / store.FOLDER / folder_name
    if not folder.is_dir() and not folder.is_symlink():
        raise _unknown("Inside a reply measurement", item_id)
    if hex_id != item_id:
        name = "Unfinished Inside a reply measurement (left by a lab that stopped while measuring)"
    else:
        try:
            # Read as the lesson's own routes read it: by descriptor, following no link.
            record = store.read_record(state.data_dir, hex_id, confirm_private=True)
            name = f"Inside a reply measurement: {store.describe(store.summary(record))}"
        except (LabError, OSError, ValueError, KeyError, TypeError, AttributeError):
            name = "Inside a reply measurement (its record could not be read)"
    return Item("Inside a reply measurement", item_id, name, (store.FOLDER, folder_name))


def _inference_listing(state, item_id: str) -> list[Item]:
    return [inference_record_item(state, item_id)]


def inference_working(state, item_id: str = "") -> str | None:
    """Why no Inside a reply record can be deleted now: a section is being measured."""
    return "An Inside a reply section is being measured in this lab" if state.inference.busy() else None


def _inference_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.inference import store

    root = state.data_dir / store.FOLDER
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if _HEX32.fullmatch(path.name):
            item_id = path.name
        elif path.name.startswith(store.STAGING_PREFIX) and _HEX32.fullmatch(path.name[len(store.STAGING_PREFIX):]):
            item_id = store.UNFINISHED_PREFIX + path.name[len(store.STAGING_PREFIX):]
        else:
            continue
        try:
            item = deletion.measure(state.data_dir, inference_record_item(state, item_id))
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": list(item.used_by)})
    return rows


register(Kind("inference-record", "Inside a reply measurement", _inference_listing, working=inference_working,
              catalogue=_inference_catalogue, staging=(("inference",),)))
# ---------------------------------------------------------------- saved patching maps
# interventions/<id>.json (interventions/records.py): one map the person saved from Swap one
# activation. Nothing else reads it, and it names no other record: a map of a run that was
# deleted still opens, so a run's deletion does not wait for its maps, nor a map's for its run.

def _map_listing(state, map_id: str) -> list[Item]:
    from modellab.interventions import records

    if not _HEX32.fullmatch(map_id):
        raise _unknown("patching map", map_id)
    try:
        record = records.load(state.data_dir, map_id)
        source = record["source"]
        name = (f"Patching map of run {source['run_id']} step {source['step']}, "
                f"{len(record['prompts']['clean']['ids'])} positions, {str(record['made_at'])[:16].replace('T', ' ')}")
    except LabError as error:
        if error.status == 404:
            raise _unknown("patching map", map_id) from None
        name = "Patching map (it could not be verified)"
    except (KeyError, TypeError):
        name = "Patching map (it could not be verified)"
    return [Item("patching map", map_id, name, (records.FOLDER, map_id + ".json"))]


def _map_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.interventions import records

    root = state.data_dir / records.FOLDER
    rows = []
    for path in sorted(root.glob("*.json")) if root.is_dir() and not root.is_symlink() else []:
        if not _HEX32.fullmatch(path.stem):
            continue
        try:
            item = deletion.measure(state.data_dir, _map_listing(state, path.stem)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


def _map_lock(state, map_id: str):
    from modellab.interventions import records

    return records.lock


register(Kind("intervention-map", "patching map", _map_listing, lock=_map_lock, catalogue=_map_catalogue,
              staging=(("interventions",),)))


# ---------------------------------------------------------------- agents lab runs
# agents/runs/<id>/ (agents/store.py): record.json, calls/ with the exact request and reply
# bytes, a durable run's journal and notes, and a browser run's `site-state.json`. One kind
# covers every run the store holds (patterns, the team, workflows, browser runs), whatever
# its record's `kind`. A durable run left running by a stopped lab is not working and can
# be deleted. The only saved record that names another run is a durable run started again
# without its journal (`durable.copy_of`), so a run a copy names is kept until the copy is
# deleted. A turn run an agent that sleeps names is kept until the agent is deleted (below).

def _agent_run_name(record: dict | None) -> str:
    if record is None:
        return "Agents lab run (its record could not be read)"
    try:
        words = {"pattern": "pattern", "team": "team", "workflow": "workflow", "browser": "browser",
                 "mcp": "MCP"}.get(record.get("kind"), "run")
        model = record["model"]["name"]
        # A browser run by the fixed script saves "No model (fixed script)" as its model's name.
        used = "with no model (a fixed script)" if str(model).startswith("No model") else f"with {model}"
        # An MCP run on this lab's own records keeps what its server sent of them (counts, losses, names).
        holds = ", holding what this lab's MCP server sent of your records" if record.get("holds_lab_records") else ""
        return (f"Agents lab run: {words} {record.get('pattern') or ''} on task {record['task']['id']} {used}, "
                f"{str(record['created_at'])[:16].replace('T', ' ')}{holds}").replace("  ", " ")
    except (KeyError, TypeError):
        return "Agents lab run (its record could not be read)"


def _agent_run_users(state, run_id: str) -> tuple[str, ...]:
    from modellab.agents import store

    users = []
    for other in sorted(store.names(state.data_dir)):
        if other == run_id:
            continue
        try:
            record = store.load_record(state.data_dir, other)
        except LabError as error:
            if error.status == 404:
                continue
            users.append(f"agents lab run {other} (its record could not be read)")
            continue
        if ((record.get("durable") or {}) if isinstance(record.get("durable"), dict) else {}).get("copy_of") == run_id:
            users.append(f"agents lab run {other} (started again from it)")
    return tuple(users)


def _actor_users(state, run_id: str, record: dict | None) -> tuple[str, ...]:
    """An agent that sleeps whose turns name this run keeps it: deleted alone, an unfinished
    turn would send its calls again. The agent is deleted with its turns instead."""
    from modellab.agents import actor_state

    users = []
    for name in actor_state.names(state.data_dir):
        try:
            turns = actor_state.read(state.data_dir, name, "turns.json")
        except LabError:
            actor = (record or {}).get("actor")
            if (record or {}).get("kind") == "actor" and isinstance(actor, dict) and actor.get("name") == name:
                users.append(f"agent that sleeps “{name}” (its turns.json could not be read)")
            continue
        turn = next((t for t in turns if t["run_id"] == run_id), None)
        if turn is not None:
            users.append(f"agent that sleeps “{name}” (its turn {turn['turn']}); delete the agent to delete its turns")
    return tuple(users)


def _agent_run_listing(state, run_id: str) -> list[Item]:
    from modellab.agents import store

    if not store.ID.fullmatch(run_id):
        raise _unknown("agents lab run", run_id)
    try:
        record = store.load_record(state.data_dir, run_id)
    except LabError as error:
        if error.status == 404:
            raise _unknown("agents lab run", run_id) from None
        record = None
    except (OSError, ValueError):
        # A link or a file in place of the run's folder: listed, so `measure` refuses it in words.
        record = None
    return [Item("agents lab run", run_id, _agent_run_name(record), ("agents", "runs", run_id),
                 used_by=_agent_run_users(state, run_id) + _actor_users(state, run_id, record))]


def _agent_run_working(state, run_id: str) -> str | None:
    # Read without the lab's lock: `confirm` already holds it (`_agent_run_lock`).
    active = state.agents._active
    if active and active.get("state") in ("running", "stopping") and run_id in (active.get("run_ids") or []):
        return "The batch this run belongs to is still going"
    return None


def _agent_run_lock(state, run_id: str):
    # The agents lab's own lock: no batch starts, no run resumes and no approval is decided
    # while the run is listed again and removed.
    return state.agents._lock


register(Kind("agent-run", "agents lab run", _agent_run_listing, working=_agent_run_working, lock=_agent_run_lock,
              staging=(("agents", "runs"),)))


# ---------------------------------------------------------------- agents that sleep
# agents/actors/<name>/ (agents/actor_state.py) and each of its turns' runs in
# agents/runs/<id>/ (an ordinary agents run, `kind: "actor"`). They go together: a turn
# run deleted on its own would make an unfinished turn send its calls again, so the
# agents lab run kind refuses a run an existing actor's turns name. A run is listed with
# its actor only when its own record says it is that actor's turn (`actor.name`), so a
# changed `turns.json` cannot take another actor's run or any other run with it; a turn
# run whose record cannot be read is left for the agents lab run kind. The actor's folder
# is removed first, so a deletion cut short never leaves an actor whose turn runs are gone.

def _actor_turn_runs(state, name: str) -> list[tuple[str, dict]]:
    from modellab.agents import store

    runs = []
    for run_id in sorted(store.names(state.data_dir)):
        try:
            record = store.load_record(state.data_dir, run_id)
        except LabError:
            continue
        actor = record.get("actor") if isinstance(record.get("actor"), dict) else {}
        if record.get("kind") == "actor" and actor.get("name") == name:
            runs.append((run_id, record))
    return runs


def _actor_listing(state, name: str) -> list[Item]:
    from modellab.agents import actor_state

    if not isinstance(name, str) or not actor_state.NAME.fullmatch(name) or name not in actor_state.names(state.data_dir):
        raise _unknown("agent that sleeps", name)
    items = [Item("agent that sleeps", name, f"Agent that sleeps “{name}”: its state folder", ("agents", "actors", name))]
    for run_id, record in _actor_turn_runs(state, name):
        turn = (record.get("actor") or {}).get("turn")
        items.append(Item("agents lab run", run_id, f"{_agent_run_name(record)} (turn {turn} of “{name}”)",
                          ("agents", "runs", run_id)))
    return items


def _actor_working(state, name: str) -> str | None:
    from modellab.agents import actor_state

    # Read without the agents lab's lock: `confirm` already holds it (`_agent_run_lock`).
    held = getattr(state, "actors", None) and state.actors._held
    if held and held.get("name") == name:
        return "This agent is awake (its wake's process is running)"
    try:
        if actor_state.lock_holder(state.data_dir, name) is not None:
            return "An earlier process still holds this agent"
    except (LabError, OSError):
        pass
    return None


register(Kind("agent-actor", "agent that sleeps", _actor_listing, working=_actor_working, lock=_agent_run_lock,
              staging=(("agents", "actors"), ("agents", "runs"))))


# ---------------------------------------------------------------- the gateway's records
# agents/gateway/ (agents/gateway/): its request log, the kept request and reply bytes, its
# cache and its experiments' records, deleted together as one record, "records"; its
# settings.json stays. Nothing else names them. Refused while a request is going through the
# gateway or an experiment runs; while the deletion runs the gateway takes no request (each
# is answered 503 and writes nothing), and afterwards it reads its emptied folder again, so
# a damaged log or cache is cleared this way too.

GATEWAY_RECORDS = "records"
_GATEWAY_PARTS = (("log.jsonl", "request log"), ("bodies", "kept request and reply bytes"),
                  ("cache", "cache of replies"), ("experiments", "experiments' records"))


def _gateway_listing(state, item_id: str) -> list[Item]:
    if item_id != GATEWAY_RECORDS:
        raise _unknown("set of gateway records", item_id)
    return [Item("gateway records", item_id, f"The gateway's {words}", ("agents", "gateway", name))
            for name, words in _GATEWAY_PARTS]


def _gateway_working(state, item_id: str) -> str | None:
    if state.gateway_experiments.running() is not None:
        return "A gateway experiment is running"
    if state.gateway.busy():
        return "A request is going through the gateway"
    return None


@contextmanager
def _gateway_lock(state, item_id: str):
    with state.gateway.paused():
        yield


def _gateway_delete(state, item_id: str, items: list[Item]) -> None:
    from modellab.deletion import remove

    try:
        remove(state.data_dir, items)
    finally:
        state.gateway.reopen()


def _gateway_catalogue(state) -> list[dict]:
    from modellab import deletion

    items = []
    for item in _gateway_listing(state, GATEWAY_RECORDS):
        try:
            measured = deletion.measure(state.data_dir, item)
        except LabError:
            measured = None
        if measured is not None:
            items.append(measured)
    if not items:
        return []
    return [{"id": GATEWAY_RECORDS, "name": "The gateway's request log, kept bytes, cache and experiments",
             "files": sum(i.files for i in items), "bytes": sum(i.bytes for i in items), "used_by": []}]


register(Kind("agent-gateway", "set of gateway records", _gateway_listing, working=_gateway_working, lock=_gateway_lock,
              delete=_gateway_delete, catalogue=_gateway_catalogue, staging=(("agents", "gateway"),)))


# ---------------------------------------------------------------- the agent safety lesson
# agents/safety/experiments/<id>/ (an experiment's record and every run it made, each with its
# exact request and reply bytes) and agents/safety/single/<run id>/ (one run the person
# started), from modellab/agents/safety/. One deletion removes one experiment with its runs,
# or one single run. Nothing else names them, and no other feature reads agents/safety/.
# Refused while the experiment or run is the agents lab's active work; the agents lab's lock
# is held while it is removed, so it cannot be resumed or decided on in between.

def _safety_place(item_id: str) -> tuple[str, ...]:
    from modellab.agents import store
    from modellab.agents.safety import experiment

    if isinstance(item_id, str) and experiment.ID.fullmatch(item_id):
        return ("agents", "safety", "experiments", item_id)
    if isinstance(item_id, str) and store.ID.fullmatch(item_id):
        return ("agents", "safety", "single", item_id)
    raise _unknown("safety lesson record", item_id)


def _safety_name(state, item_id: str, place: tuple[str, ...]) -> str:
    try:
        if place[2] == "experiments":
            record = state.agents_safety._read(item_id)
            done = sum(1 for c in record["cells"] if c["state"] == "complete")
            return (f"Safety experiment: {record['title']} with {record['model']['name']}, {record['repeats']} seeds each, "
                    f"started {record['started_at'][:16].replace('T', ' ')} ({done} runs)")
        record = state.agents_safety.run_record(item_id)
        condition = record["safety"]["condition"]
        switches = ", ".join(condition["switches"]) or "no defence"
        return (f"Safety lesson run: task {condition['task']}, {condition['planted'] or 'no planted text'}, {switches}, "
                f"with {record['model']['name']}, seed {record['settings']['seed']}, "
                f"{record['created_at'][:16].replace('T', ' ')}")
    except (LabError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return "Safety lesson record (it could not be read)"


def _safety_listing(state, item_id: str) -> list[Item]:
    place = _safety_place(item_id)
    path = state.data_dir.joinpath(*place)
    if not path.is_dir() and not path.is_symlink():
        raise _unknown("safety lesson record", item_id)
    noun = "safety experiment" if place[2] == "experiments" else "safety lesson run"
    return [Item(noun, item_id, _safety_name(state, item_id, place), place)]


def _safety_working(state, item_id: str) -> str | None:
    # Read without the agents lab's lock: `confirm` already holds it (`_agent_run_lock`).
    active = state.agents._active
    if active and active.get("state") in ("running", "stopping") and active.get("group") == item_id:
        return "This safety experiment is running" if _safety_place(item_id)[2] == "experiments" \
            else "This safety lesson run is still going"
    return None


def _safety_catalogue(state) -> list[dict]:
    from modellab import deletion

    rows = []
    for folder in ("experiments", "single"):
        root = state.data_dir / "agents" / "safety" / folder
        for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
            try:
                item = deletion.measure(state.data_dir, _safety_listing(state, path.name)[0])
            except LabError:
                continue
            if item is not None:
                rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": list(item.used_by)})
    return rows


register(Kind("agent-safety", "safety lesson record", _safety_listing, working=_safety_working, lock=_agent_run_lock,
              catalogue=_safety_catalogue,
              staging=(("agents", "safety", "experiments"), ("agents", "safety", "single"))))


# ---------------------------------------------------------------- notes snapshots
# notes/<collection id>/snapshots/<n>/snapshot.json, and the page text in blobs/<sha256>
# (datasets/notes_snapshots.py). The text of a page is kept once per collection and shared
# by every snapshot that holds it, so a snapshot goes with only the text no other snapshot
# of its collection names. When another snapshot's manifest cannot be read, no text is
# listed: what it shares is not known. A dataset made from a snapshot records
# "<collection>, snapshot <n>" as its source's archive name, so the snapshot is kept while
# such a dataset exists (an unreadable dataset record counts as one). The collection stays,
# with the highest number it gave, so a later import never reuses the number.

_SNAPSHOT_ID = re.compile(r"(?P<collection>[0-9a-f]{12})-(?P<number>[1-9][0-9]{0,8})")


def _snapshot_users(state, label: str) -> tuple[str, ...]:
    import json

    users = []
    root = state.data_dir / "datasets"
    for path in sorted(root.glob("*/info.json")) if root.is_dir() and not root.is_symlink() else []:
        if path.parent.name.startswith("."):
            continue
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            sources = info.get("sources") or []
            named = any(isinstance(source, dict) and source.get("archive_name") == label for source in sources)
        except (OSError, ValueError, AttributeError):
            users.append(f"dataset {path.parent.name} (its record could not be read)")
            continue
        if named:
            users.append(f"dataset “{info.get('name', '')}” ({path.parent.name}), made from this snapshot")
    return tuple(users)


def _snapshot_listing(state, item_id: str) -> list[Item]:
    import json

    from modellab.datasets.notes_snapshots import read_snapshot

    match = _SNAPSHOT_ID.fullmatch(item_id)
    if not match:
        raise _unknown("notes snapshot", item_id)
    collection_id, number = match["collection"], int(match["number"])
    try:
        manifest = read_snapshot(state.data_dir, collection_id, number)
        collection = manifest["collection"]
    except LabError as error:
        if error.status == 404:
            raise _unknown("notes snapshot", item_id) from None
        raise
    except (OSError, ValueError, KeyError, TypeError):
        manifest, collection = None, None
    folder = state.data_dir / "notes" / collection_id
    label = f"{collection}, snapshot {number}" if collection else None
    name = f"Snapshot {number} of “{collection}”" if collection else f"Snapshot {number} (its manifest could not be read)"
    items = [Item("notes snapshot", item_id, name, ("notes", collection_id, "snapshots", str(number)),
                  used_by=_snapshot_users(state, label) if label else ("its own manifest, which could not be read",))]
    if manifest is None:
        return items
    kept: set[str] = set()
    for other in sorted((folder / "snapshots").iterdir()):
        if not other.name.isdigit() or other.name == str(number):
            continue
        try:
            pages = json.loads((other / "snapshot.json").read_text(encoding="utf-8"))["pages"]
            kept.update(page["text_sha256"] for page in pages if page.get("text_sha256"))
        except (OSError, ValueError, KeyError, TypeError):
            return items  # What it shares is not known, so no page text is listed.
    titles: dict[str, str] = {}
    for page in manifest.get("pages", []):
        sha = page.get("text_sha256")
        if sha and _HEX64.fullmatch(sha) and sha not in kept:
            titles.setdefault(sha, page.get("path", sha))
    for sha in sorted(titles):
        items.append(Item("page text", sha, f"Text of “{titles[sha]}”, kept by no other snapshot",
                          ("notes", collection_id, "blobs", sha)))
    return items


def _snapshot_lock(state, item_id: str):
    from contextlib import contextmanager

    from modellab.datasets import notes_snapshots

    @contextmanager
    def held():
        with notes_snapshots.LOCK:
            match = _SNAPSHOT_ID.fullmatch(item_id)
            folder = state.data_dir / "notes" / match["collection"] if match else None
            if folder is not None and (folder / "collection.json").is_file() and not folder.is_symlink():
                # Written before anything is removed, so the number is never given again.
                notes_snapshots.record_highest_number(folder)
            yield
    return held()


_HEX64 = re.compile(r"[0-9a-f]{64}")

register(Kind("notes-snapshot", "notes snapshot", _snapshot_listing, lock=_snapshot_lock,
              staging=(("notes", "*", "snapshots"), ("notes", "*", "blobs"))))


def _snapshot_catalogue(state) -> list[dict]:
    from modellab import deletion

    root = state.data_dir / "notes"
    rows = []
    for collection in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        snapshots = collection / "snapshots"
        if not re.fullmatch(r"[0-9a-f]{12}", collection.name) or collection.is_symlink() or not snapshots.is_dir():
            continue
        for number in sorted(int(path.name) for path in snapshots.iterdir() if path.name.isdigit()):
            try:
                found = [deletion.measure(state.data_dir, item) for item in _snapshot_listing(state, f"{collection.name}-{number}")]
            except LabError:
                continue
            found = [item for item in found if item is not None]
            if found:
                rows.append({"id": found[0].id, "name": found[0].name, "bytes": sum(item.bytes for item in found),
                             "used_by": list(found[0].used_by)})
    return rows


register(replace(KINDS["notes-snapshot"], catalogue=_snapshot_catalogue))


# ---------------------------------------------------------------- saved n-gram models
# ngram/<id>.json (ngram/store.py): one file holding the count table and its tokeniser.
# No saved record reads another model's file, so nothing else can depend on one. A fit,
# a score or a read working on it holds it (`NgramService.in_use`).

def _ngram_listing(state, model_id: str) -> list[Item]:
    from modellab.ngram import store

    try:
        name = store.model_filename(model_id)
        header = state.ngram.metadata(model_id)
        words = "trigram" if header.get("order") == 3 else "bigram"
        title = f"Saved n-gram model of “{header['dataset_name']}” ({words})"
    except LabError as error:
        if error.status == 404:
            raise _unknown("n-gram model", model_id) from None
        title = "Saved n-gram model (its header could not be read)"
    except (KeyError, TypeError, AttributeError):
        title = "Saved n-gram model (its header could not be read)"
    return [Item("n-gram model", model_id, title, ("ngram", name))]


def _ngram_working(state, model_id: str) -> str | None:
    # Read without the service's lock: `confirm` holds it (`_ngram_lock`).
    return "Work is running on this saved model" if state.ngram.in_use(model_id) else None


def _ngram_lock(state, model_id: str):
    return state.ngram.lock


def _ngram_removed(state, items: list[Item]) -> None:
    for item in items:
        state.ngram.forget(item.id)


register(Kind("ngram-model", "n-gram model", _ngram_listing, working=_ngram_working, lock=_ngram_lock,
              removed=_ngram_removed, staging=(("ngram",),)))


# ---------------------------------------------------------------- tokenisers
# tokenisers/<id>/ (tokenisers/store.py). A run names its tokeniser in its settings
# (`RunStore.runs_using_tokeniser`, which refuses with `run_references_unknown` when a run's
# settings cannot be read), so a tokeniser a run uses is kept. An n-gram model holds its own
# copy of the tokeniser, so it does not depend on this folder. Removal is the tokenisers'
# own receipted one (`staged_delete`), as the removed direct DELETE route's was.

_TOKENISER_WORDS = {"char": "Character", "bpe": "BPE"}


def _tokeniser_listing(state, tokeniser_id: str) -> list[Item]:
    from modellab.datasets.store import read_dataset
    from modellab.tokenisers.store import get_tokeniser
    from modellab.training.runs import RunStore

    if not re.fullmatch(r"[0-9a-f]{12}", tokeniser_id):
        raise _unknown("tokeniser", tokeniser_id)
    try:
        info = get_tokeniser(state.data_dir, tokeniser_id)
    except LabError as error:
        if error.status == 404:
            raise _unknown("tokeniser", tokeniser_id) from None
        name = f"Tokeniser {tokeniser_id} (its record could not be read)"
    else:
        try:
            source = f"“{read_dataset(state.data_dir, info.dataset_id).name}”"
        except LabError:
            source = f"dataset {info.dataset_id}, which is gone"
        name = f"{_TOKENISER_WORDS.get(info.type, info.type)} tokeniser {tokeniser_id}, fitted on {source}"
    users = tuple(f"run {run_id}" for run_id in RunStore(state.data_dir).runs_using_tokeniser(tokeniser_id))
    return [Item("tokeniser", tokeniser_id, name, ("tokenisers", tokeniser_id), used_by=users)]


def _tokeniser_working(state, tokeniser_id: str) -> str | None:
    from modellab.tokenisers.store import get_tokeniser

    try:
        training = get_tokeniser(state.data_dir, tokeniser_id).status == "training"
    except LabError:
        return None
    return "This tokeniser is still training" if training else None


def _tokeniser_lock(state, tokeniser_id: str):
    # The worker's lock: no run is created naming the tokeniser while it is listed and removed.
    return state.worker._changed


def _tokeniser_delete(state, tokeniser_id: str, items: list[Item]) -> None:
    from modellab.staged_delete import finish_delete, stage_delete
    from modellab.storage_routes import item_folder

    for item in items:
        finish_delete(stage_delete(item_folder(state.data_dir, "tokeniser", item.id)))


register(Kind("tokeniser", "tokeniser", _tokeniser_listing, working=_tokeniser_working, lock=_tokeniser_lock,
              delete=_tokeniser_delete, staging=(("tokenisers",),)))


# ---------------------------------------------------------------- datasets
# datasets/<id>/ (datasets/store.py). Tokenisers fitted on it and runs that train on it
# name it (`store.dataset_users`), so a dataset is kept while one of them exists. Removal is the
# datasets' own `delete_dataset`, which checks everything again and also removes the
# dataset's token files on named locations and forgets its downloads. A dataset folder
# replaced by a link is refused by the preview (`measure`), as every kind's link is.

def _dataset_listing(state, dataset_id: str) -> list[Item]:
    from modellab.datasets import store

    if not re.fullmatch(r"[0-9a-f]{12}", dataset_id):
        raise _unknown("dataset", dataset_id)
    try:
        name = f"Dataset “{store.read_dataset(state.data_dir, dataset_id).name}”"
    except LabError as error:
        if error.status == 404:
            raise _unknown("dataset", dataset_id) from None
        name = f"Dataset {dataset_id} (its record could not be read)"
    users = tuple(store.dataset_users(state.data_dir, dataset_id))
    return [Item("dataset", dataset_id, name, ("datasets", dataset_id), used_by=users)]


def _dataset_working(state, dataset_id: str) -> str | None:
    from modellab.datasets import store
    from modellab.datasets.encoded import is_encoding

    if store.conversion_state(state.data_dir, dataset_id) == {"state": "converting"}:
        return "This dataset is being converted to records"
    try:
        if store.read_dataset(state.data_dir, dataset_id).status == "building":
            return "This dataset is still being made"
    except LabError:
        pass
    if store.being_read(state.data_dir, dataset_id) or is_encoding(state.data_dir, dataset_id):
        return "A task is using this dataset"
    return None


def _dataset_lock(state, dataset_id: str):
    # So a build cannot finish into the folder, and no reader starts, while it is removed.
    from modellab.datasets import builds

    return builds.builds_lock


def _dataset_delete(state, dataset_id: str, items: list[Item]) -> None:
    from modellab.datasets import store

    for item in items:
        store.delete_dataset(state.data_dir, item.id)


register(Kind("dataset", "dataset", _dataset_listing, working=_dataset_working, lock=_dataset_lock,
              delete=_dataset_delete, staging=(("datasets",),)))


# ---------------------------------------------------------------- recorder captures
# captures/<session id>/ (recorder/capture.py, service.py): the manifest, every recorded
# request and response body, the session's documents and the saved Outpost observations of
# one recorder session. Nothing else in the lab reads a capture, and an export already made
# is its own copy. Removal is the recorder's own (`RecorderService.delete`), which checks
# again under the recorder's lock that the session is stopped, its work settled, the capture
# store paired with this lab's runtime and nothing is exporting, and keeps every refusal the
# removed `DELETE /api/recorder/sessions/<id>` had (`recorder_busy`, `recorder_evidence`).

def _capture_place(state, sid: str) -> tuple[str, ...]:
    root = state.recorder.runtime.capture_root
    try:
        return (*root.relative_to(state.data_dir).parts, sid)
    except ValueError:
        raise LabError("deletion_not_ours", "This capture is not kept inside the lab's data folder.",
                       "The lab deletes only plain files and folders it made inside its data folder.", status=409) from None


def _capture_listing(state, sid: str) -> list[Item]:
    from modellab.recorder.capture import ID

    if not ID.fullmatch(sid) or sid.startswith("."):
        raise _unknown("saved capture", sid)
    place = _capture_place(state, sid)
    if not state.data_dir.joinpath(*place).exists() and not state.data_dir.joinpath(*place).is_symlink():
        raise _unknown("saved capture", sid)
    try:
        record = state.recorder.store.get(sid)
        name = (f"Saved capture {sid} with {record['metadata']['model']}, "
                f"{str(record['created_at'])[:16].replace('T', ' ')}")
    except (OSError, ValueError, KeyError, TypeError):
        name = f"Saved capture {sid} (its manifest could not be read)"
    return [Item("saved capture", sid, name, place)]


def _capture_working(state, sid: str) -> str | None:
    # Read only: the recorder's full check (`_stopped`) runs again at confirmation, under its lock.
    recorder = state.recorder
    with recorder._lock:
        if recorder.handle and recorder.handle.session_id == sid:
            return "This session is the running Outpost instance (stop the recorder first)"
        if recorder._exporting or (recorder._thread is not None and recorder._thread.is_alive()):
            return "A recorder operation is running"
        if recorder.cleanup_error or recorder._lease():
            return "The recorder has not finished stopping or cleaning up"
        try:
            if recorder._unsettled(recorder.store.get(sid)):
                return "This capture still has unsettled work"
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return None


def _capture_lock(state, sid: str):
    return state.recorder._lock


def _capture_delete(state, sid: str, items: list[Item]) -> dict:
    try:
        answer = state.recorder.delete(sid)
    except FileNotFoundError:
        raise LabError("recorder_missing", "The saved recorder evidence could not be found.", status=404) from None
    except (ValueError, OSError) as error:
        # As the recorder's own routes answer (recorder/routes.py RecorderRoute).
        raise LabError("recorder_evidence", "The local recorder evidence could not be opened safely.",
                       "Inspect the recorder folders before trying again.", status=409) from error
    return {"cleanup_pending": bool(answer.get("cleanup_pending"))}


def _capture_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.recorder.capture import ID

    root = state.recorder.runtime.capture_root
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if not ID.fullmatch(path.name) or not path.is_dir() or path.is_symlink():
            continue
        try:
            item = deletion.measure(state.data_dir, _capture_listing(state, path.name)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("recorder-session", "saved capture", _capture_listing, working=_capture_working, lock=_capture_lock,
              delete=_capture_delete, catalogue=_capture_catalogue))


# ---------------------------------------------------------------- training runs and their snapshots
from modellab import deletion_run_kinds  # noqa: E402,F401


# ---------------------------------------------------------------- model copies and the work made from them
# GPT-2 copies and preparations, the Qwen copy and own-examples preparations and training
# runs: their own module, with the custody lock they share.
from modellab import deletion_model_kinds  # noqa: E402,F401


# ---------------------------------------------------------------- Outpost chat case sets and comparisons, knowledge evidence
from modellab import deletion_evidence_kinds  # noqa: E402,F401


# ---------------------------------------------------------------- machines added to this control lab
from modellab import deletion_fleet_kinds  # noqa: E402,F401


# ---------------------------------------------------------------- exports for Workers AI (Train, Run elsewhere)
from modellab.remote_run import deletion_kind as remote_run_deletion_kind  # noqa: E402,F401


# ---------------------------------------------------------------- the evaluation lesson's sets, runs and saved replies
from modellab.evaluation import deletion_kind as evaluation_deletion_kind  # noqa: E402,F401

# ---------------------------------------------------------------- the distillation lesson's sets and students
from modellab.distil import deletion_kind as distil_deletion_kind  # noqa: E402,F401

# ---------------------------------------------------------------- the narrow-model lesson's runs
from modellab.narrow import deletion_kind as narrow_deletion_kind  # noqa: E402,F401
