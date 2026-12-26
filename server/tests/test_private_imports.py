"""No module of the server reaches into another module's private names, beyond a fixed list.

A name with a leading underscore has no contract: renaming it inside one feature would
break another only when that path runs. A module that another module needs gives it a
public name (lab-hhq.16). This test reads every module under `modellab/` and finds each
reference to another `modellab` module's underscore name: `from modellab.x import _y`
(also relative), and `x._y` where `x` is a `modellab` module imported by that name in the
same function or at the top of the file. It does not see a full dotted name
(`import modellab.x` then `modellab.x._y`), `getattr(x, "_y")`, a name given as a string
(`monkeypatch.setattr`, `importlib`), or underscore attributes of objects; none of these
reach another module's private name in `modellab/` today. Every reference found must be on the list below,
and every entry on the list must still be found, so the list can only shrink.

The list holds only what was left on purpose, in five groups:

- source-locked files (named in a `runtime/*/source-hashes.json`): a locked file cannot
  change, and a locked module cannot gain a public name for its callers to use;
- the checkpoint retention modules and the three top-level `retention_*` modules, which
  lab-hhq.22 is to rename into their own package with public names;
- the fleet files in review on another branch (`fleet/client.py`, `fleet/machines.py`,
  `fleet/controller_routes.py`);
- `hardware._disk_free`, which the locked training worker calls by that name and the tests
  replace by that name, so a second, public name would split the one place to replace it;
- helpers shared between modules of one package. lab-hhq.16 is about one package reaching
  into another's; these were present when it was done and are listed so no more appear.
"""

import ast
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
PACKAGE = SERVER / "modellab"


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SERVER).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _target(node: ast.ImportFrom, module: str, is_package: bool) -> str:
    if not node.level:
        return node.module or ""
    base = module.split(".") if is_package else module.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def private_references(source: str, module: str, modules: set[str], *, is_package: bool = False) -> set[tuple[str, str]]:
    """(other module, private name) for each reference in `source`, the code of `module`."""
    found: set[tuple[str, str]] = set()

    def bindings(nodes) -> dict[str, str]:
        # Names bound to modellab modules by imports in this scope (not in nested functions).
        bound: dict[str, str] = {}
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules and alias.asname:
                        bound[alias.asname] = alias.name
            elif isinstance(node, ast.ImportFrom):
                target = _target(node, module, is_package)
                for alias in node.names:
                    if f"{target}.{alias.name}" in modules:
                        bound[alias.asname or alias.name] = f"{target}.{alias.name}"
                    elif target in modules and target != module and _private(alias.name):
                        found.add((target, alias.name))
            stack.extend(ast.iter_child_nodes(node))
        return bound

    def visit(nodes, scope: dict[str, str]) -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                body = node.body if isinstance(node.body, list) else [node.body]
                visit(list(ast.iter_child_nodes(node)), {**scope, **bindings(body)})
                continue
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and _private(node.attr):
                target = scope.get(node.value.id)
                if target is not None and target != module:
                    found.add((target, node.attr))
            visit(list(ast.iter_child_nodes(node)), scope)

    tree = ast.parse(source)
    visit(tree.body, bindings(tree.body))
    return found


def _found() -> set[str]:
    paths = sorted(PACKAGE.rglob("*.py"))
    modules = {_module_name(path) for path in paths}
    found = set()
    for path in paths:
        source = path.read_text(encoding="utf-8")
        for target, name in private_references(source, _module_name(path), modules, is_package=path.name == "__init__.py"):
            found.add(f"{path.relative_to(PACKAGE).as_posix()}: {target}.{name}")
    return found


LOCKED = {
    'fine_tuning/gpt2_assets.py: modellab.fine_tuning.gpt2_runtime._snapshot',
    'fine_tuning/gpt2_comparison.py: modellab.fine_tuning.gpt2_prepare_jobs._settle',
    'fine_tuning/gpt2_jobs.py: modellab.fine_tuning.gpt2_training._STAGES',
    'fine_tuning/gpt2_jobs.py: modellab.fine_tuning.gpt2_training._gib',
    'fine_tuning/gpt2_prepare_jobs.py: modellab.fine_tuning.gpt2_preparation._admit',
    'fine_tuning/qwen_archive.py: modellab.fine_tuning.qwen_admission._ADMITTED',
    'fine_tuning/qwen_archive.py: modellab.fine_tuning.qwen_admission._LOCK',
    'fine_tuning/qwen_archive.py: modellab.fine_tuning.qwen_admission._STAGING',
    'fine_tuning/qwen_archive.py: modellab.tuning.chat_ownership._Budget',
    'fine_tuning/qwen_constructor.py: modellab.fine_tuning.qwen_data._Scope',
    'hub_lesson/jobs.py: modellab.tuning.chat_ownership._entries',
    'hub_lesson/jobs.py: modellab.tuning.chat_ownership._opened',
    'hub_lesson/jobs.py: modellab.tuning.chat_ownership._present',
    'hub_lesson/jobs.py: modellab.tuning.chat_ownership._receipt',
    'training/worker.py: modellab.hardware._disk_free',
    'tuning/chat_evaluation.py: modellab.tuning.chat_device_probe._bounded_file',
    'tuning/chat_evaluation.py: modellab.tuning.chat_lesson_contract._checked_file',
    'tuning/chat_results.py: modellab.tuning.chat_protocol._pairs',
}
RETENTION = {
    'retention_host.py: modellab.retention_runtime._admit',
    'retention_host.py: modellab.retention_runtime._root_name',
    'retention_host.py: modellab.retention_runtime._unavailable',
    'retention_runtime.py: modellab.retention_admission._Lease',
    'training/placed_weights.py: modellab.training.retention_publication._read_unchanged',
    'training/retention_apply.py: modellab.training.retention_retire._control',
    'training/retention_apply.py: modellab.training.retention_retire._move_busy',
    'training/retention_apply.py: modellab.training.retention_retire._read_intent',
    'training/retention_apply.py: modellab.training.retention_retire._retire',
    'training/retention_confirmation.py: modellab.training.retention_continue._issued',
    'training/retention_continue.py: modellab.inspect.checkpoint._checked_archive',
    'training/retention_continue.py: modellab.inspect.checkpoint._claim_check',
    'training/retention_continue.py: modellab.inspect.checkpoint._run',
    'training/retention_continue.py: modellab.inspect.checkpoint._selected_sources',
    'training/retention_continue.py: modellab.inspect.checkpoint._training_inputs',
    'training/retention_continue.py: modellab.inspect.model_targets._next_plan',
    'training/retention_continue.py: modellab.inspect.model_targets._next_starts',
    'training/retention_continue_worker.py: modellab.inspect.checkpoint._architecture',
    'training/retention_continue_worker.py: modellab.inspect.checkpoint._checked_cpu_weights',
    'training/retention_policy.py: modellab.storage._live',
    'training/retention_policy.py: modellab.storage._state',
    'training/retention_policy.py: modellab.training.retention_publication._read_unchanged',
    'training/retention_preview.py: modellab.inspect.checkpoint._architecture',
    'training/retention_preview.py: modellab.storage._archive_root',
    'training/retention_preview.py: modellab.storage._live',
    'training/retention_preview.py: modellab.storage._owned',
    'training/retention_preview.py: modellab.storage._state',
    'training/retention_preview.py: modellab.training.runs._inspect_metadata',
    'training/retention_preview.py: modellab.training.runs._status_lock',
    'training/retention_publication.py: modellab.retention_admission._require_local',
    'training/retention_retire.py: modellab.storage._live',
    'training/retention_retire.py: modellab.storage._state',
    'training/retention_retire.py: modellab.training.placed_weights._write',
    'training/retention_retire.py: modellab.training.retention_continue._issued',
    'training/retention_retire.py: modellab.training.retention_preview._step',
    'training/retention_retire.py: modellab.training.retention_publication._digest',
    'training/retention_retire.py: modellab.training.retention_publication._folders',
    'training/retention_retire.py: modellab.training.retention_publication._read',
    'training/retention_retire.py: modellab.training.retention_publication._read_unchanged',
    'training/retention_retire.py: modellab.training.retention_publication._receipt',
    'training/retention_retire.py: modellab.training.retention_publication._receipts',
    'training/retention_retire.py: modellab.training.retention_publication._same',
    'training/retention_retire.py: modellab.training.retention_staging._NAME',
    'training/retention_retire.py: modellab.training.retention_staging._checked_file',
    'training/retention_retire.py: modellab.training.retention_staging._identity',
    'training/retention_retire.py: modellab.training.retention_staging._owned_directory',
    'training/retention_retire.py: modellab.training.retention_staging._sync',
    'training/retention_retire.py: modellab.training.retention_staging._version',
    'training/retention_sources.py: modellab.retention_runtime._root_name',
    'training/retention_sources.py: modellab.retention_runtime._unavailable',
    'training/retention_staging.py: modellab.retention_admission._require_local',
}
FLEET_IN_REVIEW = {
    'fleet/controller_routes.py: modellab.fleet.send._read',
}
DISK_FREE = {
    'datasets/builds.py: modellab.hardware._disk_free',
    'downloads/service.py: modellab.hardware._disk_free',
}
SAME_PACKAGE = {
    'datasets/archive_uploads.py: modellab.datasets.uploads._now',
    'datasets/builds.py: modellab.datasets.store._ID_PATTERN',
    'datasets/builds.py: modellab.datasets.store._remove_folder',
    'datasets/builds.py: modellab.datasets.store._write_json',
    'datasets/export_read.py: modellab.datasets.hub_rows._check_parts',
    'datasets/export_routes.py: modellab.datasets.builds._read_in_child',
    'datasets/formats.py: modellab.datasets.extract._BLOCK_ELEMENTS',
    'datasets/formats.py: modellab.datasets.extract._SKIPPED_ELEMENTS',
    'datasets/outpost_mcp_receipts.py: modellab.datasets.builds._check_room',
    'downloads/hub_routes.py: modellab.downloads.routes._service',
    'downloads/service.py: modellab.downloads.records._epoch',
    'downloads/service.py: modellab.downloads.records._iso',
    'downloads/service.py: modellab.downloads.records._now',
    'downloads/service.py: modellab.downloads.records._queue_order',
    'embeddings/export_routes.py: modellab.embeddings.minilm_routes._export_for_step',
    'embeddings/export_routes.py: modellab.embeddings.minilm_routes._hash_file',
    'embeddings/export_routes.py: modellab.embeddings.minilm_routes._selection',
    'embeddings/grading.py: modellab.embeddings.corpus._as_tuple',
    'embeddings/grading.py: modellab.embeddings.corpus._eligible',
    'embeddings/grading.py: modellab.embeddings.corpus._utf8_text',
    'embeddings/grading.py: modellab.embeddings.store._folder',
    'embeddings/grading.py: modellab.embeddings.store._relabel_versions',
    'embeddings/local.py: modellab.embeddings.corpus._as_tuple',
    'embeddings/outpost_docs.py: modellab.embeddings.store._folder',
    'embeddings/routes.py: modellab.embeddings.corpus._utf8_text',
    'embeddings/scratch_inspect.py: modellab.embeddings.corpus._utf8_text',
    'fine_tuning/qwen_check.py: modellab.fine_tuning.qwen_preparation._render',
    'fine_tuning/qwen_evaluation.py: modellab.fine_tuning.qwen_training._every',
    'fine_tuning/qwen_evaluation_routes.py: modellab.fine_tuning.qwen_prepare_routes._examples',
    'fine_tuning/qwen_evaluation_routes.py: modellab.fine_tuning.qwen_prepare_routes._preparation',
    'fine_tuning/qwen_evaluation_routes.py: modellab.fine_tuning.qwen_prepare_routes._uuid',
    'fine_tuning/qwen_export_routes.py: modellab.fine_tuning.qwen_prepare_routes._preparation',
    'fine_tuning/qwen_export_routes.py: modellab.fine_tuning.qwen_prepare_routes._uuid',
    'fine_tuning/qwen_export_routes.py: modellab.fine_tuning.qwen_saved._output_folder',
    'fine_tuning/qwen_train_routes.py: modellab.fine_tuning.qwen_prepare_routes._preparation',
    'fine_tuning/qwen_train_routes.py: modellab.fine_tuning.qwen_prepare_routes._uuid',
    'fleet/compare.py: modellab.fleet.remote_runs._opened_run',
    'fleet/compare.py: modellab.fleet.remote_runs._read_rows',
    'fleet/compare.py: modellab.fleet.remote_runs._record',
    'fleet/compare.py: modellab.fleet.remote_runs._status',
    'fleet/peer_data_routes.py: modellab.fleet.peer_auth._invalid',
    'fleet/peer_routes.py: modellab.fleet.peer_auth._invalid',
    'fleet/peer_run_routes.py: modellab.fleet.peer_auth._invalid',
    'fleet/peer_run_routes.py: modellab.fleet.schemas._Invalid',
    'fleet/peer_run_routes.py: modellab.fleet.schemas._environment',
    'fleet/peer_run_routes.py: modellab.fleet.schemas._hardware_summary',
    'fleet/peer_run_routes.py: modellab.fleet.schemas._losses',
    'fleet/peer_run_routes.py: modellab.fleet.schemas._trained_on',
    'fleet/remote_runs.py: modellab.fleet.schemas._reading',
    'fleet/remote_runs.py: modellab.fleet.schemas._row',
    'hub_lesson/runs.py: modellab.hub_lesson.assets._picture_changed',
    'inspect/checkpoint_frames.py: modellab.inspect.checkpoint._descriptor',
    'inspect/checkpoint_frames.py: modellab.inspect.checkpoint._public_read_errors',
    'inspect/checkpoint_frames.py: modellab.inspect.checkpoint._run',
    'inspect/model_prompt_forward.py: modellab.inspect.checkpoint_tensors._statistics',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._encode',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._limit',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._piece',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._problem',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._source_incomplete',
    'inspect/model_prompt_generation.py: modellab.inspect.model_prompt_forward._values',
    'inspect/model_prompt_scoring.py: modellab.inspect.checkpoint._checked_archive',
    'inspect/model_prompt_scoring.py: modellab.inspect.checkpoint._checked_cpu_weights',
    'inspect/model_prompt_scoring.py: modellab.inspect.checkpoint._selected_sources',
    'inspect/model_prompt_scoring.py: modellab.inspect.checkpoint._training_inputs',
    'inspect/model_prompt_scoring.py: modellab.inspect.model_prompt_forward._encode',
    'inspect/model_prompt_scoring.py: modellab.inspect.model_prompt_forward._piece',
    'inspect/model_tensor_routes.py: modellab.inspect.model_prompt_forward._piece',
    'inspect/model_token_frequency_jobs.py: modellab.inspect.model_debugger_jobs._problem',
    'inspect/neuron_lesson.py: modellab.inspect.neurons._check_layer',
    'inspect/neuron_lesson.py: modellab.inspect.neurons._not_finite',
    'inspect/neuron_lesson.py: modellab.inspect.neurons._resolve',
    'inspect/timeline.py: modellab.inspect.service._check_layer_and_head',
    'knowledge/practice_lesson.py: modellab.knowledge.lexical._words',
    'knowledge/recovery.py: modellab.knowledge.store._read',
    'knowledge/recovery.py: modellab.knowledge.store._write',
    'recorder/model_assets.py: modellab.recorder.runtime._read',
    'recorder/model_assets.py: modellab.recorder.runtime._save',
    'recorder/model_assets.py: modellab.recorder.runtime._sync',
    'tokenisers/fitting_input.py: modellab.tokenisers.checked._catalogue_files',
    'tokenisers/store.py: modellab.tokenisers.bpe_process._train',
    'training/embedding_loop.py: modellab.training.loop._save_tensors',
    'tuning/chat_export_check.py: modellab.tuning.chat_export._run',
    'tuning/chat_run.py: modellab.tuning.chat_assets._validate_preparation',
}
ALLOWED = LOCKED | RETENTION | FLEET_IN_REVIEW | DISK_FREE | SAME_PACKAGE


def test_no_new_reference_to_another_modules_private_name():
    new = sorted(_found() - ALLOWED)
    assert not new, (
        "These reach into another module's private name. Give the name a public one in its own "
        "module (or move the helper to the module that uses it) instead of adding it here:\n" + "\n".join(new)
    )


def test_every_listed_reference_is_still_there():
    gone = sorted(ALLOWED - _found())
    assert not gone, "These no longer happen; take them off the list in this file:\n" + "\n".join(gone)


def test_the_groups_do_not_overlap():
    groups = (LOCKED, RETENTION, FLEET_IN_REVIEW, DISK_FREE, SAME_PACKAGE)
    assert sum(len(group) for group in groups) == len(ALLOWED)


def test_locked_entries_name_a_locked_file():
    import json

    locked = set()
    for hashes in (SERVER.parent / "runtime").glob("*/source-hashes.json"):
        locked.update(path for path in json.loads(hashes.read_text(encoding="utf-8")) if path.startswith("server/modellab/"))
    for entry in LOCKED:
        user, _, reference = entry.partition(": ")
        owner = "server/" + reference.rpartition(".")[0].replace(".", "/") + ".py"
        assert f"server/modellab/{user}" in locked or owner in locked, entry


def test_the_scan_finds_each_form():
    modules = {"modellab.a", "modellab.b", "modellab.pkg", "modellab.pkg.c"}
    source = (
        "from modellab.b import _one, public\n"
        "from . import b\n"
        "import modellab.b as bee\n"
        "def f():\n"
        "    from modellab.pkg import c\n"
        "    return c._two, bee._three, b.__name__, public._not_a_module\n"
        "def g(c):\n"
        "    return c._parameter_not_module\n"
        "from .pkg.c import _four\n"
        "_own = 1\n"
    )
    assert private_references(source, "modellab.a", modules) == {
        ("modellab.b", "_one"), ("modellab.pkg.c", "_two"), ("modellab.b", "_three"), ("modellab.pkg.c", "_four"),
    }
