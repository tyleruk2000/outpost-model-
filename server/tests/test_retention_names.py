"""The names the catalogue and checkpoint retention modules are reached by from outside Python imports.

lab-hhq.22 moved these modules into `modellab/catalogue/` and `modellab/training/retention/`.
An import search finds the imports; these tests pin what it would not: names that source-locked files use, which cannot change
until their lock is accepted again, the enrolment command the Storage page shows the
owner, and digests whose bytes must stay as they were.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from modellab.paths import REPOSITORY, SERVER

# The source-locked files that name a retention module, and the module names they use.
LOCKED_USERS = {
    "server/modellab/fine_tuning/gpt2_publication.py": "retention_runtime",
    "server/modellab/fine_tuning/gpt2_services.py": "retention_host",
    "server/modellab/training/worker.py": "retention_host",
}


def _locked() -> set[str]:
    paths = set()
    for hashes in (REPOSITORY / "runtime").glob("*/source-hashes.json"):
        paths.update(json.loads(hashes.read_text(encoding="utf-8")))
    return paths


def _attributes(source: str, name: str) -> set[str]:
    return {node.attr for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == name}


def test_the_locked_files_that_name_a_retention_module_are_these():
    locked = _locked()
    found = {}
    for path in sorted(locked):
        if not path.endswith(".py") or not (REPOSITORY / path).is_file():
            continue
        tree = ast.parse((REPOSITORY / path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "modellab":
                for alias in node.names:
                    if alias.name.startswith("retention_") or alias.name == "catalogue":
                        found[path] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module and (
                    "retention" in node.module or node.module.startswith("modellab.catalogue")):
                found[path] = node.module
    assert found == LOCKED_USERS


def test_every_name_a_locked_file_uses_still_resolves():
    import importlib

    for path, name in LOCKED_USERS.items():
        module = importlib.import_module(f"modellab.{name}")
        used = _attributes((REPOSITORY / path).read_text(encoding="utf-8"), name)
        assert used, path
        missing = sorted(attribute for attribute in used if not hasattr(module, attribute))
        assert not missing, (path, missing)


def _shown_command() -> str:
    text = (REPOSITORY / "web/src/features/storage/retention.ts").read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.strip().startswith('"cd server && uv run python -c'))
    return json.loads(line.strip().rstrip(";"))


def test_the_enrolment_command_the_storage_page_shows_still_works(tmp_path):
    command = _shown_command()
    prefix = 'cd server && uv run python -c "'
    assert command.startswith(prefix) and command.endswith('"')
    program = command[len(prefix):-1]
    assert "from modellab.retention_admission import enrol" in program
    # The command runs in `server/` and enrols `../data`: here, a throwaway folder beside it.
    (tmp_path / "server").mkdir()
    (tmp_path / "data").mkdir()
    environment = {**os.environ, "PYTHONPATH": str(SERVER)}
    subprocess.run([sys.executable, "-c", program], cwd=tmp_path / "server", env=environment, check=True, timeout=60)
    assert (tmp_path / "data" / ".retention-enrolment").is_file()
    assert (tmp_path / "data" / ".retention-admission").is_dir()
    # The guide for the owner shows the same command.
    guide = (REPOSITORY / "docs/saved-file-limits.md").read_text(encoding="utf-8")
    assert command in guide


def test_the_continued_training_config_digest_is_unchanged():
    # The proof packet carries it to the worker, which takes it again over the stored configuration.
    from modellab.training.retention import continuation as retention_continue

    config = {"vocab_size": 64, "n_embd": 32, "dropout": 0.1, "name": "café ✓", "b": [1, 2.5, None, True]}
    assert retention_continue.config_digest(config) == "ed9e8012fa0a539e6bc0547a5bab721fcda8631341353d50d6adf66a1d91009f"


def test_the_confirmation_evidence_digest_is_unchanged(monkeypatch):
    from types import SimpleNamespace

    from modellab.training.retention import confirmation as retention_confirmation

    monkeypatch.setattr(retention_confirmation, "_inventory_evidence",
                        lambda observed: {"saves": [{"step": 3, "size": 1.5, "name": "café"}]})
    observed = SimpleNamespace(catalogue=[1, 2], local=[3, 4], record_versions={"b": 1, "a": 2}, payload_folders=["x"],
                               policy_status="recorded", policy_sha256="ab" * 32, operation_generation=7,
                               browser_generation=8)
    policy = SimpleNamespace(model_dump=lambda mode: {"keep_last": 2, "limit_bytes": 1024, "note": "naïve"})
    evidence = retention_confirmation._evidence
    assert evidence(observed, policy, proof_revision="r1") == "68033873dd353d733aa37e6beed24fba433ac0dc64efb032184eb7006cc3446b"
    assert evidence(observed, policy) == "aeb4fd0e5a6b80e252c6775032a25658d0c875b0f9b661733383a52e9a372938"


# After lab-hhq.22: each old top-level name is the moved module itself, in either import order.
ALIASES = {
    "modellab.retention_admission": "modellab.catalogue.admission",
    "modellab.retention_runtime": "modellab.catalogue.runtime",
    "modellab.retention_host": "modellab.catalogue.owner",
}


def test_each_old_name_is_the_same_module_as_its_new_name():
    for old_first in (True, False):
        program = (
            "import importlib, sys\n"
            f"for old, new in {sorted(ALIASES.items())!r}:\n"
            f"    first, second = (old, new) if {old_first} else (new, old)\n"
            "    one, two = importlib.import_module(first), importlib.import_module(second)\n"
            "    assert one is two is sys.modules[old] is sys.modules[new], (old, new)\n"
            "    assert one.__name__ == new and one.__file__.endswith(new.replace('.', '/') + '.py')\n"
            "from modellab import retention_admission, retention_host, retention_runtime\n"
            "from modellab.catalogue import admission, owner, runtime\n"
            "assert (retention_admission, retention_host, retention_runtime) == (admission, owner, runtime)\n"
        )
        environment = {**os.environ, "PYTHONPATH": str(SERVER)}
        subprocess.run([sys.executable, "-c", program], env=environment, check=True, timeout=60)


def test_only_the_three_aliases_keep_a_retention_module_name():
    package = SERVER / "modellab"
    top = sorted(path.name for path in package.glob("retention_*.py"))
    assert top == ["retention_admission.py", "retention_host.py", "retention_runtime.py"]
    for name in top:
        assert "sys.modules[__name__] = " in (package / name).read_text(encoding="utf-8")
    assert not sorted((package / "training").glob("retention_*.py"))
    assert not (package / "training" / "checkpoint_retention.py").exists()


def test_the_continuation_proof_child_is_started_by_its_new_module_name():
    import importlib.util

    from modellab.training.retention import continuation

    assert continuation._WORKER == "modellab.training.retention.continuation_worker"
    spec = importlib.util.find_spec(continuation._WORKER)
    assert spec is not None and spec.origin == str(SERVER / "modellab/training/retention/continuation_worker.py")
