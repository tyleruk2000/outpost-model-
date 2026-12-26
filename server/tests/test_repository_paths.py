"""Where each module of the server finds the repository's other folders (lab-hhq.19).

The server runs from a folder holding `server/modellab/` beside `runtime/`, `examples/` and
`web/`: a git checkout (these tests, and the end-to-end harness, run from one), a copy
unpacked with `git archive` (the owner's lab), or `/app` in the container. These tests
pin what every path that a module works out from its own file resolves to, in a checkout
and in a copy of the package placed elsewhere, so moving them onto one helper cannot
change where any of them points.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[2]

# (module, attribute, path under the repository it must name). The source-locked modules
# keep their own computation; they are listed so the one helper is seen to agree with them.
PINNED = (
    ("modellab.paths", "PACKAGE", "server/modellab"),
    ("modellab.paths", "SERVER", "server"),
    ("modellab.paths", "REPOSITORY", "."),
    ("modellab.config", "REPO_ROOT", "."),
    ("modellab.config", "WEB_DIST", "web/dist"),
    ("modellab.child_exchange", "SERVER_ROOT", "server"),
    ("modellab.embeddings.optional", "_EXAMPLE", "examples/embeddings/minilm"),
    ("modellab.embeddings.optional", "_WORKER", "examples/embeddings/minilm/session.py"),
    ("modellab.knowledge.minilm_process", "_EXAMPLE", "examples/embeddings/minilm"),
    ("modellab.knowledge.minilm_process", "_WORKER", "server/modellab/knowledge/minilm_worker.py"),
    ("modellab.embeddings.export_routes", "_REPO", "."),
    ("modellab.embeddings.export_routes", "_OPTIONAL", "examples/embeddings/minilm"),
    ("modellab.embeddings.export_routes", "_RUNTIME", "runtime/embeddings"),
    ("modellab.embeddings.development_routes", "_ROOT", "."),
    ("modellab.embeddings.development_routes", "_EXAMPLE", "examples/embeddings/evaluate.py"),
    ("modellab.embeddings.development_routes", "_PROFILE", "runtime/embeddings/offline.sb"),
    ("modellab.fine_tuning.qwen_activation", "ROOT", "."),
    ("modellab.fine_tuning.qwen_activation", "ENVIRONMENT", "examples/standard_tools/.venv"),
    ("modellab.fine_tuning.qwen_execution", "ROOT", "."),
    ("modellab.recorder.runtime", "REPO", "."),
    ("modellab.recorder.runtime", "ASSETS", "runtime/recorder"),
    ("modellab.source.excerpts", "PACKAGE_DIR", "server/modellab"),
    ("modellab.source.excerpts", "REPO_ROOT", "."),
    ("modellab.datasets.spark", "_PROJECT", "examples/data_tools/spark"),
    ("modellab.hub_lesson.catalogue", "DEFAULT_PYTHON", "examples/hub_models/.venv/bin/python"),
    ("modellab.tuning.chat_export_jobs", "EXPORT_DIR", "examples/standard_tools/chat_export"),
    ("modellab.tuning.chat_export_jobs", "EXAMPLES", "examples/standard_tools"),
    ("modellab.tuning.chat_export_jobs", "POLICY", "runtime/chat_tuning/policy.json"),
    # Source-locked: unchanged, and the same folder.
    ("modellab.hub_lesson.process", "HUB_MODELS", "examples/hub_models"),
    ("modellab.tuning.chat_device_probe", "ROOT", "."),
    ("modellab.tuning.chat_process", "ROOT", "."),
    ("modellab.tuning.chat_evaluation", "ROOT", "."),
)
# Defaults bound when the function was defined: `(module, function, parameter, path)`.
DEFAULTS = (
    ("modellab.fine_tuning.qwen_execution", "child_sources", "root", "."),
    ("modellab.fine_tuning.qwen_execution", "source_paths", "root", "."),
)

_PROBE = r"""
import importlib, inspect, json, sys
sys.path.insert(0, sys.argv[1])
pinned, defaults = json.loads(sys.argv[2]), json.loads(sys.argv[3])
found = {}
for module, attribute, _ in pinned:
    found[f"{module}.{attribute}"] = str(getattr(importlib.import_module(module), attribute))
for module, function, parameter, _ in defaults:
    signature = inspect.signature(getattr(importlib.import_module(module), function))
    found[f"{module}.{function}({parameter})"] = str(signature.parameters[parameter].default)
import modellab.config as config
found["default_data_dir"] = str(config.default_data_dir())
found["modellab"] = importlib.import_module("modellab").__file__
print(json.dumps(found))
"""


def _resolved(root: Path, relative: str) -> Path:
    # The root resolved, as each module resolves its own file; what is under it is joined
    # as it is (a `.venv/bin/python` stays the link it is).
    return root.resolve() if relative == "." else root.resolve() / relative


def _expected(root: Path) -> dict[str, str]:
    expected = {f"{m}.{a}": str(_resolved(root, r)) for m, a, r in PINNED}
    expected.update({f"{m}.{f}({p})": str(_resolved(root, r)) for m, f, p, r in DEFAULTS})
    return expected


def _probe(server: Path) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items() if key != "MODELLAB_DATA"}
    done = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE, str(server), json.dumps(PINNED), json.dumps(DEFAULTS)],
        capture_output=True, text=True, timeout=300, env=environment, cwd=server.parent.parent, check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout)


@pytest.mark.parametrize(("module", "attribute", "relative"), PINNED)
def test_each_path_names_its_folder_in_this_checkout(module, attribute, relative):
    import importlib

    assert getattr(importlib.import_module(module), attribute) == _resolved(REPOSITORY, relative)


@pytest.mark.parametrize(("module", "function", "parameter", "relative"), DEFAULTS)
def test_each_default_root_names_this_checkout(module, function, parameter, relative):
    import importlib
    import inspect

    signature = inspect.signature(getattr(importlib.import_module(module), function))
    assert signature.parameters[parameter].default == _resolved(REPOSITORY, relative)


def test_the_outpost_documents_are_looked_for_beside_the_repository():
    from modellab.datasets.routes import DEFAULT_SOURCE

    assert DEFAULT_SOURCE == REPOSITORY.parent / "outpost" / "docs"


def test_the_default_data_folder_is_in_the_repository(monkeypatch):
    from modellab.config import default_data_dir

    monkeypatch.delenv("MODELLAB_DATA", raising=False)
    assert default_data_dir() == REPOSITORY / "data"


def test_the_gpt2_identity_is_read_from_this_checkout():
    from modellab.deletion_model_kinds import current_gpt2_source_revision
    from modellab.fine_tuning.gpt2_assets import digest

    hashes = json.loads((REPOSITORY / "runtime" / "gpt2_product" / "source-hashes.json").read_bytes())
    assert current_gpt2_source_revision() == digest(hashes)


def test_the_coding_helper_serves_the_built_web_app_of_this_checkout(monkeypatch):
    from modellab.coding_laboratory import helper

    asked = []

    def is_file(path):
        asked.append(path)
        return False

    monkeypatch.setattr(sys, "argv", ["helper"])
    monkeypatch.setattr(Path, "is_file", is_file)
    with pytest.raises(SystemExit, match="Build the web editor first"):
        helper.main()
    assert asked == [REPOSITORY / "web" / "dist" / "coding-lab.html"]


def _copy_package(lab: Path) -> Path:
    server = lab / "server"
    shutil.copytree(REPOSITORY / "server" / "modellab", server / "modellab",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return server


def test_a_copy_placed_elsewhere_finds_its_own_folders(tmp_path):
    """The layout `git archive <commit> | tar -x -C <installation>` makes: the same folders
    under another root. Every path names the copy's folder, never this checkout's."""
    lab = tmp_path / "installation"
    found = _probe(_copy_package(lab))
    assert Path(found.pop("modellab")) == lab / "server" / "modellab" / "__init__.py"
    assert Path(found.pop("default_data_dir")) == lab.resolve() / "data"
    assert found == _expected(lab)


@pytest.mark.skipif(sys.platform == "win32", reason="needs symbolic links")
def test_a_copy_reached_through_a_link_names_the_real_folder(tmp_path):
    """Each path is worked out from the resolved file, so a lab started through a link
    to its folder names the folder itself."""
    lab = tmp_path / "real"
    _copy_package(lab)
    (tmp_path / "link").symlink_to(lab, target_is_directory=True)
    found = _probe(tmp_path / "link" / "server")
    found.pop("modellab"), found.pop("default_data_dir")
    assert found == _expected(lab)


# Modules that still work out a folder outside their own from their own file: the
# source-locked ones, unchanged. (`knowledge/minilm_worker.py` also does, from a resolved
# `here`: the pinned MiniLM interpreter runs it in isolated mode before `modellab` can be
# imported.)
OWN_COMPUTATION = {
    "fine_tuning/gpt2_assets.py",
    "fine_tuning/gpt2_checkpoint.py",
    "fine_tuning/gpt2_preparation.py",
    "tuning/chat_device_probe.py",
    "tuning/chat_evaluation.py",
    "tuning/chat_process.py",
}


def test_only_the_helper_counts_folders_up_from_its_own_file():
    """A module reaches `runtime/`, `examples/` or `web/` from `modellab.paths`, not from
    `Path(__file__).parents[n]` or `.parent.parent`; a file beside its module
    (`Path(__file__).with_name(...)`) is its own and stays as it is."""
    import re

    package = REPOSITORY / "server" / "modellab"
    upward = re.compile(r"Path\(__file__\)(?:\.resolve\(\))?\.(?:parents\[|parent\.parent)")
    found = {path.relative_to(package).as_posix() for path in package.rglob("*.py")
             if upward.search(path.read_text(encoding="utf-8"))}
    assert found == OWN_COMPUTATION
