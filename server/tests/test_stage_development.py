"""The Outpost stage receipt pins what the rerun reads, not pnpm's path-bearing shims."""

import json
import os
import re
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _stage_module():
    spec = spec_from_file_location("stage_development_example", _ROOT / "examples" / "embeddings" / "stage_development.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install(repo, prefix):
    """A miniature pnpm layout: one dependency, its store copy, and a shim naming the install path."""
    (repo / "apps/server").mkdir(parents=True)
    (repo / "apps/server/package.json").write_text(json.dumps({"dependencies": {"dep": "1.0.0"}}))
    package = repo / "node_modules/.pnpm/dep@1.0.0/node_modules/dep"
    package.mkdir(parents=True)
    (package / "index.js").write_text("export default 1;\n")
    shims = package / "node_modules/.bin"
    shims.mkdir(parents=True)
    (shims / "tool").write_text(f'#!/bin/sh\nexport NODE_PATH="{prefix}/node_modules/.pnpm/node_modules"\n')
    (repo / "apps/server/node_modules").mkdir()
    (repo / "apps/server/node_modules/dep").symlink_to("../../../node_modules/.pnpm/dep@1.0.0/node_modules/dep")


def _stage(module, repo, output):
    output.mkdir()
    (output / "apps/server").mkdir(parents=True)
    (output / "apps/server/package.json").write_bytes((repo / "apps/server/package.json").read_bytes())
    module._packages(repo, output)
    return module._members(output)


def test_shims_that_name_the_install_path_are_neither_copied_nor_pinned(tmp_path):
    module = _stage_module()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _install(first / "repo", "/Users/one/install")
    _install(second / "repo", "/home/two/elsewhere")

    one = _stage(module, first / "repo", first / "stage")
    two = _stage(module, second / "repo", second / "stage")

    assert one == two
    names = [entry[0] for entry in one]
    assert "node_modules/.pnpm/dep@1.0.0/node_modules/dep/index.js" in names
    assert not any("/.bin/" in name or name.endswith("/.bin") for name in names)
    assert not (first / "stage/node_modules/.pnpm/dep@1.0.0/node_modules/dep/node_modules/.bin").exists()


def test_a_bin_folder_that_is_not_a_package_shim_folder_stays_pinned(tmp_path):
    module = _stage_module()
    tree = tmp_path / "stage"
    (tree / "packages/shared/.bin").mkdir(parents=True)
    (tree / "packages/shared/.bin/data").write_text("read\n")
    (tree / "node_modules/x/node_modules/.bin").mkdir(parents=True)
    (tree / "node_modules/x/node_modules/.bin/shim").write_text("#!/bin/sh\n")
    os.symlink("shim", tree / "node_modules/x/node_modules/.bin/link")

    names = [entry[0] for entry in module._members(tree)]

    assert names == ["packages/shared/.bin/data"]


def test_python_and_node_pin_the_same_stage_receipt():
    """Staging writes it, evaluate.py checks it first (lab-edz) and hybrid-eval.mjs checks it again."""
    python_pin = _stage_module()._STAGE_SHA
    node_source = (_ROOT / "runtime" / "embeddings" / "hybrid-eval.mjs").read_text()
    node_pin = re.search(r'const OUTPOST_STAGE_SHA = "([0-9a-f]{64})";', node_source).group(1)
    evaluate_source = (_ROOT / "examples" / "embeddings" / "evaluate.py").read_text()
    evaluate_pin = re.search(r'^OUTPOST_STAGE_SHA = "([0-9a-f]{64})"$', evaluate_source, re.MULTILINE).group(1)
    assert python_pin == node_pin == evaluate_pin


def test_the_node_check_names_the_stage_receipt_and_says_to_stage_again():
    node_source = (_ROOT / "runtime" / "embeddings" / "hybrid-eval.mjs").read_text()
    assert "A frozen development input changed." not in node_source
    assert ("The staged Outpost app's stage-receipt.json is not the receipt this version pins. "
            "Stage the app again with examples/embeddings/stage_development.py outpost-app.") in node_source
