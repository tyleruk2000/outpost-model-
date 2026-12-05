"""The guarded GPT-2 workers find their optional interpreter from their own location."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {'gpt2_product': ('runtime/gpt2_product',),
            'gpt2_tuning': ('runtime/gpt2_tuning',)}


@pytest.mark.parametrize('package', sorted(PACKAGES))
def test_source_names_no_fixed_home_directory(package):
    source = (ROOT / f'examples/standard_tools/{package}/supervision.py').read_text()
    assert "OPTIONAL_PYTHON=ROOT/'examples/standard_tools/.venv/bin/python'" in source
    assert '/Users/' not in source and 'environ' not in source.split('OPTIONAL_PYTHON=')[1].split('\n')[0]


@pytest.mark.parametrize('package', sorted(PACKAGES))
def test_copied_installation_uses_its_own_interpreter_path(tmp_path, package):
    # A clone at any location must point at the interpreter inside that clone,
    # not at the checkout the source was first written in.
    clone = tmp_path / 'somewhere else' / 'clone'
    shutil.copytree(ROOT / f'examples/standard_tools/{package}', clone / f'examples/standard_tools/{package}',
                    ignore=shutil.ignore_patterns('__pycache__'))
    for relative in PACKAGES[package]:
        shutil.copytree(ROOT / relative, clone / relative)
    code = ('import json,sys;sys.path.insert(0,sys.argv[1]);'
            f'from {package} import supervision as s;'
            'print(json.dumps([str(s.ROOT),str(s.OPTIONAL_PYTHON)]))')
    result = subprocess.run([sys.executable, '-I', '-c', code, str(clone / 'examples/standard_tools')],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    root, python = json.loads(result.stdout)
    assert Path(root) == clone.resolve()
    assert Path(python) == clone.resolve() / 'examples/standard_tools/.venv/bin/python'
