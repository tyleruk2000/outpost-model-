"""The chat export's source lock: the merge, convert and check programs the app
may start, each pinned by SHA-256 in runtime/chat_export/source-hashes.json."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from modellab.tuning import chat_export_sources as sources

ROOT = Path(__file__).resolve().parents[2]


def test_lock_names_every_export_program_and_matches_the_files():
    lock = json.loads((ROOT / 'runtime/chat_export/source-hashes.json').read_bytes())
    folder = ROOT / 'examples/standard_tools/chat_export'
    expected = {f'examples/standard_tools/chat_export/{p.name}' for p in folder.iterdir()
                if p.suffix in ('.py', '.c')} | {'runtime/chat_export/toolchain.json'}
    assert set(lock) == expected
    for relative, sha in lock.items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == sha, relative
    assert sources.checked_sources(ROOT) == sources.identity(lock)


def _copy(tmp_path):
    for relative in json.loads((ROOT / 'runtime/chat_export/source-hashes.json').read_bytes()):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    target = tmp_path / 'runtime/chat_export/source-hashes.json'
    shutil.copyfile(ROOT / 'runtime/chat_export/source-hashes.json', target)
    return tmp_path


def test_a_changed_program_refuses(tmp_path):
    root = _copy(tmp_path)
    sources.checked_sources(root)
    with (root / 'examples/standard_tools/chat_export/merge.py').open('a') as handle:
        handle.write('\n# changed\n')
    with pytest.raises(ValueError):
        sources.checked_sources(root)


def test_a_linked_program_or_a_path_outside_the_export_refuses(tmp_path):
    root = _copy(tmp_path)
    merge = root / 'examples/standard_tools/chat_export/merge.py'
    real = root / 'merge-real.py'
    merge.rename(real)
    merge.symlink_to(real)
    with pytest.raises(ValueError):
        sources.checked_sources(root)
    lock = root / 'runtime/chat_export/source-hashes.json'
    value = json.loads(lock.read_bytes())
    value['server/modellab/app.py'] = 'a' * 64
    lock.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        sources.checked_sources(root)
