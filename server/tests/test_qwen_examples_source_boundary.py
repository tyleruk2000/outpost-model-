"""The own-Qwen source identity binds what the child and the checked loader run (review S5).

The identity used to be the static import closure of lab-side modules too (212
files, including the training worker and retention modules), so unrelated
edits changed it, while hashing modules the lab had already imported bound
nothing. It is now exactly: the child's sources, the supervisor modules the
lab loads from checked bytes and the parent launch contract they import, and
the data and policy files. The sandboxed tests run the real child with an
import audit hook and check every repository file it opened is pinned.
"""
import ast
import json
import os
from pathlib import Path

import pytest

from modellab.fine_tuning.qwen_execution import source_paths, CHECKED_LOADED
from prerequisites import needs_macos_sandbox, needs_qwen_tokeniser, QWEN_BUNDLE_VARIABLE
from test_qwen_examples_supervision import service, admitted, stage  # noqa: F401
from modellab.fine_tuning import qwen_process as process

ROOT = Path(__file__).resolve().parents[2]
SUPERVISION = ROOT / 'examples/standard_tools/qwen_examples/supervision.py'


def child_sources():
    tree = ast.parse(SUPERVISION.read_bytes())
    for node in tree.body:
        if isinstance(node, ast.Assign) and [t.id for t in node.targets if isinstance(t, ast.Name)] == ['CHILD_SOURCES']:
            return tuple(ast.literal_eval(node.value))
    raise AssertionError('CHILD_SOURCES missing')


def module_level_local_imports(relative):
    """Repository modules a file imports when it runs (not lazy imports)."""
    path = ROOT / relative
    package = relative.rsplit('/', 1)[0]
    found = set()
    for node in ast.parse(path.read_bytes()).body:
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = Path(package)
                for _ in range(node.level - 1):
                    base = base.parent
                target = base / (node.module or '').replace('.', '/')
            elif (node.module or '').startswith('modellab'):
                target = Path('server') / node.module.replace('.', '/')
            else:
                continue
            for candidate in (str(target) + '.py', str(target / '__init__.py')):
                if (ROOT / candidate).is_file():
                    found.add(candidate)
    return found


def test_identity_is_the_child_the_checked_loader_and_the_data_only():
    paths = set(source_paths())
    assert set(child_sources()) <= paths
    assert set(CHECKED_LOADED) <= paths
    for unrelated in ('server/modellab/training/worker.py', 'server/modellab/fine_tuning/qwen_custody.py',
                      'server/modellab/fine_tuning/qwen_jobs.py', 'server/modellab/tuning/chat_assets.py'):
        assert unrelated not in paths
    assert not [p for p in paths if 'retention' in p]
    assert len(paths) < 40


def test_everything_the_checked_loader_runs_is_pinned():
    paths = set(source_paths())
    pending = list(CHECKED_LOADED)
    seen = set()
    while pending:
        relative = pending.pop()
        if relative in seen:
            continue
        seen.add(relative)
        assert relative in paths, relative
        pending.extend(module_level_local_imports(relative))
        # Each package initialiser on the way is executed by the import too.
        parent = Path(relative).parent
        while parent.name and str(parent) not in ('server', 'examples/standard_tools'):
            init = str(parent / '__init__.py')
            if (ROOT / init).is_file():
                pending.append(init)
            parent = parent.parent
    assert 'server/modellab/fine_tuning/qwen_launch.py' in seen


AUDIT = '''
import atexit, json, os, sys
ROOT = {root!r}
seen = set()
def hook(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir', 'import') or not args:
        return
    path = args[1] if event == 'import' else args[0]
    if isinstance(path, (str, bytes)):
        path = os.fsdecode(path)
        if os.path.isabs(path) and path.startswith(ROOT + '/'):
            seen.add(path)
sys.addaudithook(hook)
def dump():
    # An audit event fires before the kernel decides, so keep only what this
    # sandboxed process can really open (for example, a cached .pyc beside a
    # pinned source is attempted by the import system but refused).
    readable = []
    for path in sorted(seen):
        try:
            os.close(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK))
        except OSError:
            continue
        readable.append(path)
    with open(os.path.join(os.environ['TMPDIR'], 'audit.json'), 'w') as out:
        json.dump(dict(attempted=sorted(seen), readable=readable), out)
atexit.register(dump)
import runpy
runpy.run_path({entry!r}, run_name='__main__')
'''


def audited(tmp_path):
    folder = tmp_path / 'audit'
    folder.mkdir()
    script = folder / 'audited.py'
    script.write_text(AUDIT.format(root=str(ROOT), entry=str(ROOT / 'examples/standard_tools/qwen_examples/entrypoint.py')))
    return script


def repository_files(job):
    raw = json.loads((Path(job.files.path) / 'cache' / 'audit.json').read_bytes())
    # Cached bytecode the import system may attempt is refused: it never
    # stands in for a pinned source.
    venv = str(ROOT / 'examples/standard_tools/.venv') + '/'
    assert [path for path in raw['readable'] if path.endswith('.pyc') and not path.startswith(venv)] == []
    files = set()
    for path in raw['readable']:
        relative = os.path.relpath(path, ROOT)
        if relative.startswith('examples/standard_tools/.venv/') or not (ROOT / relative).is_file():
            continue
        files.add(relative)
    return files


def run_audited(service, tmp_path, monkeypatch, *, tokeniser=None):
    from test_qwen_examples_supervision import settle
    with admitted(service, tmp_path, monkeypatch, entrypoint=audited(tmp_path), tokeniser=tokeniser) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        if tokeniser is None:
            native.backend.command('close', {})
        else:
            native.run()
            assert native.commands_completed
        settle(job, native)
        assert job.child.terminal['return_code'] == 0
        return repository_files(job)


@needs_macos_sandbox
def test_sandboxed_child_startup_reads_only_pinned_repository_files(service, tmp_path, monkeypatch):
    files = run_audited(service, tmp_path, monkeypatch)
    assert 'examples/standard_tools/qwen_examples/worker.py' in files
    assert files <= set(child_sources())
    assert files <= set(source_paths())


@needs_macos_sandbox
@needs_qwen_tokeniser
def test_sandboxed_child_preparing_with_the_real_tokeniser_reads_only_pinned_files(service, tmp_path, monkeypatch):
    bundle = Path(os.environ[QWEN_BUNDLE_VARIABLE])
    files = run_audited(service, tmp_path, monkeypatch, tokeniser=bundle)
    assert 'examples/standard_tools/qwen_examples/prepare.py' in files
    assert 'examples/standard_tools/chat_tuning/common.py' in files
    assert files <= set(child_sources())
    assert files <= set(source_paths())
