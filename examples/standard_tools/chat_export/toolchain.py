"""Find the pinned llama.cpp checkout and check it is the one recorded in the receipt.

The owner approved one download: llama.cpp's source at one release tag, kept in the
git-ignored folder ``tools/llama.cpp`` at the top of the repository. Nothing is
installed. ``runtime/chat_export/toolchain.json`` records the tag, the commit, the
licence and a digest of every file the converter runs (its script, its
``conversion`` package and the ``gguf-py`` package it writes with), and the names Python could import from the
two folders the converter's import path starts with (the checkout and ``gguf-py``),
so a module added there (``torch.py``, say) cannot run in place of the real one.
A checkout that differs in any of these is refused rather than used.

Uses only the standard library, so the server can run the same check.
"""
import hashlib
import importlib.machinery
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECEIPT = ROOT / 'runtime' / 'chat_export' / 'toolchain.json'
DEFAULT_TOOLS = ROOT / 'tools' / 'llama.cpp'
# What the converter runs, relative to the checkout. LICENSE travels with it.
CONVERTER_FILES = ('convert_hf_to_gguf.py', 'LICENSE')
CONVERTER_TREES = ('conversion', 'gguf-py/gguf')
REFERENCE_BINARY = 'build-cpu/bin/reference_logits'
# The folders convert_child.py puts first on the converter's import path.
SEARCH_PATH = ('.', 'gguf-py')
MODULE_SUFFIXES = tuple({*importlib.machinery.all_suffixes(), '.py', '.pyc', '.so', '.pyd'})


def tools_folder():
    """The checkout to use: MODELLAB_LLAMA_CPP if set, else tools/llama.cpp."""
    return Path(os.environ.get('MODELLAB_LLAMA_CPP') or DEFAULT_TOOLS)


def read_receipt(path=RECEIPT):
    """Return the recorded toolchain identity."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def converter_files(folder):
    """Every file the digest covers, as sorted paths relative to the checkout."""
    folder = Path(folder)
    names = [n for n in CONVERTER_FILES if (folder / n).is_file()]
    for tree in CONVERTER_TREES:
        names += [p.relative_to(folder).as_posix() for p in (folder / tree).rglob('*.py')
                  if p.is_file() and '__pycache__' not in p.parts]
    return sorted(names)


def converter_digest(folder):
    """SHA-256 over 'path sha256' lines for every converter file, in sorted order."""
    folder = Path(folder)
    lines = ''.join(f'{name} {_sha256(folder / name)}\n' for name in converter_files(folder))
    return hashlib.sha256(lines.encode()).hexdigest()


def _module_name(entry):
    """The name Python would import a file or package folder by, or None."""
    if entry.is_dir():
        found = any((entry / f'__init__{suffix}').is_file() for suffix in MODULE_SUFFIXES)
        name = entry.name if found else None
    else:
        name = entry.name.split('.', 1)[0] if entry.name.endswith(MODULE_SUFFIXES) else None
    return name if name and name.isidentifier() else None


def importable(folder):
    """Every module or package Python could import from the search-path folders, as 'folder/name'."""
    folder = Path(folder)
    names = set()
    for root in SEARCH_PATH:
        base = folder / root
        for entry in base.iterdir() if base.is_dir() else []:
            if (name := _module_name(entry)) is not None:
                names.add(f'{root}/{name}')
    return sorted(names)


def compiled_files(folder):
    """Importable files in the converter's packages that are not Python source (outside __pycache__).

    The converter is started with its own bytecode folder (``-X pycache_prefix``), so
    ``__pycache__`` folders in the checkout are never read."""
    folder = Path(folder)
    return sorted(p.relative_to(folder).as_posix() for tree in CONVERTER_TREES for p in (folder / tree).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.py'
                  and p.name.endswith(MODULE_SUFFIXES))


def head_commit(folder):
    """The commit a detached shallow clone points at, read from .git/HEAD, or None."""
    head = Path(folder) / '.git' / 'HEAD'
    try:
        text = head.read_text().strip()
    except OSError:
        return None
    return text if re.fullmatch(r'[0-9a-f]{40}', text) else None


def check(folder=None, receipt=None):
    """Return {'state': 'ready'|'missing'|'different', 'reason', 'folder', 'reference'}.

    'missing' means no checkout at the folder; 'different' means one is there but
    its commit, licence or converter files are not the recorded ones.
    """
    folder = Path(folder) if folder is not None else tools_folder()
    receipt = receipt if receipt is not None else read_receipt()
    pinned = receipt['llama_cpp']
    result = {'folder': str(folder), 'tag': pinned['tag'], 'commit': pinned['commit'],
              'licence': pinned['licence'], 'reference': False}
    if not (folder / 'convert_hf_to_gguf.py').is_file():
        return {**result, 'state': 'missing', 'reason': 'No llama.cpp checkout in this folder.'}
    commit = head_commit(folder)
    if commit != pinned['commit']:
        return {**result, 'state': 'different',
                'reason': f'The checkout is at commit {commit or "unknown"}, not the recorded {pinned["commit"]}.'}
    if _sha256(folder / 'LICENSE') != pinned['licence_sha256']:
        return {**result, 'state': 'different', 'reason': 'The checkout\'s LICENSE file differs from the recorded one.'}
    if importable(folder) != pinned['importable'] or compiled_files(folder):
        return {**result, 'state': 'different',
                'reason': 'The checkout has modules the converter could import that are not the recorded ones.'}
    if converter_digest(folder) != pinned['converter_digest']:
        return {**result, 'state': 'different', 'reason': 'The converter\'s files differ from the recorded ones.'}
    return {**result, 'state': 'ready', 'reason': None, 'reference': (folder / REFERENCE_BINARY).is_file()}
