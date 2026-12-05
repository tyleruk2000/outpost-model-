"""Filesystem boundary tests only, no child/tokeniser/model execution."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import pytest
import sys

# The child-side modules live in the optional examples package and import the
# server's safefs, so these tests run in the server suite with that package on
# the path, as test_qwen_examples_preparation.py does.
OPTIONAL = Path(__file__).resolve().parents[2] / 'examples' / 'standard_tools'
if str(OPTIONAL) not in sys.path:
    sys.path.insert(0, str(OPTIONAL))


def api():
    try: return importlib.import_module('qwen_examples.owned_io')
    except ModuleNotFoundError: pytest.fail('checked child I/O not implemented')


def stamp(node):
    return [node.st_dev,node.st_ino,node.st_mode,node.st_uid,node.st_gid,node.st_nlink,node.st_size,node.st_mtime_ns,node.st_ctime_ns]


@pytest.fixture
def layout(tmp_path):
    root=tmp_path/'job';root.mkdir(mode=0o700)
    fds={}
    for name in ('input','output','model'):
        (root/name).mkdir(mode=0o700)
    (root/'input'/'rows.json').write_bytes(b'[1]');(root/'input'/'rows.json').chmod(0o400)
    (root/'input'/'receipt.json').write_bytes(b'{}');(root/'input'/'receipt.json').chmod(0o400)
    for name in ('LICENSE','README.md','config.json','generation_config.json','merges.txt','tokenizer.json','tokenizer_config.json','vocab.json'):
        (root/'model'/name).write_bytes(b'{}');(root/'model'/name).chmod(0o400)
    for name in ('job','input','output','model'):
        fds[name]=os.open(root if name=='job' else root/name,os.O_RDONLY|os.O_DIRECTORY)
    files={}
    for directory in ('input','model'):
        files[directory]={}
        for path in (root/directory).iterdir():
            raw=path.read_bytes()
            files[directory][path.name]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),stamp=stamp(path.stat()))
    manifest=dict(version=1,role='prepare-train',operation_id='12345678-1234-4234-8234-123456789abc',
                  fds=fds,directories={name:stamp(os.fstat(fd))[:5] for name,fd in fds.items()},files=files)
    yield root,manifest
    for fd in fds.values():os.close(fd)


def test_read_checks_expected_bytes_and_closes_only_its_duplicates(layout):
    root,manifest=layout
    with api().OwnedIO(manifest,root) as owned:
        assert owned.read_input('rows.json',1024)==b'[1]'
    for fd in manifest['fds'].values():os.fstat(fd)


@pytest.mark.parametrize('change',['symlink','hardlink','overwrite','replace','parent_move'])
def test_changed_inputs_or_ancestry_are_refused(layout,change):
    root,manifest=layout
    with api().OwnedIO(manifest,root) as owned:
        p=root/'input'/'rows.json'
        if change=='symlink':p.unlink();p.symlink_to(root/'input'/'receipt.json')
        elif change=='hardlink':os.link(p,root/'other')
        elif change=='overwrite':p.chmod(0o600);p.write_bytes(b'[2]')
        elif change=='replace':p.unlink();p.write_bytes(b'[1]');p.chmod(0o400)
        else:root.rename(root.with_name('moved'))
        with pytest.raises((ValueError,OSError)):owned.read_input('rows.json',1024)


def test_exclusive_bounded_output_cannot_overwrite_or_follow_links(layout):
    root,manifest=layout
    with api().OwnedIO(manifest,root) as owned:
        owned.write_output('preparation.json',b'[]')
        with pytest.raises((ValueError,OSError)):owned.write_output('preparation.json',b'changed')
        with pytest.raises(ValueError):owned.write_output('../escape',b'no')
        with pytest.raises(ValueError):owned.write_output('preparation.json',b' '* (8*1024*1024+1))
    assert (root/'output'/'preparation.json').read_bytes()==b'[]'
    assert not (root.parent/'escape').exists()


def test_weights_or_unknown_inherited_descriptors_refused(layout):
    root,manifest=layout
    for change in ({**manifest,'role':'train'},
                   {**manifest,'fds':{**manifest['fds'],'outside':123}},
                   {**manifest,'files':{**manifest['files'],'model':{'model.safetensors':next(iter(manifest['files']['model'].values()))}}}):
        with pytest.raises(ValueError):api().OwnedIO(change,root)


def test_cancellation_before_publication_removes_temporary_file(layout):
    root,manifest=layout
    stopped=False
    def check():
        if stopped:raise InterruptedError('stop')
    with api().OwnedIO(manifest,root,check_stop=check) as owned:
        stopped=True
        with pytest.raises(InterruptedError):owned.write_output('preparation.json',b'[]')
    assert list((root/'output').iterdir())==[]


def test_published_output_mutation_is_refused_before_close_receipt(layout):
    root,manifest=layout
    with api().OwnedIO(manifest,root) as owned:
        owned.write_output('preparation.json',b'[]')
        (root/'output'/'preparation.json').chmod(0o600)
        (root/'output'/'preparation.json').write_bytes(b'{}')
        with pytest.raises(ValueError):owned.write_output('close.json',b'{"status":"closed"}')


@pytest.mark.skipif(not hasattr(os,'O_SEARCH'),reason='Search-only directory flag is unavailable on this host')
def test_ancestry_works_without_read_directory_capability(layout,monkeypatch):
    root,manifest=layout
    original=os.open
    def search_only(path,flags,*args,**kwargs):
        if flags&os.O_DIRECTORY and flags&os.O_SEARCH!=os.O_SEARCH:
            raise PermissionError('Ancestor directory listing denied')
        return original(path,flags,*args,**kwargs)
    monkeypatch.setattr(os,'open',search_only)
    with api().OwnedIO(manifest,root) as owned:
        assert owned.read_input('rows.json',1024)==b'[1]'
