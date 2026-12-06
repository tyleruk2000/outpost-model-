"""Entrypoint validation without native imports or subprocesses."""
import importlib
import io
import json
import os
import pytest
from pathlib import Path
import sys

# The child-side modules live in the optional examples package and import the
# server's safefs, so these tests run in the server suite with that package on
# the path, as test_qwen_examples_preparation.py does.
OPTIONAL = Path(__file__).resolve().parents[2] / 'examples' / 'standard_tools'
if str(OPTIONAL) not in sys.path:
    sys.path.insert(0, str(OPTIONAL))
from test_qwen_examples_owned_io import layout
from qwen_examples.common import canonical, digest


def api():
    try:return importlib.import_module('qwen_examples.entrypoint')
    except ModuleNotFoundError:pytest.fail('preparation entrypoint missing')


def test_input_partition_hash_and_row_bindings_checked_before_tokeniser():
    m=api()
    rows=[{'id':'one','split':'train','reference':'authored'}]
    value=dict(version=1,operation_id='12345678-1234-4234-8234-123456789abc',group='train',
               examples_revision='a'*64,permission_revision='b'*64,effective_private=True,
               input_sha256=digest(rows),input_bytes=len(canonical(rows)),
               rows=[dict(id='one',split='train',source_sha256=digest(rows[0]))])
    assert m.validate_inputs(canonical(value),canonical(rows),'prepare-train',value['operation_id'])==(value,rows)
    for badrows in ([{**rows[0],'reference':'changed'}],[{**rows[0],'split':'final'}]):
        with pytest.raises(ValueError):m.validate_inputs(canonical(value),canonical(badrows),'prepare-train',value['operation_id'])
    with pytest.raises(ValueError):m.validate_inputs(canonical(value),canonical(rows),'prepare-heldout',value['operation_id'])


def test_malformed_startup_returns_fixed_failure_without_output_or_traceback(tmp_path):
    m=api();p=tmp_path/'startup';p.write_bytes(b'{"private":"sensitive"}');p.chmod(0o400)
    fd=os.open(p,os.O_RDONLY)
    try:
        output=io.BytesIO()
        assert m.main([str(fd)],stdin=io.BytesIO(),stdout=output)==70
        assert output.getvalue()==b''
        os.fstat(fd)
    finally:os.close(fd)


def test_startup_requires_bounded_readonly_owned_single_link_file(tmp_path):
    m=api();p=tmp_path/'startup';p.write_bytes(b'{}');p.chmod(0o600)
    fd=os.open(p,os.O_RDWR)
    try:
        with pytest.raises(ValueError):m.read_startup(fd)
    finally:os.close(fd)
    p.chmod(0o400);os.link(p,tmp_path/'other');fd=os.open(p,os.O_RDONLY)
    try:
        with pytest.raises(ValueError):m.read_startup(fd)
    finally:os.close(fd)


def test_cli_requires_interpreter_isolation_before_descriptor_access(monkeypatch):
    m=api()
    from types import SimpleNamespace
    monkeypatch.setattr(m,'sys',SimpleNamespace(flags=SimpleNamespace(isolated=0)))
    monkeypatch.setattr(m,'main',lambda *a,**kw:pytest.fail('Nonisolated CLI reached main'))
    assert m.cli()==70


def test_probe_refuses_before_any_network_or_path_access_when_unsandboxed(tmp_path,monkeypatch):
    m=api();import socket
    monkeypatch.setattr(m,'sandboxed',lambda:False)
    monkeypatch.setattr(socket,'socket',lambda *a,**k:pytest.fail('Unsandboxed probe reached the network'))
    owned=type('Owned',(),{'path':tmp_path/'job'})()
    with pytest.raises(ValueError,match='guard_probe_failed'):m.PreparationBackend(owned,[]).probe()
    assert list(tmp_path.iterdir())==[]


@pytest.mark.parametrize('present',[True,False])
def test_probe_only_opens_the_sentinel_and_never_creates_or_writes_it(tmp_path,monkeypatch,present):
    # Pretend the kernel check passed in an unguarded process: the network probe
    # is refused by a stand-in, so the sentinel probes run for real and must fail
    # without creating, truncating or writing anything.
    m=api();import errno,socket
    monkeypatch.setattr(m,'sandboxed',lambda:True)
    class Refused:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def connect(self,_):raise PermissionError(errno.EPERM,'refused')
    monkeypatch.setattr(socket,'socket',lambda *a,**k:Refused())
    sentinel=tmp_path/'outside-sentinel'
    if present:sentinel.write_bytes(b'unchanged')
    before=sentinel.stat() if present else None
    owned=type('Owned',(),{'path':tmp_path/'job'})()
    with pytest.raises(ValueError,match='guard_probe_failed'):m.PreparationBackend(owned,[]).probe()
    if present:
        after=sentinel.stat()
        assert sentinel.read_bytes()==b'unchanged' and (after.st_size,after.st_mtime_ns)==(before.st_size,before.st_mtime_ns)
    else:assert not sentinel.exists()


def test_cli_refuses_an_isolated_but_unsandboxed_interpreter(monkeypatch):
    m=api()
    from types import SimpleNamespace
    monkeypatch.setattr(m,'sys',SimpleNamespace(flags=SimpleNamespace(isolated=1),platform='darwin'))
    monkeypatch.setattr(m,'sandboxed',lambda:False)
    monkeypatch.setattr(m,'main',lambda *a,**kw:pytest.fail('Unsandboxed CLI reached main'))
    assert m.cli()==70
