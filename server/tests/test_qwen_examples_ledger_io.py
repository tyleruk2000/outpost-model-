"""Real bounded ledger I/O without subprocesses or native jobs."""
import importlib
import os
import pytest
from modellab.fine_tuning.qwen_contracts import canonical
from test_qwen_examples_constructor_contract import operation,claim


def api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_ledger_io')
    except ModuleNotFoundError:pytest.fail('durable ledger I/O missing')


@pytest.fixture
def ledger_root(tmp_path):
    root=tmp_path/'operation';root.mkdir(mode=0o700)
    op=operation();(root/'operation.json').write_bytes(canonical(op));(root/'operation.json').chmod(0o400)
    return root,op


def test_exclusive_records_are_readonly_pinned_and_cannot_overwrite(ledger_root):
    root,op=ledger_root
    with api().LedgerFiles(root,op) as files:
        files.write('composite.json',claim(op))
        assert files.read('composite.json')==claim(op)
        assert (root/'composite.json').stat().st_mode&0o777==0o400
        with pytest.raises((ValueError,OSError)):files.write('composite.json',claim(op))
        with pytest.raises(ValueError):files.write('../outside',{})
        with pytest.raises(ValueError):files.write('composite-terminal.json',{'x':'a'*8192})
    assert files.closed


def test_replaced_record_and_ancestor_are_refused(ledger_root):
    root,op=ledger_root
    with api().LedgerFiles(root,op) as files:
        files.write('composite.json',claim(op))
        p=root/'composite.json';p.unlink();p.write_bytes(canonical(claim(op)));p.chmod(0o400)
        with pytest.raises(ValueError):files.read('composite.json')
    with api().LedgerFiles(root,op) as files:
        root.rename(root.with_name('moved'))
        with pytest.raises((ValueError,OSError)):files.recheck()


def test_uncertain_close_is_sticky_and_never_retries_reused_fd(ledger_root,monkeypatch):
    root,op=ledger_root;files=api().LedgerFiles(root,op)
    target=files.pins['operation.json'][0];original=os.close
    def uncertain(fd):
        original(fd)
        if fd==target:raise OSError('unknown close')
    with monkeypatch.context() as patch:
        patch.setattr(os,'close',uncertain)
        with pytest.raises(OSError):files.close()
    replacement=os.open(root/'operation.json',os.O_RDONLY)
    if replacement!=target:os.dup2(replacement,target);original(replacement)
    try:
        with pytest.raises(RuntimeError):files.close()
        with pytest.raises(ValueError):files.recheck()
        os.fstat(target);assert not files.closed
    finally:original(target)


def test_raw_record_reader_refuses_duplicate_keys_and_non_utf8(ledger_root):
    root,op=ledger_root
    for raw in (b'{"version":1,"version":1}', '{}'.encode('utf-16')):
        p=root/'composite.json';p.write_bytes(raw);p.chmod(0o400)
        with api().LedgerFiles(root,op) as files:
            with pytest.raises(ValueError):files.read('composite.json')
        p.unlink()


def test_record_publication_checks_callback_before_final_pins(ledger_root):
    root,op=ledger_root
    with api().LedgerFiles(root,op) as files:
        def mutate():
            p=root/'operation.json';p.chmod(0o600);p.write_bytes(canonical({**op,'generation':'f'*32}));p.chmod(0o400)
        with pytest.raises(ValueError):files.write('composite.json',claim(op),check=mutate)
        assert not (root/'composite.json').exists()


def _complete_fixture(tmp_path):
    from test_qwen_examples_constructor_contract import complete
    op,records,children=complete();root=tmp_path/'ledger';root.mkdir(mode=0o700)
    for name,value in {'operation.json':op,**records}.items():
        p=root/name;p.write_bytes(canonical(value));p.chmod(0o400)
    # Synthetic metadata tests parser coverage only, not native exit provenance.
    for name,child in children.items():
        folder=root/name;folder.mkdir(mode=0o700)
        actual=folder.stat();child['identity'].update(device=actual.st_dev,inode=actual.st_ino)
    # Rebuild dependent binding/terminal hashes to match the actual fixture dirs.
    from modellab.fine_tuning.qwen_contracts import digest
    for role,child in zip(('prepare-train','prepare-heldout'),children.values()):
        binding=records[f'{role}-binding.json'];binding['child']=child['identity']
        records[f'{role}-launch.json']['binding_sha256']=digest(binding)
        child['plan']['binding_revision']=digest(binding)
        descriptors={item['role']:item for item in child['plan']['inherited']}
        descriptors['job'].update(device=child['identity']['device'],inode=child['identity']['inode'])
        for name in ('input','output','model'):
            directory=root/child['identity']['name']/name;directory.mkdir(mode=0o700);node=directory.stat()
            descriptors[name].update(device=node.st_dev,inode=node.st_ino,mode=node.st_mode)
        import hashlib
        for filename,key,raw in (('profile.sb','profile_revision',b'(version 1)'),('startup.json','startup_sha256',b'{}')):
            p=root/child['identity']['name']/filename;p.write_bytes(raw);p.chmod(0o400)
            child['plan'][key]=hashlib.sha256(raw).hexdigest()
            if filename=='startup.json':
                node=p.stat();descriptors['startup'].update(device=node.st_dev,inode=node.st_ino,mode=node.st_mode)
        records[f'{role}-launch.json']['profile_revision']=child['plan']['profile_revision']
        child['supervisor']['profile_revision']=child['plan']['profile_revision']
        records[f'{role}-launch.json']['plan_revision']=digest(child['plan'])
        child['supervisor']['plan_revision']=digest(child['plan'])
        terminal=records[f'{role}-terminal.json'];terminal['binding_sha256']=digest(binding)
        terminal['supervisor_sha256']=digest(child['supervisor'])
        records['composite-terminal.json']['roles'][0 if role=='prepare-train' else 1]['terminal_sha256']=digest(terminal)
        for filename,key in (('supervisor.json','supervisor'),('launch-plan.json','plan')):
            p=root/child['identity']['name']/filename;p.write_bytes(canonical(child[key]));p.chmod(0o400)
    for name,value in records.items():
        p=root/name;p.chmod(0o600);p.write_bytes(canonical(value));p.chmod(0o400)
    return root,op


def test_raw_restart_reader_checks_full_bounded_record_child_coverage(tmp_path):
    root,op=_complete_fixture(tmp_path)
    assert api().read_ledger(root,op)['outcome']=='completed'
    (root/'unknown').write_bytes(b'')
    with pytest.raises(ValueError):api().read_ledger(root,op)


def test_restart_child_inventory_stays_pinned_across_last_callback(tmp_path):
    root,op=_complete_fixture(tmp_path);calls=0
    def check():
        nonlocal calls
        calls+=1
        if calls==4:
            (next(root.glob('qwen-worker-*'))/'unexpected').write_bytes(b'x')
    with pytest.raises(ValueError):api().read_ledger(root,op,check_stop=check)
