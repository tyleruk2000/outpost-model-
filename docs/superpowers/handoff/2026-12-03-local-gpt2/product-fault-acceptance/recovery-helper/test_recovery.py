import importlib.util
from pathlib import Path
import pytest
s=importlib.util.spec_from_file_location('recovery',Path(__file__).with_name('recovery.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def test_successor_never_manufactures_resource_success():
    records=[{'event':'reviewed-resource-reconciliation','value':{'reference':'a'}}]
    assert m.next_stage(records)=='corrupt'
    records += [{'event':'stage-start','value':{'stage':'corrupt','attempt_id':'a'*32}}, {'event':'stage-finished','value':{'stage':'corrupt'}}]
    assert m.next_stage(records)=='finish'
    records += [{'event':'stage-start','value':{'stage':'finish','attempt_id':'b'*32}}, {'event':'stage-finished','value':{'stage':'finish'}}]
    assert m.next_stage(records) is None

@pytest.mark.parametrize('event',['stage-refused','resource-observed','reviewed-resource-reconciliation'])
def test_refusal_fake_success_duplicate_refuses(event):
    records=[{'event':'reviewed-resource-reconciliation','value':{'reference':'a'}},{'event':event,'value':{'stage':'corrupt'}}]
    with pytest.raises(ValueError):m.next_stage(records)

def test_unfinished_intent_refuses():
    with pytest.raises(ValueError):m.next_stage([{'event':'reviewed-resource-reconciliation','value':{}},{'event':'stage-start','value':{'stage':'corrupt','attempt_id':'a'*32}}])


def test_normal_launch_cannot_be_adjudicated_never_launched():
    with pytest.raises(ValueError):m.require_no_launch({'outcome':'child_exited','launch_attempted':True},{'pid':7})

@pytest.fixture
def copied_original(tmp_path):
    import copy,shutil,json
    ref=copy.deepcopy(m.load_reference());original=Path(ref['workspace']);root=tmp_path/'copy';root.mkdir()
    names=set(ref['pins'])
    names.update(str(p.relative_to(original)) for p in (original/ref['original_journal']).glob('[0-9]*.json'))
    for name in names:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original/name,target)
    ref['workspace']=str(root)
    return root,ref

def test_original_reference_reads_exact_preserved_history(copied_original):
    root,ref=copied_original
    assert len(m.verify_original(root,ref))==23

@pytest.mark.parametrize('damage',['head','report','binding','prefix','pad','owner'])
def test_reconciliation_cannot_ignore_changed_authority(copied_original,damage):
    root,ref=copied_original
    if damage=='head':ref['original_head']='0'*64
    elif damage=='report':next(iter(ref['reports'].values()))['sha256']='0'*64
    elif damage=='binding':ref['original_binding']['runner']['sha256']='0'*64
    elif damage=='prefix':ref['prefix']={}
    elif damage=='pad':
        p=root/ref['pad_relative'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'foreign')
    else:
        name=next(k for k in ref['pins'] if 'c04fe156' in k and k.endswith('terminal.json'));(root/name).write_bytes(b'{}')
    with pytest.raises((ValueError,KeyError)):m.verify_original(root,ref)

@pytest.mark.parametrize('damage',['unknown','live','stale'])
def test_cleanup_refuses_unsettled_or_stale(copied_original,damage):
    root,ref=copied_original;records,_=m.chain(root/ref['original_journal'])
    if damage=='stale':(root/'evidence/server-9.log').write_text('later')
    else:records[21]['value']['sampled_process_exits']['settlement']['unknown_identities' if damage=='unknown' else 'remaining_identities']=[{'pid':123}]
    with pytest.raises(ValueError):m.cleanup(root,root/ref['original_journal'],records,8)

def test_original_refused_chain_is_not_successor(copied_original):
    root,ref=copied_original;records,_=m.chain(root/ref['original_journal'])
    with pytest.raises(ValueError):m.next_stage(records)

def test_bound_helper_change_refuses_chain(tmp_path):
    binding={'helper':'reviewed'};value={'sequence':1,'binding':binding,'previous':None,'event':'reviewed-resource-reconciliation','value':{},'monotonic':1.0}
    (tmp_path/'000001.json').write_bytes(m.canonical(value))
    with pytest.raises(ValueError):m.chain(tmp_path,{'helper':'changed'})

def test_verified_loader_can_load_exact_successor_without_execution():
    import hashlib,importlib.util
    p=Path('/private/tmp/gpt2-remaining-proof/remaining_proof.py');s=importlib.util.spec_from_file_location('remaining',p);remaining=importlib.util.module_from_spec(s);s.loader.exec_module(remaining)
    helper=Path(__file__).with_name('recovery.py');module=remaining.load_checked(helper,hashlib.sha256(helper.read_bytes()).hexdigest())
    assert module.CASE=='standard-40-resource-recovery-v1'

def test_same_bytes_inode_replacement_after_capture_refuses(tmp_path,monkeypatch):
    p=tmp_path/'000001.json';value={'sequence':1,'binding':{},'previous':None,'event':'original','value':{},'monotonic':1.0}
    p.write_bytes(m.canonical(value));original=m.read;changed=[]
    def read_then_replace(path,*args):
        raw=original(path,*args)
        if not changed:
            changed.append(True);replacement=tmp_path/'replacement';replacement.write_bytes(raw);replacement.replace(path)
        return raw
    monkeypatch.setattr(m,'read',read_then_replace)
    with pytest.raises(ValueError):m.chain(tmp_path,{})


def test_mutation_during_final_reread_refuses(tmp_path,monkeypatch):
    p=tmp_path/'000001.json';value={'sequence':1,'binding':{},'previous':None,'event':'original','value':{},'monotonic':1.0}
    p.write_bytes(m.canonical(value));original=m.read;calls=[]
    def read_then_change(path,*args):
        raw=original(path,*args);calls.append(True)
        if len(calls)==2:path.write_bytes(raw+b' ')
        return raw
    monkeypatch.setattr(m,'read',read_then_change)
    with pytest.raises(ValueError):m.chain(tmp_path,{})
