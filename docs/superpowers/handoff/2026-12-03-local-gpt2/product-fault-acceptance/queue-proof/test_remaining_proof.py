import importlib.util
from pathlib import Path
import pytest
s=importlib.util.spec_from_file_location('remaining',Path(__file__).with_name('remaining_proof.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def test_replace_restores_exact_inode_on_body_failure(tmp_path):
    p=tmp_path/'preparation.json';p.write_bytes(b'original');ino=p.stat().st_ino
    with pytest.raises(RuntimeError):
        with m.changed_child_input(p,lambda:None) as info:
            assert m.json.loads(p.read_bytes())=={'revision':'0'*64};assert info['original_inode']==ino
            raise RuntimeError('body failure')
    assert p.read_bytes()==b'original' and p.stat().st_ino==ino

def test_foreign_replacement_is_not_overwritten(tmp_path):
    p=tmp_path/'preparation.json';p.write_bytes(b'original')
    with pytest.raises(ValueError):
        with m.changed_child_input(p,lambda:None):p.unlink();p.write_bytes(b'foreign')
    assert p.read_bytes()==b'foreign'
    assert len(list(tmp_path.glob('.proof-original-*')))==1

def test_no_write_without_authority(tmp_path):
    p=tmp_path/'preparation.json';p.write_bytes(b'original')
    def deny():raise PermissionError('denied')
    with pytest.raises(PermissionError):
        with m.changed_child_input(p,deny):pass
    assert list(tmp_path.iterdir())==[p]

def test_plan_has_no_execution(monkeypatch,capsys):
    monkeypatch.setattr(m,'execute',lambda *a:pytest.fail('executed'))
    assert m.main(['--plan'])==0
    assert 'no model constructor' in capsys.readouterr().out

@pytest.fixture
def journal(tmp_path):
    import sys,json
    sys.path.insert(0,'/Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools')
    from gpt2_product import acceptance as base,acceptance_faults as faults
    e=tmp_path/'evidence';e.mkdir();(tmp_path/'data').mkdir();folder=e/'faults'/'case';folder.mkdir(parents=True)
    freeze={'source_revision':m.SOURCE};marker={'length':1,'sha256':'a'*64}
    binding={'version':1,'workspace':str(tmp_path),'root_identity':[tmp_path.stat().st_dev,tmp_path.stat().st_ino],
      'data_identity':[(tmp_path/'data').stat().st_dev,(tmp_path/'data').stat().st_ino], 'marker':marker,
      'source_revision':m.SOURCE,'freeze_sha256':faults._sha(freeze),'runner':base.digest_file(Path(faults.__file__)),
      'base_runner':base.digest_file(Path(base.__file__)),'control_run':'a'*12,'case':'case'}
    j=faults.Journal(folder,binding,lambda:None);sample='process-resources-'+'b'*32+'.jsonl';who={'pid':123,'created_at':1.5,'server':True}
    (folder/sample).write_text(json.dumps({'processes':[who]})+'\n')
    (e/'server-7-exit.json').write_text(json.dumps({'pid':123,'returncode':0}));(e/'server-7.log').write_text('log')
    j.append('server-started',{'pid':123,'sequence':7,'samples':sample})
    for index,stage in enumerate(['deadline','resource','corrupt','finish']):
        j.append('stage-start',{'stage':stage,'attempt_id':str(index+1)*32})
        j.append('stage-finished',{'stage':stage})
    j.append('goal40-observed',{'run':{'step':40}})
    j.append('server-exited',{'sequence':7,'sampled_process_exits':{'identities':[who],'settlement':{'remaining_identities':[],'unknown_identities':[]}},'native_lock':{'acquired_nonblocking':True}})
    def read(path,limit=2*1024**2):
        raw=path.read_bytes();assert len(raw)<=limit;return raw
    return tmp_path,folder,j,lambda:m.fault_prior_custody(tmp_path,7,freeze,marker,base,faults,read)

def test_fault_journal_exact_cleanup(journal):assert journal[3]()['kind']=='fault'

@pytest.mark.parametrize('damage',['chain','runner','samples','unconfirmed','sequence'])
def test_fault_journal_corruption_refuses(journal,damage):
    import json
    root,folder,j,check=journal
    if damage in ('chain','runner'):
        p=folder/'000001.json';v=json.loads(p.read_bytes())
        if damage=='chain':v['previous']='a'*64
        else:v['binding']['runner']['sha256']='a'*64
        p.write_bytes(__import__('gpt2_product.acceptance',fromlist=['canonical']).canonical(v))
    elif damage=='samples':next(folder.glob('process-resources*')).write_text('{"processes":[]}\n')
    elif damage=='unconfirmed':j.append('server-cleanup-unconfirmed',{'sequence':7})
    else:(root/'evidence/server-8.log').write_text('new')
    with pytest.raises(ValueError):check()

def test_changed_helper_is_rejected_before_execution(tmp_path):
    p=tmp_path/'helper.py';sentinel=tmp_path/'side-effect'
    p.write_text(f'from pathlib import Path\nPath({str(sentinel)!r}).write_text("bad")\n')
    with pytest.raises(ValueError):m.load_checked(p,'0'*64)
    assert not sentinel.exists()


def test_matching_helper_executes_only_verified_bytes(tmp_path):
    import hashlib
    p=tmp_path/'helper.py';p.write_bytes(b'value=17\n')
    assert m.load_checked(p,hashlib.sha256(p.read_bytes()).hexdigest()).value==17

@pytest.mark.parametrize('damage',['message','run_id','path','hash'])
def test_unrelated_failure_cannot_prove_replacement(damage):
    observation={'run_id':'run','path':'new/preparation.json','type':'LabError','message':'Pinned preparation differs.','read_sha256':['a'*64]}
    if damage=='hash':observation['read_sha256']=['b'*64]
    else:observation[damage]='unrelated'
    with pytest.raises(ValueError):m.require_validation([observation],'run','new/preparation.json','a'*64)


def test_journal_reader_never_calls_unbounded_parser(journal,monkeypatch):
    from gpt2_product import acceptance_faults
    monkeypatch.setattr(acceptance_faults,'Journal',lambda *a,**k:pytest.fail('Unbounded journal reread'))
    assert journal[3]()['kind']=='fault'
