"""Bounded manifests, shared deadlines and file references, without native jobs."""
import importlib
import json
import hashlib
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():return importlib.import_module('gpt2_product.execution')


def test_shared_absolute_budget_does_not_restart_at_segment_open():
    m=api();budget=m.SessionBudget('a'*32,100.,1000.)
    budget.check(now=950.)
    assert budget.stage_deadline(120,now=950.)==1000.
    reopened=m.SessionBudget.from_dict(budget.as_dict(),now=999.)
    assert reopened==budget
    with pytest.raises(TimeoutError):reopened.check(now=1000.)


@pytest.mark.parametrize('start,end',[(True,900.),(0.,float('nan')),(0.,float('inf')),(0.,901.),(50.,49.),(101.,900.)])
def test_budget_refuses_invalid_or_future_start(start,end):
    with pytest.raises(ValueError):api().SessionBudget.from_dict({'session_id':'a'*32,'started_monotonic':start,'deadline_monotonic':end},now=100.)


def test_request_fields_and_save_names_are_exact():
    from gpt2_product import protocol
    with pytest.raises(ValueError):protocol.encode('open',{'path':'/tmp/model'},1)
    with pytest.raises(ValueError):protocol.encode('save',{'name':'../step-0.safetensors'},1)
    with pytest.raises(ValueError):protocol.encode('save',{'name':'step-41.safetensors'},1)
    assert protocol.decode(protocol.encode('save',{'name':'step-40.safetensors'},1))['payload']['name']=='step-40.safetensors'


def test_input_reference_snapshot_refuses_growth_replacement_and_links(tmp_path):
    m=api();path=tmp_path/'documents.json';path.write_bytes(b'{"small":true}')
    ref=m.InputFile.capture(path,limit=128)
    assert ref.read()==path.read_bytes()
    assert ref.record('documents.json')=={'name':'documents.json','length':14,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    raw=path.read_bytes();path.unlink();path.write_bytes(raw)
    with pytest.raises(ValueError):ref.read()
    linked=tmp_path/'linked';linked.symlink_to(path)
    with pytest.raises((ValueError,OSError)):m.InputFile.capture(linked,limit=128)


def test_bounded_json_read_and_strict_duplicate_keys(tmp_path):
    m=api();path=tmp_path/'input.json';path.write_bytes(b'{"a":1,"a":2}')
    with pytest.raises(ValueError):m.read_json(path,limit=64)
    path.write_bytes(b' '*65)
    with pytest.raises(ValueError):m.read_json(path,limit=64)


def test_operation_manifest_uses_only_fixed_checked_file_slots():
    m=api()
    value={'version':1,'mode':'prepare','asset_id':'a','asset_revision':'a'*64,'base_digest':'b'*64,
           'files':{'documents':{'name':'documents.json','length':2,'sha256':'c'*64}},'training':None,'restore_step':None}
    assert m.validate_operation(value)==value
    for change in ({'extra':True},{'files':{'documents':{'name':'../../model','length':2,'sha256':'c'*64}}},
                   {'restore_step':False},{'training':{}},{'version':True}):
        with pytest.raises(ValueError):m.validate_operation({**value,**change})


def test_supervisor_retains_original_session_deadline_without_starting_process(monkeypatch):
    from gpt2_product import supervision
    worker=object.__new__(supervision.ProductWorker)
    worker.started=950.
    worker.session_budget=api().SessionBudget('a'*32,100.,1000.)
    monkeypatch.setattr(supervision.time,'monotonic',lambda:950.)
    assert worker._session_deadline()==1000.
    worker.started=999.
    assert worker._session_deadline()==1000.


def test_launch_input_staging_retains_identity_and_bounds(tmp_path):
    m=api()
    from gpt2_product.supervision import JobDirectory
    source=tmp_path/'source.json';source.write_bytes(b'{}')
    owned=m.InputFile.capture(source,limit=m.MAX_JSON)
    op={'version':1,'mode':'prepare','asset_id':'a','asset_revision':'a'*64,'base_digest':'b'*64,
        'files':{'documents':owned.record('documents.json')},'training':None,'restore_step':None}
    with pytest.raises(ValueError):m.stage_operation(None,op,{},lambda:None)
    job=JobDirectory(tmp_path)
    try:
        assert m.stage_operation(job,op,{'documents':owned},lambda:None)==2
        assert (job.path/'documents.json').read_bytes()==b'{}'
        source.write_bytes(b'[]')
        with pytest.raises(ValueError):owned.recheck()
    finally:job.close()


def test_checked_file_uses_search_descriptors_for_both_ancestor_walks(tmp_path,monkeypatch):
    import os
    if not hasattr(os,'O_SEARCH'):pytest.skip('Search descriptors are Darwin-specific')
    m=api();path=tmp_path/'input';path.write_bytes(b'authored')
    calls=[];original=os.open
    def tracked(name,flags,*args,**kwargs):
        if flags&os.O_DIRECTORY:calls.append(flags)
        return original(name,flags,*args,**kwargs)
    monkeypatch.setattr(m.os,'open',tracked)
    with m.checked_file(path) as (stream,_):assert stream.read()==b'authored'
    assert len(calls)==2*(len(path.parts)-1)
    assert all(flags&os.O_SEARCH==os.O_SEARCH for flags in calls)


def test_search_walk_refuses_rebound_and_symlink_ancestors(tmp_path):
    m=api();parent=tmp_path/'parent';parent.mkdir();leaf=parent/'input';leaf.write_bytes(b'owned')
    alias=tmp_path/'alias';alias.symlink_to(parent,target_is_directory=True)
    with pytest.raises((OSError,ValueError)):m.InputFile.capture(alias/'input',limit=10)
    with pytest.raises(ValueError,match='directory changed'):
        with m.checked_file(leaf) as (stream,_):
            assert stream.read()==b'owned'
            parent.rename(tmp_path/'original');parent.mkdir();(parent/'input').write_bytes(b'owned')


def test_checked_file_search_walk_under_unchanged_seatbelt_profile(tmp_path):
    import os,subprocess
    if sys.platform!='darwin' or not hasattr(os,'O_SEARCH'):pytest.skip('Pinned Darwin guard regression')
    from gpt2_product.supervision import seatbelt_profile,interpreter_executables
    helper=Path(api().__file__).resolve();inside=tmp_path/'inside';inside.mkdir()
    allowed=inside/'allowed';allowed.write_bytes(b'authored allowed');outside=tmp_path/'outside';outside.write_bytes(b'authored denied')
    job=tmp_path/'job';job.mkdir();(job/'output').mkdir();(job/'cache').mkdir()
    python=Path(sys.executable)
    profile=tmp_path/'profile.sb';profile.write_text(seatbelt_profile(
        [helper,allowed,python.parent.parent.resolve(),python.resolve().parent.parent],job,
        executables=interpreter_executables(python)))
    code=r'''
import os,runpy,sys,json
m=runpy.run_path(sys.argv[1]);checked=m['checked_file'];original=os.open;directory=[]
def opened(path,flags,*args,**kwargs):
 fd=original(path,flags,*args,**kwargs)
 if flags&os.O_DIRECTORY:directory.append(fd)
 return fd
os.open=opened;result={}
try:
 with checked(sys.argv[2]) as (stream,_):
  result['allowed']=stream.read().decode()
  try:os.listdir(directory[-1]);result['listing']='unexpectedly allowed'
  except OSError as error:result['listing']=type(error).__name__
except OSError as error:result['allowed']=type(error).__name__
try:
 with checked(sys.argv[3]) as (stream,_):stream.read();result['outside']='unexpectedly allowed'
except OSError as error:result['outside']=type(error).__name__
print(json.dumps(result))
'''
    child=subprocess.run(['/usr/bin/sandbox-exec','-p',profile.read_text(),str(python),'-I','-B','-c',code,str(helper),str(allowed),str(outside)],
                         capture_output=True,text=True,timeout=15)
    assert child.returncode==0,child.stderr
    result=json.loads(child.stdout)
    assert result=={'allowed':'authored allowed','listing':'OSError','outside':'PermissionError'}
