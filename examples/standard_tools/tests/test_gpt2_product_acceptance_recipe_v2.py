"""Checks the acceptance runner adds for recipe v2 and the batch merged on 7 December 2026.

These test the runner's own reading of saved states and records; they are not evidence
that the product clips, guards or recovers anything.
"""
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'gpt2_product/acceptance.py'
V2={'version':'gpt2-prose-cpu-v2','gradient_clip_norm':1.0,'learning_rate_schedule':'constant','betas':[0.9,0.999]}


def module():
    spec=importlib.util.spec_from_file_location('acceptance_v2',PATH)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def faults():
    sys.path.insert(0,str(ROOT))
    try:
        import gpt2_product.acceptance_faults as value
        return value
    finally:sys.path.remove(str(ROOT))


def save(path,tensors,*,step,recipe=V2,learning_rate=.005):
    path.parent.mkdir(parents=True,exist_ok=True)
    manifest={'step':step,'learning_rate':learning_rate,'recipe':json.dumps(recipe,sort_keys=True,separators=(',',':'))}
    header={'__metadata__':{'manifest':json.dumps(manifest),'product':'{}'}};body=b''
    for name,values in tensors.items():
        raw=struct.pack('<'+len(values)*'f',*values)
        header[name]={'dtype':'F32','shape':[len(values)],'data_offsets':[len(body),len(body)+len(raw)]};body+=raw
    raw=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(raw))+raw+body)


def state(folder,step,gradients,previous=None,recipe=V2):
    """A saved state whose first moments follow AdamW from `gradients` (one list per tensor)."""
    moments={}
    for name,g in gradients.items():
        before=previous[name] if previous else [0.]*len(g)
        moments[name]=[.9*m+.1*x for m,x in zip(before,g)]
    tensors={'adapter/'+n:[0.]*len(g) for n,g in gradients.items()}
    if step:tensors.update({'optim/'+n+'/exp_avg':m for n,m in moments.items()})
    save(folder/f'step_{step}'/f'step-{step}.safetensors',tensors,step=step,recipe=recipe)
    return moments


def test_saved_recipe_requires_v2_with_clipping_at_one_and_a_constant_rate(tmp_path):
    a=module();path=tmp_path/'s'
    save(path,{'adapter/p':[0.]},step=0)
    assert a.saved_recipe(path)=={'version':'gpt2-prose-cpu-v2','gradient_clip_norm':1.0,'learning_rate_schedule':'constant'}
    for changed in ({'version':'gpt2-prose-cpu-v1'},{'gradient_clip_norm':None},{'learning_rate_schedule':'cosine'}):
        recipe={**V2,**changed};recipe={k:v for k,v in recipe.items() if v is not None}
        save(path,{'adapter/p':[0.]},step=0,recipe=recipe)
        with pytest.raises(ValueError,match='recipe v2'):a.saved_recipe(path)


def test_clipped_gradient_norms_are_recovered_from_consecutive_first_moments(tmp_path):
    a=module();folder=tmp_path/'checkpoints'
    state(folder,0,{'p':[0.,0.],'q':[0.]})
    first=state(folder,1,{'p':[.6,0.],'q':[.8]})           # norm 1.0: at the clip
    state(folder,2,{'p':[.3,0.],'q':[0.]},previous=first)  # norm 0.3: under it
    norms=a.clipped_gradient_norms(folder,2)
    assert [row['step'] for row in norms]==[1,2]
    assert norms[0]['clipped_gradient_norm']==pytest.approx(1.,abs=1e-6)
    assert norms[1]['clipped_gradient_norm']==pytest.approx(.3,abs=1e-6)


def test_a_recovered_gradient_above_the_clip_is_refused(tmp_path):
    a=module();folder=tmp_path/'checkpoints'
    state(folder,0,{'p':[0.]});state(folder,1,{'p':[1.5]})
    with pytest.raises(ValueError,match='above the clip'):a.clipped_gradient_norms(folder,1)


def complete(folder,step,guard,version=2):
    path=folder/f'step_{step}';path.mkdir(parents=True,exist_ok=True)
    exit={'version':version,'run_id':'r'}
    if guard is not None:exit['guard']=guard
    (path/'.complete.json').write_text(json.dumps({'record':{'step':step},'exit':exit}))
    return {'step':step,'operation_id':str(step)}


TRUE={'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}


def test_every_committed_step_must_carry_segment_evidence_v2_with_a_confirmed_probe(tmp_path):
    a=module();folder=tmp_path/'run/gpt2/checkpoints';folder.mkdir(parents=True)
    index={'committed':[complete(folder,0,TRUE),complete(folder,1,TRUE)],'pending':None}
    (folder/'index.json').write_text(json.dumps(index))
    assert a.segment_guards(tmp_path/'run')=={'committed':2,'version_2':2,'guard':TRUE}
    complete(folder,1,{**TRUE,'network_refused':False})
    with pytest.raises(ValueError,match='sandbox check'):a.segment_guards(tmp_path/'run')
    complete(folder,1,None,version=1)
    with pytest.raises(ValueError,match='sandbox check'):a.segment_guards(tmp_path/'run')


PROFILE=('(version 1)\n(allow default)\n(deny network*)\n(deny process-exec)\n'
         '(allow process-exec (literal "/v/bin/python") (literal "/p/bin/python3.13"))\n'
         '(deny signal)\n(allow signal (target self))\n(deny file-read-data (subpath "/Users"))\n')


def test_profiles_must_allow_exec_only_of_interpreter_files_and_signals_only_to_self(tmp_path):
    a=module();job=tmp_path/'data/gpt2-work/op/gpt2-worker-a';job.mkdir(parents=True)
    (job/'profile.sb').write_text(PROFILE)
    result=a.profile_rules(tmp_path/'data')
    assert result['profiles']==1 and result['executables']==[['/p/bin/python3.13','/v/bin/python']]
    for changed in (PROFILE.replace('(deny signal)\n',''),PROFILE.replace('(target self)','(target others)'),
                    PROFILE.replace('(deny process-exec)\n',''),PROFILE.replace('"/v/bin/python"','"/bin/sh"')):
        (job/'profile.sb').write_text(changed)
        with pytest.raises(ValueError,match='profile'):a.profile_rules(tmp_path/'data')
    (job/'profile.sb').unlink()
    with pytest.raises(ValueError,match='No sandbox profile'):a.profile_rules(tmp_path/'data')


def test_losses_are_read_from_the_runs_recorded_updates_in_order(tmp_path):
    a=module();run=tmp_path/'run';run.mkdir()
    rows=[{'type':'run.checkpoint','step':0},{'type':'run.step','step':1,'loss':10.9},
          {'type':'run.checkpoint','step':1},{'type':'run.step','step':2,'loss':10.5}]
    (run/'metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    assert a.update_losses(run)==[{'step':1,'loss':10.9},{'step':2,'loss':10.5}]
    (run/'metrics.jsonl').write_text(json.dumps({'type':'run.step','step':2,'loss':1.})+'\n')
    with pytest.raises(ValueError,match='update'):a.update_losses(run)


def test_refused_returns_the_reason_only_for_the_expected_status(tmp_path):
    import http.server
    import threading
    a=module()
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(409);self.send_header('Content-Type','application/json');self.end_headers()
            self.wfile.write(b'{"error":{"code":"deletion_in_use"}}')
        def log_message(self,*args):pass
    server=http.server.HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:
        api=a.API(server.server_port,tmp_path)
        assert api.refused('POST','/api/deletions/gpt2-copy/x',{'token':'t'},status=409)=={'error':{'code':'deletion_in_use'}}
        with pytest.raises(ValueError,match='Expected 403'):api.refused('POST','/api/deletions/gpt2-copy/x',{},status=403)
        with pytest.raises(ValueError,match='API refused'):api.call('POST','/api/deletions/gpt2-copy/x',{})
        assert len(list(tmp_path.glob('http-*.json')))==3
    finally:server.shutdown();server.server_close();thread.join(2)


# ---------------------------------------------------------------- deletion and an older copy


def test_deletion_preview_must_name_its_users_or_work_before_a_refusal(tmp_path):
    a=module()
    preview={'blocked':True,'used_by':['run abc'],'working':None,'token':'t','bytes':10,'files':2}
    calls=[]
    api=SimpleNamespace(call=lambda method,path,body=None:calls.append((method,path)) or preview,
                        refused=lambda method,path,body=None,*,status:calls.append((method,path,body,status)) or {'error':{'code':'deletion_in_use'}})
    result=a.deletion_refused(api,'gpt2-copy','asset_x',reason='used_by',code='deletion_in_use')
    assert result['preview']['used_by']==['run abc'] and calls[-1]==('POST','/api/deletions/gpt2-copy/asset_x',{'token':'t'},409)
    with pytest.raises(ValueError,match='working'):a.deletion_refused(api,'gpt2-copy','asset_x',reason='working',code='deletion_busy')
    preview.update(blocked=False,used_by=[])
    with pytest.raises(ValueError,match='blocked'):a.deletion_refused(api,'gpt2-copy','asset_x',reason='used_by',code='deletion_in_use')


def test_deletion_must_remove_exactly_the_previewed_folder(tmp_path):
    a=module();data=tmp_path/'data';folder=data/'gpt2-preparations'/('a'*32);folder.mkdir(parents=True)
    (folder/'info.json').write_text('{}')
    preview={'blocked':False,'used_by':[],'working':None,'token':'t','bytes':2,'files':1,
             'items':[{'path':'gpt2-preparations/'+'a'*32}]}
    def call(method,path,body=None):
        if method=='GET':return preview
        import shutil;shutil.rmtree(folder);return {'deleted':preview['items'],'bytes':2,'files':1,'finished':[]}
    result=a.deletion_succeeds(SimpleNamespace(call=call),data,'gpt2-preparation','a'*32,('gpt2-preparations','a'*32))
    assert result['confirmed']['bytes']==2 and not folder.exists()
    folder.mkdir()
    def stays(method,path,body=None):
        return preview if method=='GET' else {'deleted':preview['items'],'bytes':2,'files':1,'finished':[]}
    with pytest.raises(ValueError,match='still exists'):a.deletion_succeeds(SimpleNamespace(call=stays),data,'gpt2-preparation','a'*32,('gpt2-preparations','a'*32))


def test_an_older_copy_must_be_reported_with_the_older_copy_reason(tmp_path):
    a=module()
    source={'source_id':'development','status':'unavailable','asset_id':'asset_'+'1'*32,
            'reasons':[{'code':'older_copy','message':'This copy was made by other GPT-2 code than the lab has now, so it can no longer be opened. You can delete it here, then admit the model again.'}]}
    assert a.older_copy_reason(source,'asset_'+'1'*32)['code']=='older_copy'
    with pytest.raises(ValueError,match='older_copy'):a.older_copy_reason({**source,'reasons':[]},'asset_'+'1'*32)
    with pytest.raises(ValueError,match='older copy'):a.older_copy_reason(source,'asset_'+'2'*32)


def test_seeding_an_older_copy_needs_a_receipt_from_other_gpt2_code(tmp_path):
    a=module();old=tmp_path/'old'/('asset_'+'1'*32);(old/'base').mkdir(parents=True)
    (old/'base/model.safetensors').write_bytes(b'w')
    (old/'receipt.json').write_text(json.dumps({'execution':{'worker_source_revision':'a'*64},'info':{'source_id':'development'}}))
    data=tmp_path/'data';data.mkdir()
    seeded=a.seed_older_copy(old,data,current_revision='b'*64)
    assert seeded['asset_id']=='asset_'+'1'*32 and (data/'gpt2-assets'/seeded['asset_id']/'base/model.safetensors').read_bytes()==b'w'
    assert seeded['made_by']=='a'*64 and seeded['inventory']==a.inventory(old)
    with pytest.raises(ValueError,match='already'):a.seed_older_copy(old,data,current_revision='b'*64)
    other=tmp_path/'data2';other.mkdir()
    with pytest.raises(ValueError,match='current code'):a.seed_older_copy(old,other,current_revision='a'*64)


# ---------------------------------------------------------------- publication recovery fault


def checkpoint_run(tmp_path,steps=2):
    folder=tmp_path/'data/runs/r/gpt2/checkpoints';committed=[]
    for step in range(steps):
        path=folder/f'step_{step}';path.mkdir(parents=True)
        begin={'version':1,'phase':'started','operation_id':f'op-{step}','step':step}
        (path/'.operation.json').write_bytes(faults().base.canonical(begin))
        (path/f'step-{step}.safetensors').write_bytes(b'x'*(step+9))
        (path/'.complete.json').write_text('{}')
        committed.append({'step':step,'operation_id':f'op-{step}'})
    f=faults()
    body={'version':1,'run_id':'r','identity_revision':'i'*64,'committed':committed,'pending':None}
    (folder/'index.json').write_bytes(f.base.canonical({**body,'revision':f._sha(body)}))
    (folder/'index.json').chmod(0o600)
    return f,folder


def test_pending_index_is_the_one_written_before_the_last_steps_copy(tmp_path):
    f,folder=checkpoint_run(tmp_path)
    index=json.loads((folder/'index.json').read_bytes())
    pending=f.pending_index(index,(folder/'step_1/.operation.json').read_bytes())
    assert pending['committed']==index['committed'][:1] and pending['pending']['step']==1
    assert pending['pending']['operation_id']=='op-1'
    assert pending['pending']['begin_revision']==f._sha(json.loads((folder/'step_1/.operation.json').read_bytes()))
    assert pending['revision']==f._sha({k:v for k,v in pending.items() if k!='revision'})


def test_index_rollback_restores_the_exact_index_unless_the_product_rewrote_it(tmp_path):
    f,folder=checkpoint_run(tmp_path);original=(folder/'index.json').read_bytes()
    with f.IndexRollback(folder,tmp_path,lambda:None) as fault:
        assert json.loads((folder/'index.json').read_bytes())['pending']['step']==1
        with fault.complete_aside():
            assert not (folder/'step_1/.complete.json').exists()
        assert (folder/'step_1/.complete.json').exists()
    assert (folder/'index.json').read_bytes()==original and fault.outcome=='restored'
    with f.IndexRollback(folder,tmp_path,lambda:None) as fault:
        (folder/'index.json').write_bytes(original)          # what a finished recovery writes
    assert fault.outcome=='rewritten_by_product' and (folder/'index.json').read_bytes()==original


def test_index_rollback_keeps_a_foreign_index_for_review(tmp_path):
    f,folder=checkpoint_run(tmp_path)
    with pytest.raises(ValueError,match='retained'):
        with f.IndexRollback(folder,tmp_path,lambda:None):
            (folder/'index.json').write_text('{"foreign":true}')
    assert json.loads((folder/'index.json').read_bytes())=={'foreign':True}


def test_rollback_needs_a_saved_update_and_no_pending_step(tmp_path):
    f,folder=checkpoint_run(tmp_path,steps=1)
    with pytest.raises(ValueError,match='update'):f.IndexRollback(folder,tmp_path,lambda:None).__enter__()


def publication_work(tmp_path,monkeypatch,responses):
    f,folder=checkpoint_run(tmp_path)
    (tmp_path/'case').mkdir();journal=f.Journal(tmp_path/'case',{},lambda:None)
    binding={'run_id':'r'*1,'lineage_revision':'l'*64,'goal':40,'config':{}}
    journal.append('fault-run',binding);journal.append('corrupt-restored',{'original':{}})
    prefix={'0':{'revision':'a'},'1':{'revision':'b'}}
    calls=[];servers=[]
    intents=tmp_path/'data/runs/r/gpt2/intents.json'
    intents.write_text(json.dumps({'version':1,'current':'s','operations':[{'kind':'start','operation_id':'s','request_revision':'x'}]}))
    def attempt(method,path,body=None):
        calls.append((method,path,body));key=path.rsplit('/',1)[-1] if path.endswith(('publication','finish','continue')) else 'other'
        status,value=responses[key].pop(0) if isinstance(responses.get(key),list) else responses.get(key,(200,{}))
        if key=='continue':
            ledger=json.loads(intents.read_bytes());ledger['current']=body['operation_id']
            ledger['operations'].append({'kind':'continue','operation_id':body['operation_id'],'request_revision':'y'})
            intents.write_text(json.dumps(ledger))
        if key=='finish' and status==200:(folder/'index.json').write_bytes(original)
        return status,value
    original=(folder/'index.json').read_bytes()
    def refused(method,path,body=None,*,status):
        actual,value=attempt(method,path,body)
        if actual!=status:raise ValueError(f'Expected {status} from {method} {path}, got {actual}')
        return value
    def call(method,path,body=None):
        actual,value=attempt(method,path,body)
        if actual!=200:raise ValueError(f'API refused {method} {path}: {actual}')
        return value
    api=SimpleNamespace(attempt=attempt,call=call,refused=refused)
    monkeypatch.setattr(f.base,'saved',lambda api,run:{'states':[]})
    work=SimpleNamespace(journal=journal,data=tmp_path/'data',case_folder=tmp_path/'case',api=api,check=lambda:None,
        server=SimpleNamespace(process=None),server_settled=True,
        run=lambda run_id:{'id':'r','status':'failed','config':{}},check_run=lambda run,binding:None,
        prefix=lambda run:prefix,close_server=lambda:servers.append('close'),open=lambda:servers.append('open'),
        inventories=lambda run_id:{'intent':(tmp_path/'data/runs/r/gpt2/intents.json').read_bytes(),'work':{}})
    return f,work,calls,folder,original


def test_publication_stage_sees_incomplete_then_recoverable_and_the_exact_index_back(tmp_path,monkeypatch):
    responses={'publication':[(200,{'state':'incomplete','step':1,'operation_id':'op-1'}),
                              (200,{'state':'recoverable','step':1,'operation_id':'op-1'}),
                              (200,{'state':'none','step':None,'operation_id':None})],
               'finish':[(409,{'error':{'code':'gpt2_unavailable'}}),(200,{'state':'none','step':None,'operation_id':None})],
               'continue':[(409,{'error':{'code':'gpt2_unavailable'}}),(409,{'error':{'code':'gpt2_unavailable'}})]}
    f,work,calls,folder,original=publication_work(tmp_path,monkeypatch,responses)
    f.publication_case(work)
    observed=work.journal.latest('publication-recovered')
    assert observed['incomplete']['preview']['state']=='incomplete' and observed['recoverable']['preview']['state']=='recoverable'
    assert observed['index_restored_exactly'] is True and (folder/'index.json').read_bytes()==original
    finishes=[body for method,path,body in calls if path.endswith('/finish')]
    assert all(body['step']==1 and body['operation_id']=='op-1' for body in finishes)


@pytest.mark.parametrize('fault',['recoverable_first','finish_accepted_incomplete','continue_accepted'])
def test_publication_stage_fails_when_the_product_does_not_refuse_or_classify(tmp_path,monkeypatch,fault):
    responses={'publication':[(200,{'state':'incomplete','step':1,'operation_id':'op-1'}),
                              (200,{'state':'recoverable','step':1,'operation_id':'op-1'}),
                              (200,{'state':'none','step':None,'operation_id':None})],
               'finish':[(409,{'error':{'code':'gpt2_unavailable'}}),(200,{'state':'none','step':None,'operation_id':None})],
               'continue':[(409,{'error':{'code':'gpt2_unavailable'}}),(409,{'error':{'code':'gpt2_unavailable'}})]}
    if fault=='recoverable_first':responses['publication'][0]=(200,{'state':'recoverable','step':1,'operation_id':'op-1'})
    if fault=='finish_accepted_incomplete':responses['finish'][0]=(200,{'state':'none'})
    if fault=='continue_accepted':responses['continue'][0]=(200,{})
    f,work,calls,folder,original=publication_work(tmp_path,monkeypatch,responses)
    with pytest.raises(ValueError):f.publication_case(work)
    assert work.journal.latest('publication-recovered') is None


def test_finish_needs_the_publication_stage_first(tmp_path):
    f=faults();journal=f.Journal(tmp_path,{},lambda:None)
    journal.append('fault-run',{'run_id':'a'*12});journal.append('corrupt-restored',{})
    work=SimpleNamespace(journal=journal)
    with pytest.raises(ValueError,match='publication'):f.finish_case(work)


def test_recipe_evidence_needs_a_loss_for_every_update_and_v2_in_every_state(tmp_path):
    a=module();data=tmp_path/'data';run=data/'runs/r';folder=run/'gpt2/checkpoints'
    first=state(folder,0,{'p':[0.]}) or None
    state(folder,1,{'p':[.5]})
    index={'committed':[complete(folder,0,TRUE),complete(folder,1,TRUE)],'pending':None}
    (folder/'index.json').write_text(json.dumps(index))
    (run/'metrics.jsonl').write_text(json.dumps({'type':'run.step','step':1,'loss':2.5})+'\n')
    value=a.recipe_evidence(data,[('uninterrupted',{'id':'r'},1)])['uninterrupted']
    assert value['recipe_versions']==['gpt2-prose-cpu-v2'] and value['losses']==[{'step':1,'loss':2.5}]
    assert value['clipped_gradient_norms'][0]['clipped_gradient_norm']==pytest.approx(.5,abs=1e-6)
    (run/'metrics.jsonl').write_text('')
    with pytest.raises(ValueError,match='loss'):a.recipe_evidence(data,[('uninterrupted',{'id':'r'},1)])


def test_upgrade_and_replay_commands_never_start_a_server_without_execute(monkeypatch,tmp_path):
    a=module();monkeypatch.setattr(a.subprocess,'Popen',lambda *args,**kwargs:pytest.fail('unexpected process'))
    with pytest.raises(SystemExit):
        a.main(['upgrade','--installation',str(tmp_path),'--python','p','--development',str(tmp_path),'--older-copy',str(tmp_path)])
    with pytest.raises(SystemExit):a.main(['replay','--installation',str(tmp_path)])


def test_a_refused_continue_may_add_only_its_own_intent_record():
    f=faults()
    before={'version':1,'current':'a','operations':[{'kind':'start','operation_id':'a','request_revision':'r'}]}
    after={'version':1,'current':'b','operations':before['operations']+[{'kind':'continue','operation_id':'b','request_revision':'s'}]}
    assert f.refused_continue_ledger(before,after,'b')=={'kind':'continue','operation_id':'b','request_revision':'s'}
    for changed in ({**after,'current':'a'},{**after,'operations':after['operations'][1:]},
                    {**after,'operations':before['operations']+[{'kind':'start','operation_id':'b','request_revision':'s'}]},
                    {**after,'operations':before['operations']+[{'kind':'continue','operation_id':'c','request_revision':'s'}]}):
        with pytest.raises(ValueError,match='intent'):f.refused_continue_ledger(before,after if changed is None else changed,'b')
    with pytest.raises(ValueError,match='intent'):f.refused_continue_ledger(before,before,'b')


# ---------------------------------------------------------------- independent review, 7 December 2026


@pytest.mark.parametrize('added',['(allow network*)','(allow network-outbound (remote ip "*:*"))',
                                  '(allow process-exec (subpath "/"))','(allow process-exec*)','(allow process*)',
                                  '(allow signal)','(allow\n  network*)','(allow default)'])
def test_a_later_rule_that_widens_network_exec_or_signal_is_refused(tmp_path,added):
    """In a sandbox profile a later rule overrides an earlier one, so the required deny
    lines prove nothing if another rule for the same operation follows them."""
    a=module();job=tmp_path/'data/gpt2-work/op/gpt2-worker-a';job.mkdir(parents=True)
    (job/'profile.sb').write_text(PROFILE+added+'\n')
    with pytest.raises(ValueError,match='profile'):a.profile_rules(tmp_path/'data')


def test_segment_guards_need_every_step_up_to_the_goal_committed(tmp_path):
    a=module();folder=tmp_path/'run/gpt2/checkpoints';folder.mkdir(parents=True)
    index={'committed':[complete(folder,0,TRUE),complete(folder,1,TRUE)],'pending':None}
    (folder/'index.json').write_text(json.dumps(index))
    assert a.segment_guards(tmp_path/'run',goal=1)['committed']==2
    complete(folder,2,None)                       # saved, but not named by the index
    with pytest.raises(ValueError,match='committed'):a.segment_guards(tmp_path/'run',goal=2)
