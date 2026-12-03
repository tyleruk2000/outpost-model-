"""Acceptance orchestration checks; these do not claim a native product proof."""
import importlib.util
import json
from pathlib import Path
import struct
import pytest

PATH=Path(__file__).resolve().parents[1]/'gpt2_product/acceptance.py'

def module():
    spec=importlib.util.spec_from_file_location('acceptance_scaffold',PATH)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def test_workspace_keeps_data_empty_and_sources_separate(tmp_path):
    a=module();root=a.new_workspace(tmp_path)
    assert root.name.startswith('modellab-gpt2-acceptance-')
    assert list((root/'data').iterdir())==[]
    assert (root.stat().st_mode&0o777)==0o700
    assert (root/'data').stat().st_mode&0o777==0o700
    assert (root/'evidence').is_dir()


def test_inventory_rejects_links_and_detects_changed_original(tmp_path):
    a=module();(tmp_path/'config.json').write_text('{}')
    before=a.inventory(tmp_path);(tmp_path/'config.json').write_text('{"x":1}')
    assert a.inventory(tmp_path)!=before
    (tmp_path/'link').symlink_to(tmp_path/'config.json')
    with pytest.raises(ValueError):a.inventory(tmp_path)


def test_source_snapshot_catches_stale_lock(tmp_path):
    a=module();p=tmp_path/'runtime/gpt2_product';p.mkdir(parents=True)
    (p/'source-hashes.json').write_text(json.dumps({'runtime/gpt2_product/policy.json':'0'*64}))
    (p/'policy.json').write_text('{}')
    with pytest.raises(ValueError,match='source'):a.frozen_sources(tmp_path)


def test_goal_assertion_needs_all_committed_states():
    a=module();run={'status':'finished','step':40,'total_steps':40,'checkpoints':list(range(40))}
    with pytest.raises(ValueError):a.require_goal(run,40)
    run['checkpoints'].append(40);a.require_goal(run,40)


def test_stop_refuses_step_two_instead_of_claiming_step_one():
    a=module()
    with pytest.raises(ValueError):a.require_stopped({'status':'stopped','step':2,'checkpoints':[0,1,2]},1)
    a.require_stopped({'status':'stopped','step':1,'checkpoints':[0,1]},1)


def test_move_disposable_original_restores_on_failure(tmp_path):
    a=module();copy=tmp_path/'sources'/'standard';copy.mkdir(parents=True);(copy/'x').write_text('same')
    with pytest.raises(RuntimeError):
        with a.original_absent(tmp_path,'standard'):
            assert not copy.exists();raise RuntimeError('deliberate')
    assert (copy/'x').read_text()=='same'


def test_segment_detection_binds_run_restore_and_mode(tmp_path):
    a=module();job=tmp_path/'gpt2-work'/'op'/'gpt2-worker-1';job.mkdir(parents=True)
    path=job/'launch.json'
    value={'operation':{'mode':'train','training':{'run_id':'a'*12},'restore_step':0}}
    path.write_text(json.dumps(value));assert a.segment_started(tmp_path,'a'*12,0)
    assert not a.segment_started(tmp_path,'b'*12,0)
    assert not a.segment_started(tmp_path,'a'*12,1)
    (job/'supervisor.json').write_text('{}');assert not a.segment_started(tmp_path,'a'*12,0)


def test_storage_sample_sums_all_children_and_checkpoints(tmp_path):
    a=module()
    for relative,size in [('gpt2-work/a/model/x',7),('gpt2-work/b/model/x',11),('runs/x/gpt2/checkpoints/step_0/x',13)]:
        p=tmp_path/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x'*size)
    got=a.storage_sample(tmp_path)
    assert got['total_bytes']==31 and got['gpt2_work_bytes']==18 and got['checkpoint_bytes']==13


def test_checkpoint_named_payload_equality_does_not_compare_run_ids(tmp_path):
    a=module()
    def checkpoint(path,run_id,payload):
        header={'__metadata__':{'product':json.dumps({'run_id':run_id}),'manifest':'{}'},'adapter':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}
        raw=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(raw))+raw+payload)
    left=tmp_path/'left';right=tmp_path/'right'
    checkpoint(left,'a',struct.pack('<f',1));checkpoint(right,'b',struct.pack('<f',1))
    assert a.named_tensors(left)==a.named_tensors(right)
    checkpoint(right,'b',struct.pack('<f',2));assert a.named_tensors(left)!=a.named_tensors(right)


def test_default_cli_cannot_launch_a_server(monkeypatch):
    a=module();monkeypatch.setattr(a.subprocess,'Popen',lambda *a,**k:pytest.fail('unexpected process'))
    assert a.main(['plan'])==0


def test_receipts_archive_preserves_raw_bytes_and_reports_unconfirmed(tmp_path):
    a=module();data=tmp_path/'data';evidence=tmp_path/'evidence';evidence.mkdir()
    job=data/'gpt2-work/op/gpt2-worker-x';job.mkdir(parents=True)
    raw=b'{"child_exit_confirmed":false,"return_code":null}'
    (job/'supervisor.json').write_bytes(raw)
    (job/'launch.json').write_text('{"operation":null}')
    collected=a.collect_receipts(data,evidence)
    assert (evidence/'receipts/gpt2-work/op/gpt2-worker-x/supervisor.json').read_bytes()==raw
    assert collected['all_recorded_children_exited_cleanly'] is False
    assert collected['supervisor_receipts']==1


def test_no_receipts_is_not_a_reap_proof(tmp_path):
    a=module();(tmp_path/'data').mkdir();(tmp_path/'evidence').mkdir()
    assert a.collect_receipts(tmp_path/'data',tmp_path/'evidence')['all_recorded_children_exited_cleanly'] is False


def test_consecutive_named_tensor_comparison_includes_rng_and_moments(tmp_path):
    a=module();body=b'12345678';header={'rng/cpu':{'dtype':'U8','shape':[4],'data_offsets':[0,4]},
        'optim/moment':{'dtype':'F32','shape':[1],'data_offsets':[4,8]}}
    raw=json.dumps(header).encode();p=tmp_path/'state';p.write_bytes(struct.pack('<Q',len(raw))+raw+body)
    assert set(a.named_tensors(p))=={'rng/cpu','optim/moment'}


def test_api_refuses_missing_no_store_with_real_bounded_loopback_response(tmp_path):
    import http.server
    import threading
    a=module()
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200);self.end_headers();self.wfile.write(b'[]')
        def log_message(self,*args):pass
    server=http.server.HTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:
        with pytest.raises(ValueError,match='no-store'):a.API(server.server_port,tmp_path).call('GET',a.PREFIX+'/sources')
        record=json.loads(next(tmp_path.glob('http-*.json')).read_bytes())
        assert record['response']=='[]' and record['status']==200
    finally:server.shutdown();server.server_close();thread.join(2)
    assert not thread.is_alive()


def test_scalar_adamw_uses_saved_moments_and_detects_wrong_update():
    a=module();p0=.25;m=.02;v=.0004;lr=.005
    expected=p0*(1-lr*.01)-lr*(m/(1-.9))/((v/(1-.999))**.5+1e-8)
    assert a.scalar_adamw(p0,m,v,1,lr)==pytest.approx(expected)


def test_manifest_parity_excludes_only_run_and_lineage():
    a=module();left={'manifest':json.dumps({'step':1,'samples_seen':4}),
        'product':json.dumps({'version':1,'identity':{'run_id':'a','lineage_revision':'x','goal':3}})}
    right={'manifest':left['manifest'],'product':json.dumps({'version':1,'identity':{'run_id':'b','lineage_revision':'y','goal':3}})}
    assert a.comparable_metadata(left)==a.comparable_metadata(right)
    right['manifest']=json.dumps({'step':2,'samples_seen':8})
    assert a.comparable_metadata(left)!=a.comparable_metadata(right)


def test_checkpoint_adamw_reconstruction_refuses_changed_saved_parameter(tmp_path):
    a=module()
    def save(path,step,p,optim):
        tensors={'adapter/p':[p],'rng/cpu':[1.]}
        if optim:tensors.update({'optim/p/exp_avg':[.02],'optim/p/exp_avg_sq':[.0004],'optim/p/step':[1.]})
        header={'__metadata__':{'manifest':json.dumps({'step':step,'learning_rate':.005}),'product':'{}'}};body=b''
        for name,values in tensors.items():
            raw=struct.pack('<'+len(values)*'f',*values);header[name]={'dtype':'F32','shape':[len(values)],'data_offsets':[len(body),len(body)+len(raw)]};body+=raw
        raw=json.dumps(header).encode();path.write_bytes(struct.pack('<Q',len(raw))+raw+body)
    zero=tmp_path/'zero';one=tmp_path/'one';save(zero,0,.25,False)
    save(one,1,a.scalar_adamw(.25,.02,.0004,1,.005),True)
    assert a.reconstruct_first_update(zero,one)['scalar_count']==1
    save(one,1,.5,True)
    with pytest.raises(ValueError,match='AdamW'):a.reconstruct_first_update(zero,one)


def test_execute_preserves_virtualenv_invocation_path(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();venv=tmp_path/'venv/bin';venv.mkdir(parents=True)
    executable=tmp_path/'base-python';executable.write_text('')
    invocation=venv/'python';invocation.symlink_to(executable)
    fixtures=tmp_path/'fixtures';fixtures.mkdir()
    monkeypatch.setattr(a,'frozen_sources',lambda root:{})
    make_workspace=a.new_workspace
    monkeypatch.setattr(a,'new_workspace',lambda:make_workspace(tmp_path))
    class Done(Exception):pass
    def server(installation,python,root,port):
        assert python==invocation.absolute(), 'Virtualenv invocation symlink was resolved away'
        raise Done
    monkeypatch.setattr(a,'Server',server)
    args=SimpleNamespace(installation=str(tmp_path),python=str(invocation),standard=str(fixtures),development=str(fixtures),port=8397)
    with pytest.raises(Done):a.execute(args)


def test_real_empty_isolated_app_restarts_and_shuts_down_cleanly(monkeypatch):
    """Opt-in real app composition; no configured source or model operation."""
    import os
    import socket
    import shutil
    import sys
    installation=os.environ.get('MODELLAB_ACCEPTANCE_TEST_INSTALLATION')
    if not installation:pytest.skip('Set MODELLAB_ACCEPTANCE_TEST_INSTALLATION for the real empty-app lifecycle check')
    a=module();root=a.new_workspace();a.write(root/'sources.json',[])
    # Choose a dedicated ephemeral loopback port, never a running owner listener.
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    server=a.Server(Path(installation),Path(sys.executable).absolute(),root,port)
    try:
        server.start();first=server.process.pid
        assert a.API(port,root/'evidence').call('GET',a.PREFIX+'/sources')==[]
        marker=(root/'acceptance.json').read_bytes()
        server.close();assert server.process is None
        server.start();assert server.process.pid!=first
        assert (root/'acceptance.json').read_bytes()==marker
        assert a.API(port,root/'evidence').call('GET',a.PREFIX+'/sources')==[]
        server.close();assert server.process is None
        for n in (1,2):assert json.loads((root/'evidence'/f'server-{n}-exit.json').read_bytes())['returncode']==0
        assert not list((root/'data').glob('gpt2-work/*/gpt2-worker-*'))
    finally:
        server.close()
        evidence=os.environ.get('MODELLAB_ACCEPTANCE_TEST_EVIDENCE')
        if evidence:shutil.copytree(root/'evidence',Path(evidence)/root.name)
        shutil.rmtree(root)


def test_foreign_loopback_listener_refuses_before_mutation(tmp_path,monkeypatch):
    import http.server
    import socket
    import subprocess
    import sys
    import threading
    a=module();root=a.new_workspace();a.write(root/'sources.json',[]);seen=[]
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(('GET',self.path));self.send_response(200);self.end_headers()
            self.wfile.write(json.dumps({'data_dir':str(tmp_path/'foreign-data'),'network':False} if self.path=='/api/system' else []).encode())
        def do_POST(self):seen.append(('POST',self.path));self.send_response(500);self.end_headers()
        def log_message(self,*args):pass
    listener=http.server.HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=listener.serve_forever);thread.start()
    actual_popen=subprocess.Popen
    monkeypatch.setattr(a.subprocess,'Popen',lambda *args,**kwargs:actual_popen([sys.executable,'-c','import time;time.sleep(30)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL))
    server=a.Server(tmp_path,Path(sys.executable),root,listener.server_port)
    try:
        with pytest.raises(ValueError,match='identity'):server.start()
        assert all(method=='GET' for method,path in seen)
    finally:
        if server.process is not None:server.process.terminate();server.process.wait(5)
        listener.shutdown();listener.server_close();thread.join(2)
        import shutil
        shutil.rmtree(root)
    assert not thread.is_alive()


def test_replaced_disposable_root_refuses_before_server_launch(tmp_path,monkeypatch):
    a=module();root=a.new_workspace(tmp_path);server=a.Server(tmp_path,Path('/python'),root,8397)
    (root/'data').rename(root/'old-data');(root/'data').mkdir(mode=0o700)
    monkeypatch.setattr(a.subprocess,'Popen',lambda *args,**kwargs:pytest.fail('Launched before root identity check'))
    with pytest.raises(ValueError,match='identity'):server.start()


def test_execute_configures_development_before_standard(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();fixtures=tmp_path/'fixtures';fixtures.mkdir()
    monkeypatch.setattr(a,'frozen_sources',lambda root:{})
    make_workspace=a.new_workspace;monkeypatch.setattr(a,'new_workspace',lambda:make_workspace(tmp_path))
    class Done(Exception):pass
    def server(installation,python,root,port):
        assert [source['id'] for source in json.loads((root/'sources.json').read_bytes())]==['development','standard']
        raise Done
    monkeypatch.setattr(a,'Server',server)
    args=SimpleNamespace(installation=str(tmp_path),python='/python',standard=str(fixtures),development=str(fixtures),port=8397)
    with pytest.raises(Done):a.execute(args)


def test_sampled_identity_is_creation_bound_and_live_process_refuses(tmp_path):
    from types import SimpleNamespace
    import subprocess
    import sys
    import psutil
    a=module();root=a.new_workspace(tmp_path)
    process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    sampler=a.Sampler(root,SimpleNamespace(process=process))
    try:
        with sampler:
            sampler.sample_once()
            rows=[json.loads(line) for line in (root/'evidence/resources.jsonl').read_bytes().splitlines()]
            expected={'pid':process.pid,'created_at':psutil.Process(process.pid).create_time(),'role':'server'}
            assert expected in rows[-1]['process_identities']
            with pytest.raises(ValueError,match='live'):sampler.require_sampled_exits(timeout=0)
    finally:process.terminate();process.wait(5)
    assert sampler.require_sampled_exits()['sampled_process_identities_exited'] is True


def test_native_flock_probe_refuses_holder_without_creating_or_replacing(tmp_path):
    import os
    import fcntl
    a=module();path=tmp_path/'native.lock';path.write_bytes(b'preserve');inode=path.stat().st_ino
    fd=os.open(path,os.O_RDWR);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        with pytest.raises(BlockingIOError):a.probe_native_lock(path)
    finally:os.close(fd)
    assert a.probe_native_lock(path)['acquired_nonblocking'] is True
    assert path.read_bytes()==b'preserve' and path.stat().st_ino==inode
    with pytest.raises(FileNotFoundError):a.probe_native_lock(tmp_path/'missing')
    assert not (tmp_path/'missing').exists()


def test_pid_reuse_is_distinguished_from_the_original_sample(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import psutil
    a=module();sampler=a.Sampler(a.new_workspace(tmp_path),SimpleNamespace(process=None))
    sampler.identities[(12345,1.)]='child'
    monkeypatch.setattr(psutil,'Process',lambda pid:SimpleNamespace(create_time=lambda:2.,is_running=lambda:True))
    assert sampler.require_sampled_exits()['sampled_process_identities_exited'] is True


def test_server_close_records_sampled_exits_then_real_flock_probe(tmp_path,monkeypatch):
    import subprocess
    import sys
    a=module();root=a.new_workspace(tmp_path);lock=tmp_path/'native.lock';lock.write_bytes(b'')
    actual_probe=a.probe_native_lock;monkeypatch.setattr(a,'probe_native_lock',lambda path=None:actual_probe(lock))
    process=subprocess.Popen([sys.executable,'-u','-c','import signal,time,sys; signal.signal(signal.SIGTERM,lambda *args:sys.exit(0)); print("ready"); time.sleep(30)'],stdout=subprocess.PIPE,text=True)
    assert process.stdout.readline().strip()=='ready'
    server=object.__new__(a.Server);server.process=process;server.root=root;server.starts=1;server._custody_unconfirmed=False
    try:
        with a.Sampler(root,server) as sampler:
            sampler.sample_once();server.close()
        proof=json.loads((root/'evidence/server-1-custody.json').read_bytes())
        assert proof['sampled_process_identities_exited'] is True and proof['native_lock']['acquired_nonblocking'] is True
        assert any(item['pid']==process.pid for item in proof['identities'])
        assert process.returncode==0
    finally:
        if process.poll() is None:process.terminate();process.wait(5)
        process.stdout.close()


def test_sampler_retains_old_and_new_server_creation_identities(tmp_path,monkeypatch):
    import subprocess
    import sys
    a=module();root=a.new_workspace(tmp_path);lock=tmp_path/'native.lock';lock.write_bytes(b'')
    actual_probe=a.probe_native_lock;monkeypatch.setattr(a,'probe_native_lock',lambda path=None:actual_probe(lock))
    children=[]
    def child():
        process=subprocess.Popen([sys.executable,'-u','-c','import signal,time,sys; signal.signal(signal.SIGTERM,lambda *args:sys.exit(0)); print("ready"); time.sleep(30)'],stdout=subprocess.PIPE,text=True)
        assert process.stdout.readline().strip()=='ready';children.append(process);return process
    server=object.__new__(a.Server);server.process=child();server.root=root;server.starts=1;server._custody_unconfirmed=False
    try:
        with a.Sampler(root,server) as sampler:
            sampler.sample_once();server.close()
            server.process=child();server.starts=2;sampler.sample_once();server.close()
        proof=json.loads((root/'evidence/server-2-custody.json').read_bytes())
        assert {item['pid'] for item in proof['identities']}=={item.pid for item in children}
        assert all(item['created_at']>0 for item in proof['identities'])
    finally:
        for process in children:
            if process.poll() is None:process.terminate();process.wait(5)
            process.stdout.close()


def test_execution_failure_is_preserved_when_cleanup_also_refuses(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext
    a=module();root=a.new_workspace(tmp_path);fixtures=tmp_path/'fixture';fixtures.mkdir()
    monkeypatch.setattr(a,'new_workspace',lambda:root);monkeypatch.setattr(a,'frozen_sources',lambda path:{})
    def fail():raise ValueError('cleanup refused')
    monkeypatch.setattr(a,'Server',lambda *args:SimpleNamespace(start=lambda:None,close=fail))
    def primary(*args,**kwargs):raise RuntimeError('original API failure')
    monkeypatch.setattr(a,'API',lambda *args,**kwargs:SimpleNamespace(call=primary))
    monkeypatch.setattr(a,'Sampler',lambda *args:nullcontext())
    args=SimpleNamespace(installation=str(tmp_path),python='/python',standard=str(fixtures),development=str(fixtures),port=8397)
    with pytest.raises(ValueError,match='cleanup refused'):a.execute(args)
    result=json.loads((root/'evidence/result.json').read_bytes())
    assert result['execution_error']=={'type':'RuntimeError','message':'original API failure'}
    assert result['custody_error']=={'type':'ValueError','message':'cleanup refused'}
    assert result['acceptance_complete'] is False


def test_abnormal_server_exit_blocks_restart(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();root=a.new_workspace(tmp_path);server=a.Server(tmp_path,Path('/python'),root,8397)
    server.process=SimpleNamespace(pid=123,poll=lambda:7,wait=lambda timeout:7);server.starts=1
    with pytest.raises(RuntimeError,match='abnormally'):server.close()
    assert server._custody_unconfirmed is True
    monkeypatch.setattr(a.subprocess,'Popen',lambda *args,**kwargs:pytest.fail('Restart after abnormal exit'))
    with pytest.raises(ValueError,match='unresolved'):server.start()
    assert json.loads((root/'evidence/server-1-exit.json').read_bytes())['returncode']==7


def test_sampler_cleanup_preserves_primary_api_error_separately(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();root=a.new_workspace(tmp_path);fixtures=tmp_path/'fixture';fixtures.mkdir()
    monkeypatch.setattr(a,'new_workspace',lambda:root);monkeypatch.setattr(a,'frozen_sources',lambda path:{})
    monkeypatch.setattr(a,'Server',lambda *args:SimpleNamespace(start=lambda:None,close=lambda:None,process=None))
    def primary(*args,**kwargs):raise ValueError('actual API failure')
    monkeypatch.setattr(a,'API',lambda *args,**kwargs:SimpleNamespace(call=primary))
    original_exit=a.Sampler.__exit__
    def exit_with_failure(self,*args):
        self.error=OSError('sampler write failure');return original_exit(self,*args)
    monkeypatch.setattr(a.Sampler,'__exit__',exit_with_failure)
    args=SimpleNamespace(installation=str(tmp_path),python='/python',standard=str(fixtures),development=str(fixtures),port=8397)
    with pytest.raises(ValueError,match='actual API failure'):a.execute(args)
    result=json.loads((root/'evidence/result.json').read_bytes())
    assert result['execution_error']=={'type':'ValueError','message':'actual API failure'}
    assert result['sampler_cleanup_error']=={'type':'OSError','message':'sampler write failure'}
    assert result['acceptance_complete'] is False


def test_delayed_harmless_exit_settles_within_bound(tmp_path):
    from types import SimpleNamespace
    import subprocess
    import threading
    import time
    import sys
    import psutil
    a=module();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(.2)'])
    sampler=a.Sampler(a.new_workspace(tmp_path),SimpleNamespace(process=None))
    sampler.identities[(process.pid,psutil.Process(process.pid).create_time())]='child'
    reaper=threading.Thread(target=process.wait);reaper.start();started=time.monotonic()
    try:
        proof=sampler.require_sampled_exits(timeout=1.)
        assert proof['sampled_process_identities_exited'] is True
        assert proof['settlement']['remaining_identities']==[]
        assert .05<time.monotonic()-started<1.5
    finally:
        reaper.join(2)
        if process.poll() is None:process.terminate();process.wait(5)
    assert not reaper.is_alive()


def test_live_harmless_child_times_out_without_signal_and_names_identity(tmp_path):
    from types import SimpleNamespace
    import subprocess
    import sys
    import time
    import psutil
    a=module();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    created=psutil.Process(process.pid).create_time();sampler=a.Sampler(a.new_workspace(tmp_path),SimpleNamespace(process=None))
    sampler.identities[(process.pid,created)]='child';started=time.monotonic()
    try:
        with pytest.raises(ValueError,match='timeout'):sampler.require_sampled_exits(timeout=.1)
        assert .08<=time.monotonic()-started<1.
        assert process.poll() is None
        assert sampler.settlement_evidence['remaining_identities']==[{'pid':process.pid,'created_at':created,'role':'child'}]
    finally:process.terminate();process.wait(5)


def test_unreadable_sampled_identity_refuses_immediately(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import psutil
    import time
    a=module();sampler=a.Sampler(a.new_workspace(tmp_path),SimpleNamespace(process=None));sampler.identities[(123,1.)]='child'
    def denied(pid):raise psutil.AccessDenied(pid)
    monkeypatch.setattr(psutil,'Process',denied);started=time.monotonic()
    with pytest.raises(ValueError,match='inspect'):sampler.require_sampled_exits(timeout=1.)
    assert time.monotonic()-started<.5
    assert sampler.settlement_evidence['unknown_identities'][0]['pid']==123


@pytest.mark.parametrize('timeout',[-.1,5.01,float('nan'),True])
def test_settlement_never_accepts_unbounded_wait(tmp_path,timeout):
    from types import SimpleNamespace
    a=module();sampler=a.Sampler(a.new_workspace(tmp_path),SimpleNamespace(process=None))
    with pytest.raises(ValueError,match='bounded'):sampler.require_sampled_exits(timeout=timeout)
