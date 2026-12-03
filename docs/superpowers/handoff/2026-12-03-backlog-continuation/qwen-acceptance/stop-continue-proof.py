import json,time,sys,hashlib
from pathlib import Path
from fastapi.testclient import TestClient
from modellab.app import create_app
from modellab.config import Network
root=Path('/private/tmp/modellab-qwen-root-gate2');data=root/'data';mode=sys.argv[1]
app=create_app(data,network=Network(False,'127.0.0.1',('127.0.0.1','localhost'),(),'practice'))
with TestClient(app,base_url='http://127.0.0.1') as client:
 def get(path):
  r=client.get(path);assert r.status_code==200,r.text;return r.json()
 def post(path,body):
  r=client.post(path,json=body);assert r.status_code==200,r.text;return r.json()
 def wait(run_id,predicate):
  deadline=time.monotonic()+600
  while time.monotonic()<deadline:
   run=get('/api/runs/'+run_id)
   if predicate(run):return run
   assert run['status'] not in ('failed','interrupted'),run
   time.sleep(.1)
  raise TimeoutError('Run condition not reached')
 original=get('/api/chat-tuning/runs/adb530cba251')
 post('/api/chat-tuning/devices/check',{'asset_revision':original['identity']['asset_revision'],'device':'cpu'})
 if mode=='stop':
  run=post('/api/chat-tuning/runs',{'preparation_revision':original['identity']['preparation_revision'],'device':'cpu'})
  wait(run['id'],lambda r:r['step']>=1)
  post('/api/runs/'+run['id']+'/stop',{})
  stopped=wait(run['id'],lambda r:r['status']=='stopped')
  meta=get('/api/chat-tuning/runs/'+run['id']);assert max(meta['saved_steps'])<12
  result={'run_id':run['id'],'stopped_step':stopped['step'],'saved_steps':meta['saved_steps'],'app_instance':app.state.chat_runs.devices.app_instance_revision}
  (root/'stop-proof.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
 else:
  old=json.loads((root/'stop-proof.json').read_text());assert old['app_instance']!=app.state.chat_runs.devices.app_instance_revision
  post('/api/runs/'+old['run_id']+'/continue',{})
  run=wait(old['run_id'],lambda r:r['status']=='finished')
  meta=get('/api/chat-tuning/runs/'+run['id']);comparison=get('/api/chat-tuning/runs/'+run['id']+'/comparison')
  assert meta['comparison_status']=='complete' and comparison['status']=='available'
  assert not app.state.chat_runs.busy
  result={'run_id':run['id'],'step':run['step'],'saved_steps':meta['saved_steps'],'comparison_revision':comparison['result']['receipt_revision'],'app_instance':app.state.chat_runs.devices.app_instance_revision,'original_goal':run['total_steps']}
  (root/'continue-proof.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
