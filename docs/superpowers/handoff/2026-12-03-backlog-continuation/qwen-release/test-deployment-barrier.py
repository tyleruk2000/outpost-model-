import hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
source=Path('/private/tmp/modellab-deploy-qwen-snapshot.py').read_text()
barrier=source[source.index('# The optional probes may take time.'):source.index('for _ in range(75):')]
assert source.index('subprocess.run([str(root/\'server/.venv/bin/python\')') < source.index('# The optional probes may take time.')
for failure in ('none','changed_data','changed_process','busy'):
 with tempfile.TemporaryDirectory() as folder:
  root=Path(folder);(root/'data').mkdir();data=root/'data/owner.txt';data.write_text('owner')
  backup=root/'backup';backup.mkdir();(backup/'fingerprints.json').write_text(json.dumps({'owner.txt':hashlib.sha256(data.read_bytes()).hexdigest()}));pointer=root/'backup-pointer';pointer.write_text(str(backup));meta=root/'process.json';old={'pid':123};meta.write_text(json.dumps(old));events=[]
  if failure=='changed_data':data.write_text('owner updated during probe')
  if failure=='changed_process':meta.write_text(json.dumps({'pid':456}))
  def path(value):return pointer if str(value)=='/private/tmp/modellab-latest-owner-backup' else Path(value)
  def checked():
   events.append('idle-and-identity')
   if failure=='busy':raise SystemExit('busy')
  env=dict(Path=path,root=root,meta=meta,old=old,json=json,hashlib=hashlib,pid=123,signal=SimpleNamespace(SIGTERM=15),os=SimpleNamespace(kill=lambda *args:events.append('kill')),check_owner_idle_and_identity=checked)
  try:exec(compile(barrier,'actual final deployment barrier','exec'),env)
  except SystemExit:assert failure!='none'
  if failure=='none':assert events==['idle-and-identity','kill']
  else:assert 'kill' not in events
print('Four isolated final-barrier scenarios passed; no real process signalled.')
