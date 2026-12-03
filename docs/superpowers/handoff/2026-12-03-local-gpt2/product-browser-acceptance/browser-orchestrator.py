"""Private proof helper. --plan never starts a server/browser or writes workspace files."""
import argparse, json, os, re, socket, subprocess, sys, tempfile, time, uuid
from pathlib import Path
sys.dont_write_bytecode=True


def _read_evidence(path,limit=2*1024*1024):
    import stat
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size>limit:raise ValueError('Invalid evidence file')
        raw=b''
        while len(raw)<=limit:
            part=os.read(fd,min(65536,limit+1-len(raw)))
            if not part:break
            raw+=part
        stamp=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns,x.st_nlink)
        if len(raw)!=before.st_size or stamp(before)!=stamp(os.fstat(fd)) or stamp(before)!=stamp(path.lstat()):raise ValueError('Evidence changed')
        return raw
    finally:os.close(fd)


def prior_custody(root,sequence,freeze,marker,sources_pin):
    """Read exact prior main or browser settlement; never manufacture receipts."""
    import math
    e=root/'evidence'
    latest=max((int(m[1]) for p in e.iterdir() if (m:=re.fullmatch(r'server-(\d+)(?:-exit\.json|\.log)',p.name))),default=0)
    if latest!=sequence:raise ValueError('Prior server sequence changed')
    def read(p):return json.loads(_read_evidence(p))
    exit_record=read(e/f'server-{sequence}-exit.json')
    pid=exit_record.get('pid')
    if type(pid) is not int or pid<=0 or type(exit_record.get('returncode')) is not int or exit_record['returncode']!=0:raise ValueError('Prior server exit unconfirmed')
    def settled(value):
        return isinstance(value,dict) and value.get('remaining_identities')==[] and value.get('unknown_identities')==[]
    prior=e/f'server-{sequence}-custody.json'
    if prior.exists():
        v=read(prior)
        if (v.get('sampled_process_identities_exited') is not True or v.get('server_sequence')!=sequence or not v.get('identities') or v.get('native_lock',{}).get('acquired_nonblocking') is not True or not settled(v.get('settlement')) or not any(x.get('pid')==pid and x.get('role')=='server' for x in v['identities'])):raise ValueError('Prior main custody unavailable')
        return {'kind':'main','path':str(prior)}
    matches=[]
    for folder in sorted(e.glob('browser-*')):
        if folder.is_symlink() or not folder.is_dir():raise ValueError('Unsafe browser evidence directory')
        path=folder/'result.json'
        if not path.exists():continue
        v=read(path);cleanup=v.get('cleanup',{});sample=cleanup.get('sampled_exits',{});identities=sample.get('identities',[])
        servers=[x for x in identities if x.get('server') is True]
        if not any(x.get('pid')==pid for x in servers):continue
        if (len(servers)!=1 or v.get('workspace')!=str(root) or v.get('port')!=8397 or v.get('source_freeze')!=freeze or v.get('source_revision')!=freeze['source_revision'] or v.get('marker')!=marker or v.get('sources_pin')!=sources_pin or cleanup.get('server_exit') is not True or cleanup.get('source_and_originals_unchanged') is not True or cleanup.get('native_lock',{}).get('acquired_nonblocking') is not True or not settled(sample.get('settlement')) or any(x.get('phase')!='browser' for x in v.get('errors',[]))):raise ValueError('Prior browser cleanup unavailable')
        start=read(folder/'browser-start.json');end=read(folder/'browser-exit.json')
        if type(start.get('pid')) is not int or start['pid']<=0 or end.get('pid')!=start['pid'] or type(end.get('returncode')) is not int or end['returncode'] not in (0,1) or start.get('command')!=v.get('command'):raise ValueError('Prior browser process unsettled')
        def identity(x):
            if type(x.get('pid')) is not int or x['pid']<=0 or type(x.get('created_at')) not in (float,int) or not math.isfinite(x['created_at']) or x['created_at']<=0 or type(x.get('server')) is not bool:raise ValueError('Invalid sampled identity')
            return (x['pid'],x['created_at'],x['server'])
        recorded={identity(x) for x in identities}
        if len(recorded)!=len(identities):raise ValueError('Duplicate sampled identity')
        files=list(folder.glob('process-resources-*.jsonl'))
        if len(files)!=1:raise ValueError('Exact sampler evidence required')
        observed=set()
        for line in _read_evidence(files[0],16*1024*1024).splitlines():
            for x in json.loads(line)['processes']:observed.add(identity(x))
        if observed!=recorded:raise ValueError('Sampler identity coverage differs')
        server_identity=identity(servers[0])
        # Legacy browser runs have no explicit start receipt: bind their numbered
        # exit to the real startup log PID and exact sampled creation identity.
        log=_read_evidence(e/f'server-{sequence}.log')
        if f'Started server process [{pid}]'.encode() not in log:raise ValueError('Numbered startup identity differs')
        if (folder/'server-start.json').exists():
            sv=read(folder/'server-start.json')
            if sv!={'sequence':sequence,'pid':pid,'created_at':server_identity[1]}:raise ValueError('Server start binding differs')
        matches.append({'kind':'browser','path':str(path),'server_sequence':sequence,'server_identity':list(server_identity)})
    if len(matches)!=1:raise ValueError('Unique prior browser custody required')
    return matches[0]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',required=True,type=Path);p.add_argument('--installation',required=True,type=Path)
    p.add_argument('--python',required=True,type=Path);p.add_argument('--node',default='/opt/homebrew/bin/node',type=Path)
    p.add_argument('--config',default='/private/tmp/gpt2-external-playwright.config.ts',type=Path)
    p.add_argument('--standard-original',required=True,type=Path);p.add_argument('--development-original',required=True,type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--plan',action='store_true');g.add_argument('--execute',action='store_true')
    args=p.parse_args(argv)
    command=[str(args.node),str(args.installation/'e2e/node_modules/@playwright/test/cli.js'),'test','--config',str(args.config),'--workers=1','--retries=0']
    if args.plan:
        print(json.dumps({'mode':'plan_only','executes':False,'writes_workspace':False,'port':8397,'command':command,
          'required_before_execution':['api_scenarios_complete=true','exact frozen installation and strict marker','original/copy inventories unchanged','prior clean server exit/custody','exclusive workspace proof lock','port8397 free'],
          'cleanup':['server exit0','joined sampler','bounded exact sampled identity exit wait','actual existing native flock probe','source/original inventories after'],
          'limits':'Actual browser flow creates tiny development jobs; no execution is performed in plan mode.'},indent=2));return 0
    sys.path.insert(0,str(args.installation/'examples/standard_tools'))
    from gpt2_product import acceptance as base, acceptance_faults as fault
    import fcntl
    root=args.workspace.absolute();installation=args.installation.absolute()
    if root.resolve()!=root or root.parent not in (Path('/private/tmp'),Path(tempfile.gettempdir()).resolve()) or not re.fullmatch('modellab-gpt2-acceptance-[A-Za-z0-9_-]{8,64}',root.name):raise ValueError('Canonical private acceptance workspace required')
    result=json.loads((root/'evidence/result.json').read_bytes())
    if result.get('api_scenarios_complete') is not True:raise ValueError('Successful main API scenarios required')
    freeze=json.loads((root/'evidence/frozen-before.json').read_bytes())
    if base.frozen_sources(installation)!=freeze:raise ValueError('Frozen source differs')
    if json.loads((root/'evidence/frozen-after.json').read_bytes())!=freeze:raise ValueError('Prior final source differs')
    marker=base.digest_file(root/'acceptance.json');fault.validate_marker(json.loads((root/'acceptance.json').read_bytes()),root)
    before=json.loads((root/'evidence/originals-before.json').read_bytes())
    if json.loads((root/'evidence/originals-after.json').read_bytes())!=before:raise ValueError('Prior originals differ')
    originals={'standard':args.standard_original,'development':args.development_original}
    configured=json.loads((root/'sources.json').read_bytes())
    if len(configured)!=2 or {x['id'] for x in configured}!=set(originals) or any(x['path']!=str(root/'sources'/x['id']) or x.get('private') is not True for x in configured):raise ValueError('Sources must be exact private workspace copies')
    sources_pin=base.digest_file(root/'sources.json')
    def inventory_check():
        if base.frozen_sources(installation)!=freeze:raise ValueError('Source changed')
        for key,path in originals.items():
            if base.inventory(path)!=before[key] or base.inventory(root/'sources'/key)!=before[key]:raise ValueError('Original/copy inventory changed')
    inventory_check()
    # Reuse the exact reviewed config: no webServer/build hook or default e2e server.
    config=args.config.read_bytes();spec=installation/'e2e/gpt2-acceptance.spec.ts'
    if b'webServer:' in config or str(installation/'e2e').encode() not in config:raise ValueError('External config installation differs')
    helper_pins={str(path):base.digest_file(path) for path in [Path(__file__),args.config,spec,Path(base.__file__),Path(fault.__file__)]}
    server=fault.ResumedServer(installation,args.python.absolute(),root,8397)
    if server.starts:prior_custody(root,server.starts,freeze,marker,sources_pin)
    with fault.Directory(root) as anchor:
        lock=os.open('.fault-runner.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600,dir_fd=anchor.fd)
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            def check():
                anchor.recheck()
                fault.validate_marker(json.loads((root/'acceptance.json').read_bytes()),root)
                if base.digest_file(root/'acceptance.json')!=marker:raise ValueError('Marker changed')
                if base.digest_file(root/'sources.json')!=sources_pin:raise ValueError('Configured sources changed')
            check()
            if server.starts:prior_custody(root,server.starts,freeze,marker,sources_pin)
            # Bind-and-close only; never contact or terminate an existing listener.
            with socket.socket() as port_probe:port_probe.bind(('127.0.0.1',8397))
            folder=root/'evidence'/('browser-'+uuid.uuid4().hex);folder.mkdir(mode=0o700)
            command+=['--output',str(folder/'playwright')]
            record={'version':1,'workspace':str(root),'source_revision':freeze['source_revision'],'helper_pins':helper_pins,'marker':marker,'sources_pin':sources_pin,'original_inventories':before,'source_freeze':freeze,'command':command,'port':8397,'complete':False}
            base.write(folder/'before.json',record)
            sampler=None;browser=None;errors=[];cleanup={};log=None
            try:
                check();inventory_check()
                for name,pin in helper_pins.items():
                    if base.digest_file(Path(name))!=pin:raise ValueError('Proof helper changed')
                server.start()
                import psutil
                base.write(folder/'server-start.json',{'sequence':server.starts,'pid':server.process.pid,'created_at':psutil.Process(server.process.pid).create_time()})
                sampler=fault.EvidenceSampler(folder,root/'data',server,check);sampler.__enter__();sampler.sample_once()
                api=fault.ResumedAPI(8397,root/'evidence',server=server)
                api.call('GET','/api/system')
                env={k:v for k,v in os.environ.items() if not k.startswith(('MODELLAB_','PLAYWRIGHT_','PW_','NODE_OPTIONS'))}
                env.update(MODELLAB_GPT2_BROWSER_ACCEPTANCE='1',MODELLAB_GPT2_ACCEPTANCE_WORKSPACE=str(root),MODELLAB_GPT2_ACCEPTANCE_BASE_URL='http://127.0.0.1:8397',PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD='1')
                log=(folder/'playwright.log').open('xb')
                browser=subprocess.Popen(command,cwd=installation/'e2e',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                base.write(folder/'browser-start.json',{'pid':browser.pid,'command':command})
                code=browser.wait(timeout=1900)
                base.write(folder/'browser-exit.json',{'pid':browser.pid,'returncode':code})
                if code:raise ValueError('Browser acceptance failed; inspect exact log')
            except BaseException as error:
                errors.append({'phase':'browser','type':type(error).__name__,'message':str(error)})
            finally:
                if log is not None:log.close()
                if browser is not None and browser.poll() is None:
                    errors.append({'phase':'browser_custody','pid':browser.pid,'message':'Owned browser remains live; no restart or success claim'})
                try:server.close();cleanup['server_exit']=True
                except BaseException as error:errors.append({'phase':'server_close','type':type(error).__name__,'message':str(error)})
                if sampler is not None:
                    try:
                        sampler.__exit__(None,None,None);cleanup['sampled_exits']=sampler.require_recorded_exits()
                        if cleanup.get('server_exit'):cleanup['native_lock']=fault.probe_native_lock(Path(tempfile.gettempdir())/f'modellab-chat-native-{os.getuid()}.lock')
                    except BaseException as error:errors.append({'phase':'sampler_custody','type':type(error).__name__,'message':str(error),'settlement':sampler.settlement_evidence})
                try:check();inventory_check();cleanup['source_and_originals_unchanged']=True
                except BaseException as error:errors.append({'phase':'final_inventory','type':type(error).__name__,'message':str(error)})
                record.update(complete=not errors and bool(cleanup.get('native_lock')),errors=errors,cleanup=cleanup,acceptance_complete=False)
                base.write(folder/'result.json',record)
            if errors:raise ValueError('Browser proof incomplete: '+str(folder/'result.json'))
            print(json.dumps({'browser_component_complete':record['complete'],'evidence':str(folder),'acceptance_complete':False}));return 0
        finally:fcntl.flock(lock,fcntl.LOCK_UN);os.close(lock)

if __name__=='__main__':raise SystemExit(main())
