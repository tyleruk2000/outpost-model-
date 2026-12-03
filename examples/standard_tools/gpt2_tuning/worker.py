"""Fixed CPU authored-GPT2 proof child. Invoked only by its frozen supervisor."""
import hashlib,json,os,re,socket,sys,time,shutil,importlib.metadata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt2_tuning.protocol import encode,decode,MAX_FRAME
from gpt2_tuning.supervision import POLICY,FIXTURE,checked_sources

TEXTS={
 'a.txt':'Rain fills the stone basin. A lid keeps leaves away. Water reaches the garden through a narrow channel.',
 'b.txt':'Morning light falls across the wooden table. The small brass key rests beside a blue cup.',
 'c.txt':'A silver cloud crosses the moon. Wind bends the grass along the quiet path beside the river.',
 'd.txt':'The old clock ticks beside the window. At dusk the keeper closes the gate and lights a lamp.',
 'e.txt':'Copper leaves gather beneath the oak. Rain cools the stones after dusk.'}


def exact(payload,keys):
    if set(payload)!=set(keys):raise ValueError('unexpected fixed command fields')


def probe(job):
    result={}
    try:(job.parent/'outside-sentinel').read_bytes()
    except PermissionError:result['outside_read_refused']=True
    else:raise ValueError('read fence failed')
    try:(job/'outside-output').write_bytes(b'forbidden')
    except PermissionError:result['outside_write_refused']=True
    else:raise ValueError('write fence failed')
    try:
        with socket.socket() as s:s.connect(('127.0.0.1',9))
    except PermissionError:result['network_refused']=True
    else:raise ValueError('network fence failed')
    return result


def check_write_budget(job,extra):
    total=0;temporary=0
    for parent,dirs,files in os.walk(job,followlinks=False):
        for name in dirs+files:
            path=Path(parent)/name
            if path.is_symlink():raise ValueError('job link')
            if path.is_file():
                size=path.stat().st_size;total+=size
                if name.startswith('.') or 'cache' in path.relative_to(job).parts:temporary+=size
    if total+extra>POLICY['job_bytes'] or temporary+extra>POLICY['temporary_bytes']:raise ValueError('checked write byte cap')
    if shutil.disk_usage(job).free<POLICY['minimum_disk_free_bytes']-POLICY['job_bytes']+extra:raise ValueError('write disk bound')


def runtime_versions():
    return {'python':sys.version.split()[0],**{n:importlib.metadata.version(n) for n in POLICY['runtime'] if n!='python'}}


def check_runtime():
    actual=runtime_versions()
    if actual!=POLICY['runtime']:raise ValueError('fixed optional runtime differs')
    return actual


def main(job):
    actual_runtime=check_runtime()
    launch=json.loads((job/'launch.json').read_text())
    if launch['source_revision']!=checked_sources() or launch['policy']!=POLICY:raise ValueError('launch source/policy identity')
    sequence=0;base=None;preparation=None;recipe=None;started_cpu=time.process_time()
    while True:
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not raw:return
        message=decode(raw);sequence+=1
        if message['sequence']!=sequence:raise ValueError('sequence differs')
        command=message['command'];payload=message['payload'];cpu=time.process_time();wall=time.monotonic()
        if command=='probe':
            exact(payload,());result={'guard':probe(job),'policy':POLICY['version'],'source_revision':launch['source_revision'],'runtime':actual_runtime,'available':False}
        elif command=='prepare':
            exact(payload,())
            if base is not None:raise ValueError('already prepared')
            from gpt2_tuning.fullsize import inspect_proof_base
            from gpt2_tuning.inputs import prepare_texts
            base=inspect_proof_base(job/'model',policy=POLICY['version'],fixture_manifest=FIXTURE)
            check_write_budget(job,8192);texts=job/'output'/'texts';texts.mkdir()
            for name,text in TEXTS.items():(texts/name).write_text(text)
            preparation=prepare_texts(texts,base)
            result={'base':base.digest,'preparation':preparation.digest,'train_targets':preparation.train_targets,'validation_targets':preparation.validation_targets,
                    'parameter_count':base.parameter_count,'base_training_scope':preparation.base_training_scope,'available':False}
        elif command in ('open','restore'):
            if base is None or recipe is not None:raise ValueError('prepare once before open')
            if command=='open':
                exact(payload,())
                from gpt2_tuning.recipe import open_recipe
                recipe=open_recipe(base,preparation,71,.005)
            else:
                exact(payload,('sha256','length','step'))
                from gpt2_tuning.checkpoint import CheckpointReceipt,restore_recipe
                recipe=restore_recipe(base,preparation,CheckpointReceipt(job/'restore.safetensors',payload['sha256'],payload['length'],payload['step']))
            result={'base':base.digest,'preparation':preparation.digest,'step':recipe.step,'cpu_threads':1}
        elif command=='update':
            exact(payload,())
            if recipe is None or recipe.step>=3:raise ValueError('fixed three-update proof only')
            from dataclasses import asdict
            result=asdict(recipe.update())
        elif command=='save':
            exact(payload,('name',))
            if recipe is None or not re.fullmatch(r'step-[0-3]\.safetensors',payload['name']) or payload['name']!=f'step-{recipe.step}.safetensors':raise ValueError('saved name/cursor differs')
            check_write_budget(job,2*POLICY['checkpoint_bytes'])
            saved=recipe.save(job/'output'/payload['name'])
            result={'name':saved.path.name,'sha256':saved.sha256,'length':saved.length,'step':saved.step,'base':base.digest,'preparation':preparation.digest}
        elif command=='compare':
            exact(payload,())
            if recipe is None:raise ValueError('recipe required')
            result=recipe.compare((base.eos_id,))
        elif command=='close':
            exact(payload,());result={'step':recipe.step if recipe else None,'child_cpu_seconds':time.process_time()-started_cpu}
        else:raise ValueError('unsupported fixed command')
        result['operation_cpu_seconds']=time.process_time()-cpu;result['operation_wall_seconds']=time.monotonic()-wall
        sys.stdout.buffer.write(encode(command,result,sequence));sys.stdout.buffer.flush()
        if command=='close':return


if __name__=='__main__':main(Path(sys.argv[1]))
