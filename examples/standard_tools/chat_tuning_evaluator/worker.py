"""Fixed separate evaluator entry point; never accepts executable code or paths."""
import contextlib
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from chat_tuning.common import policy,digest,check_runtime,check_snapshot,canonical
from chat_tuning.protocol import decode,encode,MAX_FRAME


def write_progress(job,value):
    raw=canonical(value)
    if len(raw)>262144:raise ValueError('evaluation progress bound')
    tmp=job/'output/progress.writing';target=job/'output/progress.json'
    with tmp.open('wb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
    os.replace(tmp,target)


def main():
    job=Path(sys.argv[1]);frozen=policy();model=None;tokenizer=None;cases=None
    config=json.loads((job/'evaluation.json').read_bytes());identity=config['identity'];arm=config['arm']
    if arm not in ('base','tuned'):raise ValueError('invalid evaluator arm')
    report=dict(arm=arm,identity=identity,checkpoint_revision=config['checkpoint_revision'],
        evaluator_revision=config['evaluator_revision'],cases=[])
    sequence=0
    while True:
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not raw:return
        request=decode(raw);sequence+=1
        if request['sequence']!=sequence or request['payload']:raise ValueError('evaluator sequence/payload')
        command=request['command'];result={}
        if command=='probe':
            def denied(fn):
                try:fn()
                except OSError as error:
                    if error.errno in (errno.EACCES,errno.EPERM):return error.errno
                    raise
                raise ValueError('sandbox allowed forbidden operation')
            with socket.socket() as sock:network=denied(lambda:sock.connect(('127.0.0.1',9)))
            sentinel=job.parent/'outside-sentinel'
            result=dict(network_errno=network,outside_read_errno=denied(sentinel.read_bytes),
                outside_write_errno=denied(lambda:sentinel.write_bytes(b'no')))
        elif command=='open':
            if model is not None:raise ValueError('model already opened')
            check_runtime();check_snapshot(job/'model',weights=True)
            fixture_bytes=(job/'fixture.json').read_bytes()
            if hashlib.sha256(fixture_bytes).hexdigest()!=frozen['fixture_revision']:raise ValueError('fixture changed')
            input_bytes=(job/'case_inputs.json').read_bytes()
            if hashlib.sha256(input_bytes).hexdigest()!='af030f8d1ea77bce97831da6748f8038d8b088a495c0899da7be085b1ccb6cb2':raise ValueError('held-back input reference changed')
            reference=json.loads(input_bytes)
            for key in ('fixture_revision','asset_revision','tokeniser_revision','template_revision'):
                if reference[key]!=frozen[key]:raise ValueError('held-back reference identity')
            frozen={**frozen,'case_inputs':reference['cases']}
            fixture=json.loads(fixture_bytes);cases=[r for r in fixture['rows'] if r['split']!='train']
            if [r['split'] for r in cases]!=['validation']*2+['final']*4:raise ValueError('held-back splits')
            from transformers import AutoTokenizer
            from chat_tuning.recipe import open_recipe
            from chat_tuning.checkpoint import read_checked
            import torch
            tokenizer=AutoTokenizer.from_pretrained(job/'model',local_files_only=True,trust_remote_code=False)
            model=open_recipe(job/'model',identity['device'],frozen['recipe'])
            tensors,manifest,sha,_=read_checked(job/'restore.safetensors',12,model.named,identity,config['checkpoint_revision'])
            if arm=='tuned':
                with torch.no_grad():
                    for name,param in model.named.items():param.copy_(tensors['adapter.'+name].to(param.device))
            # The base arm disables adapters explicitly. Both share eval-mode FP32 maths.
            model.model.eval()
            result=dict(device=model.device,dtype='float32',base_digest=model.base_digest,
                checkpoint_revision=sha,source_revision=manifest['worker_revision'],training_performed=False)
        elif command=='evaluate':
            if model is None or report['cases']:raise ValueError('evaluation state')
            from chat_tuning.evaluate import prepare_case,measure_loss,greedy_reply
            from chat_tuning.maths import tensor_digest
            before=tensor_digest(model.named)
            with model.model.disable_adapter() if arm=='base' else contextlib.nullcontext():
                for row in cases:
                    prepared,observed=prepare_case(tokenizer,row,frozen)
                    item=dict(id=row['id'],split=row['split'],input=observed,loss=None,generation=None)
                    report['cases'].append(item);write_progress(job,report)
                    item['loss']=measure_loss(model.model,prepared,model.device);write_progress(job,report)
                    def progress(value):
                        item['generation']=value;write_progress(job,report);model.samples.read('inference')
                    item['generation']=greedy_reply(model.model,tokenizer,observed['input_ids'],model.device,frozen['decoding'],progress)
            if tensor_digest(model.named)!=before:raise ValueError('evaluation changed adapter')
            report['adapter_digest']=before;write_progress(job,report);result=report
        elif command=='close':
            if model is not None:result=model.close()
        else:raise ValueError('command not permitted for evaluator')
        sys.stdout.buffer.write(encode(command,result,sequence));sys.stdout.buffer.flush()
        if command=='close':return

if __name__=='__main__':main()
