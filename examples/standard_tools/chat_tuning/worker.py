"""Fixed framed worker entry point. Paths come only from its owned job layout."""
import hashlib
import json
import os
from pathlib import Path
import sys
# Script entry uses only the fixed adjacent package, not cwd or ambient PYTHONPATH.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from chat_tuning.common import policy,digest,check_snapshot,check_runtime
from chat_tuning.protocol import decode,encode,MAX_FRAME


def main():
    job=Path(sys.argv[1]);frozen=policy();model=None;rows=None;identity=None;tokenizer=None
    sequence=0
    while True:
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not raw:return
        request=decode(raw);sequence+=1
        if request['sequence']!=sequence:raise ValueError('out of order worker command')
        command=request['command'];payload=request['payload'];result={}
        if command=='probe':
            if payload:raise ValueError('probe payload')
            import errno,socket
            def denied(fn):
                try:fn()
                except OSError as e:
                    if e.errno in (errno.EACCES,errno.EPERM):return e.errno
                    raise
                raise ValueError('sandbox boundary permitted forbidden operation')
            with socket.socket() as s:network=denied(lambda:s.connect(('127.0.0.1',9)))
            sentinel=job.parent/'outside-sentinel'
            result={'network_errno':network,'outside_read_errno':denied(sentinel.read_bytes),
                    'outside_write_errno':denied(lambda:sentinel.write_bytes(b'no'))}
        elif command=='prepare':
            if payload or model is not None:raise ValueError('prepare state or payload')
            check_runtime();check_snapshot(job/'model')
            from transformers import AutoTokenizer
            from chat_tuning.prepare import prepare_rows
            tokenizer=AutoTokenizer.from_pretrained(job/'model',local_files_only=True,trust_remote_code=False)
            if (tokenizer.eos_token_id,tokenizer.pad_token_id)!=(151645,151643):raise ValueError('tokeniser stops')
            rows=prepare_rows(tokenizer,frozen['train_rows'])
            config=json.loads((job/'model/tokenizer_config.json').read_bytes())
            if hashlib.sha256(config['chat_template'].encode()).hexdigest()!=frozen['template_revision']:raise ValueError('template identity')
            result=dict(asset_revision=frozen['asset_revision'],fixture_revision=frozen['fixture_revision'],
                tokeniser_revision=frozen['tokeniser_revision'],template_revision=frozen['template_revision'],
                generation_revision=digest(frozen['decoding']),rows=rows,omitted=[])
            result['preparation_revision']=digest(result)
            preparation_revision=result['preparation_revision']
        elif command=='open':
            if model is not None or rows is None or set(payload)!={'identity'}:raise ValueError('open state or payload')
            identity=payload['identity']
            expected=dict(asset_revision=frozen['asset_revision'],fixture_revision=frozen['fixture_revision'],
                tokeniser_revision=frozen['tokeniser_revision'],template_revision=frozen['template_revision'],
                recipe_revision=digest(frozen['recipe']),runtime_revision=digest(frozen['runtime']),
                preparation_revision=preparation_revision,generation_revision=digest(frozen['decoding']),
                train_order_revision=frozen['train_order_revision'],split_revision=frozen['split_revision'],
                rubric_revision=frozen['rubric_revision'],guard_revision=frozen['guard_policy_revision'],
                objective='answer-only-unshifted-labels-v1')
            if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('open identity')
            check_runtime();check_snapshot(job/'model',weights=True)
            from chat_tuning.recipe import open_recipe
            model=open_recipe(job/'model',identity['device'],frozen['recipe'])
            result={'inventory':model.inventory,'frozen_parameters_digest':model.base_digest,
                    'adapter_inventory':{'trainable_tensors':len(model.named),
                        'trainable_elements':sum(p.numel() for p in model.named.values()),
                        'dtype':'float32','device':model.device,
                        'named_shapes':{n:list(p.shape) for n,p in model.named.items()}}}
        elif command=='update':
            if payload or model is None:raise ValueError('update state or payload')
            row=rows[model.step%4]
            result=model.update({**row,'positions_sha256':digest([row['input_ids'],row['labels']])})
        elif command=='save':
            # Scheduled saves take no payload; Stop saves a completed update between them.
            if model is None or payload!={} and (set(payload)!={'stop'} or payload['stop'] is not True) or (model.step in (0,1,4,8,12))==bool(payload):raise ValueError('save cadence or state')
            from chat_tuning.checkpoint import save
            model.samples.read('checkpoint')
            mps_observation=model.samples.samples[-1] if model.device=='mps' else None
            evidence={**model.last,'mps_observation':mps_observation} if model.last else None
            result=save(job/'output'/f'step-{model.step}.safetensors',model.step,model.named,model.optimizer,identity,evidence)
            result['mps_observation']=mps_observation
        elif command=='restore':
            if model is None or model.step!=0 or set(payload)!={'step','sha256'} or type(payload['step'])!=int or not 0<=payload['step']<=12:raise ValueError('restore state')
            from chat_tuning.checkpoint import restore
            result=restore(job/'restore.safetensors',payload['step'],model.named,model.optimizer,identity,payload['sha256'])
            model.step=payload['step'];model.last=result['manifest']['evidence']
        elif command=='evaluate':
            if payload:raise ValueError('inference is not admitted')
            result={'status':'unavailable','reason':'Inference awaits its separate measured rehearsal.'}
        elif command=='close':
            if payload:raise ValueError('close payload')
            if model is not None:result=model.close()
        sys.stdout.buffer.write(encode(command,result,sequence));sys.stdout.buffer.flush()
        if command=='close':return

if __name__=='__main__':main()
