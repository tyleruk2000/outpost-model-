"""Fixed framed entry point for the learn-or-look-up lesson's Qwen arms.

Started only by tuning/chat_process.py NativeWorker(role='notes') inside the same
sandbox as the chat-tuning worker. Commands, in order: probe; open (verify the
snapshot and runtime, load the float base); answer and learn, any number of times;
close (drop the adapter and confirm the base's hash is unchanged). Paths come only
from the job folder; nothing is written but the reply frames.
"""
from pathlib import Path
import sys
# Script entry uses only the fixed adjacent packages, not cwd or ambient PYTHONPATH.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from chat_tuning.common import check_snapshot,check_runtime,policy
from chat_notes.protocol import decode,encode,MAX_FRAME


def probe(job):
    import errno,socket
    def denied(fn):
        try:fn()
        except OSError as e:
            if e.errno in (errno.EACCES,errno.EPERM):return e.errno
            raise
        raise ValueError('sandbox boundary permitted forbidden operation')
    with socket.socket() as s:network=denied(lambda:s.connect(('127.0.0.1',9)))
    sentinel=job.parent/'outside-sentinel'
    return {'network_errno':network,'outside_read_errno':denied(sentinel.read_bytes),
            'outside_write_errno':denied(lambda:sentinel.write_bytes(b'no'))}


def main():
    job=Path(sys.argv[1]);notes=None;sequence=0
    while True:
        raw=sys.stdin.buffer.readline(MAX_FRAME+1)
        if not raw:return
        request=decode(raw);sequence+=1
        if request['sequence']!=sequence:raise ValueError('out of order worker command')
        command=request['command'];payload=request['payload'];result={}
        if command=='probe':
            if payload:raise ValueError('probe payload')
            result=probe(job)
        elif command=='open':
            if payload or notes is not None:raise ValueError('open state or payload')
            check_runtime();check_snapshot(job/'model',weights=True)
            import hashlib,json
            config=json.loads((job/'model/tokenizer_config.json').read_bytes())
            if hashlib.sha256(config['chat_template'].encode()).hexdigest()!=policy()['template_revision']:
                raise ValueError('template identity')
            from chat_notes.notes import Notes,RECIPE,MAX_NEW_TOKENS
            notes=Notes(job/'model')
            result={'frozen_parameters_digest':notes.base_digest,'parameters':notes.parameters,
                    'template_revision':policy()['template_revision'],'recipe':RECIPE,
                    'max_new_tokens':MAX_NEW_TOKENS,'open_ms':notes.open_ms,'device':'cpu'}
        elif command=='answer':
            if notes is None or set(payload)!={'text','adapter','max_new_tokens'} or type(payload['adapter']) is not bool:
                raise ValueError('answer state or payload')
            result=notes.answer(payload['text'],adapter=payload['adapter'],max_new_tokens=payload['max_new_tokens'])
        elif command=='learn':
            if notes is None or set(payload)!={'notes','seed'}:raise ValueError('learn state or payload')
            result=notes.learn(payload['notes'],payload['seed'])
        elif command=='close':
            if payload:raise ValueError('close payload')
            if notes is not None:result=notes.close()
        else:
            raise ValueError('command not admitted')
        sys.stdout.buffer.write(encode(command,result,sequence));sys.stdout.buffer.flush()
        if command=='close':return

if __name__=='__main__':main()
