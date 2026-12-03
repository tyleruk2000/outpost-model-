"""Versioned bounded trusted-worker envelopes; no code or commands from HTTP."""
import json
import re
MAX_FRAME=262144
COMMANDS=frozenset(('inspect','preflight','prepare','open','update','save','restore','compare','close','probe'))

def _pairs(items):
    out={}
    for key,value in items:
        if key in out:raise ValueError('duplicate frame key')
        out[key]=value
    return out

def decode(raw):
    if not isinstance(raw,bytes) or not 0<len(raw)<=MAX_FRAME:raise ValueError('frame byte bound')
    try:value=json.loads(raw,object_pairs_hook=_pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite frame')))
    except (UnicodeError,json.JSONDecodeError) as error:raise ValueError('invalid JSON frame') from error
    if (not isinstance(value,dict) or set(value)!={'version','sequence','command','payload'}
        or type(value['version'])!=int or value['version']!=2 or type(value['sequence'])!=int
        or not 1<=value['sequence']<=128 or value['command'] not in COMMANDS
        or not isinstance(value['payload'],dict)):raise ValueError('invalid worker envelope')
    return value

def validate_request(command,payload):
    if not isinstance(payload,dict):raise ValueError('Invalid request payload')
    if command=='save':
        if set(payload)!={'name'} or not isinstance(payload['name'],str) or not re.fullmatch(r'step-(?:[0-9]|[1-3][0-9]|40)\.safetensors',payload['name']):
            raise ValueError('Invalid saved step name')
    elif payload:raise ValueError('Unexpected command fields')


def encode(command,payload,sequence,*,request=True):
    if request:validate_request(command,payload)
    raw=json.dumps(dict(version=2,sequence=sequence,command=command,payload=payload),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\n'
    if request and len(raw)>8192:raise ValueError('request byte bound')
    decode(raw)
    return raw
