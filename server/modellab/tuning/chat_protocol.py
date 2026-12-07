"""Versioned bounded trusted-worker envelopes; no code or commands from HTTP."""
import json
MAX_FRAME=262144
# answer and learn are the learn-or-look-up lesson's notes child's (examples/standard_tools/chat_notes).
COMMANDS=frozenset(('prepare','open','update','save','restore','evaluate','close','probe','answer','learn'))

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
        or type(value['version'])!=int or value['version']!=1 or type(value['sequence'])!=int
        or not 1<=value['sequence']<=128 or value['command'] not in COMMANDS
        or not isinstance(value['payload'],dict)):raise ValueError('invalid worker envelope')
    return value

def encode(command,payload,sequence):
    raw=json.dumps(dict(version=1,sequence=sequence,command=command,payload=payload),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\n'
    decode(raw)
    return raw
