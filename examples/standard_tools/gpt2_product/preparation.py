"""Exact whole-document tokenisation inside the guarded optional runtime.

No directory traversal or model loading. The parent supplies a checked internal
receipt. The original dictionary and the reviewed numerical Window are reused.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import re

from gpt2_product import admission
from gpt2_tuning.inputs import Document, Exclusion, Window

MAX_DOCUMENTS=256
MAX_DOCUMENT_BYTES=1024**2
MAX_TEXT_BYTES=8*1024**2
MAX_TOKENS=262144


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


@dataclass(frozen=True)
class Preparation:
    digest: str
    base_digest: str
    train: tuple
    validation: tuple
    windows: tuple
    excluded: tuple
    train_targets: int
    validation_targets: int
    base_training_scope: str
    document_revision: str
    tokeniser_revision: str
    policy_revision: str
    block_size: int
    sample_json: bytes
    split_seed: int=42

    def payload(self):
        value=asdict(self)
        value.pop('digest');value['sample']=json.loads(value.pop('sample_json'))
        return {**value,'revision':self.digest}


def prepare_documents(receipt,base):
    """Prepare the complete admitted receipt; no truncation or refitting."""
    if not isinstance(receipt,dict) or receipt.get('version')!=1:
        raise ValueError('Unsupported document receipt')
    body={k:v for k,v in receipt.items() if k!='revision'}
    if digest(body)!=receipt.get('revision'):raise ValueError('Document receipt revision changed')
    docs=receipt.get('documents')
    if not isinstance(docs,list) or not 2<=len(docs)<=MAX_DOCUMENTS:raise ValueError('Need two to 256 complete documents')
    if type(receipt.get('consent')) is not bool or type(receipt.get('effective_private')) is not bool:
        raise ValueError('Invalid document privacy evidence')
    if receipt['effective_private'] and not receipt['consent']:raise ValueError('Private use was not acknowledged')
    total=0;unique=[];excluded=[];seen=set();keys=set()
    for row in sorted(docs,key=lambda d:d['document_id']):
        key=row['document_id'];text=row['text']
        if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{64}',key) or key in keys or not isinstance(text,str):
            raise ValueError('Invalid document identity')
        keys.add(key);raw=text.encode('utf-8');total+=len(raw)
        if len(raw)>MAX_DOCUMENT_BYTES or total>MAX_TEXT_BYTES or total+2*len(docs)>MAX_TOKENS:
            raise ValueError('Complete documents exceed byte or pretoken bound')
        if row['source_sha256']!=hashlib.sha256(raw).hexdigest() or type(row['source_length']) is not int or row['source_length']!=len(raw):
            raise ValueError('Complete document source changed')
        text=text.strip();content=hashlib.sha256(text.encode()).hexdigest()
        if not text:excluded.append(Exclusion(key,'empty'));continue
        if content in seen:excluded.append(Exclusion(key,'duplicate'));continue
        seen.add(content);unique.append(Document(key,text,content,row['source_sha256'],row['source_length']))
    if len(unique)<2:raise ValueError('Need two distinct non-empty complete documents')
    random.Random(42).shuffle(unique)
    count=max(1,len(unique)//5);validation=tuple(unique[:count]);train=tuple(unique[count:])
    # Only complete, explicitly identified exact training records justify a
    # no-exact-overlap claim. Partial records still detect a known match.
    hashes=set();complete=False
    for file in base.files:
        if file.name=='split.json':
            value=json.loads(file.data)
            entries=value.get('train',[]) if isinstance(value,dict) else []
            valid=[d.get('sha256') for d in entries if isinstance(d,dict) and isinstance(d.get('sha256'),str)
                   and re.fullmatch('[0-9a-f]{64}',d['sha256'])]
            hashes.update(valid)
            complete=isinstance(value,dict) and value.get('complete') is True and bool(entries) and len(valid)==len(entries)
    if hashes & {d.sha256 for d in validation}:raise ValueError('Known base-training overlap with held-out document')
    scope='no_exact_overlap_in_available_records' if complete else 'unknown'
    block=min(64,base.block_size)
    if type(block) is not int or block<2:raise ValueError('Invalid admitted context')
    tok=admission.open_product_tokeniser(base)
    windows=[];actual=0
    for split,documents in (('train',train),('validation',validation)):
        for doc in documents:
            ids=tok.encode(doc.text,add_special_tokens=False,verbose=False)
            if not ids or any(type(i) is not int or not 0<=i<len(tok) for i in ids):raise ValueError('Invalid encoded document')
            ids.append(base.eos_id);actual+=len(ids)
            if actual>MAX_TOKENS:raise ValueError('Actual token bound exceeded')
            for start in range(0,len(ids)-1,block-1):
                row=tuple(ids[start:start+block])
                windows.append(Window(split,doc.sha256,start,start+len(row),row,row,len(row)-1))
    counts={s:sum(w.targets for w in windows if w.split==s) for s in ('train','validation')}
    sample=windows[0]
    sample_value={'ids':list(sample.ids),'pieces':[tok.convert_ids_to_tokens(i) for i in sample.ids],'labels':list(sample.labels)}
    value={'base_digest':base.digest,'train':[asdict(d) for d in train],'validation':[asdict(d) for d in validation],
           'windows':[asdict(w) for w in windows],'excluded':[asdict(e) for e in excluded],
           'train_targets':counts['train'],'validation_targets':counts['validation'],'base_training_scope':scope,
           'document_revision':receipt['revision'],'tokeniser_revision':base.tokeniser_sha256,
           'policy_revision':digest(admission.product_policy()),'block_size':block,'sample':sample_value,'split_seed':42}
    revision=digest(value)
    return Preparation(revision,base.digest,train,validation,tuple(windows),tuple(excluded),counts['train'],counts['validation'],
                       scope,receipt['revision'],base.tokeniser_sha256,value['policy_revision'],block,canonical(sample_value))
