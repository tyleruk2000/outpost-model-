"""Bounded immutable comparison readers. Reading never imports numerical tools."""
from __future__ import annotations
import hashlib
import json
import os
import re
from . import chat_lesson_contract as c


def heldout_rows():
    return tuple(row for row in c.load_fixture().rows if row.split != 'train')


def literal_scores(reply,row):
    """Only literal shape/membership; semantic judgements require human review."""
    # Conservative literal shape, not linguistic or semantic correctness: one
    # meaningful body and terminal punctuation, optionally followed only by
    # bracketed citation markers. Citations may also precede the punctuation.
    shape=re.fullmatch(r'(?P<body>[^.!?\r\n]+)[.!?]+(?:[ \t]*\[[^\[\]\r\n]+\])*',reply.strip())
    body=re.sub(r'\[[^\[\]\r\n]+\]','',shape['body']) if shape else ''
    one=bool(shape and re.search(r'[^\W_]',body))
    citations=re.findall(r'\[([^\[\]\n]+)\]',reply)
    allowed={p.marker for p in row.passages}
    membership='pass' if citations and all(mark in allowed for mark in citations) else 'fail'
    return c.RubricScores(one_sentence='pass' if one else 'fail',fact_supported='unreviewed',
        citation_membership=membership,citation_support='unreviewed',abstention='unreviewed')


def failed_arm(status,reason,reply=None):
    return c.ReplyArm(status=status,reply=reply,reason=reason,loss=None,valid_labels=0,scores=None,
        scores_unavailable_reason='No completed reply to review.',loss_unavailable_reason='No completed loss observation.')


def checked_comparison(value):
    result=c.Comparison.model_validate(value)
    body=result.model_dump(mode='json');revision=body.pop('receipt_revision')
    if c.digest(body)!=revision:raise ValueError('comparison receipt digest mismatch')
    return result


def split_metrics(cases):
    metrics=[]
    for split in ('validation','final'):
        for arm in ('base','tuned'):
            rows=[getattr(row,arm) for row in cases if row.split==split and getattr(row,arm).loss is not None]
            labels=sum(row.valid_labels for row in rows)
            metrics.append(c.SplitMetric(split=split,arm=arm,contributing_rows=len(rows),contributing_labels=labels,
                row_mean_loss=sum(row.loss for row in rows)/len(rows) if rows else None,
                token_mean_loss=sum(row.loss*row.valid_labels for row in rows)/labels if rows else None,
                unavailable_reason=None if rows else 'No completed loss observations.'))
    return metrics


def make_envelope(comparison,evidence):
    result=checked_comparison(comparison)
    body=dict(version=1,comparison=result.model_dump(mode='json'),evidence=evidence)
    return {**body,'envelope_revision':c.digest(body)}


def checked_envelope(value):
    if not isinstance(value,dict) or set(value)!={'version','comparison','evidence','envelope_revision'} or type(value['version']) is not int or value['version']!=1:
        raise ValueError('comparison envelope fields')
    body={k:v for k,v in value.items() if k!='envelope_revision'}
    if c.digest(body)!=value['envelope_revision']:raise ValueError('comparison evidence digest mismatch')
    checked_comparison(value['comparison'])
    if len(json.dumps(value,allow_nan=False).encode())>c.MAX_RECEIPT_BYTES:raise ValueError('comparison byte bound')
    return value


def publish_comparison(directory,envelope,recheck):
    """Caller holds queue ownership; recheck must include current run/artifact state."""
    from ..downloads.safefs import Folder
    import uuid
    value=checked_envelope(envelope)
    raw=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    temporary='comparison-'+uuid.uuid4().hex+'.writing'
    with Folder.registered(directory) as folder:
        try:
            with folder.open(temporary,'xb') as out:out.write(raw);out.flush();os.fsync(out.fileno())
            recheck()
            folder.rename_exclusive(temporary,folder,'comparison.json');folder.fsync(strict=True)
        finally:folder.unlink(temporary)


def read_envelope(directory):
    """Read only one bounded immutable receipt; no forward pass or helper import."""
    from ..downloads.safefs import Folder,CompletedFile
    with Folder.registered(directory) as folder:
        handle=CompletedFile.capture(folder,'comparison.json')
        if not 0<handle.size<=c.MAX_RECEIPT_BYTES:raise ValueError('comparison byte bound')
        with handle.open() as stream:raw=stream.read(c.MAX_RECEIPT_BYTES+1)
        from .chat_protocol import _pairs
        value=checked_envelope(json.loads(raw,object_pairs_hook=_pairs,
            parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite comparison'))))
        handle.check(folder.lstat('comparison.json'))
        return value


def read_comparison(directory,run_id,identity,checkpoint_revision):
    value=read_envelope(directory)
    result=checked_comparison(value['comparison'])
    if result.run_id!=run_id or result.identity!=identity or result.checkpoint_revision!=checkpoint_revision:
        raise ValueError('saved comparison identity mismatch')
    return c.ComparisonResponse(run_id=run_id,status='available',reason=None,result=result)


# Records of the learn-or-look-up lesson's Qwen arms (examples/standard_tools/chat_notes).
# Each reply from the notes child is checked field by field before anything keeps it.
NOTES_MAX_NEW_TOKENS=48
_HEX=re.compile(r'[0-9a-f]{64}\Z')


def _number(value,*,low=0.):
    import math
    if type(value) not in (int,float) or not math.isfinite(value) or value<low:raise ValueError('notes record number')
    return float(value)


def _count(value,*,low=0,high=2**40):
    if type(value) is not int or not low<=value<=high:raise ValueError('notes record count')
    return value


def _fields(value,names):
    if not isinstance(value,dict) or set(value)!=set(names):raise ValueError('notes record fields')
    return value


def notes_opened(reply):
    """The float base as the child opened it: its weights' hash, size and the fixed recipe."""
    value=_fields(reply,('frozen_parameters_digest','parameters','template_revision','recipe','max_new_tokens','open_ms','device'))
    if not _HEX.fullmatch(str(value['frozen_parameters_digest'])) or not _HEX.fullmatch(str(value['template_revision'])):
        raise ValueError('notes record digest')
    if value['device']!='cpu' or value['max_new_tokens']!=NOTES_MAX_NEW_TOKENS or not isinstance(value['recipe'],dict):
        raise ValueError('notes record settings')
    return dict(value,parameters=_count(value['parameters']),open_ms=_number(value['open_ms']))


def notes_answer(reply,*,adapter=None):
    """One answer: the exact input after the chat template, the generated tokens and their text."""
    value=_fields(reply,('rendered_input','input_tokens','output_ids','output','output_tokens','stopped','adapter','wall_ms'))
    if not isinstance(value['rendered_input'],str) or not 0<len(value['rendered_input'])<=16384:raise ValueError('notes record input')
    ids=value['output_ids']
    if not isinstance(ids,list) or not 0<len(ids)<=NOTES_MAX_NEW_TOKENS or any(type(i) is not int or not 0<=i<2**20 for i in ids):
        raise ValueError('notes record output ids')
    if (not isinstance(value['output'],str) or len(value['output'].encode())>8192 or value['output_tokens']!=len(ids)
            or value['stopped'] not in ('end_of_turn','length') or value['adapter']!=adapter):
        raise ValueError('notes record output')
    return dict(value,input_tokens=_count(value['input_tokens'],low=1),wall_ms=_number(value['wall_ms']))


def notes_learning(reply,*,seed,updates):
    """One adapter trained on the notes: every update's loss, the adapter's size and hash."""
    value=_fields(reply,('recipe','seed','losses','tokens_seen','adapter','wall_ms'))
    if value['seed']!=seed or not isinstance(value['recipe'],dict) or value['recipe'].get('updates')!=updates:
        raise ValueError('notes record recipe')
    losses=value['losses']
    if not isinstance(losses,list) or len(losses)!=updates:raise ValueError('notes record losses')
    for step,item in enumerate(losses,1):
        _fields(item,('step','loss','grad_norm'))
        if item['step']!=step:raise ValueError('notes record step')
        _number(item['loss']);_number(item['grad_norm'])
    adapter=_fields(value['adapter'],('digest','tensors','elements','float32_bytes'))
    if (not _HEX.fullmatch(str(adapter['digest'])) or _count(adapter['tensors'],low=1)<1
            or adapter['float32_bytes']!=4*_count(adapter['elements'],low=1)):
        raise ValueError('notes record adapter')
    return dict(value,tokens_seen=_count(value['tokens_seen'],low=1),wall_ms=_number(value['wall_ms']))
