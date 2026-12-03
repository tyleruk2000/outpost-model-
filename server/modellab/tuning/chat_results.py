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
