"""Native Qwen bytes, mixed token intersections and exact causal labels."""
import hashlib,json
from types import SimpleNamespace
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from .targets import admit
from .common import policy,digest

def prepare_rows(tok,authored_rows):
    decoder={v:k for k,v in bytes_to_unicode().items()}
    results=[]
    for raw in authored_rows:
        row=SimpleNamespace(**{**raw,'passages':[SimpleNamespace(**p) for p in raw['passages']]})
        messages=[{'role':'system','content':row.system},{'role':'user','content':'\n'.join(f'[{p.marker}] {p.text}' for p in row.passages)+'\n'+row.question},{'role':'assistant','content':row.reference}]
        original={'id':row.id,'family':row.family,'messages':messages};actual=admit(tok,original)
        text=actual['rendered'].encode('utf-8'); intervals=[];cursor=0
        values=[('system','system',row.system,None)]
        values += [('user','passage',p.text,p.marker) for p in row.passages]
        values += [('user','question',row.question,None),('assistant','reference',row.reference,None)]
        for role,source,value,marker in values:
            encoded=value.encode('utf-8');start=text.index(encoded,cursor);end=start+len(encoded);cursor=end
            intervals.append((start,end,role,source,marker))
        spans=[];cursor=0;chunks=[]
        for j,token in enumerate(actual['input_ids']):
            spelling=tok.convert_ids_to_tokens(token)
            chunk=spelling.encode('utf-8') if token>=151643 else bytes(decoder[c] for c in spelling)
            chunks.append(chunk);a,b=cursor,cursor+len(chunk);cursor=b
            cuts=sorted({a,b,*[max(a,min(b,v)) for lo,hi,*_ in intervals for v in (lo,hi)]})
            fragments=[]
            for start,end in zip(cuts,cuts[1:]):
                fragment=dict(role='assistant' if j==actual['end_marker_position'] else 'wrapper',source='template',passage_marker=None,start=start,end=end,token_start=start-a,token_end=end-a)
                for lo,hi,role,source,marker in intervals:
                    if lo<=start and end<=hi:
                        fragment=dict(role=role,source=source,passage_marker=marker,start=start-lo,end=end-lo,token_start=start-a,token_end=end-a);break
                fragments.append(fragment)
            spans.append(dict(byte_length=len(chunk),intersections=fragments))
        if b''.join(chunks)!=text:raise ValueError('native token bytes do not reconstruct rendered text')
        candidate=dict(id=row.id,split=row.split,input_ids=actual['input_ids'],labels=actual['labels'],pieces=[tok.decode([i]) for i in actual['input_ids']],spans=spans,assistant_start=actual['answer_start'],assistant_end=actual['end_marker_position']+1)
        expected=policy()['case_inputs'][row.id]
        prefix_ids=tok(actual['generation_prefix'],add_special_tokens=False)['input_ids']
        if {'rendered_prompt':actual['generation_prefix'],'input_ids':prefix_ids} != expected:
            raise ValueError('native input differs from frozen authored case')
        results.append(candidate)
    return results
