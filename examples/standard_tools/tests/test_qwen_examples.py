"""Structural tokeniser doubles only; no native/runtime readiness evidence."""
import copy
import pytest
from qwen_examples.prepare import prepare_rows
from qwen_examples.common import render, schedule

class Tokeniser:
    added_tokens_decoder = {}
    def __init__(self):
        from types import SimpleNamespace
        self.added_tokens_decoder = {151644:SimpleNamespace(content='<|im_start|>'),151645:SimpleNamespace(content='<|im_end|>'),151646:SimpleNamespace(content='<think>'),151647:SimpleNamespace(content='</think>')}
    def apply_chat_template(self,messages,add_generation_prompt,**settings):
        assert settings == dict(tokenize=False,enable_thinking=False)
        text=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages[:-1] if not add_generation_prompt)
        if add_generation_prompt:text=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
        text+='<|im_start|>assistant\n<think>\n\n</think>\n\n'
        if not add_generation_prompt:text+=messages[-1]['content']+'<|im_end|>\n'
        return text
    def __call__(self,text,add_special_tokens=False):
        ids=[]
        while text:
            found=False
            for id,token in self.added_tokens_decoder.items():
                if text.startswith(token.content):ids.append(id);text=text[len(token.content):];found=True;break
            if not found:
                char=text[0];text=text[1:];ids.extend(char.encode())
        return {'input_ids':ids}
    def convert_ids_to_tokens(self,id):
        if id in self.added_tokens_decoder:return self.added_tokens_decoder[id].content
        from qwen_examples.prepare import byte_decoder
        return {v:k for k,v in byte_decoder().items()}[id]
    def decode(self,ids):
        return ''.join(self.added_tokens_decoder[i].content if i in self.added_tokens_decoder else bytes([i]).decode(errors='replace') for i in ids)

def row(id='a',split='train',reference='é'):
    return dict(id=id,family=id,split=split,system='system',passages=[dict(marker='1',text='system é é')],question='é',reference=reference)

def test_exact_source_intersections_and_labels():
    raw=row(); result=prepare_rows(Tokeniser(),[raw])[0]
    assert result['reason'] is None
    r=result['row']; assert bytes.fromhex(''.join(r['token_bytes']))==render(raw)[0].encode()
    a,b=r['assistant_start'],r['assistant_end']
    assert r['labels']==[-100]*a+r['input_ids'][a:b]+[-100]*(len(r['input_ids'])-b)
    assert r['input_ids'][b-1]==151645 and r['labels'][-1]==-100
    assert r['generation_prefix_ids']==r['input_ids'][:a]
    # Repeated role name must map to actual system content, not wrapper role.
    sources=[part for span in r['spans'] for part in span['intersections'] if part['source']=='system']
    assert sum(p['token_end']-p['token_start'] for p in sources)==6
    refs=[part for span in r['spans'] for part in span['intersections'] if part['source']=='reference']
    assert [(p['start'],p['end']) for p in refs]==[(0,1),(1,2)]

@pytest.mark.parametrize('n',[1,4,12])
def test_schedule(n):
    ids=[f'a{i}' for i in range(n)]
    assert schedule(ids)==[ids[i%n] for i in range(12)]
    assert set(schedule(ids))==set(ids)

def test_thirteen_rejected_before_tokeniser():
    with pytest.raises(ValueError,match='at_most_12'):prepare_rows(None,[row(f'a{i}') for i in range(13)])

def test_limits_and_no_truncation():
    tok=Tokeniser(); n=len(tok(render(row(reference='x'))[0])['input_ids'])
    good=prepare_rows(tok,[row(reference='x'*(129-n))])[0]
    bad=prepare_rows(tok,[row(reference='x'*(130-n))])[0]
    assert len(good['row']['input_ids'])==128
    assert bad==dict(id='a',split='train',row=None,reason='positions_exceed_128')

def test_added_token_and_boundary_failures_are_safe():
    tok=Tokeniser(); tok.added_tokens_decoder[151648]=type('Token',(),dict(content='SECRET'))()
    assert prepare_rows(tok,[row(reference='SECRET')])[0]['reason']=='reserved_content'
    class Bad(Tokeniser):
        def __call__(self,text,**kw):
            value=super().__call__(text,**kw)
            if text.endswith('é'):value['input_ids']=[]
            return value
    assert prepare_rows(Bad(),[row()])[0]['reason']=='token_boundary'
    class Wrong(Tokeniser):
        def apply_chat_template(self,*a,**kw):return super().apply_chat_template(*a,**kw)+'!'
    assert prepare_rows(Wrong(),[row()])[0]['reason']=='template_mismatch'

def test_mixed_wrapper_source_token_and_split_utf8():
    class Mixed(Tokeniser):
        def __call__(self,text,**kw):
            ids=super().__call__(text,**kw)['input_ids']; out=[]
            while ids:
                if ids[:2]==[32,195]:out.append(1000);ids=ids[2:]
                else:out.append(ids.pop(0))
            return {'input_ids':out}
        def convert_ids_to_tokens(self,id):
            if id==1000:return super().convert_ids_to_tokens(32)+super().convert_ids_to_tokens(195)
            return super().convert_ids_to_tokens(id)
        def decode(self,ids):
            return super().decode([b for id in ids for b in ([32,195] if id==1000 else [id])])
    raw=row();raw['passages']=[dict(marker='1',text='é')]
    r=prepare_rows(Mixed(),[raw])[0]['row'];index=r['input_ids'].index(1000)
    assert r['token_bytes'][index]=='20c3'
    parts=r['spans'][index]['intersections']
    assert [(p['source'],p['token_start'],p['token_end']) for p in parts]==[('template',0,1),('passage',1,2)]
    assert parts[1]['start']==0 and parts[1]['end']==1

def test_train_heldout_separation_and_aggregate_bounds(monkeypatch):
    with pytest.raises(ValueError,match='separate_train'):
        prepare_rows(None,[row(),row('b','final')])
    from qwen_examples import prepare
    monkeypatch.setattr(prepare,'MAX_PREPARED_BYTES',10)
    with pytest.raises(ValueError,match='prepared_byte_limit'):prepare_rows(Tokeniser(),[row()])
