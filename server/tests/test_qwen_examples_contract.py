"""Custom example contracts remain separate from the fixed authored lesson."""
import json
from pathlib import Path
import pytest


def rows(n=3,train=1):
    return [dict(id=f'case-{i}',family=f'family-{i}',split='train' if i<train else ('validation' if i==train else 'final'),
        system='Answer from the notes.',passages=[dict(marker='1',text=f'Note {i}.')],question=f'Question {i}?',reference=f'Answer {i}.') for i in range(n)]


def encode(value):return ('\n'.join(json.dumps(row,ensure_ascii=False) for row in value)).encode()


def test_jsonl_limit_plus_one():
    from modellab.fine_tuning.qwen_data import parse_examples
    raw=encode(rows());assert len(raw)<1048576
    assert len(parse_examples(raw+b' '*(1048576-len(raw))).rows)==3
    with pytest.raises(ValueError):parse_examples(raw+b' '*(1048577-len(raw)))
    assert len(parse_examples(encode(rows(256,12))).rows)==256
    with pytest.raises(ValueError):parse_examples(encode(rows(257,12)))


@pytest.mark.parametrize('bad',[b'\xef\xbb\xbf{}',b'\xff',b'[]',b'{"id":"a","id":"b"}',b'{"id":NaN}',b'{"id":"\\ud800"}'])
def test_jsonl_strict_unicode_keys(bad):
    from modellab.fine_tuning.qwen_data import parse_examples
    with pytest.raises(ValueError) as error:parse_examples(bad)
    assert not any(word in str(error.value) for word in ('\\ud800','NaN','b\''))


def test_family_and_exact_prompt_leak():
    from modellab.fine_tuning.qwen_data import parse_examples
    value=rows();value[1]['family']=value[0]['family']
    with pytest.raises(ValueError):parse_examples(encode(value))
    value=rows();value[1].update({key:value[0][key] for key in ('system','passages','question')})
    with pytest.raises(ValueError):parse_examples(encode(value))


@pytest.mark.parametrize('count,compatible',[(1,True),(12,True),(13,False)])
def test_total_rows_are_distinct_from_training_recipe_limit(count,compatible):
    from modellab.fine_tuning.qwen_data import parse_examples
    document=parse_examples(encode(rows(count+2,count)))
    assert document.recipe_compatible is compatible
    if not compatible:
        with pytest.raises(ValueError,match='training_rows_exceed_recipe'):document.require_recipe()


@pytest.mark.parametrize('change',[{'rubric_case':'grounded'},{'id':3},{'reference':' answer '},{'question':'<think>secret</think>'},{'system':'\u0000'},{'reference':'\ud800'}])
def test_rows_do_not_coerce_trim_or_accept_control_text(change):
    from modellab.fine_tuning.qwen_data import parse_examples
    value=rows();value[0].update(change)
    raw='\n'.join(json.dumps(row) for row in value).encode()
    with pytest.raises(ValueError):parse_examples(raw)


def test_order_crlf_and_exact_unicode_are_preserved():
    from modellab.fine_tuning.qwen_data import parse_examples
    value=rows();value[0]['question']='  café?  '
    raw=b' \r\n'+encode(value).replace(b'\n',b'\r\n')
    document=parse_examples(raw)
    assert [r.id for r in document.rows]==[r['id'] for r in value]
    assert document.rows[0].question=='  café?  '
    reversed_document=parse_examples(encode(list(reversed(value))))
    assert document.order_revision!=reversed_document.order_revision


def test_import_and_read_requests_are_strict():
    from modellab.fine_tuning import qwen_contracts as c
    value={'display_name':'Examples','reviewed':True,'operation_id':'11111111-1111-4111-8111-111111111111'}
    request=c.ImportRequest.model_validate(value)
    assert request.private and not request.confirm_private
    for patch in ({'reviewed':False},{'reviewed':1},{'private':'false'},{'path':'/tmp/no'}):
        with pytest.raises(ValueError):c.ImportRequest.model_validate({**value,**patch})


def test_generated_types_and_fixtures():
    from modellab.fine_tuning import qwen_contracts as c
    root=Path(__file__).resolve().parents[2]
    assert (root/'web/src/features/fineTuning/qwenTypes.ts').read_text()==c.render_typescript()


def test_unicode_metadata_header_fixture_is_ascii_and_lossless():
    from modellab.fine_tuning import qwen_contracts as c
    header=c.import_header_fixture()
    assert header.isascii() and len(header)<=2048
    assert json.loads(header)==c.contract_examples()['ImportRequest']
    assert 'export function qwenImportHeader' in c.render_typescript()


@pytest.mark.parametrize('patch',[{'total':4},{'recipe_compatible':False},{'warnings':['unknown_base_training_overlap']}])
def test_metadata_counts_and_recipe_flags_cannot_disagree(patch):
    from modellab.fine_tuning import qwen_contracts as c
    with pytest.raises(ValueError):c.ExamplesInfo.model_validate({**c.contract_examples()['ExamplesInfo'],**patch})


@pytest.mark.parametrize('patch',[{'training_available':0},{'maximum_rows':256.0}])
def test_setup_literals_do_not_accept_numeric_boolean_aliases(patch):
    from modellab.fine_tuning import qwen_contracts as c
    with pytest.raises(ValueError):c.SetupInfo.model_validate({'import_available':True,**patch})


def test_new_import_modules_are_model_free_in_fresh_process():
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''
import sys,importlib.abc
sys.path.insert(0,sys.argv[1])
class Refuse(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','transformers','tokenizers','peft','safetensors'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Refuse())
from modellab.fine_tuning import qwen_contracts,qwen_data,qwen_routes
assert not {'torch','transformers','tokenizers','peft','safetensors'} & sys.modules.keys()
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(root)],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr


@pytest.mark.parametrize('preparation,expected',[(None,False),({'available':False},False),({'available':True},True)])
def test_setup_preparation_available_follows_the_owner_switch(preparation,expected):
    """The setup reply says preparation is available exactly when the owner's switch
    service (qwen_activation) reports it available; it is no longer fixed to false."""
    from types import SimpleNamespace
    from modellab.fine_tuning import qwen_routes
    service=None if preparation is None else SimpleNamespace(status=lambda:{'switch':True,'reasons':[],**preparation})
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(qwen_examples=object(),qwen_preparation=service)))
    info=qwen_routes.setup(request)
    assert info.preparation_available is expected and info.training_available is False


def test_setup_preparation_available_refuses_numeric_alias():
    from modellab.fine_tuning import qwen_contracts as c
    assert c.SetupInfo.model_validate({'import_available':True,'preparation_available':True}).preparation_available
    with pytest.raises(ValueError):c.SetupInfo.model_validate({'import_available':True,'preparation_available':1})
