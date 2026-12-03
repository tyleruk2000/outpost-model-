"""Pure preparation contract tests: no native interpreter or model execution."""
import copy
import importlib.util
from pathlib import Path
import sys
import pytest
from modellab.fine_tuning import qwen_preparation as p
from modellab.fine_tuning.qwen_contracts import ExampleRow, digest

OPTIONAL=Path(__file__).resolve().parents[2]/'examples'/'standard_tools'
sys.path.insert(0,str(OPTIONAL))
from qwen_examples.prepare import prepare_rows
spec=importlib.util.spec_from_file_location('qwen_stub',OPTIONAL/'tests'/'test_qwen_examples.py')
stub=importlib.util.module_from_spec(spec);spec.loader.exec_module(stub)

def inputs(n=1):
    return tuple(ExampleRow.model_validate(stub.row(f'a{i}','train')) for i in range(n))+tuple(ExampleRow.model_validate(stub.row(split,split,reference=split)|{'question':split}) for split in ('validation','final'))

def prepared(rows):
    groups=p.partition_inputs(rows)
    tok=stub.Tokeniser()
    return prepare_rows(tok,groups['train'])+prepare_rows(tok,groups['heldout'])

def identity(rows=None):
    rows=inputs() if rows is None else rows
    return {key:'a'*64 for key in p.REVISION_FIELDS}|p.FIXED_IDENTITY|{'effective_private':True,
        'split_revision':digest([(r.id,r.family,r.split) for r in rows]),
        'order_revision':digest([r.id for r in rows])}

def test_partition_and_schedule():
    rows=inputs(4); groups=p.partition_inputs(rows)
    assert [r['id'] for r in groups['train']]==['a0','a1','a2','a3']
    assert b'final' not in p.canonical(groups['train'])
    info=p.build_preparation(rows,prepared(rows),identity(rows))
    assert info['planned_row_ids']==['a0','a1','a2','a3']*3
    assert info['scheduled_uses']=={'a0':3,'a1':3,'a2':3,'a3':3}
    assert info['data_eligible'] is True and info['available'] is False
    assert info['overlap']=='unknown'
    p.require_start_data(info,rows,identity(rows))

def test_thirteen_and_omissions_cannot_start():
    with pytest.raises(ValueError,match='at_most_12'):p.partition_inputs(inputs(13))
    rows=inputs(); outcomes=prepared(rows)
    outcomes[-1]=dict(id='final',split='final',row=None,reason='token_boundary')
    info=p.build_preparation(rows,outcomes,identity())
    assert not info['data_eligible']
    with pytest.raises(ValueError,match='omitted'):p.require_start_data(info,rows,identity())

def test_stale_identity_and_tampered_outcomes_refuse():
    rows=inputs(); outcomes=prepared(rows); info=p.build_preparation(rows,outcomes,identity())
    changed=identity()|{'permission_revision':'b'*64}
    with pytest.raises(ValueError,match='identity'):p.require_start_data(info,rows,changed)
    for mutate in (lambda r:r['labels'].__setitem__(0,1),lambda r:r['generation_prefix_ids'].__setitem__(0,1),lambda r:r['spans'][0]['intersections'][0].__setitem__('start',5),lambda r:r['token_bytes'].__setitem__(0,'ff')):
        corrupt=copy.deepcopy(outcomes);mutate(corrupt[0]['row'])
        with pytest.raises(ValueError):p.build_preparation(rows,corrupt,identity())
    with pytest.raises(ValueError):p.build_preparation(rows,outcomes[:-1],identity())
    info['planned_row_ids']=['final']*12
    with pytest.raises(ValueError):p.require_start_data(info,rows,identity())

def test_budgets_exact_and_no_boolean_sizes():
    p.check_storage_budget(8*2**20,8*2**20)
    for a,b in ((8*2**20+1,0),(8*2**20,8*2**20+1),(-1,0),(True,0)):
        with pytest.raises(ValueError):p.check_storage_budget(a,b)
    assert p.additional_disk_bytes()==16*2**20

def test_whole_store_bounded(monkeypatch):
    rows=inputs(); outcomes=prepared(rows)
    monkeypatch.setattr(p,'MAX_PREPARED_BYTES',10)
    with pytest.raises(ValueError,match='prepared_byte'):p.build_preparation(rows,outcomes,identity())

@pytest.mark.parametrize('mutation',[
    lambda r:r['input_ids'].__setitem__(0,True),
    lambda r:r['labels'].__setitem__(0,False),
    lambda r:r.__setitem__('assistant_start',True),
    lambda r:r['labels'].__setitem__(-1,r['input_ids'][-1]),
    lambda r:r['labels'].__setitem__(r['assistant_end']-1,-100),
    lambda r:r.__setitem__('labels',r['labels'][1:]+[-100]),
    lambda r:r['generation_prefix_ids'].append(r['input_ids'][r['assistant_start']]),
    lambda r:r['token_bytes'].__setitem__(0,'not-hex'),
    lambda r:r['spans'][0]['intersections'][0].__setitem__('token_start',False),
    lambda r:r['spans'][0]['intersections'].append(r['spans'][0]['intersections'][0]),
    lambda r:r['input_ids'].extend([0]*128),
    lambda r:r['pieces'].__setitem__(0,float('nan')),
])
def test_strict_native_output_rejections(mutation):
    rows=inputs();outcomes=prepared(rows);mutation(outcomes[0]['row'])
    with pytest.raises(ValueError):p.build_preparation(rows,outcomes,identity())

def test_store_identity_shape_and_detachment():
    rows=inputs();outcomes=prepared(rows)
    for wrong in (identity()|{'extra':'a'*64}, identity()|{'effective_private':1},identity()|{'runtime_revision':'not-a-digest'}):
        with pytest.raises(ValueError):p.build_preparation(rows,outcomes,wrong)
    store=p.build_preparation(rows,outcomes,identity())
    outcomes[0]['row']['labels'][0]=0
    assert store['outcomes'][0]['row']['labels'][0]==-100
    with pytest.raises(ValueError):p.build_preparation(rows,[store['outcomes'][0]]*3,identity())
    # Cross-job ordering is reconstructed only by exact unique row identities.
    reordered=p.build_preparation(rows,list(reversed(store['outcomes'])),identity())
    assert reordered==store
    store['train_order']=['final']
    with pytest.raises(ValueError):p.require_start_data(store,rows,identity())

def test_identity_binds_actual_splits_order_and_fixed_recipe():
    rows=inputs();outcomes=prepared(rows)
    for field in ('split_revision','order_revision','asset_revision','tokeniser_revision','template_revision','objective_revision','recipe_revision','runtime_revision'):
        wrong=identity()|{field:'b'*64}
        with pytest.raises(ValueError):p.build_preparation(rows,outcomes,wrong)

@pytest.mark.parametrize('entry', ['partition', 'build', 'start'])
@pytest.mark.parametrize('malformed', ['extra', 'surrogate'])
def test_invalid_rows_have_private_safe_errors_and_tracebacks(entry, malformed):
    import traceback
    secret = 'PRIVATE_REVIEW_SENTINEL_9b95'
    rows = [r.model_dump(mode='json') for r in inputs()]
    if malformed == 'extra':
        rows[0]['unexpected_private_text'] = secret
    else:
        rows[0]['system'] = secret + '\ud800'
    store = p.build_preparation(inputs(), prepared(inputs()), identity())
    with pytest.raises(ValueError) as caught:
        if entry == 'partition':
            p.partition_inputs(rows)
        elif entry == 'build':
            p.build_preparation(rows, [], identity())
        else:
            p.require_start_data(store, rows, identity())
    assert str(caught.value) == 'invalid_row'
    assert secret not in ''.join(traceback.format_exception(caught.value))
    assert caught.value.__suppress_context__ is True
