"""Strict browser contracts and activation identity; no optional runtime imports."""
import copy,json,subprocess,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
ROOT=Path(__file__).resolve().parents[2]


def api():
    from modellab.fine_tuning import gpt2_contracts
    return gpt2_contracts


@pytest.mark.parametrize('name',['SourceInfo','ScanRequest','ScanReceipt','AdmissionRequest','AssetInfo','PrepareRequest','PreparationInfo','StartRequest','ContinueRequest','SavedReadRequest','SavedState','SavedStateInfo','CompareRequest','ComparisonInfo','JobInfo','ApprovalReceipt'])
def test_public_contract_examples_and_extra_field_rejection(name):
    c=api();data=c.contract_examples()[name];model=getattr(c,name)
    assert model.model_validate(data).model_dump(mode='json')==data
    with pytest.raises(ValueError):model.model_validate({**data,'path':'/private/model'})


@pytest.mark.parametrize('name,field,value',[
 ('ScanRequest','source_id','../model'),('ScanRequest','source_id','é'),('ScanRequest','source_id','a'*129),
 ('ScanRequest','expected_config_revision','A'*64),('ScanRequest','confirm_private',1),('ScanRequest','operation_id','not-a-uuid'),
 ('AdmissionRequest','expected_source_revision','x'*64),('AdmissionRequest','scan_id','/tmp/scan'),
 ('PrepareRequest','dataset_id','not-a-catalogue-id'),('CompareRequest','run_id','a'*13),
 ('StartRequest','steps',True),('StartRequest','steps',0),('StartRequest','steps',41),('StartRequest','steps','3'),
 ('StartRequest','seed',True),('StartRequest','seed',-1),('StartRequest','seed',2147483648),
 ('StartRequest','learning_rate',float('nan')),('StartRequest','learning_rate',float('inf')),('StartRequest','learning_rate',.02),
 ('CompareRequest','step',True),('CompareRequest','step',41),('CompareRequest','prompt','é'*129),
 ('ScanReceipt','expires_at','2026-02-30T00:00:00Z'),('SourceInfo','runtime_status','running'),
 ('AssetInfo','parameter_count',True),('AssetInfo','context_limit',65),('AssetInfo','licence_text','x'*4097),
 ('PreparationInfo','train_documents',0),('PreparationInfo','validation_targets',True),
 ('ComparisonInfo','zero_mean_loss',float('nan')),('ComparisonInfo','final_mean_loss',-1),
 ('JobInfo','status','published'),('ApprovalReceipt','schema_version',True),('ApprovalReceipt','maximum_start_steps',41),
])
def test_strict_bounds(name,field,value):
    c=api();data=copy.deepcopy(c.contract_examples()[name]);data[field]=value
    with pytest.raises(ValueError):getattr(c,name).model_validate(data)


def test_continue_never_accepts_new_goal_or_settings():
    c=api();sample=c.contract_examples()['ContinueRequest']
    for field in ('additional_steps','steps','seed','learning_rate','preparation_id','recipe'):
        with pytest.raises(ValueError):c.ContinueRequest.model_validate({**sample,field:1})


def test_scan_file_allowlist_counts_and_totals():
    c=api();sample=copy.deepcopy(c.contract_examples()['ScanReceipt'])
    for mutation in ('name','duplicate','bytes_bool','total','count'):
        data=copy.deepcopy(sample)
        if mutation=='name':data['files'][0]['name']='model.py'
        elif mutation=='duplicate':data['files'].append(data['files'][0].copy())
        elif mutation=='bytes_bool':data['files'][0]['bytes']=True
        elif mutation=='total':data['bundle_bytes']+=1
        else:data['files']*=12
        with pytest.raises(ValueError):c.ScanReceipt.model_validate(data)
    assert len(c.ScanReceipt.model_validate(sample).model_dump_json().encode())<=16384


def test_scan_preserves_config_permission_and_private_binding_without_source_access():
    c=api();data=c.contract_examples()['ScanReceipt']
    assert set(('config_revision','permission_revision','effective_private','policy_revision'))<=data.keys()
    # Consent-before-read and reauthorisation are Task 2's server-owned access seam.
    request=c.ScanRequest.model_validate(c.contract_examples()['ScanRequest'])
    assert request.confirm_private is False
    assert 'directory' not in request.model_dump()


def test_sample_and_comparison_pair_bounds():
    c=api();data=copy.deepcopy(c.contract_examples()['PreparationInfo'])
    data['sample']['ids']=[1]*65
    with pytest.raises(ValueError):c.PreparationInfo.model_validate(data)
    data=copy.deepcopy(c.contract_examples()['PreparationInfo']);data['sample']['labels']=[-1]
    with pytest.raises(ValueError):c.PreparationInfo.model_validate(data)
    data=copy.deepcopy(c.contract_examples()['ComparisonInfo']);data['final_next_tokens'][0]['id']=2
    with pytest.raises(ValueError):c.ComparisonInfo.model_validate(data)
    data=copy.deepcopy(c.contract_examples()['ComparisonInfo']);data['zero_next_tokens'][0]['probability']=1.01
    with pytest.raises(ValueError):c.ComparisonInfo.model_validate(data)
    data=copy.deepcopy(c.contract_examples()['ComparisonInfo']);data['generated_text']='invented'
    with pytest.raises(ValueError):c.ComparisonInfo.model_validate(data)


def test_approval_is_bounded_strict_and_identity_bound():
    c=api();sample=c.contract_examples()['ApprovalReceipt'];raw=json.dumps(sample).encode()
    expected={k:sample[k] for k in ('policy_sha256','worker_source_revision','runtime_revision','guard_policy_revision')}
    assert c.approval_matches(raw,shape_class='development',**expected)
    for bad in (None,b'{}',b'x'*16385,json.dumps({**sample,'surprise':True}).encode(),b'{"schema_version":1,"schema_version":1}'):
        assert not c.approval_matches(bad,shape_class='development',**expected)
    for key in expected:
        assert not c.approval_matches(raw,shape_class='development',**{**expected,key:'f'*64})
    wrong={**sample,'accepted_shape_classes':['development']}
    assert not c.approval_matches(json.dumps(wrong).encode(),shape_class='standard124m',**expected)
    assert not c.approval_matches(raw,shape_class='other',**expected)


def test_typescript_is_generated_from_server_models_and_fixtures():
    c=api();path=ROOT/'web/src/features/fineTuning/gpt2Types.ts'
    assert path.read_text()==c.render_typescript()


def test_contract_import_and_activation_never_import_optional_packages():
    code='''
import sys,importlib.abc
sys.path.insert(0,sys.argv[1])
class Forbid(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','numpy','transformers','tokenizers','peft','safetensors'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Forbid())
from modellab.fine_tuning import gpt2_contracts as c
assert not c.approval_matches(None,shape_class='development',policy_sha256='a'*64,worker_source_revision='b'*64,runtime_revision='c'*64,guard_policy_revision='d'*64)
assert not {'torch','numpy','transformers','tokenizers','peft','safetensors'} & sys.modules.keys()
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(ROOT/'server')],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_scan_file_metadata_uses_per_basename_limits():
    c=api()
    for name,limit in [('config.json',65536),('tokenizer_config.json',65536),('tokenizer.json',8388608),('merges.txt',4194304),('model.safetensors',497824776)]:
        with pytest.raises(ValueError):c.FileRecord.model_validate({'name':name,'bytes':limit+1,'sha256':'a'*64})


def test_saved_state_read_contract_is_bounded_and_exact():
    c=api()
    request=c.SavedReadRequest(expected_revision='a'*64)
    assert request.confirm_private is False
    for extra in ({'path':'/private/model'}, {'operation_id':'12345678-1234-4234-8234-123456789abc'},
                  {'confirm_private':1}, {'expected_revision':'A'*64}):
        with pytest.raises(ValueError):c.SavedReadRequest.model_validate({**request.model_dump(),**extra})
    base={'run_id':'0123456789ab','lineage_revision':'a'*64,'effective_private':True}
    states=[{'step':i,'revision':format(i,'064x')} for i in range(41)]
    assert len(c.SavedStateInfo.model_validate({**base,'states':states}).states)==41
    assert c.SavedStateInfo.model_validate({**base,'states':[]}).states==[]
    for rows in ([{'step':True,'revision':'b'*64}], states+[{'step':41,'revision':'b'*64}],
                 [states[1]], [states[0],states[0]], [states[0],states[2]],
                 [{**states[0],'path':'/tmp/save'}], [{'step':0,'revision':'A'*64}]):
        with pytest.raises(ValueError):c.SavedStateInfo.model_validate({**base,'states':rows})

@pytest.mark.parametrize('name',['SourceInfo','AssetInfo','PreparationInfo','ComparisonInfo'])
def test_explicit_isolated_acceptance_label_survives_public_receipts(name):
    c=api();value={**c.contract_examples()[name],'activation_mode':'isolated_acceptance'}
    result=getattr(c,name).model_validate(value)
    assert result.model_dump()['activation_mode']=='isolated_acceptance'
    with pytest.raises(ValueError):getattr(c,name).model_validate({**value,'activation_mode':'approved_by_test'})
