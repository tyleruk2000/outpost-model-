"""Tests use authored DTO examples, never label them measured inference."""
import copy
import pytest
from modellab.tuning import chat_lesson_contract as c

def results_module():
    from modellab.tuning import chat_results
    return chat_results

def test_format_and_citation_membership_do_not_pass_unsupported_claim():
    r=results_module()
    row=next(x for x in c.load_fixture().rows if x.split=='final')
    scores=r.literal_scores('The moon is cheese [1].',row)
    assert scores.fact_supported=='unreviewed'
    assert scores.citation_support=='unreviewed'
    assert scores.abstention=='unreviewed'

def test_reopened_arms_use_same_exact_input():
    r=results_module()
    example=copy.deepcopy(c.contract_examples()['comparison'])
    example['cases'][0]['tuned_input']['input_ids'][0]=12
    with pytest.raises(ValueError):r.checked_comparison(example)

def test_partial_timeout_and_unavailable_are_preserved():
    r=results_module()
    for status,text in [('incomplete','Partial words'),('timeout','Partial words'),('unavailable',None)]:
        arm=r.failed_arm(status,'Bound reached.',text)
        assert arm.status==status and arm.reply==text and arm.scores is None

def test_heldout_cases_never_enter_optimiser():
    r=results_module()
    rows=r.heldout_rows()
    assert [x.split for x in rows]==['validation']*2+['final']*4
    assert not set(x.id for x in rows)&set(x.id for x in c.load_fixture().rows if x.split=='train')

def test_receipt_digest_checked_not_trusted():
    r=results_module()
    value=copy.deepcopy(c.contract_examples()['comparison'])
    with pytest.raises(ValueError,match='receipt'):r.checked_comparison(value)

@pytest.mark.parametrize('loss',[float('nan'),float('inf'),-1.0])
def test_nonfinite_or_negative_loss_refused(loss):
    r=results_module()
    value=copy.deepcopy(c.contract_examples()['comparison']);value['cases'][0]['base']['loss']=loss
    with pytest.raises(ValueError):r.checked_comparison(value)

def test_evaluator_source_lock_detects_reused_supervisor_change(tmp_path,monkeypatch):
    from modellab.tuning import chat_evaluation as e
    import shutil
    for name in e.LOCK_MEMBERS | {e.LOCK_PATH}:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(e.ROOT/name,path)
    monkeypatch.setattr(e,'ROOT',tmp_path)
    e.verified_evaluator_sources()
    (tmp_path/'server/modellab/tuning/chat_process.py').write_text('changed')
    with pytest.raises(ValueError,match='source'):e.verified_evaluator_sources()

def test_atomic_comparison_refuses_changed_identity_and_duplicate(tmp_path):
    r=results_module()
    value=copy.deepcopy(c.contract_examples()['comparison']);value.pop('receipt_revision')
    value['receipt_revision']=c.digest(value)
    envelope=r.make_envelope(value,{'test_evidence':'schema illustration'})
    def changed():raise ValueError('checkpoint changed')
    with pytest.raises(ValueError,match='checkpoint changed'):r.publish_comparison(tmp_path,envelope,changed)
    assert not (tmp_path/'comparison.json').exists()
    r.publish_comparison(tmp_path,envelope,lambda:None)
    with pytest.raises(FileExistsError):r.publish_comparison(tmp_path,envelope,lambda:None)
    result=r.read_comparison(tmp_path,value['run_id'],c.RunIdentity.model_validate(value['identity']),value['checkpoint_revision'])
    assert result.result.receipt_revision==value['receipt_revision']
    with pytest.raises(ValueError):r.read_comparison(tmp_path,value['run_id'],c.RunIdentity.model_validate(value['identity']),'f'*64)

def report_fixture():
    from modellab.tuning import chat_evaluation as e
    example=c.contract_examples()['comparison'];row=example['cases'][0]
    identity=c.RunIdentity.model_validate(example['identity'])
    report=dict(arm='base',identity=identity.model_dump(mode='json'),checkpoint_revision='a'*64,evaluator_revision='b'*64,
        cases=[dict(id=row['id'],split=row['split'],input=row['base_input'],loss=None,
            generation=dict(status='incomplete',reply='Actual partial',generated_ids=[100],stop_token_id=None,reason='cap'))])
    return e,identity,report

@pytest.mark.parametrize('mutation',['duplicate','input','checkpoint','source','nonfinite','stop'])
def test_changed_or_duplicated_arm_evidence_refused(mutation):
    e,identity,report=report_fixture()
    if mutation=='duplicate':report['cases']*=2
    if mutation=='input':report['cases'][0]['input']['input_ids'][0]=1
    if mutation=='checkpoint':report['checkpoint_revision']='c'*64
    if mutation=='source':report['evaluator_revision']='c'*64
    if mutation=='nonfinite':report['cases'][0]['loss']={'nll_sum':float('nan'),'valid_labels':2,'target_observation':{}}
    if mutation=='stop':report['cases'][0]['generation']['generated_ids']=[c.EOS,1]
    with pytest.raises(ValueError):e.validate_report(report,identity,'a'*64,'b'*64,'base')

def test_partial_timeout_keeps_raw_reply_and_completed_loss():
    e,identity,report=report_fixture();item=report['cases'][0]
    item['loss']={'nll_sum':6.0,'valid_labels':2}
    observed,arm=e.observed_arm(item,results_module().heldout_rows()[0],'timeout')
    assert observed is not None and arm.status=='timeout' and arm.reply=='Actual partial'
    assert arm.loss==3.0 and arm.valid_labels==2 and arm.scores is None

def test_read_rejects_nonregular_file_and_oversized_file(tmp_path):
    r=results_module();example=c.contract_examples()['comparison'];identity=c.RunIdentity.model_validate(example['identity'])
    outside=tmp_path/'outside';outside.write_text('{}');(tmp_path/'comparison.json').symlink_to(outside)
    with pytest.raises(OSError):r.read_comparison(tmp_path,example['run_id'],identity,example['checkpoint_revision'])
    (tmp_path/'comparison.json').unlink();(tmp_path/'comparison.json').write_bytes(b' '* (c.MAX_RECEIPT_BYTES+1))
    with pytest.raises(ValueError,match='bound'):r.read_comparison(tmp_path,example['run_id'],identity,example['checkpoint_revision'])

def test_passive_dependency_binding_refuses_changed_runtime():
    from modellab.tuning import chat_evaluation as e
    with pytest.raises(ValueError,match='dependencies'):
        e.check_dependencies({'source_revision':'a'*64},{'source_revision':'b'*64})

def test_raw_reply_and_published_reply_must_match():
    from modellab.tuning import chat_evaluation as e
    value=copy.deepcopy(c.contract_examples()['comparison'])
    with pytest.raises(ValueError,match='raw'):
        e.check_raw_comparison(c.Comparison.model_validate(value),{'base':None,'tuned':None},{'base':'unavailable','tuned':'unavailable'})

def test_replacement_after_evaluation_withholds_publication(tmp_path,monkeypatch):
    from modellab.tuning import chat_evaluation as e
    r=results_module();value=copy.deepcopy(c.contract_examples()['comparison']);value.pop('receipt_revision');value['receipt_revision']=c.digest(value)
    class Saved:
        replaced=False
        def recheck(self):
            if self.replaced:raise ValueError('checkpoint replaced after evaluation')
    class Receipt:
        def recheck(self,callback=lambda:None):callback()
    saved=Saved();receipt=Receipt();identity=c.RunIdentity.model_validate(value['identity'])
    monkeypatch.setattr(e,'checked_identity',lambda *args:identity)
    monkeypatch.setattr(e,'dependency_fingerprint',lambda *args:{'test':'same'})
    envelope=r.make_envelope(value,{'dependencies':{'test':'same'},'evaluator_revision':e.verified_evaluator_sources(),'checkpoint_revision':value['checkpoint_revision']})
    saved.revision=value['checkpoint_revision']
    e.recheck_comparison_inputs(receipt,saved,envelope)
    saved.replaced=True
    with pytest.raises(ValueError,match='replaced'):
        r.publish_comparison(tmp_path,envelope,lambda:e.recheck_comparison_inputs(receipt,saved,envelope))
    assert not (tmp_path/'comparison.json').exists()

def test_evaluator_native_cache_is_owned_without_ambient_environment(tmp_path,monkeypatch):
    from modellab.tuning import chat_evaluation as e
    monkeypatch.setenv('SECRET_TOKEN','must not cross')
    env=e.evaluation_environment(tmp_path)
    assert env['CFFIXED_USER_HOME']==str(tmp_path/'cache')
    assert 'SECRET_TOKEN' not in env and env['PYTORCH_ENABLE_MPS_FALLBACK']=='0'

def test_supervisor_output_cap_preserves_failure_without_weakening_identity_refusal():
    from modellab.tuning import chat_evaluation as e
    assert e.operational_failure(ValueError('native stderr bound'))=='unavailable'
    assert e.operational_failure(TimeoutError('deadline'))=='timeout'
    with pytest.raises(ValueError,match='identity'):
        e.operational_failure(ValueError('actual evaluator open identity mismatch'))

def test_saved_evidence_availability_does_not_hide_failed_arm():
    from modellab.tuning.chat_comparison_status import comparison_status
    r=results_module();value=copy.deepcopy(c.contract_examples()['comparison']);value.pop('receipt_revision');value['receipt_revision']=c.digest(value)
    envelope=r.make_envelope(value,{'failures':{'base':'unavailable','tuned':None}})
    assert comparison_status(envelope)==('incomplete','The base arm ended unavailable; inspect the retained observations.')
    envelope=r.make_envelope(value,{'failures':{'base':None,'tuned':None}})
    assert comparison_status(envelope)==('complete',None)
    value['cases'][0]['base'].update(status='incomplete',reason='Generation cap reached.')
    value.pop('receipt_revision');value['receipt_revision']=c.digest(value)
    envelope=r.make_envelope(value,{'failures':{'base':None,'tuned':None}})
    assert comparison_status(envelope)[0]=='incomplete'

@pytest.mark.parametrize('reply',[
    'One sentence. Another unfinished sentence',
    'One sentence. !!!',
    'One sentence. Another sentence.',
    'One sentence. [1] unfinished',
    'One sentence. [1] !!!',
    'One sentence.\nAnother fragment',
    '!!!', '[1].', '',
])
def test_one_sentence_covers_whole_meaningful_reply(reply):
    row=results_module().heldout_rows()[0]
    scores=results_module().literal_scores(reply,row)
    assert scores.one_sentence=='fail'
    assert scores.fact_supported==scores.citation_support==scores.abstention=='unreviewed'

@pytest.mark.parametrize('reply',[
    'One sentence.', 'One sentence [1].', 'One sentence. [1]',
    'One sentence. [1] [2]', 'One sentence!', 'One sentence? [1]',
    'Alder station has six crates. [1]', 'Alder station has six crates [1].',
    "The colour of Hazel's tent is not mentioned in the passage.",
    'The Aspen key is stored inside the blue box, so you should look there.',
    'Pine camp has two radios. [1]', 'Larch station has four pumps [1].',
])
def test_one_sentence_accepts_declared_citation_placements_and_retained_replies(reply):
    row=results_module().heldout_rows()[0]
    scores=results_module().literal_scores(reply,row)
    assert scores.one_sentence=='pass'
    assert scores.fact_supported==scores.citation_support==scores.abstention=='unreviewed'
    markers=__import__('re').findall(r'\[([^\[\]\n]+)\]',reply)
    assert scores.citation_membership==('pass' if markers and all(m in {p.marker for p in row.passages} for m in markers) else 'fail')
