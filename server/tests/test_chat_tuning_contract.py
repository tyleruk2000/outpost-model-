"""Public lesson contracts reject ambiguous targets and mutable identities."""
import copy
import importlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError


def contract():
    return importlib.import_module('modellab.tuning.chat_lesson_contract')


def test_contract_strict_public_fixture():
    c = contract()
    fixture = c.load_fixture()
    assert [len(fixture.rows_for(s)) for s in ('train', 'validation', 'final')] == [4, 2, 4]
    assert c.fixture_digest() == c.FIXTURE_SHA256
    assert fixture.rows_for('train')[1].messages()[1]['content'] == '[1] The Élan shelf is in Birch room.\nWhere is the Élan shelf?'
    raw = fixture.model_dump()
    raw['rows'][0]['url'] = 'https://example.com'
    with pytest.raises(ValidationError):
        c.LessonFixture.model_validate(raw)


def test_contract_refuses_split_leak():
    c = contract()
    raw = c.load_fixture().model_dump()
    raw['rows'][4]['family'] = raw['rows'][0]['family']
    with pytest.raises(ValidationError, match='family'):
        c.LessonFixture.model_validate(raw)
    raw = c.load_fixture().model_dump()
    raw['rows'][4]['id'] = raw['rows'][0]['id']
    with pytest.raises(ValidationError, match='duplicate'):
        c.LessonFixture.model_validate(raw)


@pytest.mark.parametrize('value', ['../private', 'https://host', 'UPPER', 'x' * 80])
def test_case_ids_are_bounded_labels(value):
    c = contract()
    raw = c.load_fixture().rows[0].model_dump()
    raw['id'] = value
    with pytest.raises(ValidationError):
        c.AuthoredRow.model_validate(raw)


def test_train_inbox_excludes_validation_and_final():
    c = contract()
    inbox = c.training_messages()
    assert len(inbox) == 4
    assert {row['id'] for row in inbox} == {r.id for r in c.load_fixture().rows_for('train')}
    assert all(set(row) == {'id', 'family', 'messages'} for row in inbox)
    assert all(r.split == 'train' for r in c.setup_fixture().rows)


def test_strict_actions_reject_coercion_paths_and_unapproved_options():
    c = contract()
    c.PrepareRequest(asset_revision='a' * 64)
    c.StartRequest(preparation_revision='b' * 64, device='cpu')
    for cls, data in [(c.PrepareRequest, {'asset_revision': 'A' * 64}),
                      (c.StartRequest, {'preparation_revision': 'b' * 64, 'device': 'cuda'}),
                      (c.DownloadRequest, {'acknowledge': 1}),
                      (c.LocalAssetRequest, {'path': '/tmp/model'})]:
        with pytest.raises(ValidationError):
            cls.model_validate(data)


def test_prepared_labels_have_exact_causal_positions_and_real_answer():
    c = contract()
    raw = c.contract_examples()['prepared_row']
    row = c.PreparedRow.model_validate(raw)
    assert row.labels == (-100, -100, 42, 151645)
    for change in ({'labels': [-100, 3, 42, 151645]},
                   {'labels': [-100, -100, -100, 151645]},
                   {'input_ids': [1, 2, 41, 151645]},
                   {'pieces': ['x']}, {'assistant_start': 0}):
        bad = {**raw, **change}
        with pytest.raises(ValidationError):
            c.PreparedRow.model_validate(bad)


def test_setup_does_not_promote_historical_device_evidence():
    c = contract()
    setup = c.default_setup()
    assert all(d.status == 'unavailable' for d in setup.devices)
    assert setup.training_tools == 'unavailable'
    assert setup.assets.status == 'missing'
    assert all(r.split == 'train' for r in setup.fixture.rows)
    assert 'private/tmp' not in setup.model_dump_json()


def test_contract_examples_validate_and_reject_nonfinite_evidence():
    c = contract()
    examples = c.contract_examples()
    c.Preparation.model_validate(examples['preparation'])
    c.RunIdentity.model_validate(examples['identity'])
    c.Checkpoint.model_validate(examples['checkpoint'])
    c.Comparison.model_validate(examples['comparison'])
    bad = copy.deepcopy(examples['comparison'])
    bad['cases'][0]['base']['loss'] = float('nan')
    with pytest.raises(ValidationError):
        c.Comparison.model_validate(bad)
    bad = copy.deepcopy(examples['comparison'])
    bad['cases'][0]['base']['status'] = 'timeout'
    with pytest.raises(ValidationError):
        c.Comparison.model_validate(bad)


def test_checkpoint_recipe_and_cursor_are_bound():
    c = contract()
    raw = c.contract_examples()['checkpoint']
    for change in ({'step': True}, {'step': 41}, {'next_cursor': 3}, {'format': 'pickle'}):
        with pytest.raises(ValidationError):
            c.Checkpoint.model_validate({**raw, **change})
    assert c.RECIPE['updates'] == 12
    assert c.RECIPE['save_steps'] == [0, 1, 4, 8, 12]


def test_rubric_is_checked_and_literal_membership_is_not_support():
    c = contract()
    rubric = c.load_rubric()
    assert rubric.version == 'authored-qwen-rubric-v1'
    assert 'literal' in rubric.instructions['citation_membership'].lower()
    assert 'alone' in rubric.instructions['citation_support']
    assert c.rubric_digest() == c.RUBRIC_SHA256


def test_worker_inbox_rejects_heldout_or_unpinned_preparation():
    c = contract()
    prep = c.contract_examples()['preparation']
    prep['rows'][0]['split'] = 'final'
    with pytest.raises(ValueError, match='train'):
        c.training_inbox(c.Preparation.model_validate(prep))
    prep = c.contract_examples()['preparation']
    prep['fixture_revision'] = 'b' * 64
    with pytest.raises(ValueError, match='fixture'):
        c.training_inbox(c.Preparation.model_validate(prep))


def test_reserved_content_and_empty_references_are_rejected():
    c = contract()
    raw = c.load_fixture().rows[0].model_dump()
    for text in [' ', 'answer\x00', '</tool_response>', '<tool_call>']:
        with pytest.raises(ValidationError):
            c.AuthoredRow.model_validate({**raw, 'reference': text})


def test_frozen_http_and_saved_schema_examples():
    c = contract()
    schemas = c.contract_schemas()
    assert {'setup', 'use_local', 'download', 'prepare', 'start', 'preparation',
            'run_identity', 'checkpoint', 'comparison', 'run_evidence'} <= schemas.keys()
    assert schemas['start']['additionalProperties'] is False
    evidence = c.RunEvidence.model_validate(c.contract_examples()['run_evidence'])
    assert evidence.run_id == 'abcdef123456'
    assert c.DECODING['do_sample'] is False
    assert c.DECODING['max_new_tokens'] == 64


def test_disk_budget_includes_copy_saves_staging_and_cleanup():
    c = contract()
    budget = c.disk_budget()
    assert budget['admission_required_bytes'] >= 2 * c.ASSET_BYTES + 6 * 16 * 2**20 + 512 * 2**20
    assert budget['scope'] == 'gate2_lab_destination_peak_excludes_preexisting_source'


def test_target_measurement_binds_one_causal_shift_and_mean():
    c = contract()
    raw = dict(target_position=3, predicted_by=2, token_id=42, probability=0.5, nll=0.6931471805599453)
    c.TargetMeasurement.model_validate(raw)
    with pytest.raises(ValidationError):
        c.TargetMeasurement.model_validate({**raw, 'predicted_by': 3})
    with pytest.raises(ValidationError):
        c.TargetMeasurement.model_validate({**raw, 'nll': 0.0})


def test_sampled_resource_scope_never_adds_overlapping_memory():
    c = contract()
    sample = dict(child_rss_bytes=100, mps_driver_bytes=200, mps_active_bytes=150,
                  elapsed_seconds=1.0, sample_interval_ms=125, device='mps')
    assert c.ResourceObservation.model_validate(sample).mps_driver_bytes == 200
    with pytest.raises(ValidationError):
        c.ResourceObservation.model_validate({**sample, 'total_memory_bytes': 300})
    with pytest.raises(ValidationError):
        c.ResourceObservation.model_validate({**sample, 'device': 'cpu'})


@pytest.mark.parametrize('token', [151643, 151644, 151657, 151668, 151669, 151935])
def test_review_mask_refuses_control_or_unassigned_answer(token):
    c = contract(); row = c.contract_examples()['prepared_row']
    row['input_ids'][2] = row['labels'][2] = token
    with pytest.raises(ValidationError):
        c.PreparedRow.model_validate(row)


def test_review_spans_bind_reference_terminator_and_passage():
    c = contract(); row = c.contract_examples()['prepared_row']
    for position, source in [(2, 'padding'), (3, 'reference')]:
        bad = copy.deepcopy(row); bad['spans'][position]['intersections'][0]['source'] = source
        with pytest.raises(ValidationError): c.PreparedRow.model_validate(bad)
    with pytest.raises(ValidationError):
        c.SourceSpan(role='user', source='passage', start=0, end=2)
    a = c.SourceSpan(role='user', source='passage', passage_marker='1', start=0, end=2,token_start=0,token_end=2)
    b = c.SourceSpan(role='user', source='passage', passage_marker='2', start=0, end=2,token_start=0,token_end=2)
    assert a != b


def test_review_order_and_known_identity_cannot_drift():
    c = contract(); rows=[]
    for r in c.load_fixture().rows_for('train'):
        row=copy.deepcopy(c.contract_examples()['prepared_row']); row['id']=r.id; rows.append(row)
    prep=c.contract_examples()['preparation']; prep['rows']=rows
    assert [r.id for r in c.training_inbox(c.Preparation.model_validate(prep))] == [r.id for r in c.load_fixture().rows_for('train')]
    prep['rows'].reverse()
    with pytest.raises(ValueError): c.training_inbox(c.Preparation.model_validate(prep))
    with pytest.raises(ValidationError): c.AssetStatus(status='ready', asset_revision='0'*64)
    for key in ['asset_revision','train_order_revision','split_revision']:
        with pytest.raises(ValidationError):
            c.RunIdentity.model_validate({**c.contract_examples()['identity'],key:'0'*64})
    c.PrepareRequest(asset_revision='0'*64)  # Stale request reaches the mismatch handler.


def test_review_comparison_cases_and_evaluated_policy_are_bound():
    c=contract(); raw=c.contract_examples()['comparison']; c.Comparison.model_validate(raw)
    for cases in [[], [{**raw['cases'][0], 'id':'cedar-sensor', 'split':'final'}],
                  [{**raw['cases'][0], 'id':'unknown', 'split':'final'}]]:
        with pytest.raises(ValidationError): c.Comparison.model_validate({**raw,'cases':cases})
    for key,value in [('final_step',8),('decoding_revision','0'*64),('evaluated_runtime_revision','0'*64)]:
        with pytest.raises(ValidationError): c.Comparison.model_validate({**raw,key:value})
    changed=copy.deepcopy(raw); changed['cases'][0]['tuned_input']['ids_revision']='0'*64
    with pytest.raises(ValidationError): c.Comparison.model_validate(changed)
    c.ComparisonResponse.model_validate(c.contract_examples()['comparison_pending'])
    c.ComparisonResponse.model_validate(c.contract_examples()['comparison_available'])


def test_review_missing_scores_loss_have_explicit_reasons():
    c=contract(); raw=c.contract_examples()['comparison']['cases'][0]['base']
    with pytest.raises(ValidationError): c.ReplyArm.model_validate({**raw,'scores':None})
    with pytest.raises(ValidationError): c.ReplyArm.model_validate({**raw,'loss':None})


def test_review_capture_owned_by_step_one_row_device_and_target():
    c=contract(); example=c.contract_examples()['step_evidence']; c.StepEvidence.model_validate(example)
    for step in [0,4,8,12]:
        changed=copy.deepcopy(example); changed['checkpoint']['step']=step; changed['checkpoint']['next_cursor']=step
        if step==0: changed['checkpoint']['optimiser']='empty'
        with pytest.raises(ValidationError): c.StepEvidence.model_validate(changed)
    for key,value in [('parameter','arbitrary'),('indices',[-1,-2]),('optimiser_step',12)]:
        changed=copy.deepcopy(example); changed['checkpoint']['capture'][key]=value
        with pytest.raises(ValidationError): c.StepEvidence.model_validate(changed)
    changed=copy.deepcopy(example); changed['row']['id']='juniper-tag'
    with pytest.raises(ValidationError): c.StepEvidence.model_validate(changed)
    changed=copy.deepcopy(example); changed['resources']['device']='mps'
    with pytest.raises(ValidationError): c.StepEvidence.model_validate(changed)
    changed=copy.deepcopy(example); changed['checkpoint']['capture']['target_token_id']=43
    with pytest.raises(ValidationError): c.StepEvidence.model_validate(changed)


def test_review_admission_and_success_response_examples():
    c=contract(); examples=c.contract_examples()
    c.DownloadStarted.model_validate(examples['download_started'])
    c.AssetStatus.model_validate(examples['local_verified'])
    admitted=c.DeviceAdmission.model_validate(examples['device_admission'])
    for key,value in [('system','Linux'),('machine','x86_64'),('guard_policy_revision','0'*64),('runtime_revision','0'*64)]:
        with pytest.raises(ValidationError): c.DeviceAdmission.model_validate({**examples['device_admission'],key:value})
    with pytest.raises(ValueError): c.verify_admission(admitted, current_session_revision='0'*64, current_profile_revision=admitted.profile_revision)
    c.verify_admission(admitted,current_session_revision=admitted.session_revision,current_profile_revision=admitted.profile_revision)


def test_review_byte_offsets_and_control_provenance_are_checked():
    c=contract(); raw=c.contract_examples()['prepared_row']
    bad=copy.deepcopy(raw); bad['spans'][2]['intersections'][0]['end']=8192
    with pytest.raises(ValidationError): c.PreparedRow.model_validate(bad)
    bad=copy.deepcopy(raw); bad['input_ids'][0]=151644
    with pytest.raises(ValidationError): c.PreparedRow.model_validate(bad)


def test_review_capture_before_odds_match_own_target_measurement():
    c=contract(); raw=c.contract_examples()['step_evidence']
    raw['checkpoint']['capture']['probability_before']=0.9
    with pytest.raises(ValidationError): c.StepEvidence.model_validate(raw)


def test_review_observed_input_contains_hash_checked_bytes_and_ids():
    c=contract(); raw=c.contract_examples()['comparison']['cases'][0]['base_input']
    assert len(raw['input_ids']) > 0
    with pytest.raises(ValidationError):
        c.ObservedInput.model_validate({**raw,'rendered_prompt':'different prompt'})
    with pytest.raises(ValidationError):
        c.ObservedInput.model_validate({**raw,'input_ids':[44]})


def test_review_closing_piece_and_available_device_receipt_are_exact():
    c=contract(); raw=c.contract_examples()['prepared_row']; raw['pieces'][-1]='not a closing marker'
    with pytest.raises(ValidationError): c.PreparedRow.model_validate(raw)
    check=c.contract_examples()['device_check']
    with pytest.raises(ValidationError):
        c.DeviceStatus(device='cpu',status='ready',reason='Checked',resource_scope='sampled',
                       evidence_revision='a'*64,runtime_revision=c.RUNTIME_SHA256,guard_revision='a'*64)
    c.DeviceStatus(device='cpu',status='ready',reason='Checked',resource_scope='sampled',
                   evidence_revision='a'*64,runtime_revision=c.RUNTIME_SHA256,guard_revision='a'*64,
                   check=check)


def test_fix2_mixed_pine_and_full_stop_tokens_keep_every_byte():
    c=contract()
    # Real Qwen Larch token41509 is ' Pine'; token624 is '.\n'.
    pine=c.TokenSources.model_validate(dict(byte_length=5, intersections=[
        dict(role='wrapper',source='template',start=169,end=170,token_start=0,token_end=1),
        dict(role='user',source='passage',passage_marker='2',start=0,end=4,token_start=1,token_end=5)]))
    assert [(p.source,p.start,p.end) for p in pine.intersections] == [('template',169,170),('passage',0,4)]
    dot=c.TokenSources.model_validate(dict(byte_length=2,intersections=[
        dict(role='user',source='passage',passage_marker='2',start=27,end=28,token_start=0,token_end=1),
        dict(role='wrapper',source='template',start=198,end=199,token_start=1,token_end=2)]))
    assert dot.intersections[0].source == 'passage'
    prompt=c.load_case_input('larch-citation')['rendered_prompt'].encode()
    passage=b'Pine station has nine pumps.'
    def reconstruct(token):
        return b''.join((prompt if p.source=='template' else passage)[p.start:p.end] for p in token.intersections)
    assert reconstruct(pine) == b' Pine'
    assert reconstruct(dot) == b'.\n'
    bad=pine.model_dump(); bad['intersections']=bad['intersections'][1:]
    with pytest.raises(ValidationError): c.TokenSources.model_validate(bad)


def test_fix2_successful_preparation_requires_pinned_base_and_fixture():
    c=contract()
    for key in ['asset_revision','fixture_revision']:
        bad=c.contract_examples()['preparation'];bad[key]='0'*64
        with pytest.raises(ValidationError): c.Preparation.model_validate(bad)
    c.PrepareRequest(asset_revision='0'*64)


def test_fix2_same_wrong_real_prompt_in_both_arms_is_not_this_case():
    c=contract(); raw=c.contract_examples()['comparison']
    alder=copy.deepcopy(raw['cases'][0]['base_input'])
    raw['cases'][-1]['base_input']=alder;raw['cases'][-1]['tuned_input']=copy.deepcopy(alder)
    with pytest.raises(ValidationError): c.Comparison.model_validate(raw)
    expected=c.load_case_input('larch-citation')
    assert 'Pine station' in expected['rendered_prompt']
    assert 'Larch station' in expected['rendered_prompt']


@pytest.mark.parametrize('step',[4,8,12])
def test_fix2_later_checkpoint_loss_does_not_require_coordinate(step):
    c=contract(); raw=c.contract_examples()['step_evidence']
    raw['checkpoint'].update(step=step,next_cursor=step,capture=None,capture_unavailable_reason='Coordinate captured only at step one.')
    raw['row']['id']='juniper-tag'
    c.StepEvidence.model_validate(raw)
    raw['row']['id']='cedar-sensor'
    with pytest.raises(ValidationError): c.StepEvidence.model_validate(raw)


def checked_device():
    c=contract()
    return c.contract_examples()['device_check']


def native_observation():
    c=contract()
    opened=json.loads((Path(__file__).parent/'fixtures/chat_tuning_native_open.json').read_text())
    return dict(run_id='abcdef123456', identity=c.contract_examples()['identity'],
                observation_revision='a'*64, source_revision='b'*64, **opened)


def test_device_check_is_historical_queue_eligibility_not_live_admission():
    c=contract(); raw=checked_device(); checked=c.DeviceCheck.model_validate(raw)
    assert checked.scope == 'queue-eligibility-only'
    with pytest.raises(ValidationError): c.DeviceAdmission.model_validate(raw)
    with pytest.raises(ValidationError): c.DeviceCheck.model_validate(c.contract_examples()['device_admission'])
    ready=dict(device='cpu',status='ready',reason='Checked for starting',resource_scope='Sampled',
               evidence_revision=checked.evidence_revision,runtime_revision=checked.runtime_revision,
               guard_revision=checked.profile_revision,check=raw)
    c.DeviceStatus.model_validate(ready)
    for key,value in [('device','mps'),('evidence_revision','b'*64),('guard_revision','b'*64),
                      ('status','unavailable'),('check',None)]:
        with pytest.raises(ValidationError): c.DeviceStatus.model_validate({**ready,key:value})
    with pytest.raises(ValidationError):
        c.DeviceStatus.model_validate({**ready,'admission':c.contract_examples()['device_admission']})


@pytest.mark.parametrize('key,value',[
    ('runtime_revision','b'*64),('guard_policy_revision','b'*64),('asset_revision','b'*64),
    ('hardware','Apple M3'),('system','Linux'),('model_opened',True),('training_performed',True),
    ('inference_available',True),('guard_boundary_verified',False),('parent_backstop_verified',False),
    ('resource_checks_verified',False),('native_device_verified',False),('app_instance_revision',''),
    ('source_revision',''),('probe_revision',''),('numerical_history_revision',''),('dtype','bfloat16'),
    ('observed_device','mps'),('probe_result',float('nan')),('probe_result',float('inf')),
    ('guard_boundary_verified',1),('model_opened',0),
])
def test_device_check_refuses_unverified_or_unsupported_claims(key,value):
    c=contract()
    with pytest.raises(ValidationError): c.DeviceCheck.model_validate({**checked_device(),key:value})


def test_check_request_and_schema_are_bounded():
    c=contract()
    c.DeviceCheckRequest(asset_revision=c.ASSET_REVISION,device='cpu')
    for bad in [dict(asset_revision=c.ASSET_REVISION,device='cuda'),
                dict(asset_revision=c.ASSET_REVISION,device='cpu',path='/tmp/model')]:
        with pytest.raises(ValidationError): c.DeviceCheckRequest.model_validate(bad)
    assert {'device_check','device_check_request','native_open_observation'} <= c.contract_schemas().keys()


def test_actual_native_open_maps_without_renaming_or_inventing_inventory():
    c=contract(); raw=native_observation(); obj=c.NativeOpenObservation.model_validate(raw)
    assert obj.model_dump(mode='json') == raw
    assert obj.inventory.unique_live_elements < obj.inventory.live_named_elements_including_alias
    assert obj.adapter_inventory.trainable_tensors == len(obj.adapter_inventory.named_shapes)
    evidence=c.contract_examples()['run_evidence']
    evidence.update(model_observation=raw,model_observation_unavailable_reason=None)
    c.RunEvidence.model_validate(evidence)
    for key,value in [('run_id','123456abcdef'),('identity',{**raw['identity'],'device':'mps'})]:
        bad={**raw,key:value}
        with pytest.raises(ValidationError):
            c.RunEvidence.model_validate({**evidence,'model_observation':bad})


@pytest.mark.parametrize('part,key,value',[
    ('inventory','unique_live_elements',True),('inventory','unique_live_elements',2**63),
    ('inventory','stored_dtype_elements',{'unknown':1}),('inventory','tied_live_object_and_storage',False),
    ('inventory','stored_tensor_count',1),('inventory','tied_live_names',['lm_head.weight']),
    ('adapter_inventory','device','mps'),('adapter_inventory','dtype','bfloat16'),
    ('adapter_inventory','trainable_elements',1),('adapter_inventory','named_shapes',{}),
])
def test_native_observation_rejects_wrong_types_shapes_and_inconsistent_inventory(part,key,value):
    c=contract(); raw=native_observation();raw[part][key]=value
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)


def test_native_alias_offsets_and_named_shapes_are_checked():
    c=contract(); raw=native_observation()
    aliases=raw['inventory']['stored_tied_aliases']
    aliases['lm_head.weight']['data_offsets']=[311164928,0]
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)
    raw=native_observation();raw['adapter_inventory']['named_shapes'][c.CAPTURE_PARAMETER]=[1024,8]
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)
    raw=native_observation();raw['adapter_inventory']['named_shapes']['extra']= [1,1]
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)


def test_optional_read_measurements_require_explicit_absence_reasons():
    c=contract(); raw=c.contract_examples()['checkpoint']
    old=c.Checkpoint.model_validate(raw)
    assert old.file_bytes is None and old.file_bytes_unavailable_reason
    c.Checkpoint.model_validate({**raw,'file_bytes':1024,'file_bytes_unavailable_reason':None})
    for extra in [dict(file_bytes=1024),dict(file_bytes=None,file_bytes_unavailable_reason=None),
                  dict(file_bytes=True,file_bytes_unavailable_reason=None),
                  dict(file_bytes=2**30,file_bytes_unavailable_reason=None)]:
        with pytest.raises(ValidationError): c.Checkpoint.model_validate({**raw,**extra})
    evidence=c.contract_examples()['run_evidence']
    assert c.RunEvidence.model_validate(evidence).model_observation_unavailable_reason
    with pytest.raises(ValidationError):
        c.RunEvidence.model_validate({**evidence,'model_observation_unavailable_reason':None})
    with pytest.raises(ValidationError):
        c.RunEvidence.model_validate({**evidence,'model_observation':native_observation()})


def test_preparation_serialisation_is_byte_identical_to_pre_amendment():
    import hashlib
    c=contract(); obj=c.Preparation.model_validate(c.contract_examples()['preparation'])
    assert hashlib.sha256(obj.model_dump_json().encode()).hexdigest() == 'd8e3e9e2c227b2db9bb0c1c24d733cff49fa79e6d3c0ea6ae3241ea0386fd521'
    assert c.digest(obj.model_dump(mode='json')) == 'b1de232b9389bccce32892effc836dc8896aeac43dffe5a5d6363362873bd304'


def test_accepted_actual_preparation_keeps_its_canonical_digest():
    c=contract()
    raw=json.loads((Path(__file__).parent/'fixtures/chat_tuning_accepted_preparation.json').read_text())
    prepared=c.Preparation.model_validate(raw)
    body=prepared.model_dump(mode='json'); body.pop('preparation_revision')
    assert prepared.preparation_revision == '4f266e8c698c47871093b8ca2abd8f95b00e543f94aa7a7756aa0c235baf56e8'
    assert c.digest(body) == prepared.preparation_revision


def test_device_check_requires_separate_helper_source_identity():
    c=contract(); raw=checked_device()
    assert len(raw['probe_revision']) == 64
    del raw['probe_revision']
    with pytest.raises(ValidationError): c.DeviceCheck.model_validate(raw)


@pytest.mark.parametrize('part,key,value',[
    ('inventory','layers',28.0),('inventory','query_heads',16.0),
])
def test_native_fixed_dimensions_do_not_coerce_float_literals(part,key,value):
    c=contract(); raw=native_observation(); raw[part][key]=value
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)


def test_native_stored_shape_literals_require_integers():
    c=contract(); raw=native_observation()
    raw['inventory']['stored_tied_aliases']['lm_head.weight']['shape']=[151936.0,1024]
    with pytest.raises(ValidationError): c.NativeOpenObservation.model_validate(raw)


def test_review1_historical_object_cannot_pass_live_admission_verifier():
    c=contract(); check=c.DeviceCheck.model_validate(checked_device())
    with pytest.raises(ValueError, match='live DeviceAdmission'):
        c.verify_admission(check,current_session_revision=check.session_revision,
                           current_profile_revision=check.profile_revision)
    live=c.DeviceAdmission.model_validate(c.contract_examples()['device_admission'])
    c.verify_admission(live,current_session_revision=live.session_revision,current_profile_revision=live.profile_revision)
    for session,profile in [('b'*64,live.profile_revision),(live.session_revision,'b'*64)]:
        with pytest.raises(ValueError,match='stale'):
            c.verify_admission(live,current_session_revision=session,current_profile_revision=profile)


def setup_with_checked_cpu():
    c=contract(); raw=c.default_setup().model_dump(mode='json'); check=checked_device()
    raw.update(assets=c.contract_examples()['local_verified'],training_tools='ready')
    raw['devices'][0].update(status='ready',reason='Checked for starting',check=check,
        evidence_revision=check['evidence_revision'],runtime_revision=check['runtime_revision'],
        guard_revision=check['profile_revision'])
    return raw


@pytest.mark.parametrize('asset_status',['missing','candidate','invalid'])
def test_review1_setup_queue_eligibility_requires_ready_assets(asset_status):
    c=contract(); raw=setup_with_checked_cpu()
    raw['assets'].update(status=asset_status,asset_revision=None)
    with pytest.raises(ValidationError,match='ready assets and tools'):
        c.Setup.model_validate(raw)


def test_review1_setup_requires_tools_but_allows_mixed_device_status():
    c=contract(); raw=setup_with_checked_cpu()
    result=c.Setup.model_validate(raw)
    assert [d.status for d in result.devices] == ['ready','unavailable']
    raw['training_tools']='unavailable'
    with pytest.raises(ValidationError,match='ready assets and tools'):
        c.Setup.model_validate(raw)
    c.Setup.model_validate(c.default_setup().model_dump(mode='json'))


def test_review1_inventory_totals_must_contain_the_tied_weight_and_stored_aliases():
    c=contract(); raw=native_observation()
    raw['inventory'].update(unique_live_elements=1,live_named_elements_including_alias=155582465,
        stored_dtype_elements={'BF16':155582465},unique_live_tensors=1,stored_tensor_count=2)
    with pytest.raises(ValidationError,match='inventory payload'):
        c.NativeOpenObservation.model_validate(raw)


def test_review1_alias_offsets_are_bounded_by_tensor_payload_not_asset_bundle():
    c=contract(); raw=native_observation()
    raw['inventory']['stored_tied_aliases']['model.embed_tokens.weight']['data_offsets']=[
        c.ASSET_BYTES-311164928,c.ASSET_BYTES]
    with pytest.raises(ValidationError,match='inventory payload'):
        c.NativeOpenObservation.model_validate(raw)
