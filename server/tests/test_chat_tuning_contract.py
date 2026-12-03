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
    admission=c.contract_examples()['device_admission']
    with pytest.raises(ValidationError):
        c.DeviceStatus(device='cpu',status='ready',reason='Checked',resource_scope='sampled',
                       evidence_revision='a'*64,runtime_revision=c.RUNTIME_SHA256,guard_revision='a'*64)
    c.DeviceStatus(device='cpu',status='ready',reason='Checked',resource_scope='sampled',
                   evidence_revision='a'*64,runtime_revision=c.RUNTIME_SHA256,guard_revision='a'*64,
                   admission=admission)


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
