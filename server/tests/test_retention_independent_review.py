"""Independent adversarial review of archived older-full extension."""
import json
from time import monotonic
import pytest
import torch
from modellab.errors import LabError
from modellab.training.retention import continuation as retention_continuation, retire as retention_retire
from modellab.training.retention.staging import Stage
from test_retention_preview import managed_root
from test_retention_full import stopped_with_older_full, approve_full, retire_with_worker_guard
from test_runs_api import start, wait_for_status
from test_training_lesson import assert_tensors_equal, saved_weights


def fail_tokeniser(root, config):
    info = root / 'tokenisers' / config['tokeniser_id'] / 'info.json'
    record = json.loads(info.read_bytes())
    record['status'] = 'failed'
    info.write_text(json.dumps(record))


@pytest.mark.parametrize('override_check', [False, True])
@pytest.mark.parametrize('placement', ['local', 'named'])
def test_forged_proof_must_not_authorise_full_retirement(managed_root, tmp_path, monkeypatch, placement, override_check):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, config, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            fail_tokeniser(managed_root, config)
            with pytest.raises(LabError):
                retention_continuation.verify(managed_root, newest)
            class ForgedSubclass(retention_continuation.ContinuationProof):
                def check(self):
                    return None
            proof_type = ForgedSubclass if override_check else retention_continuation.ContinuationProof
            forged = proof_type(newest, '0' * 64, newest.step + 1, monotonic() + 60, lambda: None)
            approval = approve_full(worker, local, old, newest)
            try:
                retire_with_worker_guard(worker, approval, forged)
            except LabError:
                pass
            assert (owner / 'checkpoints/step_2.pt').exists(), 'Caller-constructed proof deleted the older full despite genuine verifier refusing'


@pytest.mark.parametrize('placement', ['local', 'named'])
def test_changed_proof_inputs_during_unlink_authority_preserve_old_bytes(managed_root, tmp_path, monkeypatch, placement):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, config, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            original_remove = Stage.remove
            original_owner_check = retention_retire._check_source_owner
            state = {'unlink': False, 'changed': False}
            def remove(self, *args, **kwargs):
                state['unlink'] = True
                return original_remove(self, *args, **kwargs)
            def owner_check(*args, **kwargs):
                result = original_owner_check(*args, **kwargs)
                if state['unlink'] and not state['changed']:
                    fail_tokeniser(managed_root, config)
                    state['changed'] = True
                return result
            monkeypatch.setattr(Stage, 'remove', remove)
            monkeypatch.setattr(retention_retire, '_check_source_owner', owner_check)
            try:
                retire_with_worker_guard(worker, approval, proof)
            except LabError:
                pass
            assert state['changed']
            with pytest.raises(LabError):
                proof.check()
            assert list(owner.glob('.retire-*/weights')) or (owner / 'checkpoints/step_2.pt').exists(), 'Full checkpoint unlinked after native proof inputs became invalid during authority check'


@pytest.mark.parametrize('placement', ['local', 'named'])
def test_actual_continue_after_retirement_matches_native_control(managed_root, tmp_path, monkeypatch, placement):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, config, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            assert retire_with_worker_guard(worker, approval, proof) == old.version[2]
        assert not (owner / 'checkpoints/step_2.pt').exists()
        control_id = start(lab, config)['id']
        wait_for_status(lab.client, control_id, 'finished')
        response = lab.client.post(f'/api/runs/{old.run_id}/continue', json={'step': newest.step})
        assert response.is_success, response.text
        wait_for_status(lab.client, old.run_id, 'finished')
        control, resumed = (saved_weights(lab, run, 6) for run in (control_id, old.run_id))
        assert_tensors_equal(control['model'], resumed['model'])
        assert torch.equal(control['batch_rng'], resumed['batch_rng'])
        assert torch.equal(control['cpu_rng'], resumed['cpu_rng'])
        assert control['optimiser']['param_groups'] == resumed['optimiser']['param_groups']
        assert control['optimiser']['state'].keys() == resumed['optimiser']['state'].keys()
        for key, row in control['optimiser']['state'].items():
            assert_tensors_equal(row, resumed['optimiser']['state'][key])
