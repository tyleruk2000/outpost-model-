"""Finishing an interrupted GPT-2 save: a read-only preview, then an explicit action
that completes only a publication the preview found durable (lab-hhq.17).

The journal mechanics are tested in test_gpt2_publication.py; here the service's
guards, with the publication functions replaced by recording doubles."""
from uuid import uuid4

import pytest

from test_gpt2_training import admitted_service  # noqa: F401
from modellab.errors import LabError
from modellab.fine_tuning import gpt2_contracts as c

OP = '12345678-1234-4234-8234-123456789abc'


@pytest.fixture
def started(admitted_service, monkeypatch):  # noqa: F811
    from modellab.fine_tuning import gpt2_publication
    service, info, _, _ = admitted_service
    run = service.start(c.StartRequest(preparation_id=info.preparation_id, preparation_revision=info.revision,
                                       operation_id=str(uuid4())))
    lineage = run.config['gpt2_product']['identity']['lineage_revision']
    calls = []
    state = {'value': dict(state='recoverable', step=3, operation_id=OP)}
    monkeypatch.setattr(gpt2_publication, 'publication_state',
                        lambda store, run, *, identity: (calls.append('state'), dict(state['value']))[1])
    def recover(store, run, *, operation_id, identity, check_stop):
        calls.append(('recover', operation_id)); check_stop()
        state['value'] = dict(state='none', step=None, operation_id=None)
    monkeypatch.setattr(gpt2_publication, 'recover_operation', recover)
    return service, run, lineage, calls, state


def test_preview_reads_only_and_explains_what_finishing_does(started):
    service, run, lineage, calls, _ = started
    preview = service.publication_preview(run.id, c.PublicationRequest(expected_revision=lineage))
    assert calls == ['state']
    assert preview.state == 'recoverable' and preview.step == 3 and preview.operation_id == OP
    assert preview.message == ('Saving step 3 was interrupted after its file and its record were written in full; '
                               'both check. Finishing adds step 3 to the run’s saved states. It removes nothing.')


def test_finish_completes_only_the_previewed_operation(started):
    service, run, lineage, calls, _ = started
    after = service.recover_publication(run.id, c.PublicationRecoveryRequest(
        expected_revision=lineage, operation_id=OP, step=3))
    assert ('recover', OP) in calls and after.state == 'none' and after.step is None


@pytest.mark.parametrize('change', ['step', 'operation', 'incomplete', 'lineage'])
def test_finish_refuses_when_the_preview_no_longer_holds(started, change):
    service, run, lineage, calls, state = started
    request = dict(expected_revision=lineage, operation_id=OP, step=3)
    if change == 'step': request['step'] = 2
    if change == 'operation': request['operation_id'] = str(uuid4())
    if change == 'incomplete': state['value'] = dict(state='incomplete', step=3, operation_id=OP)
    if change == 'lineage': request['expected_revision'] = 'f' * 64
    with pytest.raises(LabError):
        service.recover_publication(run.id, c.PublicationRecoveryRequest(**request))
    assert not any(isinstance(call, tuple) for call in calls)


def test_finish_refuses_while_the_run_trains(started):
    service, run, lineage, calls, _ = started
    service.worker._run_id = run.id
    try:
        preview = service.publication_preview(run.id, c.PublicationRequest(expected_revision=lineage))
        assert preview.state == 'running' and calls == []
        with pytest.raises(LabError):
            service.recover_publication(run.id, c.PublicationRecoveryRequest(expected_revision=lineage, operation_id=OP, step=3))
        assert calls == []
    finally:
        service.worker._run_id = 'other'


def test_private_run_needs_acknowledgement_for_preview_and_finish(started):
    service, run, lineage, calls, _ = started
    service.assets.private = True
    with pytest.raises(PermissionError):
        service.publication_preview(run.id, c.PublicationRequest(expected_revision=lineage))
    with pytest.raises(PermissionError):
        service.recover_publication(run.id, c.PublicationRecoveryRequest(expected_revision=lineage, operation_id=OP, step=3))
    assert calls == []
    assert service.publication_preview(run.id, c.PublicationRequest(expected_revision=lineage, confirm_private=True)).state == 'recoverable'


@pytest.mark.parametrize('value,needle', [
    (dict(state='none', step=None, operation_id=None), 'No save was interrupted'),
    (dict(state='incomplete', step=2, operation_id=OP), 'cannot finish it'),
    (dict(state='review', step=None, operation_id=None), 'does not change it'),
    (dict(state='busy', step=None, operation_id=None), 'being written now'),
])
def test_every_state_has_its_own_explanation(started, value, needle):
    service, run, lineage, _, state = started
    state['value'] = value
    preview = service.publication_preview(run.id, c.PublicationRequest(expected_revision=lineage))
    assert preview.state == value['state'] and needle in preview.message
