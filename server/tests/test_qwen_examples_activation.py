"""The owner's switch for own-example Qwen preparation (off by default).

Preparation starts sandboxed processes, so the service exists only when the
switch is 1, the lab listens on loopback, the macOS sandbox and the optional
runtime are present, and the data folder is a disposable practice lab whose
acceptance intent matches the current sources. Otherwise it reports why.
"""
import platform
from types import SimpleNamespace

import pytest

from modellab.events import EventBus
from modellab.fine_tuning import qwen_activation as activation
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.fine_tuning.qwen_execution import issue_acceptance
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from test_qwen_examples_execution import identity

LOOPBACK = SimpleNamespace(bind='127.0.0.1', enabled=False)


def services(data):
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    return worker, ExamplesService(worker)


def codes(service):
    return [r['code'] for r in service.status()['reasons']]


def test_off_by_default_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv(activation.FLAG, raising=False)
    worker, examples = services(tmp_path)
    try:
        service = activation.open_service(tmp_path, worker, examples, network=LOOPBACK)
        assert service.jobs is None and service.switch is False
        assert service.status() == dict(switch=False, available=False, reasons=[activation.reason('switch_off')])
        assert list(tmp_path.iterdir()) == []
    finally:
        worker.shutdown(timeout=5)


def test_an_unknown_switch_value_refuses_to_start(tmp_path):
    worker, examples = services(tmp_path)
    try:
        with pytest.raises(ValueError):
            activation.open_service(tmp_path, worker, examples, network=LOOPBACK, flag='yes')
    finally:
        worker.shutdown(timeout=5)


def test_switch_on_in_an_ordinary_lab_says_why_it_is_unavailable(tmp_path):
    worker, examples = services(tmp_path)
    try:
        service = activation.open_service(tmp_path, worker, examples, network=SimpleNamespace(bind='0.0.0.0', enabled=True), flag='1')
        assert service.jobs is None and service.switch is True and service.status()['available'] is False
        assert {'not_loopback', 'acceptance_missing'} <= set(codes(service))
        assert not (tmp_path / 'qwen-prepare-work.lock').exists()
    finally:
        worker.shutdown(timeout=5)


@pytest.fixture
def practice_lab(tmp_path, monkeypatch):
    """An issued practice lab with the runtime checks stood in (no runtime needed)."""
    monkeypatch.setattr(activation, 'runtime_inventory', lambda: SimpleNamespace(revision='b' * 64))
    monkeypatch.setattr(activation, 'execution_identity', lambda runtime: identity())
    monkeypatch.setattr(activation.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(activation, 'SANDBOX_EXEC', type('P', (), {'is_file': lambda self: True})())
    acceptance = issue_acceptance(tmp_path, identity(), root_opt_in=True)
    data = acceptance.data_root
    acceptance.close()
    return data


def test_a_practice_lab_with_the_switch_on_has_the_job_service(practice_lab):
    worker, examples = services(practice_lab)
    service = activation.open_service(practice_lab, worker, examples, network=LOOPBACK, flag='1')
    try:
        assert service.jobs is not None and service.static_reasons == ()
        # No verified model copy in this lab yet: still unavailable, and it says so.
        assert service.status() == dict(switch=True, available=False, reasons=[activation.reason('model_missing')])
        assert service.active() == []
    finally:
        service.close()
        worker.shutdown(timeout=5)
    assert service.jobs is None and service.acceptance is None


def test_a_second_service_on_the_same_folder_is_refused_with_a_reason(practice_lab):
    worker, examples = services(practice_lab)
    first = activation.open_service(practice_lab, worker, examples, network=LOOPBACK, flag='1')
    try:
        second = activation.open_service(practice_lab, worker, examples, network=LOOPBACK, flag='1')
        assert second.jobs is None and codes(second) == ['folder_busy']
    finally:
        first.close()
        worker.shutdown(timeout=5)


def test_a_changed_checkout_refuses_the_old_practice_lab(practice_lab, monkeypatch):
    monkeypatch.setattr(activation, 'execution_identity', lambda runtime: {**identity(), 'source_revision': 'f' * 64})
    worker, examples = services(practice_lab)
    try:
        service = activation.open_service(practice_lab, worker, examples, network=LOOPBACK, flag='1')
        assert service.jobs is None and codes(service) == ['acceptance_changed']
    finally:
        worker.shutdown(timeout=5)


@pytest.mark.skipif(platform.system() == 'Darwin' and activation.SANDBOX_EXEC.is_file(),
                    reason='checks the unavailable state on a computer without the macOS sandbox')
def test_without_the_macos_sandbox_it_is_unavailable(tmp_path):
    worker, examples = services(tmp_path)
    try:
        service = activation.open_service(tmp_path, worker, examples, network=LOOPBACK, flag='1')
        assert 'unsupported_platform' in codes(service)
    finally:
        worker.shutdown(timeout=5)
