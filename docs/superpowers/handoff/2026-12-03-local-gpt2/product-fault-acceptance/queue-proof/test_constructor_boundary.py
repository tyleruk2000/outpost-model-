import importlib.util
import inspect
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('queue_proof_v2', Path(__file__).with_name('remaining_proof.py'))
proof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proof)


def test_observer_is_the_actual_segment_constructor_import(monkeypatch):
    from modellab.fine_tuning.gpt2_training import Gpt2Training
    from modellab.fine_tuning import gpt2_assets

    target = proof.constructor_target()
    assert target is gpt2_assets
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('No constructor permitted')
    monkeypatch.setattr(target, 'construct_owned', forbidden)
    seen = []
    class StopBeforeWork(Exception):
        pass
    def recheck():
        # The actual method has executed its local import, but no storage,
        # scheduler, runtime or model work has been entered.
        seen.append(inspect.currentframe().f_back.f_locals['construct_owned'])
        raise StopBeforeWork
    attempt = Gpt2Training.__new__(Gpt2Training)
    attempt.recheck = recheck
    with pytest.raises(StopBeforeWork):
        attempt._segment()
    assert seen == [forbidden]
    assert calls == []


def test_missing_constructor_refuses_at_preflight(monkeypatch):
    from modellab.fine_tuning import gpt2_assets
    monkeypatch.setattr(gpt2_assets, 'construct_owned', None)
    with pytest.raises(ValueError, match='Actual constructor boundary unavailable'):
        proof.constructor_target()
