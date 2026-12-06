"""The cheap tokeniser-only execution cannot be used silently for weights.

``checked_execution`` skips hashing the weights unless asked
(``weights=True``). It now records which mode it ran in as
``weights_verified``; the supervisor reads the pinned policy (named by the
launch plan's source revision) and refuses, before the durable launch marker,
an execution whose mode is missing or that did not verify the weights for a
job that reads them. Nothing is downloaded and no model is opened.
"""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from modellab.fine_tuning import qwen_process as process
from prerequisites import needs_macos_sandbox
from test_qwen_examples_supervision import admitted, service  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
from qwen_examples import supervision  # noqa: E402


@pytest.mark.parametrize('tokeniser_only, verified, allowed', [
    (True, False, True), (True, True, True), (False, True, True), (False, False, False)])
def test_a_job_that_reads_weights_needs_a_weights_verified_execution(tokeniser_only, verified, allowed):
    policy = {'tokeniser_only': tokeniser_only}
    execution = SimpleNamespace(weights_verified=verified)
    if allowed:
        supervision.require_weights_mode(policy, execution)
    else:
        with pytest.raises(ValueError, match='weights_not_verified'):
            supervision.require_weights_mode(policy, execution)


@pytest.mark.parametrize('value', [None, 1, 'yes', 'missing'])
def test_an_execution_without_a_recorded_mode_is_refused(value):
    execution = SimpleNamespace() if value == 'missing' else SimpleNamespace(weights_verified=value)
    for tokeniser_only in (True, False):
        with pytest.raises(ValueError):
            supervision.require_weights_mode({'tokeniser_only': tokeniser_only}, execution)


@needs_macos_sandbox
def test_supervisor_refuses_an_unrecorded_mode_before_the_marker(service, tmp_path, monkeypatch):  # noqa: F811
    with admitted(service, tmp_path, monkeypatch) as job:
        del job.execution.weights_verified
        with pytest.raises(ValueError):
            process.open_preparation(job.child, job.execution, job.files)
        native = job.child.native_owners[0]
        assert not job.child.launch_attempted and native.settled_without_launch()
        job.child.finish_without_launch()
        job.composite.finish('failed')
        assert job.composite.settled()
