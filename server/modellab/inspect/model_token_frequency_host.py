"""Bind exact counts to the saved GPT inputs and the shared protected reader."""
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from weakref import WeakSet

from modellab.datasets import encoded, input_evidence
from modellab.inspect import checkpoint
from modellab.inspect.model_targets import open_verified_input
from modellab.inspect.model_token_frequency_jobs import FrequencyJobs
from modellab.inspect.model_token_frequency_types import FrequencyIdentity, VerifiedFrequencyInput
from modellab.kinds import registry

_jobs_lock = Lock()
_jobs: WeakSet[FrequencyJobs] = WeakSet()


def _forget_run(run_id: str) -> None:
    with _jobs_lock:
        services = tuple(_jobs)
    for jobs in services:
        jobs.revoke_run(run_id)


registry.on_forget(_forget_run)


def make_frequency_jobs(data_dir: Path) -> FrequencyJobs:
    """Use the same admission and immutable saved splits as input inspection."""
    def selection(pinned):
        return checkpoint.Source(pinned.run_id, checkpoint.StateRequest(
            step=pinned.step, expected_revision=pinned.expected_revision,
            confirm_private=pinned.confirm_private, format=pinned.format,
        ))

    @contextmanager
    def admit():
        with checkpoint.input_admission() as observe_inputs:
            def observe(request, measure, *, check_stop):
                pinned, split = request.source, request.split
                source = selection(pinned)

                def inspect(inputs):
                    expected, frozen = inputs.split(split), inputs.tokeniser
                    identity = FrequencyIdentity(
                        inputs.source, inputs.dataset_id, inputs.dataset_fingerprint, inputs.location_id,
                        split, expected.text_sha256, expected.ids_sha256, expected.tokens, frozen.id, frozen.sha256,
                    )
                    with open_verified_input(data_dir, inputs, split, confirm_private=pinned.confirm_private,
                                             check_stop=check_stop, exact_dataset=True) as (reader, check_evidence):
                        def chunks():
                            return reader.verified_chunks(encoded.SPLIT_NAMES[split], input_evidence.CHUNK_IDS, check_stop)

                        answer = measure(VerifiedFrequencyInput(identity, frozen.tokeniser, chunks))
                    return answer, check_evidence

                check_stop()
                answer, check_evidence = observe_inputs(data_dir, source, inspect)
                # verify the prepared and token file receipts after the saved model recheck
                check_evidence()
                check_stop()
                return answer

            yield observe

    jobs = FrequencyJobs(admit, protect=lambda request: checkpoint.reserve_source(data_dir, selection(request.source)))
    with _jobs_lock:
        _jobs.add(jobs)
    return jobs
