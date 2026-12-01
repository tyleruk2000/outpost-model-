"""Exact input frequency jobs keep capabilities and publication separate from the source reader."""
import time
from contextlib import contextmanager
from dataclasses import replace
from threading import Event, Thread

import numpy as np
import pytest

from modellab.errors import LabError
from modellab.inspect.checkpoint_inputs import SavedInputSource
from modellab.inspect.model_token_frequency_jobs import FrequencyJobs
from modellab.inspect.model_token_frequency_types import (
    FrequencyIdentity, FrequencySource, FrequencyStart, FrequencyTicket, VerifiedFrequencyInput,
)
from modellab.tokenisers.char import CharTokeniser

RUN = "a" * 12
REV = "b" * 64
START = FrequencyStart(source=FrequencySource(run_id=RUN, step=2, expected_revision=REV, confirm_private=True),
                       split="train", scope="exact")
IDENTITY = FrequencyIdentity(SavedInputSource(RUN, 2, REV, "snapshot"), "c" * 12, "d" * 64, "local",
                             "train", "e" * 64, "f" * 64, 4, "0" * 12, "1" * 64)


class Provider:
    """Use real frozen rules and immutable shaped arrays with controlled verification failures."""

    def __init__(self):
        self.identity = IDENTITY
        self.observations = 0
        self.chunk_reads = 0
        self.live = 0
        self.before = lambda _request, _check: None
        self.tokeniser = CharTokeniser(["b", "a", "x"])

    @contextmanager
    def admit(self):
        assert self.live == 0
        self.live += 1
        try:
            yield self.observe
        finally:
            self.live -= 1

    def observe(self, request, measure, *, check_stop):
        self.observations += 1
        check_stop()
        self.before(request, check_stop)
        check_stop()

        def chunks():
            self.chunk_reads += 1
            values = np.frombuffer(bytes.fromhex("0000020002000100"), dtype="<u2")
            yield values

        return measure(VerifiedFrequencyInput(self.identity, self.tokeniser, chunks))


@pytest.fixture
def provider():
    return Provider()


@pytest.fixture
def jobs(provider):
    service = FrequencyJobs(provider.admit)
    yield service
    assert service.shutdown()


def start(jobs, request=START):
    initial = jobs.start(request)
    assert initial.state == "running" and initial.phase == "verifying"
    assert initial.done is None and initial.total is None
    return FrequencyTicket(**request.model_dump(), token=initial.token)


def wait_for(jobs, ticket, state):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        status = jobs.status(ticket)
        if status.state != "running":
            assert status.state == state, status
            return status
        time.sleep(.002)
    pytest.fail("The frequency job did not settle.")


def test_full_source_checks_before_count_claim_and_cache_reuse(jobs, provider):
    ticket = start(jobs)
    ready = wait_for(jobs, ticket, "ready")
    assert set(ready.model_dump(exclude_none=True)) == {"token", "state"}
    assert provider.observations == 1 and provider.chunk_reads == 1

    result = jobs.result(ticket)
    assert provider.observations == 2 and provider.chunk_reads == 1
    assert result.source == IDENTITY.source
    assert result.input.ids_sha256 == IDENTITY.ids_sha256 and result.scope == "exact"
    assert result.observed_ids == 4 and result.counts == (1, 1, 2, 0)
    assert result.vocabulary.pieces == ("�", "b", "a", "x")
    assert result.vocabulary.unknown_id == 0
    with pytest.raises(LabError) as consumed:
        jobs.result(ticket)
    assert consumed.value.code == "token_frequency_job_unavailable"

    repeated = start(jobs)
    wait_for(jobs, repeated, "ready")
    assert provider.observations == 3 and provider.chunk_reads == 1
    assert jobs.result(repeated) == result
    assert provider.observations == 4 and provider.chunk_reads == 1


def test_a_changed_protected_split_cannot_publish_labels_or_reuse_its_old_counts(jobs, provider):
    ticket = start(jobs)
    wait_for(jobs, ticket, "ready")
    provider.identity = replace(provider.identity, ids_sha256="2" * 64)
    with pytest.raises(LabError) as stale:
        jobs.result(ticket)
    assert stale.value.code == "input_evidence_mismatch"
    assert provider.observations == 2 and provider.chunk_reads == 1

    same_request = start(jobs)
    wait_for(jobs, same_request, "ready")
    assert provider.chunk_reads == 2


def test_refuses_changed_privacy_before_a_claim_and_sanitises_unavailable_sources(jobs, provider):
    ticket = start(jobs)
    wait_for(jobs, ticket, "ready")
    def refused(_request, _check):
        raise LabError("private_training_data", "Raw private source /owner/secret.txt", status=403)
    provider.before = refused
    with pytest.raises(LabError) as failure:
        jobs.result(ticket)
    assert failure.value.status == 403 and failure.value.code == "private_training_data"
    assert "secret.txt" not in failure.value.message

    def vanished(_request, _check):
        raise LabError("source_changed", "Raw file /owner/secret.txt", status=409)
    provider.before = vanished
    failed = wait_for(jobs, start(jobs), "failed")
    assert failed.error is not None and failed.error.code == "source_changed"
    assert "secret.txt" not in failed.model_dump_json()
    assert not any(name in failed.model_dump(exclude_none=True) for name in ("counts", "pieces", "vocabulary"))


@pytest.mark.parametrize(("code", "status", "public_code", "public_status"), [
    ("dataset_metadata_too_large", 413, "dataset_metadata_too_large", 413),
    ("dataset_unreadable", 409, "dataset_unreadable", 409),
    ("dataset_metadata_changed", 409, "dataset_metadata_changed", 409),
    ("checkpoint_too_large", 413, "checkpoint_too_large", 413),
    ("unexpected_provider_failure", 418, "token_frequency_failed", 503),
])
def test_claim_and_worker_problem_replace_raw_reader_messages_and_hints(jobs, provider, code, status, public_code, public_status):
    ticket = start(jobs)
    wait_for(jobs, ticket, "ready")

    def refuse(_request, _check):
        raise LabError(code, "Private notebook at /owner/private.txt", "Restore /owner/private.txt", status=status)

    provider.before = refuse
    with pytest.raises(LabError) as claimed:
        jobs.result(ticket)
    error = claimed.value
    assert (error.code, error.status) == (public_code, public_status)
    assert "private" not in (error.message + error.hint).lower()
    failed = wait_for(jobs, start(jobs), "failed")
    assert failed.error is not None
    assert (failed.error.code, failed.error.message, failed.error.hint) == (public_code, error.message, error.hint)


def test_wrong_scope_split_or_consent_is_an_unavailable_ticket(jobs):
    ticket = start(jobs)
    wait_for(jobs, ticket, "ready")
    for wrong in [
        ticket.model_copy(update={"split": "val"}),
        ticket.model_copy(update={"token": "x" * 32}),
        ticket.model_copy(update={"source": ticket.source.model_copy(update={"confirm_private": False})}),
    ]:
        for endpoint in (jobs.status, jobs.cancel, jobs.result):
            with pytest.raises(LabError) as failure:
                endpoint(wrong)
            assert failure.value.code == "token_frequency_job_unavailable"


@pytest.mark.parametrize("phase", ["count", "claim"])
def test_cancel_prevents_publication_and_keeps_the_slot_until_old_work_stops(jobs, provider, phase):
    entered, release = Event(), Event()
    def pause(_request, check_stop):
        entered.set()
        assert release.wait(3)
        check_stop()

    failures = []
    if phase == "count":
        provider.before = pause
        ticket = start(jobs)
        worker = None
    else:
        ticket = start(jobs)
        wait_for(jobs, ticket, "ready")
        provider.before = pause
        def claim():
            try:
                jobs.result(ticket)
            except LabError as error:
                failures.append(error.code)
        worker = Thread(target=claim)
        worker.start()

    try:
        assert entered.wait(3)
        assert jobs.cancel(ticket).state == "cancelled"
        assert jobs.occupied
        with pytest.raises(LabError) as busy:
            jobs.start(START)
        assert busy.value.code == "token_frequency_busy"
    finally:
        release.set()
    if worker is not None:
        worker.join(3)
        assert failures == ["token_frequency_job_unavailable"]
    deadline = time.monotonic() + 3
    while jobs.occupied and time.monotonic() < deadline:
        time.sleep(.002)
    assert not jobs.occupied and provider.live == 0


def test_completed_cache_expires_and_reset_clears_a_verified_number(provider):
    jobs = FrequencyJobs(provider.admit, ttl=.06)
    try:
        first = start(jobs)
        wait_for(jobs, first, "ready")
        jobs.result(first)
        time.sleep(.09)
        second = start(jobs)
        wait_for(jobs, second, "ready")
        jobs.result(second)
        assert provider.chunk_reads == 2
        assert jobs.revoke_all()
        third = start(jobs)
        wait_for(jobs, third, "ready")
        assert provider.chunk_reads == 3
    finally:
        assert jobs.shutdown()


def test_worker_deadline_is_exposed_as_failure_and_releases_admission(provider):
    def slow(_request, check_stop):
        time.sleep(.03)
        check_stop()
    provider.before = slow
    jobs = FrequencyJobs(provider.admit, deadline=.01)
    try:
        status = wait_for(jobs, start(jobs), "failed")
        assert status.error is not None and status.error.code == "token_frequency_timeout"
        assert provider.live == 0 and not jobs.occupied
    finally:
        assert jobs.shutdown()
