"""Check projection publication against an injected source authority."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from time import monotonic, sleep

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from modellab.errors import LabError, install_error_handler
from modellab.inspect.model_projections_jobs import ProjectionJobs
from modellab.inspect.model_projections_math import EmbeddingTable
from modellab.inspect.model_projections_records import (
    ExactSource, ObservedEmbedding, ReadyProjection, SavedSource, TokenPiece, TokeniserIdentity,
)
from modellab.inspect.model_projections_routes import router

base = "/api/model-projections"
run_id = "a" * 12
ticket_pattern = "a" * 32


class Provider:
    def __init__(self):
        self.reads = []
        self.checks = []
        self.stale = None
        self.shape_changed = None
        self.constant = False
        self.read_gate = None
        self.verify_gate = None
        self.inside = Event()

    def protect(self, sources):
        return nullcontext()

    def read(self, source: ExactSource, *, include_pieces, check_stop):
        self.reads.append((source, include_pieces))
        if self.read_gate:
            self.inside.set()
            assert self.read_gate.wait(3)
        check_stop()
        values = [[1, 1], [1, 1]] if self.constant else [[0, 1 + source.step], [2, 0]]
        if self.shape_changed == source.step:
            values = [[0, 1, 2], [3, 4, 5]]
        matrix = np.array(values, dtype="<f4")
        return ObservedEmbedding(
            SavedSource(run_id=source.run_id, step=source.step, revision=source.expected_revision,
                        format="snapshot" if source.step else "checkpoint"),
            TokeniserIdentity(id="c" * 12, type="char", sha256="d" * 64),
            EmbeddingTable(*matrix.shape, matrix.tobytes()),
            (TokenPiece(id=0, kind="unknown", text="�"), TokenPiece(id=1, kind="piece", text=" ")) if include_pieces else None,
            lambda confirm_private: None,
        )

    def verify(self, observed, *, confirm_private):
        self.checks.append((tuple(item.source for item in observed), confirm_private))
        if self.verify_gate:
            self.inside.set()
            assert self.verify_gate.wait(3)
        if self.stale is not None:
            error = LabError("checkpoint_changed", "Changed file in /private/physical/path.", "Private path.", 409)
            error.step = self.stale
            raise error


@pytest.fixture
def fixture():
    provider = Provider()
    jobs = ProjectionJobs(provider, ttl=2.0)
    app = FastAPI()
    install_error_handler(app)
    app.state.projection_jobs = jobs
    app.include_router(router)
    with TestClient(app) as client:
        yield provider, jobs, client
    jobs.shutdown()


def start(client, private=True):
    sources = [
        {"run_id": run_id, "step": step, "expected_revision": digit * 64, "confirm_private": private}
        for step, digit in [(2, "2"), (0, "1")]
    ]
    response = client.post(f"{base}/start", json={"sources": sources, "reference_step": 0})
    assert response.status_code == 202, response.text
    assert response.headers["cache-control"] == "no-store"
    return {"ticket": response.json()["ticket"], "confirm_private": private}


def wait_for(client, body):
    end = monotonic() + 3
    while monotonic() < end:
        response = client.post(f"{base}/status", json=body)
        assert response.headers["cache-control"] == "no-store"
        assert response.status_code == 200, response.text
        data = response.json()
        if data["phase"] in {"ready", "failed", "cancelled"}:
            return data
        sleep(0.01)
    pytest.fail("projection did not settle")


def test_every_ready_claim_rechecks_cohort_without_rereading_tables(fixture):
    provider, _, client = fixture
    body = start(client)
    result = wait_for(client, body)
    assert result["phase"] == "ready", result
    receipt = result["receipt"]
    assert [frame["source"]["step"] for frame in receipt["frames"]] == [0, 2]
    assert receipt["shape"] == [2, 2]
    assert [(source.step, pieces) for source, pieces in provider.reads] == [(0, True), (2, False)]
    previous_checks = len(provider.checks)
    verified = client.post(f"{base}/verify", json=body)
    assert verified.status_code == 200 and len(provider.checks) == previous_checks + 1
    token = client.post(f"{base}/token", json={**body, "token_id": 0, "steps": [2, 0]})
    assert token.status_code == 200 and len(provider.checks) == previous_checks + 3
    assert [frame["row"] for frame in token.json()["frames"]] == [[0, 3], [0, 1]]
    export = client.post(f"{base}/export", json=body)
    assert export.headers["content-disposition"].endswith('.json"')
    assert export.json() == receipt and len(provider.checks) == previous_checks + 5
    assert len(provider.reads) == 2
    assert all([item.step for item in cohort] == [0, 2] and private for cohort, private in provider.checks)


def test_a_stale_cached_claim_retires_evidence_and_hides_provider_path(fixture):
    provider, _, client = fixture
    body = start(client)
    assert wait_for(client, body)["phase"] == "ready"
    provider.stale = 2
    refused = client.post(f"{base}/verify", json=body)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "checkpoint_changed"
    assert "step 2" in refused.json()["error"]["message"].lower()
    assert refused.json()["error"]["step"] == 2
    assert "/private" not in refused.text and "Private path" not in refused.text
    assert client.post(f"{base}/status", json=body).status_code == 404


def test_consistent_fresh_confirmation_is_required_to_claim_private_evidence(fixture):
    provider, _, client = fixture
    body = start(client)
    assert wait_for(client, body)["phase"] == "ready"
    calls = len(provider.checks)
    refused = client.post(f"{base}/status", json={**body, "confirm_private": False})
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "private_training_data"
    assert len(provider.checks) == calls
    assert client.post(f"{base}/status", json=body).status_code == 404


def test_cancel_during_a_final_claim_returns_no_cached_bytes(fixture):
    provider, _, client = fixture
    body = start(client)
    assert wait_for(client, body)["phase"] == "ready"
    provider.verify_gate = Event()
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, f"{base}/export", json=body)
        assert provider.inside.wait(2)
        cancelled = client.post(f"{base}/cancel", json={"ticket": body["ticket"]})
        provider.verify_gate.set()
        assert cancelled.json()["phase"] == "cancelling"
        response = pending.result(3)
    assert response.status_code == 404 and "coordinates" not in response.text


def test_cancel_during_native_read_holds_slot_until_the_read_settles(fixture):
    provider, jobs, client = fixture
    provider.read_gate = Event()
    body = start(client)
    assert provider.inside.wait(2)
    cancelling = client.post(f"{base}/cancel", json={"ticket": body["ticket"]})
    assert cancelling.status_code == 200 and cancelling.json()["phase"] == "cancelling"
    assert jobs.occupied
    provider.read_gate.set()
    end = monotonic() + 2
    while jobs.occupied and monotonic() < end:
        sleep(0.01)
    assert not jobs.occupied and len(provider.reads) == 1
    settled = client.post(f"{base}/cancel", json={"ticket": body["ticket"]})
    assert settled.json()["phase"] == "cancelled"


def test_malformed_over_limit_and_unknown_ticket_responses_are_no_store(fixture):
    _, _, client = fixture
    for reply in (
        client.post(f"{base}/start", json={"sources": [], "reference_step": 0}),
        client.post(f"{base}/start", content=b"x" * 1025),
        client.post(f"{base}/status", json={"ticket": ticket_pattern, "confirm_private": False}),
    ):
        assert reply.status_code in {404, 413, 422} and reply.headers["cache-control"] == "no-store"

def test_native_shape_change_refuses_named_frame_before_cohort_work(fixture):
    provider, _, client = fixture
    provider.shape_changed = 2
    receipt = wait_for(client, start(client))
    assert receipt["phase"] == "failed"
    assert receipt["error"]["code"] == "projection_source_mismatch"
    assert receipt["error"]["step"] == 2 and provider.checks == []


def test_constant_frame_keeps_null_fraction_and_expires(fixture):
    provider, jobs, client = fixture
    provider.constant = True
    shorter = ProjectionJobs(provider, ttl=0.3)
    client.app.state.projection_jobs = shorter
    try:
        body = start(client)
        result = wait_for(client, body)
        assert result["phase"] == "ready"
        assert result["receipt"]["radius_3d"] == 0
        assert result["receipt"]["frames"][0]["spread_3d"]["fraction"] is None
        deadline = monotonic() + 2
        while monotonic() < deadline:
            expired = client.post(f"{base}/verify", json=body)
            if expired.status_code == 404:
                break
            sleep(0.05)
        assert expired.status_code == 404 and expired.json()["error"]["code"] == "projection_unavailable"
    finally:
        shorter.shutdown()
        client.app.state.projection_jobs = jobs



@pytest.mark.parametrize("reason", ["cancel", "expiry"])
def test_ready_response_encoding_holds_claim_and_checks_terminal_lifetime(fixture, monkeypatch, reason):
    _, jobs, client = fixture
    if reason == "expiry":
        jobs._ttl = 0.5
    body = start(client)
    assert wait_for(client, body)["phase"] == "ready"
    encode = ReadyProjection.model_dump_json
    entered, release = Event(), Event()

    def hold_after_encoding(self, *args, **kwargs):
        encoded = encode(self, *args, **kwargs)
        assert '"coordinates"' in encoded
        entered.set()
        assert release.wait(3)
        return encoded

    monkeypatch.setattr(ReadyProjection, "model_dump_json", hold_after_encoding)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, f"{base}/status", json=body)
        try:
            assert entered.wait(1), "ready status returned before occupied encoding"
            assert jobs.occupied
            blocked = client.post(f"{base}/token", json={**body, "token_id": 0, "steps": [0]})
            assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "projection_busy"
            if reason == "cancel":
                reply = client.post(f"{base}/cancel", json={"ticket": body["ticket"]})
                assert reply.json()["phase"] == "cancelling"
            else:
                sleep(0.55)
                assert jobs.occupied
        finally:
            release.set()
        rejected = pending.result(3)
    assert rejected.status_code == 404 and "coordinates" not in rejected.text
    assert not jobs.occupied
