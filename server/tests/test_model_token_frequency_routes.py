"""The exact frequency routes require bounded source-bound request bodies."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_model_token_frequency_jobs import START, Provider, wait_for

from modellab.errors import install_error_handler
from modellab.inspect.model_token_frequency_jobs import FrequencyJobs
from modellab.inspect.model_token_frequency_routes import router
from modellab.inspect.model_token_frequency_types import FrequencyTicket

API = "/api/model-token-frequencies"


def test_start_poll_and_claim_keep_the_capability_out_of_the_url():
    app = FastAPI()
    install_error_handler(app)
    service = FrequencyJobs(Provider().admit)
    app.state.token_frequency_jobs = service
    app.include_router(router)
    client = TestClient(app)
    try:
        body = START.model_dump()
        initial = client.post(f"{API}/start", json=body)
        assert initial.status_code == 202, initial.text
        assert initial.headers["cache-control"] == "no-store"
        progress = initial.json()
        assert set(progress) == {"token", "state", "phase"}
        ticket = {**body, "token": progress["token"]}
        wait_for(service, FrequencyTicket.model_validate(ticket), "ready")
        status = client.post(f"{API}/status", json=ticket)
        assert status.status_code == 200
        assert status.headers["cache-control"] == "no-store"
        assert set(status.json()) == {"token", "state"}
        wrong = client.post(f"{API}/result", json={**ticket, "scope": "sample"})
        assert wrong.status_code == 422 and wrong.headers["cache-control"] == "no-store"
        result = client.post(f"{API}/result", json=ticket)
        assert result.status_code == 200, result.text
        assert result.headers["cache-control"] == "no-store"
        assert result.json()["counts"] == [1, 1, 2, 0]
        unavailable = client.post(f"{API}/result", json=ticket)
        assert unavailable.status_code == 404 and unavailable.headers["cache-control"] == "no-store"
    finally:
        assert service.shutdown()
