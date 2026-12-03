"""Router honours existing host/origin/auth fences and never starts on GET."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from test_gpt2_assets import service, request
from test_gpt2_jobs import lease_factory


@pytest.fixture
def client(tmp_path):
    from modellab.fine_tuning.gpt2_routes import router
    from modellab.fine_tuning.gpt2_jobs import JobService
    from modellab.hosts import TrustedHostMiddleware
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    app = FastAPI()
    app.state.gpt2_assets, app.state.gpt2_jobs = assets, jobs
    app.include_router(router)
    app.add_middleware(TrustedHostMiddleware, allowed=['testserver'])
    with TestClient(app) as client:
        yield client, assets, jobs
    jobs.close(); assets.close()


def test_catalogue_is_passive_and_strict_requests_are_no_store(client):
    client, assets, jobs = client
    assert client.get('/api/fine-tuning/gpt2/sources').status_code == 200
    assert jobs.active() == [] and not assets._scans
    response = client.post('/api/fine-tuning/gpt2/scan', json={**request(assets).model_dump(), 'path':'/private/other'})
    assert response.status_code == 422
    assert response.headers['cache-control'] == 'no-store'


@pytest.mark.parametrize('headers,status', [({'host':'evil.example'},400), ({'origin':'https://evil.example'},403)])
def test_host_and_origin_denied_before_work(client, headers, status):
    client, assets, jobs = client
    response = client.post('/api/fine-tuning/gpt2/scan', json=request(assets).model_dump(), headers=headers)
    assert response.status_code == status
    assert not assets._scans and not jobs.active()


def test_permission_denial_does_not_echo_paths(client):
    from modellab.fine_tuning.gpt2_assets import Permission
    client, assets, _ = client
    req = request(assets)
    assets.permission = lambda _: Permission(False, 'a'*64, False)
    response = client.post('/api/fine-tuning/gpt2/scan', json=req.model_dump())
    assert response.status_code == 403
    assert response.headers['cache-control'] == 'no-store'
    assert '/private/' not in response.text


def test_existing_access_middleware_denies_unauthenticated_remote_action(tmp_path):
    from modellab.fine_tuning.gpt2_routes import router
    from modellab.access import Access, AccessMiddleware
    assets, _, _, _ = service(tmp_path)
    access_dir = tmp_path / 'auth'; access_dir.mkdir(mode=0o700)
    app = FastAPI(); app.state.gpt2_assets = assets
    app.include_router(router)
    app.add_middleware(AccessMiddleware, access=Access(access_dir), binding=None)
    with TestClient(app, client=('192.0.2.5', 12345)) as browser:
        response = browser.post('/api/fine-tuning/gpt2/scan', json=request(assets).model_dump())
    assert response.status_code == 401
    assert not assets._scans


def test_prepare_route_is_explicit_strict_and_no_store(client):
    from modellab.fine_tuning import gpt2_contracts as c
    from test_gpt2_jobs import preparation_provider
    browser,_,jobs=client;jobs.preparations=preparation_provider()
    body=c.contract_examples()['PrepareRequest']
    response=browser.post('/api/fine-tuning/gpt2/prepare',json={**body,'path':'/private/model'})
    assert response.status_code==422 and not jobs.active()
    response=browser.post('/api/fine-tuning/gpt2/prepare',json=body)
    assert response.status_code==200 and response.json()['kind']=='prepare'
    assert response.headers['cache-control']=='no-store'


def test_compare_route_requires_explicit_bounded_post(client):
    from modellab.fine_tuning import gpt2_contracts as c
    from test_gpt2_comparison_jobs import Provider
    browser,_,jobs=client;jobs.comparisons=Provider()
    body=c.contract_examples()['CompareRequest']
    refused=browser.post('/api/fine-tuning/gpt2/compare',json={**body,'path':'/private/model'})
    assert refused.status_code==422 and refused.headers['cache-control']=='no-store'
    response=browser.post('/api/fine-tuning/gpt2/compare',json=body)
    assert response.status_code==200 and response.json()['kind']=='compare'
    assert response.headers['cache-control']=='no-store'
