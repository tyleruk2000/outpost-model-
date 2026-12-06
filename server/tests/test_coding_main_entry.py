"""The normal app exposes disabled runner status without starting a helper."""

def test_main_app_has_disabled_runner_status_and_refuses_execution(lab):
    response = lab.client.get('/api/coding-runner/status', headers={'x-modellab-page': '1'})
    assert response.status_code == 200
    assert response.json() == {'enabled': False, 'reachable': False, 'cleanup_pending': False}
    assert response.headers['cache-control'] == 'no-store'
    assert lab.client.post('/api/coding-runner/control/run', json={}).status_code == 403
