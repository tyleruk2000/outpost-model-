"""Dedicated product admission and existing Continue route remain strict and passive."""
from types import SimpleNamespace
from uuid import uuid4


def test_existing_continue_uses_strict_product_contract(lab,monkeypatch):
    from test_gpt2_training import config
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    calls=[]
    service=SimpleNamespace(continue_run=lambda run_id,body:(calls.append(body),run)[1])
    lab.app.state.gpt2_runs=service
    body=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4()))
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=body)
    assert response.status_code==200 and len(calls)==1
    assert response.headers['cache-control']=='no-store'
    response=lab.client.post(f'/api/runs/{run.id}/continue',json={**body,'step':0})
    assert response.status_code==422 and len(calls)==1
    assert response.headers['cache-control']=='no-store'


def test_dedicated_start_missing_service_is_bounded_and_no_store():
    from modellab.fine_tuning.gpt2_run_routes import router
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app=FastAPI();app.include_router(router)
    response=TestClient(app).post('/api/fine-tuning/gpt2/runs',json=dict(preparation_id='a'*32,preparation_revision='b'*64,operation_id=str(uuid4())))
    assert response.status_code==503
    assert response.headers['cache-control']=='no-store'


import pytest


@pytest.mark.parametrize('endpoint',['losses','trained-on'])
def test_generic_learning_views_refuse_product_descendant(lab,endpoint):
    from test_gpt2_training import config
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    response=lab.client.get(f'/api/runs/{run.id}/{endpoint}')
    assert response.status_code==409
    assert response.json()['error']['code']=='ability_unavailable'


def test_unexpected_continue_failure_is_bounded_and_no_store(lab):
    from test_gpt2_training import config
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    def fail(*args):raise RuntimeError('/private/secret native failure')
    lab.app.state.gpt2_runs=SimpleNamespace(continue_run=fail)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4())))
    assert response.status_code==500
    assert response.headers['cache-control']=='no-store'
    assert '/private/secret' not in response.text


def test_native_continue_preserves_validation_error_contract(lab):
    run=lab.app.state.worker.store.create('gpt',{'steps':1},run_id='b'*12)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json={'confirm_private':'yes'})
    assert response.status_code==422
    assert response.json()['error']['code']=='invalid_request'
