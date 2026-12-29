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


def test_continue_refused_for_memory_is_the_labs_refusal_with_the_measured_figures(lab):
    # As on 29 December 2026: the supervisor's MemoryRefused (a RuntimeError with its
    # bounded gpt2_reason) raised while Continue restored step 1, before any update;
    # Gpt2Training notes what was kept on the way out. It must not be a bare 500.
    from test_gpt2_training import config
    from modellab.fine_tuning.gpt2_training import _note_progress
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    GIB=1024**3
    def refuse(*args):
        error=RuntimeError('insufficient parent available memory before model open')
        error.gpt2_reason={'cause':'memory_not_started','needed_bytes':8*GIB,'available_bytes':8440692736}
        _note_progress(error,1,False)
        raise error
    lab.app.state.gpt2_runs=SimpleNamespace(continue_run=refuse)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4())))
    assert response.status_code==409
    assert response.headers['cache-control']=='no-store'
    assert response.json()=={'error':{'code':'gpt2_memory_not_started',
        'message':'Not started: this needs 8 GiB of free memory and 7.8 GiB is free now.',
        'hint':'Saved states up to step 1 are kept. Close other apps, then Continue.'}}


def test_continue_refused_for_disk_space_says_free_some_space_not_the_dedicated_flow(lab):
    # The parent's free-space check before a segment (Gpt2Training._segment) raises the lab's
    # own gpt2_unavailable refusal with a bounded gpt2_reason; on Continue it is reached while
    # the request is answered. Its words must be the run's own disk words, as for memory,
    # not "Use the dedicated local GPT-2 flow".
    from test_gpt2_training import config
    from modellab.fine_tuning.gpt2_training import _note_progress, unavailable
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    GIB=1024**3
    def refuse(*args):
        error=unavailable('There is not enough free space for the checked segment.')
        error.gpt2_reason={'cause':'storage','measure':'disk_free','limit_bytes':6*GIB,'observed_bytes':5*GIB}
        _note_progress(error,1,False)
        raise error
    lab.app.state.gpt2_runs=SimpleNamespace(continue_run=refuse)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4())))
    assert response.status_code==409
    assert response.headers['cache-control']=='no-store'
    assert response.json()=={'error':{'code':'gpt2_storage_stopped',
        'message':'Not started: this needs 6 GiB of free disk space and 5 GiB is free now.',
        'hint':'Saved states up to step 1 are kept. Free some space, then Continue.'}}


def test_a_lab_refusal_without_a_limit_reason_keeps_its_own_words(lab):
    from test_gpt2_training import config
    from modellab.fine_tuning.gpt2_training import unavailable
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    def refuse(*args):raise unavailable('Lineage changed.')
    lab.app.state.gpt2_runs=SimpleNamespace(continue_run=refuse)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4())))
    assert response.status_code==409
    assert response.json()=={'error':{'code':'gpt2_unavailable','message':'Lineage changed.','hint':'Use the dedicated local GPT-2 flow.'}}


def test_continue_failure_with_an_unexpected_reason_stays_the_general_500(lab):
    from test_gpt2_training import config
    from modellab.fine_tuning.gpt2_training import _note_progress
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    def fail(*args):
        error=RuntimeError('/private/secret');error.gpt2_reason={'cause':'something_else'}
        _note_progress(error,1,False);raise error
    lab.app.state.gpt2_runs=SimpleNamespace(continue_run=fail)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json=dict(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4())))
    assert response.status_code==500 and '/private/secret' not in response.text


def test_native_continue_preserves_validation_error_contract(lab):
    run=lab.app.state.worker.store.create('gpt',{'steps':1},run_id='b'*12)
    response=lab.client.post(f'/api/runs/{run.id}/continue',json={'confirm_private':'yes'})
    assert response.status_code==422
    assert response.json()['error']['code']=='invalid_request'
