"""Own Qwen chat examples through the running app: check, save, template, preparation.

Checking, saving and the template view start no process. Preparation is off
by default, and the page gets each reason; nothing creates the preparation
folders or its lock while it is off.
"""
import json
from uuid import uuid4


from modellab.fine_tuning import qwen_store
from test_qwen_examples_check import GOOD, lines, row
from test_qwen_examples_store import record_for, settled_ledger

NDJSON = {'content-type': 'application/x-ndjson'}


def header(private=True, operation_id=None):
    value = dict(display_name='My examples', reviewed=True, private=private, confirm_private=private,
                 operation_id=operation_id or str(uuid4()))
    return {**NDJSON, 'x-qwen-import': json.dumps(value)}


def upload(lab, raw=None, private=True):
    reply = lab.client.post('/api/fine-tuning/qwen/examples', content=raw or lines(*GOOD), headers=header(private))
    assert reply.status_code == 200, reply.text
    return reply.json()


def test_check_reports_every_refused_line_and_saves_nothing(lab):
    raw = lines(GOOD[0], row(5, system='Use <|im_start|> here.'), *GOOD[1:])
    reply = lab.client.post('/api/fine-tuning/qwen/examples/check', content=raw, headers=NDJSON)
    assert reply.status_code == 200 and reply.headers['cache-control'] == 'no-store'
    body = reply.json()
    assert body['ok'] is False and [(p['line'], p['code']) for p in body['problems']] == [(2, 'control_marker')]
    assert not (lab.data_dir / 'qwen-examples').exists()


def test_check_needs_json_lines(lab):
    reply = lab.client.post('/api/fine-tuning/qwen/examples/check', content=b'{}', headers={'content-type': 'text/plain'})
    assert reply.status_code == 415


def test_saved_examples_are_listed_and_their_template_needs_private_confirmation(lab):
    info = upload(lab)
    assert [e['examples_id'] for e in lab.client.get('/api/fine-tuning/qwen/examples').json()] == [info['examples_id']]
    url = f"/api/fine-tuning/qwen/examples/{info['examples_id']}/template"
    refused = lab.client.post(url, json=dict(expected_revision=info['revision'], operation_id=str(uuid4())))
    assert refused.status_code == 403
    reply = lab.client.post(url, json=dict(expected_revision=info['revision'], confirm_private=True,
                                           operation_id=str(uuid4()), limit=2))
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert [r['id'] for r in body['rows']] == ['row-1', 'row-2'] and body['next_offset'] == 2
    first = body['rows'][0]
    assert ''.join(p['text'] for p in first['pieces'][first['prompt_end']:]) == 'Door 1.<|im_end|>\n'


def test_preparation_is_off_by_default_and_says_why(lab):
    body = lab.client.get('/api/fine-tuning/qwen/preparation').json()
    assert body['switch'] is False and body['available'] is False
    assert [r['code'] for r in body['reasons']] == ['switch_off'] and body['preparations'] == [] and body['active'] == []
    info = upload(lab)
    reply = lab.client.post('/api/fine-tuning/qwen/preparation', json=dict(
        examples_id=info['examples_id'], examples_revision=info['revision'], confirm_private=True,
        operation_id=str(uuid4())))
    assert reply.status_code == 409 and reply.json()['error']['code'] == 'qwen_preparation_unavailable'
    for name in ('qwen-prepare-work', 'qwen-prepare-work.lock', 'qwen-preparations'):
        assert not (lab.data_dir / name).exists()


def test_a_staged_record_without_its_terminal_is_never_completed(lab):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    qwen_store.stage(lab.data_dir, op, record_for(op))
    body = lab.client.get('/api/fine-tuning/qwen/preparation').json()
    assert body['preparations'] == [dict(operation_id=op['operation_id'], state='staged_without_terminal',
                                         preparation_revision=record_for(op)['revision'])]
    one = lab.client.get(f"/api/fine-tuning/qwen/preparation/{op['operation_id']}").json()
    assert one == dict(operation_id=op['operation_id'], state='unconfirmed', job_state=None, preparation_revision=None,
                   failure=None)


def test_a_joined_preparation_is_completed_but_its_rows_need_the_examples_it_was_made_from(lab):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(lab.data_dir, revision=record['revision'])
    qwen_store.stage(lab.data_dir, op, record)
    one = lab.client.get(f"/api/fine-tuning/qwen/preparation/{op['operation_id']}").json()
    assert one['state'] == 'completed' and one['preparation_revision'] == record['revision']
    info = upload(lab)
    reply = lab.client.post(f"/api/fine-tuning/qwen/preparation/{op['operation_id']}/rows", json=dict(
        examples_id=info['examples_id'], expected_revision=info['revision'], confirm_private=True,
        operation_id=str(uuid4())))
    assert reply.status_code == 409 and reply.json()['error']['code'] == 'qwen_preparation_other_examples'


def test_unknown_preparation_is_not_found(lab):
    assert lab.client.get(f'/api/fine-tuning/qwen/preparation/{uuid4()}').status_code == 404
    assert lab.client.get('/api/fine-tuning/qwen/preparation/not-an-id').status_code == 404


def test_a_damaged_store_is_reported_not_hidden(lab):
    (lab.data_dir / qwen_store.ROOT_NAME).mkdir(mode=0o700)
    (lab.data_dir / qwen_store.ROOT_NAME / 'stray.txt').write_bytes(b'x')
    reply = lab.client.get('/api/fine-tuning/qwen/preparation')
    assert reply.status_code == 409 and reply.json()['error']['code'] == 'qwen_preparation_store_damaged'


def test_reset_removes_own_examples_and_preparations_and_rebinds_the_services(lab):
    from test_reset_data import reset
    from test_qwen_examples_constructor_contract import operation
    upload(lab)
    op = operation()
    qwen_store.stage(lab.data_dir, op, record_for(op))
    before = lab.app.state.qwen_preparation
    result = reset(lab)
    assert result.status_code == 200, result.text
    for name in ('qwen-examples', 'qwen-examples-work', 'qwen-preparations'):
        assert not (lab.data_dir / name).exists()
    assert lab.app.state.qwen_preparation is not before
    assert lab.client.get('/api/fine-tuning/qwen/examples').json() == []
    assert lab.client.get('/api/fine-tuning/qwen/preparation').json()['preparations'] == []


def test_the_task_board_lists_no_preparation_while_none_runs(lab):
    assert lab.app.state.tasks.qwen_preparation is lab.app.state.qwen_preparation
    assert all(task['kind'] != 'qwen_prepare' for task in lab.client.get('/api/tasks').json()['tasks'])


def test_a_failed_job_reports_its_code_and_a_plain_reason(lab):
    from types import SimpleNamespace
    import threading
    operation_id = str(uuid4())
    job = SimpleNamespace(state='failed', failure_code='insufficient_parent_memory')
    lab.app.state.qwen_preparation.jobs = SimpleNamespace(_lock=threading.Lock(), jobs={operation_id: job})
    try:
        body = lab.client.get(f'/api/fine-tuning/qwen/preparation/{operation_id}').json()
    finally:
        lab.app.state.qwen_preparation.jobs = None
    assert body['state'] == 'failed' and body['failure']['code'] == 'insufficient_parent_memory'
    assert '8 GiB' in body['failure']['message']
