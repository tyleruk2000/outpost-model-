import json
import os

import pytest

from modellab.errors import LabError
from modellab.tuning.chat_ownership import assert_jobs_settled


def job(root, name='worker-one', value=None):
    path = root / 'chat-tuning-jobs' / name
    path.mkdir(parents=True)
    if value is not None:
        (path / 'supervisor.json').write_text(json.dumps(value))
    return path


def refused(root):
    with pytest.raises(LabError) as caught:
        assert_jobs_settled(root)
    assert caught.value.code == 'chat_ownership_unresolved'
    assert caught.value.status == 409


def test_absent_empty_and_terminal_jobs_are_settled(tmp_path):
    assert_jobs_settled(tmp_path)
    (tmp_path / 'chat-tuning-jobs').mkdir()
    assert_jobs_settled(tmp_path)
    for name, code in [('worker-one', 0), ('probe-two', -9), ('base-three', 0), ('tuned-four', 1)]:
        job(tmp_path, name, {'child_exit_confirmed': True, 'return_code': code})
    (tmp_path / 'chat-tuning-jobs' / 'outside-sentinel').write_bytes(b'sentinel')
    assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('name', ['worker-one', 'probe-one', 'base-one', 'tuned-one'])
@pytest.mark.parametrize('value', [None, {}, [], {'child_exit_confirmed': False, 'return_code': 0},
    {'child_exit_confirmed': 1, 'return_code': 0}, {'child_exit_confirmed': True, 'return_code': None},
    {'child_exit_confirmed': True, 'return_code': True}, {'child_exit_confirmed': True, 'return_code': '0'}])
def test_unresolved_receipt_is_never_assumed_idle(tmp_path, name, value):
    job(tmp_path, name, value)
    refused(tmp_path)


@pytest.mark.parametrize('raw', [b'{', b'null', b'\xff', b'{"child_exit_confirmed":false,"child_exit_confirmed":true,"return_code":0}'])
def test_malformed_receipt_refuses(tmp_path, raw):
    path = job(tmp_path)
    (path / 'supervisor.json').write_bytes(raw)
    refused(tmp_path)


@pytest.mark.parametrize('where', ['root', 'job', 'receipt', 'sentinel'])
def test_links_refuse_without_following(tmp_path, where):
    outside = tmp_path / 'outside'
    outside.mkdir()
    receipt = outside / 'supervisor.json'
    receipt.write_text('{"child_exit_confirmed":true,"return_code":0}')
    root = tmp_path / 'chat-tuning-jobs'
    if where == 'root':
        root.symlink_to(outside, target_is_directory=True)
    else:
        root.mkdir()
        if where == 'job':
            (root / 'worker-one').symlink_to(outside, target_is_directory=True)
        elif where == 'sentinel':
            (root / 'outside-sentinel').symlink_to(receipt)
        else:
            (root / 'worker-one').mkdir()
            (root / 'worker-one' / 'supervisor.json').symlink_to(receipt)
    refused(tmp_path)
    assert receipt.read_text() == '{"child_exit_confirmed":true,"return_code":0}'


@pytest.mark.parametrize('name', ['other', 'worker-', 'probe-', 'worker-one/file'])
def test_unexpected_root_layout_refuses(tmp_path, name):
    path = tmp_path / 'chat-tuning-jobs' / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b'')
    refused(tmp_path)


def test_receipt_replacement_during_read_refuses(tmp_path, monkeypatch):
    path = job(tmp_path, value={'child_exit_confirmed': True, 'return_code': 0})
    read = os.read
    changed = False
    def replacing(fd, size):
        nonlocal changed
        result = read(fd, size)
        if not changed:
            changed = True
            replacement = path / 'replacement'
            replacement.write_text('{"child_exit_confirmed":false,"return_code":null}')
            replacement.replace(path / 'supervisor.json')
        return result
    monkeypatch.setattr(os, 'read', replacing)
    refused(tmp_path)


def test_limits_refuse(tmp_path, monkeypatch):
    from modellab.tuning import chat_ownership as ownership
    job(tmp_path, value={'child_exit_confirmed': True, 'return_code': 0})
    monkeypatch.setattr(ownership, 'MAX_RECEIPT_BYTES', 8)
    refused(tmp_path)


def test_entry_count_is_bounded(tmp_path, monkeypatch):
    from modellab.tuning import chat_ownership as ownership
    job(tmp_path, value={'child_exit_confirmed': True, 'return_code': 0})
    monkeypatch.setattr(ownership, 'MAX_ENTRIES', 0)
    refused(tmp_path)


def test_aggregate_receipt_bytes_are_bounded(tmp_path, monkeypatch):
    from modellab.tuning import chat_ownership as ownership
    first = job(tmp_path, 'worker-one', {'child_exit_confirmed': True, 'return_code': 0})
    job(tmp_path, 'probe-two', {'child_exit_confirmed': True, 'return_code': 0})
    monkeypatch.setattr(ownership, 'MAX_TOTAL_BYTES', (first / 'supervisor.json').stat().st_size)
    refused(tmp_path)


def test_fifo_receipt_refuses_without_blocking(tmp_path):
    path = job(tmp_path)
    os.mkfifo(path / 'supervisor.json')
    refused(tmp_path)


def test_root_replacement_during_receipt_read_refuses(tmp_path, monkeypatch):
    job(tmp_path, value={'child_exit_confirmed': True, 'return_code': 0})
    root = tmp_path / 'chat-tuning-jobs'
    read = os.read
    changed = False
    def replacing(fd, size):
        nonlocal changed
        result = read(fd, size)
        if not changed:
            changed = True
            root.rename(tmp_path / 'previous-jobs')
            root.mkdir()
        return result
    monkeypatch.setattr(os, 'read', replacing)
    refused(tmp_path)


def test_deeply_nested_json_refuses_as_domain_error(tmp_path):
    path = job(tmp_path)
    (path / 'supervisor.json').write_text('[' * 2000 + '0' + ']' * 2000)
    refused(tmp_path)


def test_check_never_changes_job_bytes(tmp_path):
    path = job(tmp_path, value={'child_exit_confirmed': True, 'return_code': 0})
    (path / 'output').mkdir()
    (path / 'output' / 'saved.bin').write_bytes(b'original saved bytes')
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert_jobs_settled(tmp_path)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
