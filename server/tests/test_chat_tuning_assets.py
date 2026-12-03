"""The small local bundle exercises publication, never native model execution."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from modellab.errors import LabError
from modellab.tuning import chat_lesson_contract as contract


def assets_module():
    from modellab.tuning import chat_assets
    return chat_assets


def test_status_and_prepare_never_fetch(tmp_path, monkeypatch):
    assets = assets_module()
    monkeypatch.setenv('MODELLAB_QWEN3_SOURCE', str(tmp_path / 'not-read'))
    service = assets.ChatAssetService(tmp_path)
    setup = service.setup()
    assert setup.assets.status == 'candidate'
    assert setup.training_tools == 'unavailable'
    assert all(x.status == 'unavailable' for x in setup.devices)
    with pytest.raises(LabError) as error:
        service.prepare(contract.PrepareRequest(asset_revision=contract.ASSET_REVISION))
    assert error.value.code == 'chat_tools_unavailable'
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    assets = assets_module()
    source = tmp_path / 'source'; source.mkdir()
    data = tmp_path / 'data'; data.mkdir()
    manifest = json.loads(json.dumps(assets.MANIFEST))
    for name, record in manifest['files'].items():
        value = ('fixture for ' + name).encode()
        (source / name).write_bytes(value)
        record['bytes'] = len(value)
        record['sha256'] = hashlib.sha256(value).hexdigest()
    monkeypatch.setattr(assets, 'MANIFEST', manifest)
    return assets, source, data


def test_local_admission_publishes_owned_copy_and_checked_handles(bundle):
    assets, source, data = bundle
    receipt = assets.verify_local_bundle(source, data, lambda: None)
    assert receipt.asset_revision == contract.ASSET_REVISION
    assert len(receipt.files) == 9
    for name, handle in receipt.files.items():
        with handle.open() as stream:
            assert stream.read() == (source / name).read_bytes()
        assert handle.directory != source
    service = assets.ChatAssetService(data)
    assert service.setup().assets.status == 'ready'
    assert all(d.status == 'unavailable' for d in service.setup().devices)
    assert assets.verify_local_bundle(source, data, lambda: None) == receipt


def test_local_admission_refuses_replaced_member(bundle):
    assets, source, data = bundle
    changed = False
    def barrier():
        nonlocal changed
        if not changed:
            changed = True
            target = source / 'vocab.json'
            value = target.read_bytes(); target.unlink(); target.write_bytes(value)
    with pytest.raises((LabError, OSError)):
        assets.verify_local_bundle(source, data, barrier)
    assert assets.ChatAssetService(data).setup().assets.status != 'ready'


@pytest.mark.parametrize('damage', ['missing', 'content', 'symlink', 'hardlink'])
def test_mixed_or_partial_bundle_is_not_ready(bundle, damage):
    assets, source, data = bundle
    target = source / 'vocab.json'
    if damage == 'missing': target.unlink()
    if damage == 'content': target.write_bytes(b'wrong')
    if damage in ('symlink', 'hardlink'):
        outside = source.parent / 'outside'; outside.write_bytes(target.read_bytes()); target.unlink()
        if damage == 'symlink': target.symlink_to(outside)
        else: os.link(outside, target)
    with pytest.raises((LabError, OSError)):
        assets.verify_local_bundle(source, data, lambda: None)
    assert assets.ChatAssetService(data).setup().assets.status != 'ready'


def test_cancel_and_insufficient_space_publish_nothing(bundle, monkeypatch):
    assets, source, data = bundle
    with pytest.raises(LabError):
        assets.verify_local_bundle(source, data, lambda: (_ for _ in ()).throw(LabError('cancelled', 'Stopped.')))
    monkeypatch.setattr(assets.Folder, 'free_bytes', lambda self: 0)
    with pytest.raises(LabError) as error:
        assets.verify_local_bundle(source, data, lambda: None)
    assert error.value.code == 'chat_disk_space'
    assert assets.ChatAssetService(data).setup().assets.status != 'ready'


def test_receipt_and_member_replacement_invalidate_saved_admission(bundle):
    assets, source, data = bundle
    receipt = assets.verify_local_bundle(source, data, lambda: None)
    target = receipt.files['vocab.json'].directory / 'vocab.json'
    value = target.read_bytes(); target.unlink(); target.write_bytes(value)
    assert assets.ChatAssetService(data).setup().assets.status == 'invalid'
    with pytest.raises((LabError, OSError)):
        assets.read_receipt(data)


def test_approved_download_fixed_manifest_only(bundle):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    service = DownloadService(data)
    try:
        lesson = assets.ChatAssetService(data, downloads=service)
        # No scheduler starts: exercise the real transfer records without network.
        result = lesson.download(contract.DownloadRequest(acknowledge=True))
        assert len(result.download_ids) == 9
        records = [service.detail(i)['download'] for i in result.download_ids]
        assert all(contract.UPSTREAM_REVISION in r['url'] for r in records)
        assert {Path(service.detail(i)['destination']['file_path']).name for i in result.download_ids} == set(assets.MANIFEST['files'])
        with pytest.raises(LabError) as error:
            lesson.download(contract.DownloadRequest(acknowledge=True))
        assert error.value.code == 'chat_assets_busy'
        lesson.close()
        assert not lesson.busy()
    finally:
        service.close()


def test_changed_receipt_is_refused_across_admission_barrier(bundle):
    assets, source, data = bundle
    receipt = assets.verify_local_bundle(source, data, lambda: None)
    path = next(iter(receipt.files.values())).directory / 'receipt.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises((LabError, OSError)):
        receipt.recheck()


def test_preparation_checks_revision_and_persists_only_authored_training(bundle):
    assets, source, data = bundle
    assets.verify_local_bundle(source, data, lambda: None)
    value = contract.Preparation.model_validate(contract.contract_examples()['preparation']).model_dump(mode='json')
    value['preparation_revision'] = contract.digest({k: v for k,v in value.items() if k != 'preparation_revision'})
    prepared = contract.Preparation.model_validate(value)
    lesson = assets.ChatAssetService(data, prepare_authored=lambda receipt, check: prepared)
    result = lesson.prepare(contract.PrepareRequest(asset_revision=contract.ASSET_REVISION))
    assert result == assets.read_preparation(data, result.preparation_revision)
    assert len(result.rows) == 4
    assert all(r.split == 'train' for r in result.rows)
    with pytest.raises(LabError):
        lesson.prepare(contract.PrepareRequest(asset_revision='0' * 64))
    path = data / assets.COLLECTION / 'preparations' / (result.preparation_revision + '.json')
    record = json.loads(path.read_text()); record['generation_revision'] = '0' * 64
    path.write_text(json.dumps(record))
    with pytest.raises(LabError):
        assets.read_preparation(data, result.preparation_revision)


def test_untrusted_preparation_is_not_published(bundle):
    assets, source, data = bundle
    assets.verify_local_bundle(source, data, lambda: None)
    prepared = contract.Preparation.model_validate(contract.contract_examples()['preparation'])
    lesson = assets.ChatAssetService(data, prepare_authored=lambda receipt, check: prepared)
    with pytest.raises(LabError):
        lesson.prepare(contract.PrepareRequest(asset_revision=contract.ASSET_REVISION))
    assert not (data / assets.COLLECTION / 'preparations').exists()


def test_download_limit_refuses_before_any_transfer(bundle):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data, max_bytes=1)
    try:
        lesson = assets.ChatAssetService(data, downloads=downloads)
        with pytest.raises(LabError) as error:
            lesson.download(contract.DownloadRequest(acknowledge=True))
        assert error.value.code == 'download_too_large'
        assert downloads._records == {}
        assert not lesson.busy()
    finally:
        downloads.close()


def test_routes_have_no_browser_path_or_download_without_ack(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modellab.errors import install_error_handler
    from modellab.tuning.chat_assets_routes import router
    assets = assets_module()
    app = FastAPI(); app.state.chat_assets = assets.ChatAssetService(tmp_path)
    app.include_router(router); install_error_handler(app)
    with TestClient(app) as client:
        assert client.get('/api/chat-tuning/setup').status_code == 200
        assert client.post('/api/chat-tuning/assets/use-local', json={'source': '/other'}).status_code == 422
        assert client.post('/api/chat-tuning/assets/download', json={'acknowledge': False}).status_code == 422
        assert client.post('/api/chat-tuning/assets/download', json={'acknowledge': True, 'url': 'https://other.invalid'}).status_code == 422
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('slow_wait', [False, True])
def test_fixed_downloads_publish_through_real_service_with_fixture_transport(bundle, monkeypatch, slow_wait):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    from modellab.downloads import fetcher
    def local_transport(transfer):
        name = transfer.url.rsplit('/', 1)[-1]
        content = (source / name).read_bytes()
        with transfer.open_part(False) as stream:
            stream.write(content)
        transfer.progress(len(content), len(content))
    monkeypatch.setattr(fetcher, 'run', local_transport)
    downloads = DownloadService(data)
    lesson = assets.ChatAssetService(data, downloads=downloads)
    if slow_wait:
        from types import SimpleNamespace
        clock = [0]
        monkeypatch.setattr(assets, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
        original_wait = downloads.wait
        def wait(*args, **kwargs):
            result = original_wait(*args, **kwargs)
            clock[0] += 1000  # Network wait does not consume the local-stage budget.
            return result
        monkeypatch.setattr(downloads, 'wait', wait)
    try:
        downloads.start_scheduler()
        group = lesson.download(contract.DownloadRequest(acknowledge=True))
        lesson._thread.join(10)
        assert not lesson.busy()
        assert lesson.last_download_error is None
        assert lesson.setup().assets.status == 'ready'
        assert len(assets.read_receipt(data).files) == 9
        assert all(downloads.detail(i)['integrity']['verified'] for i in group.download_ids)
        assert downloads._claims == {}
    finally:
        lesson.close(); downloads.close()


def test_partial_download_start_failure_releases_busy_and_cancels_queued(bundle, monkeypatch):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data)
    start = downloads.start
    def fail_second(**kwargs):
        if downloads._records:
            raise LabError('fixture', 'Fixture transfer failure.')
        return start(**kwargs)
    monkeypatch.setattr(downloads, 'start', fail_second)
    try:
        lesson = assets.ChatAssetService(data, downloads=downloads)
        with pytest.raises(LabError):
            lesson.download(contract.DownloadRequest(acknowledge=True))
        assert not lesson.busy()
        assert all(record['state'] == 'cancelled' for record in downloads._records.values())
        assert lesson.setup().assets.status != 'ready'
    finally:
        downloads.close()


def test_interrupted_stage_is_not_ready_and_local_retry_is_safe(bundle):
    assets, source, data = bundle
    stage = data / assets.COLLECTION / '.stage-interrupted'
    stage.mkdir(parents=True); (stage / 'receipt.json').write_text('{}')
    assert assets.ChatAssetService(data).setup().assets.status != 'ready'
    assets.verify_local_bundle(source, data, lambda: None)
    assert assets.ChatAssetService(data).setup().assets.status == 'ready'


def test_close_keeps_busy_until_synchronous_owner_unwinds(bundle, monkeypatch):
    import threading
    assets, source, data = bundle
    monkeypatch.setenv('MODELLAB_QWEN3_SOURCE', str(source))
    entered = threading.Event(); release = threading.Event(); errors = []
    original = assets._verify_handles
    def blocked(*args):
        entered.set(); release.wait(5); return original(*args)
    monkeypatch.setattr(assets, '_verify_handles', blocked)
    lesson = assets.ChatAssetService(data)
    def work():
        try: lesson.use_local()
        except LabError as error: errors.append(error.code)
    thread = threading.Thread(target=work); thread.start()
    assert entered.wait(5)
    lesson.close(timeout=0)
    assert lesson.busy()
    release.set(); thread.join(5)
    assert not lesson.busy()
    assert errors == ['chat_assets_cancelled']
    assert lesson.setup().assets.status != 'ready'


def test_partial_start_cleanup_preserves_completed_transfers_and_releases_owner(bundle, monkeypatch):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data)
    original = downloads.start
    def start(**kwargs):
        if downloads._records:
            # A transfer can finish before a later queue request fails.
            with downloads._lock:
                record = next(iter(downloads._records.values()))
                downloads._set_state(record, 'completed')
            raise LabError('fixture', 'Later transfer refused.')
        return original(**kwargs)
    monkeypatch.setattr(downloads, 'start', start)
    lesson = assets.ChatAssetService(data, downloads=downloads)
    try:
        with pytest.raises(LabError):
            lesson.download(contract.DownloadRequest(acknowledge=True))
        assert not lesson.busy()
    finally:
        downloads.close()


def test_explicit_download_rejoins_saved_group_after_restart(bundle):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data)
    ids = []
    try:
        for name, record in assets.MANIFEST['files'].items():
            item = downloads.start(url=f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{contract.UPSTREAM_REVISION}/{name}',
                title='Qwen3 training model', file_name=name, expected_bytes=record['bytes'], sha256=record['sha256'])
            ids.append(item['id'])
        saved = contract.DownloadStarted(group_id='a' * 12, job_id='b' * 12, download_ids=tuple(ids), status='queued')
        root = data / assets.COLLECTION; root.mkdir()
        (root / 'download-group.json').write_text(saved.model_dump_json())
        lesson = assets.ChatAssetService(data, downloads=downloads)
        # Passive reopening leaves existing manager records unchanged.
        lesson.setup()
        assert len(downloads._records) == 9
        result = lesson.download(contract.DownloadRequest(acknowledge=True))
        assert result.download_ids == tuple(ids)
        assert len(downloads._records) == 9
        lesson.close()
    finally:
        downloads.close()


def test_retry_after_removed_history_cancels_remaining_old_group(bundle):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data)
    first = assets.ChatAssetService(data, downloads=downloads)
    retry = assets.ChatAssetService(data, downloads=downloads)
    try:
        group = first.download(contract.DownloadRequest(acknowledge=True))
        first.close()
        downloads.remove(group.download_ids[0])
        # Simulate the old process ending with one queued and one completed member.
        with downloads._lock:
            downloads._set_state(downloads._records[group.download_ids[1]], 'queued')
            downloads._set_state(downloads._records[group.download_ids[2]], 'completed')
        new_group = retry.download(contract.DownloadRequest(acknowledge=True))
        assert len(new_group.download_ids) == 9
        assert set(new_group.download_ids).isdisjoint(group.download_ids)
        assert downloads.detail(group.download_ids[2])['download']['state'] == 'completed'
        assert all(downloads.detail(i)['download']['state'] == 'cancelled' for i in group.download_ids[1:] if i != group.download_ids[2])
    finally:
        first.close(); retry.close(); downloads.close()


def test_missing_history_does_not_mask_mismatched_remaining_identity(bundle):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    downloads = DownloadService(data)
    first = assets.ChatAssetService(data, downloads=downloads)
    retry = assets.ChatAssetService(data, downloads=downloads)
    try:
        group = first.download(contract.DownloadRequest(acknowledge=True))
        first.close()
        downloads.remove(group.download_ids[0])
        with downloads._lock:
            downloads._records[group.download_ids[1]]['sha256_expected'] = '0' * 64
        with pytest.raises(LabError) as error:
            retry.download(contract.DownloadRequest(acknowledge=True))
        assert error.value.code == 'chat_assets_invalid'
        assert len(downloads._records) == 8
        assert not retry.busy()
    finally:
        first.close(); retry.close(); downloads.close()


def test_download_verification_honours_stage_deadline(bundle, monkeypatch):
    assets, source, data = bundle
    from modellab.downloads.service import DownloadService
    from modellab.downloads import fetcher
    def local_transport(transfer):
        content = (source / transfer.url.rsplit('/', 1)[-1]).read_bytes()
        with transfer.open_part(False) as stream:
            stream.write(content)
        transfer.progress(len(content), len(content))
    monkeypatch.setattr(fetcher, 'run', local_transport)
    monkeypatch.setitem(contract.STAGE_LIMITS, 'verify_seconds', 0)
    downloads = DownloadService(data)
    lesson = assets.ChatAssetService(data, downloads=downloads)
    try:
        downloads.start_scheduler()
        lesson.download(contract.DownloadRequest(acknowledge=True))
        lesson._thread.join(10)
        assert lesson.setup().assets.status != 'ready'
        assert not lesson.busy()
        assert downloads._claims == {}
        assert lesson.last_download_error is not None
    finally:
        lesson.close(); downloads.close()


def test_preparation_file_verification_expires_before_runtime(bundle, monkeypatch):
    assets, source, data = bundle
    assets.verify_local_bundle(source, data, lambda: None)
    def forbidden(receipt, check):
        pytest.fail('Runtime must not start after verification times out')
    lesson = assets.ChatAssetService(data, prepare_authored=forbidden)
    monkeypatch.setitem(contract.STAGE_LIMITS, 'verify_seconds', 0)
    with pytest.raises(LabError) as error:
        lesson.prepare(contract.PrepareRequest(asset_revision=contract.ASSET_REVISION))
    assert error.value.code == 'chat_assets_timeout'
    assert not lesson.busy()
    assert not (data / assets.COLLECTION / 'preparations').exists()
