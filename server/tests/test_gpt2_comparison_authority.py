"""Pinned comparison metadata keeps permission live without catalogue reconstruction."""
import json
from types import SimpleNamespace
import pytest
from test_gpt2_assets import service
from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_assets import digest,Permission


@pytest.fixture
def evidence(tmp_path):
    assets,source,config,permission=service(tmp_path)
    info=c.AssetInfo.model_validate(c.contract_examples()['AssetInfo']).model_copy(update={'asset_id':'asset_'+'a'*32,'source_id':'local','bundle_bytes':1,'weight_bytes':1,'revision':'0'*64,'effective_private':False})
    manifest=dict(info=info.model_dump(mode='json'),files=[dict(name='model.safetensors',bytes=1,sha256='a'*64)],execution={},operation_id='11111111-1111-4111-8111-111111111111',request_digest='a'*64)
    manifest['info']['revision']=digest(manifest);info=c.AssetInfo.model_validate(manifest['info'])
    folder=assets.data_dir/'gpt2-assets'/info.asset_id;folder.mkdir(parents=True);(folder/'receipt.json').write_text(json.dumps(manifest))
    run=SimpleNamespace(id='a'*12,kind='gpt2_lora',config={'immutable':'value'})
    root=assets.data_dir/'runs';directory=root/run.id;directory.mkdir(parents=True)
    (directory/'config.json').write_text(json.dumps(dict(id=run.id,kind=run.kind,config=run.config)))
    runs=SimpleNamespace(data_dir=assets.data_dir,assets=assets,worker=SimpleNamespace(data_dir=assets.data_dir,store=SimpleNamespace(root=root)))
    return runs,run,info,assets.access('local','compare'),permission,config


def test_pinned_authority_does_not_reconstruct_metadata(evidence,monkeypatch):
    from modellab.fine_tuning.gpt2_comparison_authority import CheckedComparisonAccess
    runs,run,asset,access,_,_=evidence
    with CheckedComparisonAccess(runs,run,asset,access,False,True,lambda:None) as check:
        monkeypatch.setattr(runs.assets,'_asset_metadata',lambda *a:pytest.fail('metadata reconstructed'))
        monkeypatch.setattr(runs.assets,'_config',lambda:pytest.fail('operator config reparsed'))
        for _ in range(20):check()
    with pytest.raises(ValueError):check()


@pytest.mark.parametrize('change',['config','asset','operator','permission','private','authority','ancestor'])
def test_pinned_authority_refuses_each_current_change(evidence,change):
    from modellab.fine_tuning.gpt2_comparison_authority import CheckedComparisonAccess
    runs,run,asset,access,permission,config=evidence
    with CheckedComparisonAccess(runs,run,asset,access,False,True,lambda:None) as check:
        path=runs.worker.store.root/run.id/'config.json'
        if change=='asset':path=runs.data_dir/'gpt2-assets'/asset.asset_id/'receipt.json'
        if change=='operator':path=config
        if change in ('config','asset','operator'):path.write_bytes(path.read_bytes()+b' ')
        elif change=='permission':permission[0]=Permission(False,'b'*64,False)
        elif change=='private':runs.assets._private.add('local')
        elif change=='authority':runs.assets._authority=object()
        else:path.parent.rename(path.parent.with_name('replaced'));path.parent.mkdir()
        with pytest.raises((ValueError,OSError,PermissionError)):check()


def test_permission_callback_cannot_mutate_pins_after_their_check(evidence):
    from modellab.fine_tuning.gpt2_comparison_authority import CheckedComparisonAccess
    runs,run,asset,access,permission,config=evidence
    with CheckedComparisonAccess(runs,run,asset,access,False,True,lambda:None) as check:
        def changed(_):
            config.write_bytes(config.read_bytes()+b' ')
            return permission[0]
        runs.assets.permission=changed
        with pytest.raises(ValueError):check()
