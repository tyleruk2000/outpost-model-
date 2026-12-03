"""Bounded container validation uses synthetic authored bytes, never a model."""
import hashlib
import json
import struct
from pathlib import Path
from uuid import uuid4

import pytest


def identity():
    return dict(run_id='a'*12,lineage_revision='b'*64,asset_id='asset_one',asset_revision='c'*64,
                base_digest='d'*64,preparation_revision='e'*64,product_preparation_revision='f'*64,
                goal=3,seed=42,learning_rate=.005,runtime_revision='1'*64,source_revision='2'*64,
                guard_revision='3'*64,policy_revision='4'*64)


def test_budget_counts_all_states_and_two_transient_copies():
    from modellab.fine_tuning.gpt2_checkpoint import checkpoint_budget
    value = checkpoint_budget({'n_layer':1,'n_embd':8},3)
    # 32 + 96 adapter floats, their two moments and two scalar counters; two RNGs.
    expected = 8 + 1048576 + 128*12 + 8 + 2*5056
    assert value == dict(checkpoint_bytes=expected,retained_bytes=expected*4,
                         temporary_bytes=expected*2,checkpoint_count=4)


@pytest.mark.parametrize('change', [{'run_id':'bad'}, {'goal':True}, {'seed':-1}, {'learning_rate':float('nan')}, {'lineage_revision':'x'*64}])
def test_identity_rejects_forged_controls(change):
    from modellab.fine_tuning.gpt2_checkpoint import validate_identity
    with pytest.raises(ValueError):
        validate_identity({**identity(),**change})


def container(tmp_path, mutate=lambda header:None):
    from modellab.fine_tuning import gpt2_checkpoint as m
    value = identity(); numerical='5'*64
    policy, value['policy_revision'] = m.installed_policy()
    value['runtime_revision'] = m.digest(policy['runtime'])
    expected_manifest = dict(base=value['base_digest'],preparation=numerical,runtime=m.frozen_runtime(),
        recipe=m.RECIPE_JSON,execution={'version':'gpt2-checkpoint-v1','sampler':'torch-randint-with-replacement-v1',
        'attention':'eager','loss':'target-weighted-next-token-v1'},seed=42,learning_rate=.005,step=0,samples_seen=0)
    header={'__metadata__':{'manifest':json.dumps(expected_manifest),
        'product':json.dumps({'version':1,'identity':value,'numerical_preparation_revision':numerical})}}
    cursor=0
    for name, shape, dtype, length in [
        ('adapter/base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight',[4,8],'F32',128),
        ('adapter/base_model.model.transformer.h.0.attn.c_attn.lora_B.default.weight',[24,4],'F32',384),
        ('rng/cpu',[5056],'U8',5056),('rng/sampler',[5056],'U8',5056)]:
        header[name]={'shape':shape,'dtype':dtype,'data_offsets':[cursor,cursor+length]};cursor+=length
    mutate(header)
    raw=json.dumps(header,separators=(',',':')).encode(); data=struct.pack('<Q',len(raw))+raw+b'\0'*cursor
    path=tmp_path/'step-0.safetensors';path.write_bytes(data)
    saved=dict(name=path.name,length=len(data),sha256=hashlib.sha256(data).hexdigest(),step=0,
               base_digest=value['base_digest'],product_preparation_revision=value['product_preparation_revision'],
               numerical_preparation_revision=numerical,available=False,operation_cpu_seconds=.1,operation_wall_seconds=.2)
    return path,saved,value


def test_staged_container_rechecks_held_bytes_and_normalises_durations(tmp_path):
    from modellab.fine_tuning import gpt2_checkpoint as m
    path,saved,value=container(tmp_path)
    with m.CheckpointFile(path) as source:
        staged=m.inspect_staged_checkpoint(source,saved,value,shape={'n_layer':1,'n_embd':8})
        assert staged.step == 0 and staged.length == path.stat().st_size
        assert set(staged.saved_receipt)==set(saved)-{'operation_cpu_seconds','operation_wall_seconds'}
        staged.recheck()
        path.write_bytes(path.read_bytes()[:-1]+b'x')
        with pytest.raises(ValueError):staged.recheck()


@pytest.mark.parametrize('mutate', [
    lambda h:h['rng/cpu'].update(shape=[5055]),
    lambda h:h['rng/sampler'].update(data_offsets=[512,5568]),
    lambda h:h['adapter/base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight'].update(dtype='F64'),
    lambda h:h['__metadata__'].update(extra='untrusted'),
])
def test_staged_rejects_wrong_schema_before_numerical_restore(tmp_path, mutate):
    from modellab.fine_tuning import gpt2_checkpoint as m
    path,saved,value=container(tmp_path,mutate)
    with m.CheckpointFile(path) as source, pytest.raises(ValueError):
        m.inspect_staged_checkpoint(source,saved,value,shape={'n_layer':1,'n_embd':8})


def test_admitted_development_width_1024_has_bounded_checkpoint_budget():
    from modellab.fine_tuning.gpt2_checkpoint import checkpoint_budget
    assert checkpoint_budget({'n_layer':1,'n_embd':1024},3)['checkpoint_bytes'] < 16*1024*1024


@pytest.mark.parametrize('mutation', [
    lambda h:h['adapter/base_model.model.transformer.h.0.attn.c_attn.lora_A.default.weight'].update(shape=[4.0,8]),
    lambda h:h['__metadata__'].update(manifest=h['__metadata__']['manifest'].replace('"step": 0','"step": false')),
    lambda h:h['__metadata__'].update(product=h['__metadata__']['product'].replace('"version": 1','"version": true')),
])
def test_checkpoint_rejects_equal_but_wrong_serialised_types(tmp_path,mutation):
    from modellab.fine_tuning import gpt2_checkpoint as m
    path,saved,value=container(tmp_path,mutation)
    with m.CheckpointFile(path) as source,pytest.raises(ValueError):
        m.inspect_staged_checkpoint(source,saved,value,shape={'n_layer':1,'n_embd':8})
