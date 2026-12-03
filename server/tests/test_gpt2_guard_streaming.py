"""Keep each streamed proof pinned while classifying the complete operation."""
import json
from pathlib import Path
from uuid import uuid4
import pytest
from modellab.errors import LabError
from modellab.tuning import chat_ownership as guard
from modellab.fine_tuning import gpt2_assets as assets
from test_gpt2_constructor_custody import owned,run_owned,supervisor


class AllocatedFailure:
    def __init__(self,*args,**kwargs):
        self._job_anchor=supervisor().JobDirectory(kwargs['job_parent'],constructor_state=self._constructor_custody)
        self._job_anchor.write('supervisor.json',json.dumps({'child_exit_confirmed':False,'return_code':None,'source_revision':'a'*64}).encode())
        raise ValueError('before native launch')


def records(tmp_path,kind):
    return owned(tmp_path,AllocatedFailure) if kind=='job' else run_owned(tmp_path,AllocatedFailure)


@pytest.mark.parametrize('kind',['job','run'])
@pytest.mark.parametrize('proofs_first',[False,True])
def test_claimed_child_validation_is_independent_of_entry_order(tmp_path,monkeypatch,kind,proofs_first):
    with records(tmp_path,kind) as values:
        lease=values[1];path=values[3] if kind=='job' else values[2];runtime=values[4] if kind=='job' else values[3]
        with pytest.raises(ValueError):assets.construct_owned(AllocatedFailure,runtime_authority=runtime,job_parent=path,lease=lease)
        original=guard._entries
        def entries(fd,budget):
            names=list(original(fd,budget))
            yield from sorted(names,key=lambda n:(n.startswith('constructor-')!=proofs_first,n))
        monkeypatch.setattr(guard,'_entries',entries)
        guard.assert_jobs_settled(path.parents[1])
        child=next(path.glob('gpt2-worker-*'));assert (child/'supervisor.json').exists()


@pytest.mark.parametrize('kind',['job','run'])
@pytest.mark.parametrize('suffix',['','-child','-terminal'])
@pytest.mark.parametrize('when',['next_entry','after_read'])
def test_streamed_constructor_proof_is_pinned_before_next_entry(tmp_path,monkeypatch,kind,suffix,when):
    with records(tmp_path,kind) as values:
        lease=values[1];path=values[3] if kind=='job' else values[2];runtime=values[4] if kind=='job' else values[3]
        with pytest.raises(ValueError):assets.construct_owned(AllocatedFailure,runtime_authority=runtime,job_parent=path,lease=lease)
        claim=next(p for p in path.glob('constructor-*.json') if len(p.stem)==len('constructor-')+32)
        target=claim.with_name(claim.stem+suffix+'.json');target.chmod(0o600)
        original=guard._entries
        def entries(fd,budget):
            for name in original(fd,budget):
                yield name
                if name==target.name:target.write_bytes(target.read_bytes())
        if when=='next_entry':monkeypatch.setattr(guard,'_entries',entries)
        else:
            read=guard._read_json
            def after_read(fd,name,limit,budget):
                value=read(fd,name,limit,budget)
                if name==target.name:target.write_bytes(target.read_bytes())
                return value
            monkeypatch.setattr(guard,'_read_json',after_read)
        with pytest.raises(LabError):guard.assert_jobs_settled(path.parents[1])


@pytest.mark.parametrize('kind',['job','run'])
@pytest.mark.parametrize('receipt',[None,{}, {'child_exit_confirmed':True,'return_code':True}])
def test_legacy_child_without_exact_terminal_still_refuses(tmp_path,kind,receipt):
    if kind=='run':
        from test_gpt2_run_guard import operation
        path=operation(tmp_path)
    else:
        from test_gpt2_ownership import operation
        path=operation(tmp_path)
    child=path/('gpt2-worker-'+uuid4().hex);child.mkdir()
    if receipt is not None:(child/'supervisor.json').write_text(json.dumps(receipt))
    with pytest.raises(LabError):guard.assert_jobs_settled(tmp_path)


def test_streaming_keeps_aggregate_entry_budget(tmp_path,monkeypatch):
    from test_gpt2_run_guard import operation,terminal
    path=operation(tmp_path);terminal(path)
    monkeypatch.setattr(guard,'MAX_ENTRIES',2)
    with pytest.raises(LabError):guard.assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('kind',['job','run'])
def test_claimed_metadata_and_child_receipts_share_byte_budget(tmp_path,monkeypatch,kind):
    with records(tmp_path,kind) as values:
        lease=values[1];path=values[3] if kind=='job' else values[2];runtime=values[4] if kind=='job' else values[3]
        with pytest.raises(ValueError):assets.construct_owned(AllocatedFailure,runtime_authority=runtime,job_parent=path,lease=lease)
        metadata=sum(p.stat().st_size for p in path.rglob('*.json'))
        monkeypatch.setattr(guard,'MAX_TOTAL_BYTES',metadata-1)
        with pytest.raises(LabError):guard.assert_jobs_settled(path.parents[1])
