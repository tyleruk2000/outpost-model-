"""Proof collector archives registered-owner records without reclassifying exits."""
import json
from test_gpt2_product_acceptance import module


def test_constructor_claim_binding_terminal_are_archived_separately(tmp_path):
    a=module();data=tmp_path/'data';evidence=tmp_path/'evidence';evidence.mkdir()
    operation=data/'gpt2-work'/'operation';operation.mkdir(parents=True)
    names=['constructor-'+'a'*32+suffix+'.json' for suffix in ('','-child','-terminal')]
    for name in names:(operation/name).write_text(json.dumps({'outcome':'registered_without_launch'}))
    child=operation/'gpt2-worker-one';child.mkdir();(child/'supervisor.json').write_text('{"child_exit_confirmed":false,"return_code":null}')
    result=a.collect_receipts(data,evidence)
    assert result['registered_owner_record_files']==3
    assert result['all_recorded_children_exited_cleanly'] is False
    for name in names:assert (evidence/'receipts/gpt2-work/operation'/name).read_bytes()==(operation/name).read_bytes()
