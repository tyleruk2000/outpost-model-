"""Own-example held-back comparison: the base and the base with a run's adapter answer the
same held-back rows, one sandboxed child per arm.

The request names a completed training run (``qwen_saved``). Its preparation's held-back
rows (validation and final, the ones the preparation kept), the run's identity and its
latest save are derived again from held files at every check of the operation, so a
changed examples file, permission, preparation or save refuses before and during the run.
The base arm (``evaluate-base``) gets the rows, the identity and a copy of the verified
weights; the tuned arm (``evaluate-tuned``) also gets the save. Each child answers the
rows in the same order with the chat lesson's decoding (greedy, thinking off, at most 64
new tokens) and publishes every row's exact input and output (``qwen_examples/evaluate.py``).

The parent hashes the lab's copy of the weights before and after both arms, keeps a
600-second budget for each arm (rows not reached are listed as not attempted), and stages
the record before the composite terminal names its revision. At most 125 rows are
answered (the frame sequence limit); any beyond that are listed as not attempted too.
"""
import hashlib

from .qwen_contracts import canonical, digest
from .qwen_store import Store

KIND = 'qwen_examples_evaluate'
CLOCK_SECONDS = 1800
ARM_SECONDS = 600
MAX_CASES = 125
ROLES = ('evaluate-base', 'evaluate-tuned')
EVALUATIONS = Store('qwen-evaluations', 'qwen_examples_evaluation_staged', ('qwen-evaluate-archive', 'qwen-evaluate-work'))


def _require(condition, code='invalid_qwen_evaluation'):
    if not condition:
        raise ValueError(code)


def latest_save(record):
    return max(record['saves'], key=int)


def derive(data_dir, owned, operation_id, run_id, revisions):
    """(staged files per role, inputs, facts) for one comparison, from held files."""
    from . import qwen_saved, qwen_store
    from .qwen_preparation import require_start_data
    owned.recheck()
    info = owned.info
    _require(type(run_id) is str)
    joined = qwen_saved.read_run(data_dir, run_id, owned.recheck)
    _require(joined.state == 'completed', 'training_not_completed')
    run = joined.record
    identity = run['identity']
    _require(identity['examples_revision'] == info.revision and identity['permission_revision'] == info.permission_revision
             and identity['effective_private'] == info.effective_private, 'training_identity_changed')
    prepared = qwen_store.read_joined(data_dir, run['preparation_id'], owned.recheck)
    _require(prepared.state == 'completed' and prepared.record['revision'] == run['preparation_revision'],
             'training_identity_changed')
    preparation = require_start_data(prepared.record, list(owned.document.rows), prepared.record['identity'])
    heldout = [o for o in preparation['outcomes'] if o['split'] != 'train']
    kept = [o['row'] for o in heldout if o['row'] is not None]
    rows = kept[:MAX_CASES]
    _require(rows, 'no_heldout_rows')
    raw = canonical(rows)
    receipt = dict(version=1, operation_id=operation_id, group='heldout', examples_revision=info.revision,
                   permission_revision=info.permission_revision, effective_private=info.effective_private,
                   input_sha256=digest(rows), input_bytes=len(raw),
                   rows=[dict(id=row['id'], split=row['split'], source_sha256=row['source_sha256']) for row in rows])
    step = latest_save(run)
    _, save = qwen_saved.read_save(data_dir, run_id, step, owned.recheck)
    adapter = dict(step=int(step), sha256=hashlib.sha256(save).hexdigest())
    owned.recheck()
    base = {'receipt.json': canonical(receipt), 'rows.json': raw, 'identity.json': canonical(identity)}
    staged = {'evaluate-base': base,
              'evaluate-tuned': {**base, 'adapter.json': canonical(adapter), 'adapter.safetensors': save}}
    inputs = {'evaluate-base': dict(input_sha256=digest(rows), input_receipt_sha256=digest([receipt, identity])),
              'evaluate-tuned': dict(input_sha256=digest(rows),
                                     input_receipt_sha256=digest([receipt, identity, adapter]))}
    facts = dict(run=run, adapter=adapter, rows=[dict(id=r['id'], split=r['split']) for r in rows],
                 not_attempted=[dict(id=o['id'], split=o['split'], reason='row_limit') for o in heldout
                                if o['row'] is not None][MAX_CASES:],
                 omitted=[dict(id=o['id'], split=o['split'], reason=o['reason']) for o in heldout if o['row'] is None])
    return staged, inputs, facts


def request_inputs(data_dir, revisions):
    """The job service's ``request_inputs(owned, operation_id, run_id)``."""
    def inputs(owned, operation_id, run_id):
        return derive(data_dir, owned, operation_id, run_id, revisions)[1]
    return inputs


def _arm(result):
    return dict(ended=result['ended'], open=result['open'], close=result['close'], cases=result['cases'],
                answered=len(result['cases']))


def compare(record):
    """Row by row, which rows changed between the arms. Text-free counts for the summary."""
    base = {c['id']: c for c in record['arms']['base']['cases']} if record['arms'].get('base') else {}
    tuned = {c['id']: c for c in record['arms']['tuned']['cases']} if record['arms'].get('tuned') else {}
    both = [row['id'] for row in record['rows'] if row['id'] in base and row['id'] in tuned]
    changed = [i for i in both if base[i]['output_ids'] != tuned[i]['output_ids']]
    return dict(rows=len(record['rows']), compared=len(both), changed=len(changed),
                literal_matches=dict(base=sum(base[i]['literal_match'] for i in both),
                                     tuned=sum(tuned[i]['literal_match'] for i in both)),
                lower_reference_nll=sum(tuned[i]['reference_mean_nll'] < base[i]['reference_mean_nll'] for i in both),
                complete=len(both) == len(record['rows']))


def evaluation_body(data_dir, acceptance, runtime, *, asset_data_dir=None):
    """Stage, run the base arm then the tuned arm, hash the base again, stage the record."""
    from modellab.tuning.chat_assets import MANIFEST, read_receipt
    from . import qwen_store
    from .qwen_coordinator import run_role
    from .qwen_execution import checked_execution
    from .qwen_training import _every

    def body(job, composite):
        asset = read_receipt(asset_data_dir or data_dir)
        op = composite.operation
        staged, inputs, facts = derive(data_dir, composite.binding.examples, op['operation_id'], job.context, op)
        _require(canonical(inputs) == canonical(op['inputs']), 'evaluation_inputs_changed')
        expected = MANIFEST['files']['model.safetensors']['sha256']
        weights = asset.files['model.safetensors']
        before = weights.sha256(1 << 20, _every(64, composite.check_active))
        _require(before == expected, 'base_changed')
        arms = {}
        for role in ROLES:
            arm = role.split('-')[1]

            def observe(case, arm=arm):
                if case is not None:
                    job.progress.append(dict(arm=arm, index=case['index'], finish=case['finish'],
                                             literal_match=case['literal_match'], seconds=case['seconds'],
                                             reference_mean_nll=case['reference_mean_nll']))
                return job.stop_requested.is_set()

            result = run_role(composite, role, composite.binding.examples, asset,
                              lambda binding: checked_execution(acceptance, binding, asset, runtime, weights=True),
                              staged_inputs=staged[role], observe=observe)
            # After Stop the tuned arm still opens and closes (answering no row), since a
            # completed comparison has both children; its rows are listed as not attempted.
            arms[arm] = _arm(result)
        after = weights.sha256(1 << 20, _every(64, composite.check_active))
        _require(after == expected, 'base_changed')
        _require(all(a['open']['frozen_parameters_digest'] == a['close']['frozen_parameters_digest']
                     for a in arms.values()), 'base_changed')
        run = facts['run']
        record = dict(version=1, kind='qwen_examples_evaluation', operation_id=op['operation_id'],
                      training_run_id=job.context, preparation_id=run['preparation_id'],
                      identity={k: op[k] for k in qwen_store.BOUND}, run_identity=run['identity'],
                      adapter=facts['adapter'], rows=facts['rows'], not_attempted=facts['not_attempted'],
                      omitted=facts['omitted'], stopped=job.stop_requested.is_set(), arms=arms,
                      children={role: child.binding['child']['name'] for role, child in
                                zip(ROLES, composite.children)},
                      base=dict(file='model.safetensors', expected_sha256=expected, before_sha256=before,
                                after_sha256=after))
        composite.check_active()
        record['revision'] = digest({k: v for k, v in record.items() if k != 'revision'})
        revision = qwen_store.stage(data_dir, op, record, composite.check_active, store=EVALUATIONS)
        return 'completed', revision
    return body


def read(data_dir, operation_id, check=lambda: None):
    from . import qwen_store
    return qwen_store.read_joined(data_dir, operation_id, check, store=EVALUATIONS)


def list_all(data_dir, check=lambda: None):
    from . import qwen_store
    return qwen_store.list_staged(data_dir, check, store=EVALUATIONS)


def summary(record):
    return dict(operation_id=record['operation_id'], training_run_id=record['training_run_id'],
                adapter=record['adapter'], stopped=record['stopped'], base=record['base'],
                not_attempted=len(record['not_attempted']), omitted=len(record['omitted']),
                ended={arm: value['ended'] for arm, value in record['arms'].items()}, **compare(record))


