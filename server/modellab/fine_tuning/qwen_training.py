"""Own-example Qwen training: one sandboxed child runs the chat lesson's recipe
unchanged on the person's prepared train rows.

The request names a completed preparation (``qwen_store.read_joined``). Its
train rows, a text-free receipt and the child's identity are derived again from
held files at every check of the operation (``training_inputs``), so a changed
examples file, permission or preparation refuses before and during the run.
The child gets those three files, the tokeniser files and a copy of the
verified weights, and publishes only its fixed outputs: an open record, one
evidence file per update, saves at steps 0, 1, 4, 8 and 12, and a close record.

The body hashes the lab's copy of the weights before and after the run, keeps
each update's numbers for the screen, and stages the run record
(``qwen_saved``) before the composite terminal names its revision.
"""
from .qwen_contracts import canonical, digest

KIND = 'qwen_examples_train'
CLOCK_SECONDS = 1800
SAVES = (0, 1, 4, 8, 12)


def _require(condition, code='invalid_qwen_training'):
    if not condition:
        raise ValueError(code)


def _every(n, check):
    """A block callback that runs ``check`` every ``n`` blocks (64 MiB at 1 MiB)."""
    count = [0]
    def callback(_):
        count[0] += 1
        if count[0] % n == 0:
            check()
    return callback


def child_identity(preparation, info, revisions):
    """The child's identity record (qwen_examples/identity.py's fields)."""
    pid = preparation['identity']
    return dict(version=1, kind='qwen_examples', device='cpu', optimiser_start='fresh',
                effective_private=info.effective_private,
                asset_revision=pid['asset_revision'], examples_revision=info.revision,
                split_revision=pid['split_revision'], order_revision=pid['order_revision'],
                permission_revision=info.permission_revision, preparation_revision=preparation['revision'],
                schedule_revision=digest(dict(train_order=preparation['train_order'],
                                              planned_row_ids=preparation['planned_row_ids'])),
                tokeniser_revision=pid['tokeniser_revision'], template_revision=pid['template_revision'],
                objective_revision=pid['objective_revision'], recipe_revision=pid['recipe_revision'],
                runtime_revision=pid['runtime_revision'],
                guard_revision=revisions['guard_revision'], source_revision=revisions['source_revision'])


def derive(data_dir, owned, operation_id, preparation_id, revisions):
    """(staged files, preparation) for one training operation, from held files.

    Refuses unless the preparation's join is completed and it matches the
    examples as they are now (``require_start_data``: same rows, permission,
    split and order, no omitted row).
    """
    from . import qwen_store
    from .qwen_preparation import require_start_data
    owned.recheck()
    info = owned.info
    joined = qwen_store.read_joined(data_dir, preparation_id, owned.recheck)
    _require(joined.state == 'completed', 'preparation_not_completed')
    preparation = joined.record
    pid = preparation['identity']
    _require(pid['examples_revision'] == info.revision and pid['permission_revision'] == info.permission_revision
             and pid['effective_private'] == info.effective_private, 'preparation_identity_changed')
    preparation = require_start_data(preparation, list(owned.document.rows), pid)
    rows = [outcome['row'] for outcome in preparation['outcomes'] if outcome['split'] == 'train']
    _require([row['id'] for row in rows] == preparation['train_order'] and 1 <= len(rows) <= 12)
    raw = canonical(rows)
    receipt = dict(version=1, operation_id=operation_id, group='train', examples_revision=info.revision,
                   permission_revision=info.permission_revision, effective_private=info.effective_private,
                   input_sha256=digest(rows), input_bytes=len(raw),
                   rows=[dict(id=row['id'], split='train', source_sha256=row['source_sha256']) for row in rows])
    identity = child_identity(preparation, info, revisions)
    owned.recheck()
    staged = {'receipt.json': canonical(receipt), 'rows.json': raw, 'identity.json': canonical(identity)}
    inputs = {'train': dict(input_sha256=digest(rows), input_receipt_sha256=digest([receipt, identity]))}
    return staged, inputs, preparation


def request_inputs(data_dir, revisions):
    """The job service's ``request_inputs(owned, operation_id, preparation_id)``."""
    def inputs(owned, operation_id, preparation_id):
        _require(type(preparation_id) is str)
        return derive(data_dir, owned, operation_id, preparation_id, revisions)[1]
    return inputs


def training_body(data_dir, acceptance, runtime, *, asset_data_dir=None):
    """Stage, run the training child, hash the base again, stage the record."""
    from modellab.tuning.chat_assets import MANIFEST, read_receipt
    from . import qwen_saved
    from .qwen_coordinator import run_role
    from .qwen_execution import checked_execution

    def body(job, composite):
        asset = read_receipt(asset_data_dir or data_dir)
        op = composite.operation
        staged, inputs, preparation = derive(data_dir, composite.binding.examples, op['operation_id'],
                                             job.context, op)
        _require(canonical(inputs) == canonical(op['inputs']), 'training_inputs_changed')
        expected = MANIFEST['files']['model.safetensors']['sha256']
        weights = asset.files['model.safetensors']
        before = weights.sha256(1 << 20, _every(64, composite.check_active))
        _require(before == expected, 'base_changed')

        def observe(summary):
            if summary is not None:
                job.progress.append({k: summary[k] for k in ('step', 'loss', 'gradient_norm_before_clip',
                                                             'target_tokens', 'seconds')})
            return job.stop_requested.is_set()

        result = run_role(composite, 'train', composite.binding.examples, asset,
                          lambda binding: checked_execution(acceptance, binding, asset, runtime, weights=True),
                          staged_inputs=staged, observe=observe)
        after = weights.sha256(1 << 20, _every(64, composite.check_active))
        _require(after == expected, 'base_changed')
        child = composite.children[0]
        record = dict(version=1, kind='qwen_examples_training', operation_id=op['operation_id'],
                      preparation_id=job.context, preparation_revision=preparation['revision'],
                      identity=result['identity'], train_order=preparation['train_order'],
                      planned_row_ids=preparation['planned_row_ids'], stopped=result['stopped'],
                      updates=result['updates'], saves={str(k): v for k, v in sorted(result['saves'].items())},
                      child=child.binding['child']['name'],
                      base=dict(file='model.safetensors', expected_sha256=expected, before_sha256=before,
                                after_sha256=after),
                      frozen_parameters_digest=result['close']['frozen_parameters_digest'],
                      adapter_digest=result['close']['adapter_digest'],
                      open_frozen_parameters_digest=result['open']['frozen_parameters_digest'],
                      adapter_inventory=result['open']['adapter_inventory'])
        _require(record['frozen_parameters_digest'] == record['open_frozen_parameters_digest'], 'base_changed')
        composite.check_active()
        revision = qwen_saved.stage(data_dir, op, record, check=composite.check_active)
        return 'completed', revision
    return body
