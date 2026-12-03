"""Actual custom worker command dispatch, without an executable entry point yet.

The next custody component must supply checked owned I/O, source admission and
sandbox construction. No pathname, native process or numerical model is opened
by importing this module. A backend seam permits pure state-machine tests; it
must not be mistaken for numerical or process-custody acceptance.
"""
from .common import digest
from .identity import validate_identity, validate_input_receipt, validate_schedule
from .protocol import decode_request, encode_reply

SAVES = frozenset((0, 1, 4, 8, 12))


def _require(condition):
    if not condition: raise ValueError('invalid_custom_worker_state')


class Worker:
    def __init__(self, role, backend, input_receipt, *, identity=None,
                 latest_restore=None, check_stop=lambda: None):
        _require(role in ('train', 'prepare-train', 'prepare-heldout'))
        self.input = validate_input_receipt(input_receipt)
        _require(self.input['group'] == ('heldout' if role == 'prepare-heldout' else 'train'))
        self.identity = validate_identity(identity) if role == 'train' else None
        if role != 'train': _require(identity is None and latest_restore is None)
        self.planned = None
        if role == 'train':
            for field in ('examples_revision', 'permission_revision', 'effective_private'):
                _require(self.identity[field] == self.input[field])
            self.planned = validate_schedule([row['id'] for row in self.input['rows']], self.identity)
        self.latest_restore = None
        if latest_restore is not None:
            # Validate the same strict receipt as the wire response, but never
            # let a caller choose an earlier save at restore-command time.
            encode_reply('restore', latest_restore, 1)
            _require('error' not in latest_restore and latest_restore['step'] < 12)
            self.latest_restore = dict(latest_restore)
        self.role = role; self.backend = backend; self.check_stop = check_stop
        self.sequence = 0; self.step = 0; self.saved_steps = set()
        self.failed = False; self.closed = False; self.probed = False
        self.prepared = False; self.opened = False; self.restored = False

    def dispatch(self, raw):
        """One strict frame in/out. Any failure permanently poisons this worker.

        Teardown remains the supervising owner’s responsibility, even on failure.
        Cancellation is checked both before work and before accepting its result.
        """
        try:
            _require(not self.failed and not self.closed)
            self.check_stop()
            request = decode_request(raw)
            _require(request['sequence'] == self.sequence + 1)
            command, payload = request['command'], request['payload']
            result = self._execute(command, payload)
            encoded = encode_reply(command, result, request['sequence'])
            _require('error' not in result)
            self.check_stop()
            # All state commits happen only after strict response validation and
            # cancellation checks. A numerical side effect followed by failure
            # is terminal, never retried in the same process.
            if command == 'probe': self.probed = True
            elif command == 'prepare': self.prepared = True
            elif command == 'open': self.opened = True
            elif command == 'update': self.step = result['step']
            elif command == 'save': self.saved_steps.add(self.step)
            elif command == 'restore':
                self.step = result['step']; self.restored = True
                self.saved_steps.add(self.step)
            elif command == 'close': self.closed = True
            self.sequence = request['sequence']
            return encoded
        except BaseException:
            self.failed = True
            raise

    def _execute(self, command, payload):
        if command == 'probe':
            _require(not self.probed)
            return self.backend.probe()
        _require(self.probed)
        if command == 'close': return self.backend.close()
        if command == 'prepare':
            _require(self.role != 'train' and not self.prepared)
            _require(payload == {key: self.input[key] for key in ('operation_id', 'input_sha256', 'group')})
            result = self.backend.prepare(self.input['group'])
            _require(type(result) is dict and result.get('row_count') == len(self.input['rows']))
            return result
        _require(self.role == 'train')
        if command == 'open':
            _require(not self.opened)
            _require(payload == dict(operation_id=self.input['operation_id'], input_sha256=self.input['input_sha256'],
                                     preparation_revision=self.identity['preparation_revision'], identity_sha256=digest(self.identity)))
            return self.backend.open(dict(self.identity))
        _require(self.opened)
        if command == 'restore':
            _require(self.latest_restore is not None and not self.restored and self.step == 0 and not self.saved_steps)
            _require(payload == {key: self.latest_restore[key] for key in ('step', 'sha256')})
            result = self.backend.restore(payload['step'], payload['sha256'])
            _require(result == self.latest_restore)
            return result
        _require(self.latest_restore is None or self.restored)
        if command == 'save':
            _require(self.step in SAVES and self.step not in self.saved_steps)
            result = self.backend.save()
            _require(type(result) is dict and type(result.get('step')) is int and result['step'] == self.step)
            return result
        if command == 'update':
            _require(self.step < 12 and (self.step not in SAVES or self.step in self.saved_steps))
            result = self.backend.update(self.planned[self.step])
            _require(type(result) is dict and type(result.get('step')) is int and result['step'] == self.step + 1)
            return result
        raise ValueError('invalid_custom_worker_state')


class RecipeBackend:
    """Thin actual numerical backend over a future checked owned-I/O custodian.

    Required ``owned`` operations (not implemented by this component):
    ``recheck()`` revalidates held input/preparation/base/source/current permission;
    ``model_directory`` is its checked original-base snapshot; ``probe()`` tests
    the process sandbox; ``write_output(name, bytes)`` exclusively publishes a
    fixed basename; ``read_restore(limit, sha256)`` reads the held restore file.
    The custodian must validate the full accepted preparation/byte-span proof
    before construction. Checks below additionally enforce the training-only
    numerical input, without pulling heldout text into this process.

    Native functions remain unexecuted until root allocates numerical acceptance.
    No entry point constructs this backend yet.
    """
    def __init__(self, owned, input_receipt, identity, train_rows):
        import json
        from .common import canonical, MAX_PREPARED_BYTES, MAX_ROW_BYTES
        self.input = validate_input_receipt(input_receipt)
        self.identity = validate_identity(identity)
        _require(self.input['group'] == 'train')
        for key in ('examples_revision', 'permission_revision', 'effective_private'):
            _require(self.input[key] == self.identity[key])
        self.planned = validate_schedule([r['id'] for r in self.input['rows']], self.identity)
        _require(type(train_rows) is list and len(train_rows) == len(self.input['rows']))
        _require(len(canonical(train_rows)) <= MAX_PREPARED_BYTES)
        self.rows = {}
        keys = {'id', 'split', 'source_sha256', 'input_ids', 'labels', 'assistant_start',
                'assistant_end', 'generation_prefix_ids', 'generation_prefix_sha256',
                'pieces', 'token_bytes', 'spans'}
        for row, source in zip(train_rows, self.input['rows']):
            _require(type(row) is dict and set(row) == keys and len(canonical(row)) <= MAX_ROW_BYTES)
            _require(row['id'] == source['id'] and row['split'] == 'train'
                     and row['source_sha256'] == source['source_sha256'])
            ids = row['input_ids']; labels = row['labels']; start = row['assistant_start']; end = row['assistant_end']
            _require(type(ids) is list and 1 <= len(ids) <= 128
                     and all(type(i) is int and 0 <= i < 151669 for i in ids))
            _require(type(start) is int and type(end) is int and 0 < start < end-1 < len(ids)-1)
            _require(type(labels) is list and all(type(i) is int for i in labels)
                     and labels == [-100]*start + ids[start:end] + [-100]*(len(ids)-end))
            _require(ids[end-1] == 151645 and 151645 not in ids[start:end-1]
                     and canonical(row['generation_prefix_ids']) == canonical(ids[:start]))
            self.rows[row['id']] = json.loads(canonical(row))
        self.owned = owned; self.model = None

    def _publish(self, name, value):
        import hashlib
        from .common import canonical
        from .protocol import MAX_FRAME
        raw = canonical(value)
        _require(0 < len(raw) <= MAX_FRAME)
        self.owned.recheck()
        self.owned.write_output(name, raw)
        self.owned.recheck()
        return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

    def probe(self):
        return self.owned.probe()

    def open(self, identity):
        from .identity import require_identity
        require_identity(identity, self.identity)
        _require(self.model is None)
        self.owned.recheck()
        # Explicit read-only reuse: fixed common, recipe, maths, resources,
        # targets, package __init__ and fixed policy must all be source-pinned
        # by the future custom admission. No fixed source_revision is called.
        from chat_tuning.common import policy, check_runtime, check_snapshot
        frozen = policy()
        for key in ('asset_revision', 'tokeniser_revision', 'template_revision'):
            _require(self.identity[key] == frozen[key])
        _require(self.identity['recipe_revision'] == digest(frozen['recipe'])
                 and self.identity['runtime_revision'] == digest(frozen['runtime'])
                 and self.identity['objective_revision'] == digest('answer-only-unshifted-labels-v1'))
        check_runtime(); check_snapshot(self.owned.model_directory, weights=True)
        from chat_tuning.recipe import open_recipe
        self.model = open_recipe(self.owned.model_directory, 'cpu', frozen['recipe'])
        _require(self.model.step == 0 and not self.model.optimizer.state)
        return self._publish('open.json', dict(inventory=self.model.inventory,
            frozen_parameters_digest=self.model.base_digest,
            adapter_inventory=dict(trainable_tensors=len(self.model.named),
                trainable_elements=sum(p.numel() for p in self.model.named.values()),
                dtype='float32', device='cpu', named_shapes={n:list(p.shape) for n,p in self.model.named.items()})))

    def update(self, row_id):
        _require(self.model is not None and self.model.step < 12
                 and row_id == self.planned[self.model.step])
        self.owned.recheck()
        row = self.rows[row_id]
        evidence = self.model.update({**row, 'positions_sha256': digest([row['input_ids'], row['labels']])})
        result = self._publish(f'update-{self.model.step}.json', evidence)
        return {**result, 'step': self.model.step}

    def save(self):
        from .checkpoint import save_bytes
        _require(self.model is not None and self.model.step in SAVES)
        self.owned.recheck()
        raw, result = save_bytes(self.model.step, self.model.named, self.model.optimizer,
                                 self.identity, self.model.last)
        self.owned.write_output(f'step-{self.model.step}.safetensors', raw)
        self.owned.recheck()
        return result

    def restore(self, step, sha256):
        from .checkpoint import restore_bytes, MAX_STATE_BYTES
        _require(self.model is not None and self.model.step == 0 and not self.model.optimizer.state)
        self.owned.recheck()
        raw = self.owned.read_restore(MAX_STATE_BYTES, sha256)
        manifest = restore_bytes(raw, step, self.model.named, self.model.optimizer, self.identity, sha256)
        self.model.step = manifest['next_cursor']; self.model.last = manifest['evidence']
        self.owned.recheck()
        return dict(sha256=sha256, bytes=len(raw), step=self.model.step)

    def close(self):
        result = self.model.close() if self.model is not None else {'status': 'closed_before_open'}
        return self._publish('close.json', result)
