"""Pure custom Qwen preparation validators, not a service or readiness receipt.

No file I/O, optional-runtime imports, model work or permission acquisition occurs
here. Task2's custodian must hold/recheck the owned input and current access before
and after native work and publication. Identity values must come from those checked
receipts, never the browser. A structurally eligible result is always unavailable
until a separately proven runtime/service admits it.
"""
import re
from .qwen_contracts import ExampleRow, MAX_ROWS, canonical, digest
from modellab.tuning.chat_lesson_contract import (ASSET_REVISION, TOKENISER_REVISION,
                                                TEMPLATE_REVISION, RECIPE, RUNTIME)

MAX_ROW_BYTES = 256 * 1024
MAX_PREPARED_BYTES = 8 * 1024 * 1024
MAX_COMBINED_BYTES = 16 * 1024 * 1024
REVISION_FIELDS = ('examples_revision', 'asset_revision', 'tokeniser_revision',
                   'template_revision', 'objective_revision', 'recipe_revision',
                   'runtime_revision', 'guard_revision', 'source_revision',
                   'permission_revision', 'split_revision', 'order_revision')
FIXED_IDENTITY = dict(asset_revision=ASSET_REVISION, tokeniser_revision=TOKENISER_REVISION,
                      template_revision=TEMPLATE_REVISION, recipe_revision=digest(RECIPE),
                      runtime_revision=digest(RUNTIME),
                      objective_revision=digest('answer-only-unshifted-labels-v1'))
OMISSIONS = frozenset(('reserved_content', 'reference_whitespace', 'template_mismatch',
                      'token_boundary', 'positions_exceed_128', 'end_marker_boundary',
                      'token_byte_reconstruction', 'row_byte_limit'))
ROW_KEYS = frozenset(('id', 'split', 'input_ids', 'labels', 'pieces', 'token_bytes',
                     'spans', 'assistant_start', 'assistant_end', 'generation_prefix_ids',
                     'generation_prefix_sha256', 'source_sha256'))


def _require(condition, code):
    if not condition: raise ValueError(code)


def _rows(rows):
    _require(type(rows) in (list, tuple) and 3 <= len(rows) <= MAX_ROWS, 'row_count')
    try:
        values = [ExampleRow.model_validate(r.model_dump() if type(r) is ExampleRow else r) for r in rows]
    except (ValueError, UnicodeError):
        # Pydantic includes input_value in its error; Unicode errors can carry
        # the original private string. Neither belongs in errors or tracebacks.
        raise ValueError('invalid_row') from None
    _require(len({r.id for r in values}) == len(values), 'duplicate_id')
    _require({r.split for r in values} == {'train', 'validation', 'final'}, 'three_nonempty_splits_required')
    families = {}; prompts = {}
    for row in values:
        prompt = digest(row.messages()[:2])
        _require(families.get(row.family, row.split) == row.split and prompts.get(prompt, row.split) == row.split, 'split_leak')
        families[row.family] = row.split; prompts[prompt] = row.split
    return values


def _schedule(ids):
    _require(1 <= len(ids) <= 12 and len(set(ids)) == len(ids), 'training_rows_require_1_to_12_edit_and_reimport_at_most_12')
    return [ids[i % len(ids)] for i in range(12)]


def partition_inputs(rows):
    """Call before any tokeniser launch, and again at Start.

    Returned groups are bulk owned-file payloads, never inline protocol commands.
    The training process receives only train; heldout has a separate tokeniser job.
    """
    rows = _rows(rows)
    train = [r.model_dump(mode='json') for r in rows if r.split == 'train']
    _schedule([r['id'] for r in train])
    return dict(train=train, heldout=[r.model_dump(mode='json') for r in rows if r.split != 'train'])


def _render(row):
    """Independent exact-template reconstruction for parent byte-span checks."""
    text = ''; intervals = []
    def add(value, role=None, source=None, marker=None):
        nonlocal text
        start = len(text.encode('utf-8')); text += value
        if source: intervals.append((start, len(text.encode('utf-8')), role, source, marker))
    add('<|im_start|>system\n'); add(row.system, 'system', 'system')
    add('<|im_end|>\n<|im_start|>user\n')
    for i, passage in enumerate(row.passages):
        if i: add('\n')
        add('[' + passage.marker + '] '); add(passage.text, 'user', 'passage', passage.marker)
    add('\n'); add(row.question, 'user', 'question')
    add('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    prefix = text
    add(row.reference, 'assistant', 'reference'); add('<|im_end|>\n')
    return text, prefix, intervals


def validate_prepared_row(value, row):
    """Validate bounded structural evidence against the exact original row.

    Token ID-to-byte truth still requires the verified native tokeniser/source;
    this function cannot establish that cryptographic/native provenance itself.
    """
    _require(type(value) is dict and set(value) == ROW_KEYS, 'prepared_row_shape')
    _require(len(canonical(value)) <= MAX_ROW_BYTES, 'row_byte_limit')
    _require(value['id'] == row.id and value['split'] == row.split and value['source_sha256'] == digest(row.model_dump(mode='json')), 'row_identity')
    ids = value['input_ids']; labels = value['labels']; prefix_ids = value['generation_prefix_ids']
    _require(type(ids) is list and 1 <= len(ids) <= 128 and all(type(i) is int and 0 <= i < 151669 for i in ids), 'input_ids')
    n = len(ids); a, b = value['assistant_start'], value['assistant_end']
    _require(type(a) is int and type(b) is int and 0 < a < b-1 < n-1, 'assistant_bounds')
    _require(type(labels) is list and all(type(i) is int for i in labels) and labels == [-100]*a + ids[a:b] + [-100]*(n-b), 'answer_labels')
    _require(ids[b-1] == 151645 and 151645 not in ids[a:b-1], 'answer_end_marker')
    _require(type(prefix_ids) is list and all(type(i) is int for i in prefix_ids) and prefix_ids == ids[:a], 'generation_prefix_ids')
    _require(type(value['pieces']) is list and len(value['pieces']) == n and all(type(s) is str for s in value['pieces']), 'pieces')
    _require(type(value['token_bytes']) is list and len(value['token_bytes']) == n, 'token_bytes')
    _require(all(type(s) is str and re.fullmatch(r'(?:[0-9a-f]{2})+', s) for s in value['token_bytes']), 'token_bytes')
    chunks = [bytes.fromhex(s) for s in value['token_bytes']]
    rendered, prefix, intervals = _render(row)
    _require(b''.join(chunks) == rendered.encode('utf-8') and b''.join(chunks[:a]) == prefix.encode('utf-8')
             and b''.join(chunks[a:b-1]) == row.reference.encode('utf-8')
             and chunks[b-1] == b'<|im_end|>' and b''.join(chunks[b:]) == b'\n', 'token_byte_reconstruction')
    _require(value['generation_prefix_sha256'] == digest(dict(rendered_prompt=prefix, input_ids=prefix_ids)), 'generation_prefix_hash')
    # Verify every intersection and its coordinates, including mixed tokens.
    expected_spans = []; cursor = 0
    for j, chunk in enumerate(chunks):
        lo, hi = cursor, cursor + len(chunk); cursor = hi
        cuts = sorted({lo, hi, *[max(lo, min(hi, v)) for x, y, *_ in intervals for v in (x, y)]})
        parts = []
        for x, y in zip(cuts, cuts[1:]):
            part = dict(role='assistant' if j == b-1 else 'wrapper', source='template', passage_marker=None,
                        start=x, end=y, token_start=x-lo, token_end=y-lo)
            for source_lo, source_hi, role, source, marker in intervals:
                if source_lo <= x and y <= source_hi:
                    part.update(role=role, source=source, passage_marker=marker, start=x-source_lo, end=y-source_lo); break
            parts.append(part)
        expected_spans.append(dict(byte_length=len(chunk), intersections=parts))
    # Canonical equality rejects bool-as-int coordinates as well as extra keys.
    _require(canonical(value['spans']) == canonical(expected_spans), 'source_intersections')
    return value


def _identity(identity):
    _require(type(identity) is dict and set(identity) == {*REVISION_FIELDS, 'effective_private'}, 'preparation_identity')
    _require(type(identity['effective_private']) is bool and all(type(identity[k]) is str and re.fullmatch('[0-9a-f]{64}', identity[k]) for k in REVISION_FIELDS), 'preparation_identity')
    _require(all(identity[k] == v for k, v in FIXED_IDENTITY.items()), 'fixed_preparation_identity')
    return dict(identity)


def check_storage_budget(prepared_bytes, input_bytes):
    """Include all retained/staged custom input and preparation copies in counts."""
    _require(type(prepared_bytes) is int and type(input_bytes) is int and min(prepared_bytes, input_bytes) >= 0, 'storage_byte_count')
    _require(prepared_bytes <= MAX_PREPARED_BYTES, 'prepared_byte_limit')
    _require(prepared_bytes + input_bytes <= MAX_COMBINED_BYTES, 'combined_byte_limit')


def additional_disk_bytes():
    """Reserve on every affected volume, in addition to existing admission budgets."""
    return MAX_COMBINED_BYTES


def build_preparation(rows, outcomes, identity, *, input_bytes=0):
    """Build a private internal store record, not a public catalogue/response.

    All outcomes are included in original input order. The custody layer reads
    bounded child output files and supplies their decoded outcomes here; do not
    send this aggregate over the 256 KiB protocol or read-page envelope.
    """
    rows = _rows(rows); groups = partition_inputs(rows); identity = _identity(identity)
    _require(identity['split_revision'] == digest([(r.id, r.family, r.split) for r in rows])
             and identity['order_revision'] == digest([r.id for r in rows]), 'source_split_order_identity')
    _require(type(outcomes) is list and len(outcomes) == len(rows), 'row_outcomes')
    # Separate jobs return split batches; restore source order explicitly.
    _require(all(type(o) is dict and set(o) == {'id', 'split', 'row', 'reason'} for o in outcomes), 'row_outcomes')
    _require(len({o['id'] for o in outcomes}) == len(rows), 'row_outcomes')
    by_id = {o['id']:o for o in outcomes}; ordered = []
    counts = dict(train=0, validation=0, final=0)
    for row in rows:
        _require(row.id in by_id, 'row_outcomes')
        outcome = by_id[row.id]
        _require(outcome['split'] == row.split and len(canonical(outcome)) <= MAX_ROW_BYTES, 'row_outcome_identity_or_bound')
        if outcome['row'] is None:
            _require(type(outcome['reason']) is str and outcome['reason'] in OMISSIONS, 'omission_reason')
        else:
            _require(outcome['reason'] is None, 'omission_reason')
            validate_prepared_row(outcome['row'], row); counts[row.split] += 1
        ordered.append(outcome)
    train_ids = [r['id'] for r in groups['train']]; planned = _schedule(train_ids)
    result = dict(version=1, identity=identity, rows_revision=digest([r.model_dump(mode='json') for r in rows]),
                  outcomes=ordered, train_order=train_ids, planned_row_ids=planned,
                  scheduled_uses={id:planned.count(id) for id in train_ids}, admitted_counts=counts,
                  overlap='unknown', data_eligible=sum(counts.values()) == len(rows), available=False)
    result['revision'] = digest(result)
    check_storage_budget(len(canonical(result)), input_bytes)
    # Detach mutable caller-owned nested lists/dicts after validation.
    import json
    return json.loads(canonical(result))


def require_start_data(preparation, rows, current_identity, *, input_bytes=0):
    """Data-only Start gate, not permission, lease, runtime or device admission."""
    _require(type(preparation) is dict and preparation.get('identity') == _identity(current_identity), 'preparation_identity_changed')
    rebuilt = build_preparation(rows, preparation.get('outcomes'), current_identity, input_bytes=input_bytes)
    _require(canonical(preparation) == canonical(rebuilt), 'preparation_revision_or_schedule_changed')
    _require(rebuilt['data_eligible'], 'omitted_rows_edit_and_reimport')
    return rebuilt
