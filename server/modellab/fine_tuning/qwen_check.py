"""Check own chat examples before saving them, and show each row's template text.

``check_examples`` reads the same bytes the import reads and reports *every*
line it would refuse, with a reason code and the field, never the text. The
import itself (``qwen_data.parse_examples``) stops at the first problem; this
check is for the person to fix them all at once. It saves nothing and starts no
process. ``ok`` is true exactly when the import would accept the bytes.

``template`` splits one row's chat-template text into labelled pieces: the
fixed wrapper text the Qwen3 template adds, and the person's own system line,
passages, question and reference. The pieces join to exactly the text
``qwen_preparation._render`` checks token bytes against, and ``prompt_end`` is
where the answer starts: everything before it is the prompt the model reads,
the reference and its end marker are what it is trained to write.

How many tokens a row becomes is not known here: only the real tokeniser
measures that, during preparation (rows over 128 positions are left out then).
"""
import hashlib
import json

from pydantic import ValidationError

from . import qwen_contracts as c
from .qwen_preparation import _render

TEXT_FIELDS = ('system', 'question', 'reference')


def _strict(line):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError('duplicate_key')
            value[key] = item
        return value
    return json.loads(line, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite')))


def _texts(value):
    """(field, text) for every text field present with a string value."""
    for name in TEXT_FIELDS:
        if type(value.get(name)) is str:
            yield name, value[name]
    passages = value.get('passages')
    if type(passages) is list:
        for i, passage in enumerate(passages):
            if type(passage) is dict and type(passage.get('text')) is str:
                yield f'passages[{i}].text', passage['text']


def _content_problem(value):
    """The first content reason, in the order the contract checks them."""
    for field, text in _texts(value):
        marker = next((m for m in c.RESERVED if m in text), None)
        if marker is not None:
            return dict(code='control_marker', field=field, marker=marker.replace('\0', '\\0'))
        if any(ord(ch) < 32 and ch not in '\n\r\t' for ch in text):
            return dict(code='control_character', field=field)
        if text and not text.strip():
            return dict(code='empty_text', field=field)
    reference = value.get('reference')
    if type(reference) is str and reference.strip() and reference.strip() != reference:
        return dict(code='reference_whitespace', field='reference')
    return None


def _field_problem(error):
    first = error.errors(include_input=False, include_url=False)[0]
    field = '.'.join(str(part) for part in first['loc']) or 'row'
    kind = first['type']
    if kind == 'missing':
        return dict(code='missing_field', field=field)
    if kind == 'extra_forbidden':
        return dict(code='unknown_field', field=field)
    if kind in ('string_too_long', 'too_long'):
        return dict(code='too_long', field=field)
    if kind in ('string_too_short', 'too_short'):
        return dict(code='empty_text', field=field)
    if kind == 'string_pattern_mismatch':
        return dict(code='invalid_name', field=field)
    if kind == 'literal_error':
        return dict(code='invalid_choice', field=field)
    if 'duplicate_marker' in str(first.get('msg', '')):
        return dict(code='duplicate_marker', field='passages')
    return dict(code='invalid_field', field=field)


def template(row):
    """Labelled pieces of one row's exact chat-template text, and where the answer starts."""
    pieces = []

    def add(text, kind, marker=None):
        pieces.append(dict(text=text, kind=kind, marker=marker))
    add('<|im_start|>system\n', 'wrapper')
    add(row.system, 'system')
    add('<|im_end|>\n<|im_start|>user\n', 'wrapper')
    for i, passage in enumerate(row.passages):
        if i:
            add('\n', 'wrapper')
        add('[' + passage.marker + '] ', 'wrapper')
        add(passage.text, 'passage', passage.marker)
    add('\n', 'wrapper')
    add(row.question, 'question')
    add('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'wrapper')
    prompt_end = len(pieces)
    add(row.reference, 'reference')
    add('<|im_end|>', 'end_marker')
    add('\n', 'wrapper')
    text, prefix, _ = _render(row)
    if ''.join(p['text'] for p in pieces) != text or ''.join(p['text'] for p in pieces[:prompt_end]) != prefix:
        raise ValueError('template_disagrees_with_preparation')
    return dict(pieces=pieces, prompt_end=prompt_end)


def check_examples(raw):
    """Every refused line with its reason; the accepted rows with their template text."""
    refused = []
    rows = []
    if type(raw) is not bytes or not raw:
        return dict(ok=False, problems=[dict(line=0, code='empty_file', field='')], rows=[], counts=None, warnings=[])
    if len(raw) > c.MAX_UPLOAD:
        return dict(ok=False, problems=[dict(line=0, code='upload_byte_limit', field='')], rows=[], counts=None, warnings=[])
    if raw.startswith(b'\xef\xbb\xbf'):
        return dict(ok=False, problems=[dict(line=0, code='bom_refused', field='')], rows=[], counts=None, warnings=[])
    try:
        text = raw.decode('utf-8')
    except UnicodeError:
        return dict(ok=False, problems=[dict(line=0, code='invalid_utf8', field='')], rows=[], counts=None, warnings=[])
    seen_ids = {}
    families = {}
    prompts = {}
    counted = 0
    for number, line in enumerate(text.split('\n'), 1):
        if not line.strip():
            continue
        counted += 1
        if counted > c.MAX_ROWS:
            refused.append(dict(line=number, code='row_limit', field=''))
            break
        try:
            value = _strict(line)
        except (ValueError, RecursionError) as error:
            refused.append(dict(line=number, code='duplicate_key' if 'duplicate_key' in str(error) else 'invalid_json', field=''))
            continue
        if type(value) is not dict:
            refused.append(dict(line=number, code='not_an_object', field=''))
            continue
        problem = _content_problem(value)
        if problem is None:
            try:
                row = c.ExampleRow.model_validate(value)
            except ValidationError as error:
                problem = _field_problem(error)
            except (ValueError, UnicodeError):
                problem = dict(code='invalid_field', field='row')
        if problem is not None:
            refused.append(dict(line=number, **problem))
            continue
        if row.id in seen_ids:
            refused.append(dict(line=number, code='duplicate_id', field='id', other_line=seen_ids[row.id]))
            continue
        family = families.get(row.family)
        if family is not None and family[0] != row.split:
            refused.append(dict(line=number, code='family_split_leak', field='family', other_line=family[1],
                                other_split=family[0]))
            continue
        prompt = c.digest(row.messages()[:2])
        earlier = prompts.get(prompt)
        if earlier is not None and earlier[0] != row.split:
            refused.append(dict(line=number, code='prompt_split_leak', field='question', other_line=earlier[1],
                                other_split=earlier[0]))
            continue
        seen_ids[row.id] = number
        families.setdefault(row.family, (row.split, number))
        prompts.setdefault(prompt, (row.split, number))
        rows.append(dict(line=number, id=row.id, family=row.family, split=row.split, **template(row)))
    counts = {split: sum(r['split'] == split for r in rows) for split in ('train', 'validation', 'final')}
    problems = list(refused)
    if not refused and any(n == 0 for n in counts.values()):
        problems.append(dict(line=0, code='three_nonempty_splits_required', field='split'))
    warnings = []
    if counts['train'] > c.MAX_TRAIN_ROWS:
        warnings.append('training_rows_exceed_recipe')
    return dict(ok=not problems, problems=problems, rows=rows, counts=counts, warnings=warnings,
                sha256=hashlib.sha256(raw).hexdigest())
