"""Checking own chat examples before saving: every refused line, and template text."""
import json

import pytest

from modellab.fine_tuning.qwen_check import check_examples, template
from modellab.fine_tuning.qwen_contracts import ExampleRow, canonical
from modellab.fine_tuning.qwen_data import ExamplesError, parse_examples
from modellab.fine_tuning.qwen_preparation import _render


def row(i, split='train', family=None, **changes):
    value = dict(id=f'row-{i}', family=family or f'family-{i}', split=split, system='Answer from the passage only.',
                 passages=[dict(marker='1', text=f'The door number is {i}.')],
                 question=f'What is door {i}?', reference=f'Door {i}.')
    value.update(changes)
    return value


def lines(*rows):
    return b'\n'.join(r if type(r) is bytes else canonical(r) for r in rows)


GOOD = [row(1), row(2), row(3, 'validation'), row(4, 'final')]


def imports(raw):
    try:
        parse_examples(raw)
        return True
    except ExamplesError:
        return False


def test_a_good_file_is_ok_and_every_row_has_its_template():
    result = check_examples(lines(*GOOD))
    assert result['ok'] is True and result['problems'] == []
    assert result['counts'] == dict(train=2, validation=1, final=1)
    assert [r['id'] for r in result['rows']] == ['row-1', 'row-2', 'row-3', 'row-4']
    assert imports(lines(*GOOD))


def test_every_refused_line_is_reported_not_only_the_first():
    raw = lines(GOOD[0], row(5, system='Use <|im_start|> here.'), b'{not json', GOOD[1],
                row(6, reference=' Padded.'), row(7, 'final', family='family-1'), GOOD[2], GOOD[3])
    result = check_examples(raw)
    assert result['ok'] is False and not imports(raw)
    assert [(p['line'], p['code'], p['field']) for p in result['problems']] == [
        (2, 'control_marker', 'system'), (3, 'invalid_json', ''), (5, 'reference_whitespace', 'reference'),
        (6, 'family_split_leak', 'family')]
    assert result['problems'][0]['marker'] == '<|'
    assert result['problems'][3]['other_line'] == 1 and result['problems'][3]['other_split'] == 'train'
    # No refusal carries the person's text.
    assert 'here' not in json.dumps(result['problems'])


def test_the_same_prompt_in_two_splits_is_a_leak():
    copy = row(8, 'final', question=GOOD[0]['question'], passages=GOOD[0]['passages'], family='other')
    raw = lines(*GOOD, copy)
    result = check_examples(raw)
    assert [(p['code'], p['other_line']) for p in result['problems']] == [('prompt_split_leak', 1)]
    assert not imports(raw)


@pytest.mark.parametrize('changes,code,field', [
    (dict(system='Tab\x01'), 'control_character', 'system'),
    (dict(question='   '), 'empty_text', 'question'),
    (dict(question=''), 'empty_text', 'question'),
    (dict(reference='x' * 257), 'too_long', 'reference'),
    (dict(extra=1), 'unknown_field', 'extra'),
    (dict(split='test'), 'invalid_choice', 'split'),
    (dict(id='Bad Id'), 'invalid_name', 'id'),
    (dict(passages=[dict(marker='1', text='a'), dict(marker='1', text='b')]), 'duplicate_marker', 'passages'),
    (dict(passages=[dict(marker='1', text='<think>')]), 'control_marker', 'passages[0].text'),
])
def test_each_reason_matches_the_import(changes, code, field):
    raw = lines(*GOOD, row(9, **changes))
    result = check_examples(raw)
    assert [(p['code'], p['field']) for p in result['problems']] == [(code, field)]
    assert not imports(raw)


def test_a_missing_field_and_a_duplicate_id():
    value = row(9)
    del value['question']
    raw = lines(*GOOD, value, GOOD[0])
    result = check_examples(raw)
    assert [(p['code'], p['field']) for p in result['problems']] == [('missing_field', 'question'), ('duplicate_id', 'id')]


def test_a_missing_split_is_reported_once():
    raw = lines(GOOD[0], GOOD[2])
    result = check_examples(raw)
    assert [p['code'] for p in result['problems']] == ['three_nonempty_splits_required'] and not imports(raw)


@pytest.mark.parametrize('raw,code', [(b'', 'empty_file'), (b'\xef\xbb\xbf{}', 'bom_refused'),
                                      (b'\xff', 'invalid_utf8'), (b'x' * 1048577, 'upload_byte_limit')])
def test_whole_file_refusals(raw, code):
    assert [p['code'] for p in check_examples(raw)['problems']] == [code]


def test_more_than_twelve_training_rows_is_a_warning_not_a_refusal():
    many = [row(i) for i in range(13)] + [row(20, 'validation'), row(21, 'final')]
    result = check_examples(lines(*many))
    assert result['ok'] is True and result['warnings'] == ['training_rows_exceed_recipe']


def test_template_pieces_join_to_the_exact_text_the_preparation_checks():
    value = ExampleRow.model_validate(row(1, passages=[dict(marker='1', text='Café 世界.'), dict(marker='2', text='Two.')]))
    shown = template(value)
    text, prefix, _ = _render(value)
    assert ''.join(p['text'] for p in shown['pieces']) == text
    assert ''.join(p['text'] for p in shown['pieces'][:shown['prompt_end']]) == prefix
    kinds = [p['kind'] for p in shown['pieces'][shown['prompt_end']:]]
    assert kinds == ['reference', 'end_marker', 'wrapper']
    assert [p['marker'] for p in shown['pieces'] if p['kind'] == 'passage'] == ['1', '2']
