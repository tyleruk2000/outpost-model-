"""The learn-or-look-up lesson's notes child (chat_notes).

Without the model: the frames, and the order the child accepts commands in. With
MODELLAB_TEST_QWEN_BUNDLE naming a verified float Qwen3-0.6B folder (read only), the
real base: answers repeat exactly, learning leaves the base's hash unchanged, and the
same seed gives the same adapter.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_frames_are_bounded_and_name_only_the_notes_commands():
    from chat_notes.protocol import COMMANDS, MAX_FRAME, decode, encode
    assert COMMANDS == {'probe', 'open', 'answer', 'learn', 'close'}
    assert decode(encode('answer', {}, 1))['command'] == 'answer'
    for raw in (b'{}', b'x' * (MAX_FRAME + 1), encode('answer', {}, 1).replace(b'answer', b'update')):
        with pytest.raises(ValueError):
            decode(raw)


def child(tmp_path, *frames):
    from chat_notes.protocol import encode
    job = tmp_path / 'job'
    job.mkdir()
    raw = b''.join(encode(command, payload, n) for n, (command, payload) in enumerate(frames, 1))
    return subprocess.run([sys.executable, '-I', str(ROOT / 'chat_notes/worker.py'), str(job)], input=raw,
                          capture_output=True, timeout=60)


@pytest.mark.parametrize('frames', [
    [('answer', {'text': 'Q', 'adapter': False, 'max_new_tokens': 4})],
    [('learn', {'notes': ['Falcon has 3 servers.'], 'seed': 0})],
    [('open', {'extra': 1})],
    [('close', {'extra': 1})],
])
def test_the_child_refuses_commands_out_of_order_or_with_extra_fields(tmp_path, frames):
    result = child(tmp_path, *frames)
    assert result.returncode != 0 and result.stdout == b''


def test_close_without_open_ends_cleanly(tmp_path):
    result = child(tmp_path, ('close', {}))
    assert result.returncode == 0 and json.loads(result.stdout)['payload'] == {}


def test_recipe_is_the_one_the_guide_states():
    from chat_notes.notes import MAX_NEW_TOKENS, RECIPE
    assert RECIPE == {'version': 'qwen-notes-lora-v1', 'r': 8, 'lora_alpha': 16, 'lora_dropout': 0.0,
                      'target_modules': ['q_proj', 'v_proj'], 'updates': 60, 'learning_rate': 2e-4,
                      'weight_decay': 0.0, 'clip_norm': 1.0, 'separator': '\n\n', 'cpu_threads': 4}
    assert MAX_NEW_TOKENS == 48


@pytest.fixture(scope='module')
def notes():
    source = os.environ.get('MODELLAB_TEST_QWEN_BUNDLE')
    if not source:
        pytest.skip('set MODELLAB_TEST_QWEN_BUNDLE to a verified float Qwen3-0.6B folder to run the real base')
    from chat_notes.notes import Notes
    return Notes(Path(source))


def test_real_base_answers_repeat_and_learning_leaves_the_base_unchanged(notes):
    from chat_notes import notes as module
    question = 'Use references if present. Say when unknown. Cite [n].\nQ: How many racks does Bittern have?\nA:'
    first = notes.answer(question, adapter=False, max_new_tokens=12)
    assert notes.answer(question, adapter=False, max_new_tokens=12)['output_ids'] == first['output_ids']
    assert first['rendered_input'].startswith('<|im_start|>user\n') and '<think>\n\n</think>' in first['rendered_input']
    saved = dict(module.RECIPE)
    module.RECIPE['updates'] = 3
    try:
        one = notes.learn(['Bittern has 6 racks.', 'The Bittern room is on floor 8.'], 0)
        two = notes.learn(['Bittern has 6 racks.', 'The Bittern room is on floor 8.'], 0)
    finally:
        module.RECIPE.clear()
        module.RECIPE.update(saved)
    assert one['adapter'] == two['adapter'] and one['adapter']['elements'] == 1146880
    assert [x['loss'] for x in one['losses']] == [x['loss'] for x in two['losses']]
    assert notes.answer(question, adapter=True, max_new_tokens=12)['adapter'] == one['adapter']['digest']
    assert notes.answer(question, adapter=False, max_new_tokens=12)['output_ids'] == first['output_ids']
    assert notes.close() == {'frozen_parameters_digest': notes.base_digest}
    with pytest.raises(ValueError):
        notes.answer(question, adapter=True, max_new_tokens=12)
