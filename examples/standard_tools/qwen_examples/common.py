"""Pure custom-data format. No runtime/source approval is implied by these helpers."""
import hashlib
import json

MAX_ROW_BYTES = 256 * 1024
MAX_PREPARED_BYTES = 8 * 1024 * 1024
MAX_COMBINED_BYTES = 16 * 1024 * 1024
EOS = 151645
IGNORED = -100


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def schedule(ids):
    if not 1 <= len(ids) <= 12 or len(set(ids)) != len(ids):
        raise ValueError('training_rows_require_1_to_12_edit_and_reimport_at_most_12')
    return [ids[i % len(ids)] for i in range(12)]


def render(row):
    """Construct the exact pinned no-thinking template and source byte intervals.

    Explicit concatenation avoids searching repeated source strings in wrappers.
    The actual tokeniser template must independently produce these same bytes.
    """
    text = ''; intervals = []
    def add(value, role=None, source=None, marker=None):
        nonlocal text
        start = len(text.encode('utf-8')); text += value
        if source:
            intervals.append((start, len(text.encode('utf-8')), role, source, marker))
    add('<|im_start|>system\n'); add(row['system'], 'system', 'system')
    add('<|im_end|>\n<|im_start|>user\n')
    for i, passage in enumerate(row['passages']):
        if i: add('\n')
        add('[' + passage['marker'] + '] ')
        add(passage['text'], 'user', 'passage', passage['marker'])
    add('\n'); add(row['question'], 'user', 'question')
    add('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    prefix = text
    add(row['reference'], 'assistant', 'reference'); add('<|im_end|>\n')
    return text, prefix, intervals
