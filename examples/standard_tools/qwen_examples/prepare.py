"""Tokeniser-only custom-row preparation; no model, files or native job launch.

The caller supplies an already verified pinned Qwen tokeniser and split-only rows.
The parent owns schema, current access, process custody and bounded publication.
"""
from .common import EOS, IGNORED, MAX_ROW_BYTES, MAX_PREPARED_BYTES, canonical, digest, render, schedule


class Omitted(ValueError):
    pass


def byte_decoder():
    # Exact reversible GPT-2/Qwen byte alphabet, without importing Transformers.
    values = list(range(ord('!'), ord('~') + 1)) + list(range(161, 173)) + list(range(174, 256))
    chars = values[:]; extra = 0
    for value in range(256):
        if value not in values:
            values.append(value); chars.append(256 + extra); extra += 1
    return dict(zip(map(chr, chars), values))


def _prepare(tok, raw):
    messages = [dict(role='system', content=raw['system']), dict(role='user', content='\n'.join('['+p['marker']+'] '+p['text'] for p in raw['passages'])+'\n'+raw['question']), dict(role='assistant', content=raw['reference'])]
    reserved = ('<|', '|>', '\0', '<think>', '</think>', '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>', *(t.content for t in tok.added_tokens_decoder.values()))
    if any(not m['content'].strip() or any(mark in m['content'] for mark in reserved) for m in messages):
        raise Omitted('reserved_content')
    if raw['reference'] != raw['reference'].strip(): raise Omitted('reference_whitespace')
    rendered, prefix, intervals = render(raw)
    settings = dict(tokenize=False, enable_thinking=False)
    if (tok.apply_chat_template(messages, add_generation_prompt=False, **settings) != rendered
            or tok.apply_chat_template(messages[:-1], add_generation_prompt=True, **settings) != prefix):
        raise Omitted('template_mismatch')
    def ids(text): return tok(text, add_special_tokens=False)['input_ids']
    prefix_ids = ids(prefix); complete = ids(rendered); answer_end = ids(prefix + raw['reference'])
    if (not prefix_ids or len(answer_end) <= len(prefix_ids) or complete[:len(prefix_ids)] != prefix_ids
            or complete[:len(answer_end)] != answer_end): raise Omitted('token_boundary')
    if len(complete) > 128: raise Omitted('positions_exceed_128')
    if (ids('<|im_end|>') != [EOS] or complete[len(answer_end):] != [EOS, *ids('\n')]
            or EOS in complete[len(prefix_ids):len(answer_end)]): raise Omitted('end_marker_boundary')
    start, end = len(prefix_ids), len(answer_end)+1
    labels = [IGNORED]*start + complete[start:end] + [IGNORED]*(len(complete)-end)
    decoder = byte_decoder(); chunks = []; spans = []; cursor = 0
    for j, token in enumerate(complete):
        spelling = tok.convert_ids_to_tokens(token)
        try: chunk = spelling.encode('utf-8') if token in tok.added_tokens_decoder else bytes(decoder[c] for c in spelling)
        except (KeyError, UnicodeError): raise Omitted('token_byte_reconstruction') from None
        if not chunk: raise Omitted('token_byte_reconstruction')
        chunks.append(chunk); a, b = cursor, cursor + len(chunk); cursor = b
        cuts = sorted({a, b, *[max(a, min(b, v)) for lo, hi, *_ in intervals for v in (lo, hi)]})
        fragments = []
        for lo, hi in zip(cuts, cuts[1:]):
            fragment = dict(role='assistant' if j == end-1 else 'wrapper', source='template', passage_marker=None, start=lo, end=hi, token_start=lo-a, token_end=hi-a)
            for source_lo, source_hi, role, source, marker in intervals:
                if source_lo <= lo and hi <= source_hi:
                    fragment.update(role=role, source=source, passage_marker=marker, start=lo-source_lo, end=hi-source_lo); break
            fragments.append(fragment)
        spans.append(dict(byte_length=len(chunk), intersections=fragments))
    if b''.join(chunks) != rendered.encode('utf-8'): raise Omitted('token_byte_reconstruction')
    result = dict(id=raw['id'], split=raw['split'], input_ids=complete, labels=labels,
                  pieces=[tok.decode([id]) for id in complete], token_bytes=[b.hex() for b in chunks], spans=spans,
                  assistant_start=start, assistant_end=end, generation_prefix_ids=prefix_ids,
                  generation_prefix_sha256=digest(dict(rendered_prompt=prefix, input_ids=prefix_ids)), source_sha256=digest(raw))
    if len(canonical(result)) > MAX_ROW_BYTES: raise Omitted('row_byte_limit')
    return result


def prepare_rows(tok, rows):
    """Return every row outcome in input order. Never truncate or drop failures.

    Train and heldout rows must be sent in different tokeniser jobs. A heldout-only
    batch is valid; a mixed batch is refused before accessing the tokeniser.
    """
    train = [r['id'] for r in rows if r['split'] == 'train']
    if train:
        schedule(train)
        if len(train) != len(rows): raise ValueError('separate_train_and_heldout_jobs_required')
    results = []; total_bytes = 2
    for raw in rows:
        try: result = _prepare(tok, raw); reason = None
        except Omitted as error: result = None; reason = str(error)
        outcome = dict(id=raw['id'], split=raw['split'], row=result, reason=reason)
        total_bytes += len(canonical(outcome)) + (1 if results else 0)
        if total_bytes > MAX_PREPARED_BYTES: raise ValueError('prepared_byte_limit')
        results.append(outcome)
    return results
