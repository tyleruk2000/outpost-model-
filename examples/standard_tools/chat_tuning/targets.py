"""Prepare one exact answer-only Qwen chat example and expose its causal labels."""

import hashlib

from .common import canonical


TURN_END = "<|im_end|>"
EOS = 151645
IGNORED = -100
MAX_POSITIONS = 128
RENDER_SETTINGS = {"tokenize": False, "enable_thinking": False}


def admit(tokenizer, row):
    """Keep answer and end marker as labels, and prove both token boundaries."""
    if set(row) != {"id", "family", "messages"} or not row["id"] or not row["family"]:
        raise ValueError("invalid authored row")
    messages = row["messages"]
    roles = [message["role"] for message in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
        raise ValueError("invalid roles")
    # The pinned tokenizer also registers tool and thinking delimiters as added
    # tokens whose 'special' flag is false.
    reserved = ("<|", "|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "\0", *(token.content for token in tokenizer.added_tokens_decoder.values()))
    for message in messages:
        content = message["content"]
        if (set(message) != {"role", "content"} or not isinstance(content, str)
                or not content.strip() or any(mark in content for mark in reserved)):
            raise ValueError("empty, malformed or reserved message content")
    answer = messages[-1]["content"]
    if answer != answer.strip():
        raise ValueError("assistant whitespace must be explicit and preserved")

    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **RENDER_SETTINGS)
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **RENDER_SETTINGS)
    if rendered.encode() != f"{prefix}{answer}{TURN_END}\n".encode():
        raise ValueError("assistant suffix differs from the exact authored text and known separator")

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    prefix_ids = ids(prefix)
    complete_ids = ids(rendered)
    answer_end = ids(prefix + answer)
    if (not prefix_ids or complete_ids[:len(prefix_ids)] != prefix_ids
            or len(answer_end) <= len(prefix_ids) or complete_ids[:len(answer_end)] != answer_end):
        raise ValueError("token boundary moved between the generation prefix, answer or full row")
    if len(complete_ids) > MAX_POSITIONS:
        raise ValueError("the complete row exceeds 128 token positions")
    if (ids(TURN_END) != [EOS] or complete_ids[len(answer_end):] != [EOS, *ids("\n")]
            or EOS in complete_ids[len(prefix_ids):len(answer_end)]):
        raise ValueError("expected one turn-end target followed by a separately tokenised newline")
    start = len(prefix_ids)
    stop = len(answer_end) + 1
    labels = [IGNORED] * start + complete_ids[start:stop] + [IGNORED] * (len(complete_ids) - stop)
    return {
        "id": row["id"],
        "family": row["family"],
        "source_sha256": hashlib.sha256(canonical(row)).hexdigest(),
        "rendered": rendered,
        "generation_prefix": prefix,
        "answer_start": start,
        "end_marker_position": stop - 1,
        "input_ids": complete_ids,
        "labels": labels,
        "positions_sha256": hashlib.sha256(canonical([complete_ids, labels])).hexdigest(),
    }


def positions(example):
    """Return the input index whose logit predicts each non-masked target."""
    return [
        {"target_position": index, "predicted_by": index - 1, "token_id": label}
        for index, label in enumerate(example["labels"])
        if index and label != IGNORED
    ]
