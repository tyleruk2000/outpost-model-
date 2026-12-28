"""The inference lesson's constrained decoding (`modellab/inference/constrained.py`), phase 3.

Every model is a small random GPT built in the test, on the CPU, and every tokeniser is
trained in the test (character, whole-word and byte-pair), so nothing needs model files.
Timings are recorded, never asserted: the machine is shared.
"""

import itertools
import json
import math
import random
import time
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from modellab.inference import constrained as cd
from modellab.inference import json_grammar as jg
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.tokenisers.bpe import BYTE_COUNT, BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.word import WordTokeniser

RECORD = [("name", jg.TEXT), ("count", jg.WHOLE_NUMBER)]
TEXT = (
    'Name: Ada. Count: 3.\nJSON: {"name":"Ada","count":3}\n'
    'Name: Bo. Count: 12.\nJSON: {"name":"Bo","count":12}\n'
    "the cat sat on the mat, [true] or false or null? -0.5e+2 x\\y \n"
)


def char_tokeniser(text: str = TEXT) -> CharTokeniser:
    return CharTokeniser.train(text)


def word_tokeniser(text: str = TEXT) -> WordTokeniser:
    return WordTokeniser.train(text, 200)


def bpe_tokeniser(text: str = TEXT * 4) -> BPETokeniser:
    return BPETokeniser.train(text, BYTE_COUNT + 40)


TOKENISERS = {"char": char_tokeniser, "word": word_tokeniser, "bpe": bpe_tokeniser}
GRAMMARS = {"record": lambda: jg.ShapeGrammar(RECORD), "object": jg.ObjectGrammar}


def model_for(vocab_size: int, seed: int = 0, preset: str = "tiny", **switches) -> GPT:
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=vocab_size, **PRESETS[preset], **switches))
    # As the cache lab's tests: a wider token table makes a random model's choices
    # depend on the context, so different seeds write different replies.
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)
    return model.eval()


def reachable(constraint: cd.Constraint) -> set:
    """Every state the vocabulary's tokens reach from the start, by the simple method."""
    start = constraint.grammar.start()
    seen = {start}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for following in constraint.transitions_simple(state).values():
            if following not in seen:
                seen.add(following)
                queue.append(following)
    return seen


# The vocabulary as texts


def test_token_texts_leave_out_the_unknown_token_and_keep_the_rest():
    tokeniser = char_tokeniser()
    texts = cd.token_texts(tokeniser)
    assert len(texts) == tokeniser.vocab_size
    assert texts[tokeniser.unknown_id] is None
    assert texts[tokeniser.encode("{")[0]] == "{"
    words = word_tokeniser()
    assert cd.token_texts(words)[words.encode("name")[0]] == "name"


def test_a_bpe_token_that_is_part_of_a_character_can_never_be_allowed():
    tokeniser = bpe_tokeniser()
    texts = cd.token_texts(tokeniser)
    # Byte 0xC3 alone is half of "é"; its text is the replacement character, which is
    # not ASCII, so no state of either grammar accepts it.
    constraint = cd.Constraint(jg.ObjectGrammar(), texts)
    inside_string = jg.run(constraint.grammar, '{"a":"')[0]
    assert 0xC3 not in constraint.allowed_ids(inside_string)
    assert ord("x") in constraint.allowed_ids(inside_string)


# The allowed set: the trie against every token fed alone


@pytest.mark.parametrize("kind", TOKENISERS)
@pytest.mark.parametrize("grammar", GRAMMARS)
def test_the_trie_gives_the_same_allowed_set_as_feeding_every_token(kind, grammar):
    constraint = cd.Constraint(GRAMMARS[grammar](), cd.token_texts(TOKENISERS[kind]()))
    states = reachable(constraint)
    assert len(states) > 10
    for state in states:
        assert constraint.transitions(state) == constraint.transitions_simple(state), state


def test_a_token_is_allowed_only_if_all_its_characters_keep_the_text_valid():
    # `{"` and `{"a` begin a document; `{a` does not, though `{` alone does.
    texts = ["{", '{"', '{"a', "{a", "}", None, ""]
    constraint = cd.Constraint(jg.ObjectGrammar(), texts)
    assert sorted(constraint.allowed_ids(constraint.grammar.start())) == [0, 1, 2]


# The fewest tokens to finish: against a brute-force search


TINY_VOCABULARY = ["{", "}", '{"', '":', '"', "a", "1", ",", "0}", '"a":1}', " "]
# Fewer tokens for the brute force, which tries every sequence.
BRUTE_VOCABULARY = ["{", "}", '{"', '":', '"', "a", ",", "0}", " "]


def _fewest_by_brute_force(grammar, texts, prefix: str, longest: int = 4) -> int | None:
    """Try every sequence of up to `longest` tokens after `prefix`; the shortest that
    makes a whole document, as plain text fed character by character."""
    for length in range(longest + 1):
        for sequence in itertools.product([text for text in texts if text], repeat=length):
            state, refused = jg.run(grammar, prefix + "".join(sequence))
            if refused is None and grammar.complete(state):
                return length
    return None


def test_the_fewest_tokens_to_finish_equals_a_brute_force_search():
    grammar = jg.ObjectGrammar()
    constraint = cd.Constraint(grammar, BRUTE_VOCABULARY)
    checked = 0
    # Every text of up to three tokens that the grammar accepts as a prefix.
    for length in range(4):
        for sequence in itertools.product(BRUTE_VOCABULARY, repeat=length):
            prefix = "".join(sequence)
            state, refused = jg.run(grammar, prefix)
            if refused is not None:
                continue
            expected = _fewest_by_brute_force(grammar, BRUTE_VOCABULARY, prefix)
            if expected is None:
                # Not within four tokens: the distance must be more than four (or none).
                assert constraint.distance(state) is None or constraint.distance(state) > 4, prefix
            else:
                assert constraint.distance(state) == expected, prefix
            checked += 1
    assert checked > 50


@pytest.mark.parametrize("kind", TOKENISERS)
def test_the_fewest_tokens_by_search_backwards_equals_a_search_forwards(kind):
    # For every reachable state, a forward breadth-first search over tokens from that
    # state alone (the simple allowed sets) finds the same number.
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), cd.token_texts(TOKENISERS[kind]()))
    for state in reachable(constraint):
        seen = {state: 0}
        queue = deque([state])
        found = None
        while queue:
            current = queue.popleft()
            if constraint.grammar.complete(current):
                found = seen[current]
                break
            for following in constraint.transitions_simple(current).values():
                if following not in seen:
                    seen[following] = seen[current] + 1
                    queue.append(following)
        assert constraint.distance(state) == found, state


def test_a_character_vocabulary_needs_one_token_per_character():
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), cd.token_texts(char_tokeniser()))
    start = constraint.grammar.start()
    assert constraint.distance(start) == len('{"name":"","count":0}')


def test_a_word_vocabulary_writes_a_key_only_as_a_whole_piece():
    tokeniser = word_tokeniser()
    texts = cd.token_texts(tokeniser)
    assert "name" in texts and "n" not in texts and "na" not in texts
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), texts)
    # { " name " : " " , " count " : 0 }: fourteen pieces.
    assert constraint.distance(constraint.grammar.start()) == 14
    after_quote = jg.run(constraint.grammar, '{"')[0]
    assert [texts[id_] for id_ in constraint.allowed_ids(after_quote)] == ["name"]


# Feasibility: can this vocabulary write a whole document at all, and in how few tokens?


def test_a_vocabulary_without_an_opening_brace_cannot_write_json():
    tokeniser = char_tokeniser("the cat sat on the mat")
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    verdict = constraint.feasibility(48)
    assert verdict["feasible"] is False and verdict["fewest_tokens"] is None
    assert verdict["message"] == "No token of this vocabulary begins with `{`, so no reply from this model can be JSON."


def test_a_word_vocabulary_without_the_key_says_what_is_missing():
    tokeniser = word_tokeniser('{"name":"Ada","amount":3} the cat')
    assert "count" not in cd.token_texts(tokeniser)
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), cd.token_texts(tokeniser))
    verdict = constraint.feasibility(48)
    assert verdict["feasible"] is False and verdict["fewest_tokens"] is None
    # The furthest the reply can get is the start of the second key; from there the
    # shortest way to finish begins with `c`, and no token begins with it.
    assert verdict["stuck_after"] == '{"name":"","'
    assert verdict["missing"] == "c"
    assert "`c`" in verdict["message"] and 'count":0}' in verdict["message"]


def test_a_budget_too_small_names_the_fewest_tokens_needed():
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), cd.token_texts(char_tokeniser()))
    verdict = constraint.feasibility(20)
    assert verdict == {
        "feasible": False, "fewest_tokens": 21, "stuck_after": None, "missing": None,
        "message": "A reply of this shape needs at least 21 tokens of this vocabulary; the limit is 20.",
    }
    assert constraint.feasibility(21)["feasible"] is True


# The budget rule: counted in tokens


def test_the_budget_rule_keeps_only_tokens_that_can_still_finish_in_time():
    constraint = cd.Constraint(jg.ObjectGrammar(), TINY_VOCABULARY)
    start = constraint.grammar.start()
    # From the start, `{` then `}` finishes in 2 tokens; `{"` then `":` then `0}` (the
    # document `{"":0}`) in 3.
    assert constraint.distance(start) == 2
    assert constraint.distance(jg.run(constraint.grammar, '{"')[0]) == 2
    with_room = {TINY_VOCABULARY[id_] for id_ in constraint.allowed(start, 10)}
    assert with_room == {"{", '{"'}
    # With exactly two tokens left, only `{` keeps a finish in reach.
    assert {TINY_VOCABULARY[id_] for id_ in constraint.allowed(start, 2)} == {"{"}
    with pytest.raises(cd.NoAllowedToken, match="nothing written yet"):
        constraint.allowed(start, 1)


# The free reply's checker, the shape checker and the value checker


@pytest.mark.parametrize("reply,value", [
    ('{"name":"Ada","count":3}', {"name": "Ada", "count": 3}),
    ('  \n\t{"a": 1} and then the model writes on', {"a": 1}),
    ("3 apples", None),  # raw_decode alone would read the number 3
    ("[1, 2]", None),
    ('"text"', None),
    ('{"a":1', None),
    ("the cat", None),
    ("", None),
    ("null", None),
    # Python's `json` reads NaN and Infinity, which JSON does not have.
    ('{"a":NaN}', None),
    ('{"a":[Infinity]} more', None),
    ('{"a":-Infinity}', None),
])
def test_a_free_reply_is_valid_only_if_it_begins_with_an_object(reply, value):
    assert cd.free_value(reply) == value


def test_a_forced_reply_is_read_whole():
    assert cd.forced_value('{"a":1}') == {"a": 1}
    assert cd.forced_value('{"a":1} more') is None
    assert cd.forced_value('{"a":') is None
    assert cd.forced_value("[1]") is None
    assert cd.forced_value('{"a":NaN}') is None  # Python's `json` reads it; JSON has no NaN


@pytest.mark.parametrize("value,shaped", [
    ({"name": "Ada", "count": 3}, True),
    ({"count": 3, "name": "Ada"}, True),  # an object's keys have no order
    ({"name": "Ada", "count": "3"}, False),
    ({"name": "Ada", "count": True}, False),  # true is not a whole number
    ({"name": "Ada", "count": 3.0}, False),
    ({"name": "Ada"}, False),
    ({"name": "Ada", "count": 3, "extra": 1}, False),
    ({"name": 7, "count": 3}, False),
    (None, False),
])
def test_the_shape_checker_reads_keys_and_types(value, shaped):
    assert cd.has_shape(value, RECORD) is shaped


def test_the_shape_checker_for_any_object_and_for_true_or_false():
    assert cd.has_shape({"x": [1]}, None) is True
    assert cd.has_shape(None, None) is False
    assert cd.has_shape({"ok": False}, [("ok", jg.TRUE_FALSE)]) is True
    assert cd.has_shape({"ok": 0}, [("ok", jg.TRUE_FALSE)]) is False


def test_the_value_checker_compares_with_the_card():
    card = {"name": "Ada", "count": 3}
    assert cd.is_right({"name": "Ada", "count": 3}, card) is True
    assert cd.is_right({"count": 3, "name": "Ada"}, card) is True
    assert cd.is_right({"name": "ada", "count": 3}, card) is False  # text exactly
    assert cd.is_right({"name": "Ada", "count": 4}, card) is False
    assert cd.is_right({"name": "Ada", "count": 3.0}, card) is False  # numbers as integers
    assert cd.is_right({"name": "Ada", "count": True}, card) is False
    assert cd.is_right(None, card) is False
    # Right needs the shape too, so the page's counts nest (right within shaped within
    # valid): an extra key is not the card's record, even with the card's values in it.
    assert cd.is_right({"name": "Ada", "count": 3, "extra": 1}, card) is False


def test_the_tally_counts_right_only_among_the_shaped():
    # A reply with the card's values and one key more is valid but not shaped, so not right.
    cards = [{"name": "Ada", "count": 3}]
    free = ['{"name":"Ada","count":3,"x":1}']
    forced = [{"text": '{"name":"Ada","count":3,"x":1}', "complete": True}]
    counts = cd.tally(free, forced, RECORD, cards)
    assert counts["free"] == {"valid": 1, "shaped": 0, "right": 0}
    assert counts["forced"] == {"valid": 1, "shaped": 0, "right": 0, "cut_off": 0}


def test_the_tally_counts_valid_shaped_and_right_separately():
    cards = [{"name": "Ada", "count": 3}, {"name": "Bo", "count": 12}, {"name": "Cy", "count": 1}]
    free = ['{"name":"Ada","count":3} and', "3 apples", '{"name":"Cy"}']
    forced = [
        {"text": '{"name":"Ada","count":3}', "complete": True},
        {"text": '{"name":"Bo","count":7}', "complete": True},
        {"text": '{"name":"","count":0}', "complete": True},
    ]
    assert cd.tally(free, forced, RECORD, cards) == {
        "replies": 3,
        "free": {"valid": 2, "shaped": 1, "right": 1},
        "forced": {"valid": 3, "shaped": 3, "right": 1, "cut_off": 0},
    }
    # Without cards (the person's own prompt) "right" is not checked.
    assert cd.tally(free, forced, RECORD, None)["forced"]["right"] is None


# Forced and free replies on a random GPT, every tokeniser kind


def card_prompt(tokeniser) -> list[int]:
    return cd.encode_prompt(tokeniser, "Name: Ada. Count: 3.\nJSON: ")["ids"]


@pytest.mark.parametrize("kind", TOKENISERS)
@pytest.mark.parametrize("grammar", GRAMMARS)
def test_every_forced_reply_is_valid_has_the_shape_and_is_never_cut_off(kind, grammar):
    tokeniser = TOKENISERS[kind]()
    constraint = cd.Constraint(GRAMMARS[grammar](), cd.token_texts(tokeniser))
    fields = RECORD if grammar == "record" else None
    model = model_for(tokeniser.vocab_size)
    prompt = card_prompt(tokeniser)
    fewest = constraint.distance(constraint.grammar.start())
    room = model.config.block_size - len(prompt)
    budgets = sorted({fewest, fewest + 1, fewest + 3, room})
    assert fewest <= room
    for budget, (temperature, top_k), seed in itertools.product(budgets, [(0.0, None), (1.0, None), (1.5, 5)], range(3)):
        reply = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=budget,
                                temperature=temperature, top_k=top_k, seed=seed)
        assert reply["complete"] is True and reply["cut_off"] is False, (budget, seed)
        assert len(reply["tokens"]) <= budget
        value = cd.forced_value(reply["text"])
        assert value is not None, reply["text"]
        assert cd.has_shape(value, fields)
        assert all(step["allowed_count"] >= 1 for step in reply["steps"])
    # With the budget exactly the fewest tokens, the reply is exactly that long.
    tight = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=fewest, temperature=1.0, seed=0)
    assert len(tight["tokens"]) == fewest


class Adversary(torch.nn.Module):
    """A stand-in model that never wants to finish: every step, it scores highest the
    token whose next state is furthest from a whole document (with `letters`, any
    token of letters above all, which keeps a string open for ever). It reads the reply so far
    through the grammar to know the state. Random weights do not test the budget rule;
    this does."""

    def __init__(self, constraint, prompt_length: int, block_size: int, letters: bool):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))  # so `parameters()` names a device
        self.constraint, self.prompt_length, self.letters = constraint, prompt_length, letters
        # Uncached, so every call sees the whole sequence (the loop's path for a model
        # without the causal mask).
        self.config = SimpleNamespace(block_size=block_size, use_causal_mask=False)

    def forward(self, idx, cache=None):
        state = self.constraint.grammar.start()
        for id_ in idx[0, self.prompt_length:].tolist():
            state = self.constraint.transitions(state)[id_]
        row = torch.full((self.constraint.vocab_size,), -5.0)
        for id_, following in self.constraint.transitions(state).items():
            text = self.constraint.texts[id_]
            fewest = self.constraint.distance(following)
            row[id_] = 10.0 * (100 if fewest is None else fewest) + len(text)
            if self.letters and text.isalpha():
                row[id_] += 1000.0
        return row.expand(1, idx.shape[1], -1).clone(), None


@pytest.mark.parametrize("kind", TOKENISERS)
@pytest.mark.parametrize("grammar", GRAMMARS)
@pytest.mark.parametrize("letters", [False, True], ids=["furthest", "letters"])
def test_a_model_that_never_wants_to_finish_is_still_closed_within_the_budget(kind, grammar, letters):
    tokeniser = TOKENISERS[kind]()
    constraint = cd.Constraint(GRAMMARS[grammar](), cd.token_texts(tokeniser))
    prompt = card_prompt(tokeniser)
    fewest = constraint.distance(constraint.grammar.start())
    for budget in sorted({fewest, fewest + 1, fewest + 5, fewest + 40}):
        model = Adversary(constraint, len(prompt), len(prompt) + budget, letters)
        for temperature, top_k in [(0.0, None), (1.0, None), (3.0, 2)]:
            reply = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=budget,
                                    temperature=temperature, top_k=top_k, seed=budget)
            assert reply["complete"] is True and len(reply["tokens"]) <= budget, reply["text"]
            assert cd.has_shape(cd.forced_value(reply["text"]), RECORD if grammar == "record" else None)
    # Greedy, the adversary uses the whole budget, and only the budget rule closes it:
    # its last steps record the grammar-allowed tokens the rule removed.
    if grammar == "object":
        greedy = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=budget)
        assert len(greedy["tokens"]) == budget and greedy["complete"]
        assert greedy["steps"][-1]["budget_removed"] > 0
        assert greedy["steps"][1]["budget_removed"] == 0
        for step in greedy["steps"]:
            state = jg.run(constraint.grammar, tokeniser.decode(greedy["tokens"][:step["index"]]))[0]
            assert step["allowed_count"] + step["budget_removed"] == len(constraint.transitions(state))


def test_forced_generation_stops_when_the_object_closes():
    tokeniser = char_tokeniser()
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    model = model_for(tokeniser.vocab_size)
    prompt = card_prompt(tokeniser)
    reply = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=30, temperature=1.0, seed=4)
    assert reply["text"].endswith("}")
    assert len(reply["tokens"]) == len(reply["steps"]) <= 30
    assert reply["stopped"] == "complete"


def test_each_step_records_what_the_model_wanted_and_what_it_was_allowed():
    tokeniser = char_tokeniser()
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), cd.token_texts(tokeniser))
    model = model_for(tokeniser.vocab_size)
    prompt = card_prompt(tokeniser)
    reply = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=30, temperature=0.0, seed=0)
    # Check each step against the model's own logits, recomputed here without a cache.
    sequence = list(prompt)
    for step in reply["steps"]:
        with torch.no_grad():
            logits = model(torch.tensor([sequence]))[0][0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        top = torch.topk(probs, 5)
        assert [entry["id"] for entry in step["wanted"]] == top.indices.tolist()
        assert [entry["prob"] for entry in step["wanted"]] == pytest.approx(top.values.tolist(), abs=1e-5)
        assert step["vocab_size"] == tokeniser.vocab_size
        assert 0.0 <= step["allowed_share"] <= 1.0 + 1e-6
        assert step["removed_share"] == pytest.approx(1.0 - step["allowed_share"])
        assert step["forced"] is (step["allowed_count"] == 1)
        assert len(step["allowed_top"]) == min(5, step["allowed_count"])
        # Greedy: the token drawn is the allowed token the model scored highest.
        assert step["token"] == step["allowed_top"][0]["id"]
        assert step["forward_ms"] >= 0 and step["pick_ms"] >= step["mask_ms"] >= 0
        sequence.append(step["token"])
    # The fixed text of the record is forced one character at a time.
    assert all(step["forced"] for step in reply["steps"][:9])  # {"name":"
    assert reply["text"].startswith('{"name":"')


def test_the_allowed_share_is_the_models_own_probability_on_allowed_tokens():
    tokeniser = char_tokeniser()
    texts = cd.token_texts(tokeniser)
    constraint = cd.Constraint(jg.ShapeGrammar(RECORD), texts)
    model = model_for(tokeniser.vocab_size)
    prompt = card_prompt(tokeniser)
    reply = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=30, temperature=1.0, seed=2)
    sequence, state = list(prompt), constraint.grammar.start()
    for index, step in enumerate(reply["steps"]):
        with torch.no_grad():
            logits = model(torch.tensor([sequence]))[0][0, -1].float()
        allowed = constraint.allowed(state, 30 - index)
        share = float(torch.softmax(logits, dim=-1)[sorted(allowed)].sum())
        assert step["allowed_share"] == pytest.approx(share, abs=1e-5)
        assert step["allowed_count"] == len(allowed)
        state = allowed[step["token"]]
        sequence.append(step["token"])


def test_a_free_reply_runs_to_the_limit_with_the_same_draws():
    tokeniser = char_tokeniser()
    model = model_for(tokeniser.vocab_size)
    prompt = card_prompt(tokeniser)
    reply = cd.free_reply(model, tokeniser, prompt, max_new_tokens=20, temperature=1.0, seed=3)
    assert len(reply["tokens"]) == 20 and reply["text"] == tokeniser.decode(reply["tokens"])
    again = cd.free_reply(model, tokeniser, prompt, max_new_tokens=20, temperature=1.0, seed=3)
    assert again["tokens"] == reply["tokens"]


def test_the_same_seed_gives_the_same_forced_reply_with_or_without_the_causal_mask_cache():
    tokeniser = char_tokeniser()
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    prompt = card_prompt(tokeniser)
    model = model_for(tokeniser.vocab_size)
    first = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=30, temperature=1.0, seed=5)
    second = cd.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=30, temperature=1.0, seed=5)
    assert first["tokens"] == second["tokens"]
    # A model without the causal mask has no cache; it is run on the whole text each step.
    unmasked = model_for(tokeniser.vocab_size, use_causal_mask=False)
    reply = cd.forced_reply(unmasked, tokeniser, constraint, prompt, max_new_tokens=30, temperature=1.0, seed=5)
    assert reply["complete"] and cd.forced_value(reply["text"]) is not None


def test_a_reply_past_the_context_is_refused():
    tokeniser = char_tokeniser()
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    model = model_for(tokeniser.vocab_size)
    with pytest.raises(ValueError, match="context"):
        cd.forced_reply(model, tokeniser, constraint, [1] * 60, max_new_tokens=10)


def test_an_infeasible_constraint_is_refused_before_any_step():
    tokeniser = char_tokeniser("the cat sat on the mat")
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    model = model_for(tokeniser.vocab_size)
    with pytest.raises(cd.NotFeasible, match="begins with `{`"):
        cd.forced_reply(model, tokeniser, constraint, [1, 2], max_new_tokens=10)


def test_the_prompt_marks_characters_the_vocabulary_lacks():
    tokeniser = char_tokeniser("Name: Ada")
    encoded = cd.encode_prompt(tokeniser, "Name: Zoe")
    assert encoded["unknown_positions"] == [6, 7]  # Z and o are not in "Name: Ada"
    assert encoded["ids"] == tokeniser.encode("Name: Zoe")
    # A byte-pair vocabulary has every byte, so nothing is unknown.
    assert cd.encode_prompt(bpe_tokeniser(), "Name: Zoe")["unknown_positions"] == []


# The cost of the allowed set on the largest vocabulary the lab allows


def synthetic_bpe(vocab_size: int = 8192, seed: int = 0) -> BPETokeniser:
    """A byte-pair tokeniser of `vocab_size` tokens made from random merges of printable
    ASCII tokens (each at most 12 bytes): no training text is needed, and tokens of
    letters and punctuation are the hard case for the allowed set, since most of them
    can go inside a string."""
    rng = random.Random(seed)
    lengths = {byte: 1 for byte in range(BYTE_COUNT)}
    printable = [byte for byte in range(0x20, 0x7F)]
    pool = list(printable)
    merges, seen = [], set()
    while len(merges) < vocab_size - BYTE_COUNT:
        left, right = rng.choice(pool), rng.choice(pool)
        if (left, right) in seen or lengths[left] + lengths[right] > 12:
            continue
        seen.add((left, right))
        new = BYTE_COUNT + len(merges)
        lengths[new] = lengths[left] + lengths[right]
        merges.append((left, right, 2))
        pool.append(new)
    return BPETokeniser(merges)


def test_the_allowed_set_on_the_largest_bpe_vocabulary():
    # Measured on the owner's Mac (Mac14,5, 12 hardware threads), 28 December 2026, 1-minute
    # load average 30 to 40 (other agents' work), 8,192 tokens: see the design's phase 3
    # "as built" notes for the numbers. This test checks the two methods agree there and
    # records the times; it asserts no time.
    tokeniser = synthetic_bpe()
    texts = cd.token_texts(tokeniser)
    assert len(texts) == 8192
    for grammar in (jg.ShapeGrammar(RECORD), jg.ObjectGrammar()):
        constraint = cd.Constraint(grammar, texts)
        for prefix in ["", "{", '{"name":"Ad', '{"name":"Ada","count":1']:
            state, refused = jg.run(grammar, prefix)
            assert refused is None
            started = time.perf_counter_ns()
            simple = constraint.transitions_simple(state)
            simple_ms = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            trie = constraint.transitions(state)
            trie_ms = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            constraint.transitions(state)
            remembered_ms = (time.perf_counter_ns() - started) / 1e6
            assert trie == simple
            print(f"{type(grammar).__name__} {prefix!r}: {len(trie)} allowed; every token {simple_ms:.1f} ms, "
                  f"trie {trie_ms:.1f} ms, remembered {remembered_ms:.3f} ms")


def test_the_mask_puts_minus_infinity_on_every_token_not_allowed():
    mask = cd.mask([1, 3], 5)
    assert mask.tolist() == [-math.inf, 0.0, -math.inf, 0.0, -math.inf]
    logits = torch.tensor([5.0, 1.0, 9.0, 2.0, 0.0])
    probs = torch.softmax(logits + mask, dim=-1)
    assert probs[[0, 2, 4]].tolist() == [0.0, 0.0, 0.0]
    assert float(probs.sum()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cd.mask([], 5)


def test_json_dumps_check_of_the_reply_text_agrees_with_the_machine():
    # A sanity check on the test's own reading: a forced reply's text is ASCII JSON.
    tokeniser = bpe_tokeniser()
    constraint = cd.Constraint(jg.ObjectGrammar(), cd.token_texts(tokeniser))
    model = model_for(tokeniser.vocab_size)
    for seed in range(4):
        reply = cd.forced_reply(model, tokeniser, constraint, card_prompt(tokeniser), max_new_tokens=40,
                                temperature=1.2, seed=seed)
        assert reply["text"].isascii()
        assert json.loads(reply["text"]) == cd.forced_value(reply["text"])
