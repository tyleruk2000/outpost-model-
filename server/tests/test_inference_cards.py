"""The inference lesson's record cards (`modellab/inference/cards.py`), phase 3."""

import pytest

from modellab.inference import cards
from modellab.inference import constrained as cd
from modellab.inference import json_grammar as jg


def test_a_card_is_its_prompt_and_its_values():
    card = cards.card("Ada", 3)
    assert card == {"prompt": "Name: Ada. Count: 3.\nJSON: ", "values": {"name": "Ada", "count": 3}}


def test_the_same_seed_gives_the_same_cards():
    assert cards.cards(seed=0) == cards.cards(seed=0)
    assert cards.cards(seed=0) != cards.cards(seed=1)
    assert len(cards.cards(seed=0)) == cards.CARD_COUNT == 32
    assert len(cards.cards(seed=0, count=5)) == 5


def test_every_card_comes_from_the_fixed_lists():
    for card in cards.cards(seed=3):
        assert card["values"]["name"] in cards.NAMES
        assert card["values"]["count"] in cards.COUNTS
        assert card["prompt"] == cards.card(card["values"]["name"], card["values"]["count"])["prompt"]


def test_the_correct_reply_to_every_card_is_a_record_of_the_default_shape():
    # So "right" can be reached: the card's values written as JSON pass the grammar,
    # the shape checker and the value checker.
    grammar = jg.ShapeGrammar(cards.SHAPE)
    for card in cards.cards(seed=0):
        reply = cards.answer(card)
        state, refused = jg.run(grammar, reply)
        assert refused is None and grammar.complete(state)
        value = cd.forced_value(reply)
        assert cd.has_shape(value, cards.SHAPE) and cd.is_right(value, card["values"])


def test_a_count_outside_the_list_is_refused():
    with pytest.raises(ValueError):
        cards.cards(seed=0, count=0)
