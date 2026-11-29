"""Give characters stable ids and translate in both directions."""


def test_ids_follow_unicode_order_and_reserve_zero(answer):
    tokeniser = answer("🙂b a🙂")
    assert tokeniser.vocab_size == 5
    assert tokeniser.encode("🙂? aab") == [4, 0, 1, 2, 2, 3]
    assert tokeniser.decode([4, 0, 1, 2, 2, 3]) == "🙂� aab"


def test_known_text_round_trips_and_order_of_training_text_does_not_matter(answer):
    text = "e\u0301\né"  # A combining accent and an accented letter are distinct characters.
    prompt = "é\ne\u0301"
    first = answer(text)
    second = answer(text[::-1])
    assert first.encode(prompt) == second.encode(prompt)
    assert len(first.encode(prompt)) == len(prompt)
    assert first.decode(first.encode(prompt)) == prompt


def test_empty_training_text_keeps_one_unknown_id(answer):
    tokeniser = answer("")
    assert tokeniser.vocab_size == 1
    assert tokeniser.encode("") == []
    assert tokeniser.decode([]) == ""
    assert tokeniser.encode("é🙂") == [0, 0]
