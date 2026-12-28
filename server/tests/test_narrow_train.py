"""The narrow lesson's GPT arm: the loss on the answer only, the two answer modes, and a short run's record."""

import torch

from modellab.narrow import answer, examples, train, words


def test_the_targets_are_the_answer_characters_and_the_closing_full_stop_only():
    idx, targets = train.batch(["vat>bat.", "ab>."])
    ids = train.TOKENISER.encode
    assert idx.shape == targets.shape == (2, 7)
    assert idx[0].tolist() == ids("vat>bat")
    # Position 3 is ">": it predicts "b"; positions before it carry no loss.
    assert targets[0].tolist() == [train.IGNORE] * 3 + ids("bat.")
    assert targets[1].tolist() == [train.IGNORE] * 2 + ids(".") + [train.IGNORE] * 4
    assert idx[1].tolist() == ids("ab>") + [train.PAD] * 4


def test_tiny_with_the_alphabet_has_107008_parameters():
    model = train.make_model(train.settings(), 0)
    assert train.parameters(model) == 107_008
    again = train.make_model(train.settings(), 0)
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))


class Fixed(torch.nn.Module):
    """A stand-in model whose next-character scores are the same at every position."""

    def __init__(self, favour: str, second: str | None = None):
        super().__init__()
        self.scores = torch.full((train.VOCAB_SIZE,), -10.0)
        self.scores[train.TOKENISER.encode(favour)[0]] = 5.0
        if second:
            self.scores[train.TOKENISER.encode(second)[0]] = 4.0

    def forward(self, idx):
        return self.scores.expand(idx.shape[0], idx.shape[1], -1).clone(), None


def test_held_decoding_never_leaves_the_list_and_can_offer_nothing():
    allowed = answer.Allowed(["bat", "bath", "cat"])
    # A model that always favours ".": the empty answer, nothing, is the likeliest.
    assert answer.held_offers(Fixed("."), ["vat"], allowed) == {"vat": None}
    # A model that always favours "z", which no word holds: it is never written.
    found = answer.held(Fixed("z", "a"), ["vat", "qqq"], allowed)
    for ranked in found.values():
        assert ranked and all(text in {"", "bat", "bath", "cat"} for text, _ in ranked)
        assert len(ranked) <= answer.BEAM


def test_free_decoding_can_write_anything_and_stops_at_the_full_stop():
    assert answer.free(Fixed("."), ["vat"]) == {"vat": ""}
    written = answer.free(Fixed("z"), ["vat"])["vat"]
    assert written == "z" * answer.MAX_ANSWER


def test_a_short_run_on_the_sample_keeps_a_whole_record():
    listed = words.sample()
    lines = examples.training_lines(listed, examples.split(listed), "new").lines
    seen = []
    trained = train.train(lines, 0, train.settings(steps=30), check=lambda model: {"dev": 0},
                          progress=lambda step, curve: seen.append(step))
    record = trained.record()
    assert record["steps_done"] == 30 and record["ended"] == "complete"
    assert [point["step"] for point in record["curve"]] == [0, 30] and seen == [0, 30]
    assert record["curve"][0]["loss"] is None and record["curve"][1]["loss"] > 0
    assert record["parameters"] == 107_008 and record["weight_bytes"] == 428_032


def test_stop_ends_between_updates():
    calls = []

    def stop():
        calls.append(1)
        if len(calls) > 5:
            raise train.Stopped

    trained = train.train(["vat>bat."], 0, train.settings(steps=50), check_stop=stop)
    assert trained.ended == "stopped" and trained.steps_done == 5
