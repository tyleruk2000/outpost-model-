import math

import torch


def test_greedy_and_top_one_pick_the_highest_score(answer):
    scores = torch.tensor([-1., 2., 4., 3.])
    rng = torch.Generator().manual_seed(19)
    for temperature, top_k in [(0., None), (1., 1)]:
        picked = answer(scores, temperature, top_k, rng)
        assert isinstance(picked, int)
        assert picked == 2

    # Even nearly tied scores must use the greedy branch below the threshold.
    near_tie = torch.tensor([0., .000001, 0.])
    assert all(answer(near_tie, .00009, None, rng) == 1 for _ in range(8))


def test_draws_follow_temperature_and_top_k(answer):
    # Temperature 2 halves the log scores. The retained weights are 2 and 4,
    # so id 2 should be picked about two thirds of the time.
    scores = torch.tensor([0., math.log(4), math.log(16)])
    rng = torch.Generator().manual_seed(319)
    draws = [answer(scores, 2., 2, rng) for _ in range(1024)]
    assert set(draws) == {1, 2}
    assert abs(draws.count(2) / len(draws) - 2 / 3) < .065


def test_same_seed_replays_draws_and_unrestricted_k_keeps_all_tokens(answer):
    scores = torch.zeros(3)

    def draw(k):
        rng = torch.Generator().manual_seed(7)
        return [answer(scores, 1., k, rng) for _ in range(64)]

    for k in (None, 0, 4):
        first = draw(k)
        assert set(first) == {0, 1, 2}
        assert draw(k) == first
