"""Compare queries with keys, then gather values in the resulting proportions."""

import math

import torch


def test_scaled_scores_give_known_weights_and_weighted_values(answer):
    # D = 4. The first query's scaled scores are [0, log(3)], so its odds are 1 to 3.
    q = torch.tensor([[[2., 0., 0., 0.], [0., 0., 0., 0.]]])
    k = torch.tensor([[[0., 0., 0., 0.], [math.log(3), 0., 0., 0.]]])
    v = torch.tensor([[[0., 4., 2., -2.], [8., 0., 2., 2.]]])
    out, weights = answer(q, k, v)
    assert out.shape == (1, 2, 4)
    assert weights.shape == (1, 2, 2)
    torch.testing.assert_close(weights, torch.tensor([[[0.25, 0.75], [0.5, 0.5]]]))
    torch.testing.assert_close(out, torch.tensor([[[6., 1., 2., 1.], [4., 2., 2., 0.]]]))


def test_mask_applies_before_softmax_and_sequences_stay_separate(answer):
    def hide_future(scores):
        future = torch.tensor([[False, True], [False, False]])
        return scores.masked_fill(future, -torch.inf)

    q = k = torch.zeros(2, 2, 1)
    v = torch.tensor([[[2.], [8.]], [[3.], [5.]]])
    out, weights = answer(q, k, v, hide_future)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 2))
    torch.testing.assert_close(out, torch.tensor([[[2.], [5.]], [[3.], [4.]]]))
    assert torch.all(weights[:, 0, 1] == 0)
    v[:, 1] += 100
    changed, _ = answer(q, k, v, hide_future)
    torch.testing.assert_close(changed[:, 0], out[:, 0])


def test_values_keys_and_queries_can_all_learn(answer):
    q = torch.tensor([[[1.], [2.]]], requires_grad=True)
    k = torch.tensor([[[-1.], [1.]]], requires_grad=True)
    v = torch.tensor([[[3.], [5.]]], requires_grad=True)
    out, _ = answer(q, k, v)
    out.sum().backward()
    for vector in (q, k, v):
        assert vector.grad is not None
        assert torch.isfinite(vector.grad).all()
        assert vector.grad.abs().sum() > 0
