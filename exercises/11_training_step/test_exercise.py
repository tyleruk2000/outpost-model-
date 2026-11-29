import math

import pytest
import torch
from torch.nn import functional as F


def test_one_step_returns_starting_loss_and_moves_only_used_weights(answer):
    # Each embedding row holds the next-token scores for one input id.
    model = torch.nn.Embedding.from_pretrained(torch.zeros(2, 2), freeze=False)
    optimiser = torch.optim.SGD(model.parameters(), lr=.2)
    model.weight.grad = torch.ones_like(model.weight)  # left by the preceding batch

    def next_token_loss(scores, targets):
        return F.cross_entropy(scores.flatten(0, 1), targets.flatten())

    measured = answer(model, optimiser, torch.tensor([[0]]), torch.tensor([[1]]), next_token_loss)
    assert isinstance(measured, float)
    assert measured == pytest.approx(math.log(2))
    # At equal odds the gradient for target 1 is [+0.5, -0.5].
    torch.testing.assert_close(model.weight, torch.tensor([[-.1, .1], [0., 0.]]))


def test_uses_the_supplied_loss_and_optimiser_on_each_step(answer):
    model = torch.nn.Embedding.from_pretrained(torch.ones(2, 1), freeze=False)
    optimiser = torch.optim.SGD(model.parameters(), lr=.25)
    inputs = torch.tensor([[0, 1]])
    targets = torch.tensor([[3, 1]])

    def squared_error(scores, targets):
        return (scores.squeeze(-1) - targets).square().mean()

    before = answer(model, optimiser, inputs, targets, squared_error)
    again = answer(model, optimiser, inputs, targets, squared_error)
    assert [before, again] == pytest.approx([2., 1.125])
    torch.testing.assert_close(model.weight, torch.tensor([[1.875], [1.]]))
