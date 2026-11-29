import math

import torch
from torch import nn


def causal_head(q, k, v):
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    future = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
    weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return weights @ v, weights


def test_two_heads_choose_different_mixtures(answer):
    # At position 1, head 0 gives the new token 3/4 of its weight, head 1 gives it 1/4.
    x = torch.tensor([[[0., 1.], [1., 0.]]])
    qkv = nn.Linear(2, 6)
    proj = nn.Linear(2, 2)
    with torch.no_grad():
        qkv.weight.copy_(torch.tensor([
            [0., 0.], [0., 0.],                         # queries are both 1 (bias)
            [math.log(3), 0.], [0., math.log(3)],       # keys
            [4., 0.], [0., 4.],                         # values, before their biases
        ]))
        qkv.bias.copy_(torch.tensor([1., 1., 0., 0., 2., 4.]))
        proj.weight.copy_(torch.tensor([[1., 1.], [-1., 1.]]))
        proj.bias.copy_(torch.tensor([1., -2.]))

    # Joined heads give [2, 8] then [5, 7]. The projection mixes each pair.
    expected = torch.tensor([[[11., 4.], [13., 0.]]])
    torch.testing.assert_close(answer(x, qkv, proj, 2, causal_head), expected)


def test_changing_a_later_token_leaves_earlier_outputs_alone(answer):
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10
    qkv, proj = nn.Linear(4, 12), nn.Linear(4, 4)
    before = answer(x, qkv, proj, 2, causal_head)
    changed = x.clone()
    changed[:, -1] += 10
    after = answer(changed, qkv, proj, 2, causal_head)
    assert before.shape == (2, 3, 4)
    torch.testing.assert_close(after[:, :-1], before[:, :-1])


def test_the_supplied_head_decides_what_each_group_returns(answer):
    # A head that reads only its own position gives each row of values back unchanged.
    def read_self(q, k, v):
        # Two batches, two positions and 6 / 3 = 2 numbers per head.
        assert q.shape == k.shape == v.shape == (2, 2, 2)
        weights = torch.eye(2).expand(2, 2, 2)
        return v, weights

    x = torch.arange(24, dtype=torch.float32).reshape(2, 2, 6)
    qkv, proj = nn.Linear(6, 18), nn.Linear(6, 6)
    expected = proj(qkv(x)[..., 12:])
    torch.testing.assert_close(answer(x, qkv, proj, 3, read_self), expected)
