"""Look up a vector for each id and add the vector for its position."""

import torch
from torch import nn


def test_same_token_at_different_positions_in_two_sequences(answer):
    token = nn.Embedding.from_pretrained(torch.tensor([[1., 2.], [3., 4.], [5., 6.]]))
    position = nn.Embedding.from_pretrained(torch.tensor([[8., 0.], [0., 9.], [7., 7.]]))
    ids = torch.tensor([[2, 2], [0, 1]])
    vectors = answer(ids, token, position)
    assert vectors.shape == (2, 2, 2)
    expected = torch.tensor([[[13., 6.], [5., 15.]], [[9., 2.], [3., 13.]]])
    torch.testing.assert_close(vectors, expected)


def test_repeated_ids_and_shared_positions_accumulate_gradients(answer):
    token = nn.Embedding(3, 1)
    position = nn.Embedding(3, 1)
    vectors = answer(torch.tensor([[1, 1], [2, 1]]), token, position)
    vectors.sum().backward()
    torch.testing.assert_close(token.weight.grad, torch.tensor([[0.], [3.], [1.]]))
    torch.testing.assert_close(position.weight.grad, torch.tensor([[2.], [2.], [0.]]))
