import torch


def test_a_query_can_see_itself_and_earlier_keys(answer):
    scores = torch.tensor([[2., 8., 1.], [-4., 0., 5.], [3., -1., 6.]])
    hidden = float("-inf")
    expected = torch.tensor([[2., hidden, hidden], [-4., 0., hidden], [3., -1., 6.]])
    torch.testing.assert_close(answer(scores), expected)


def test_all_batches_and_heads_give_future_tokens_zero_weight(answer):
    scores = torch.arange(36, dtype=torch.float32).reshape(2, 2, 3, 3)
    weights = answer(scores).softmax(dim=-1)
    assert weights.shape == (2, 2, 3, 3)
    assert torch.count_nonzero(weights.triu(diagonal=1)) == 0
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 2, 3))
    assert torch.all(weights.diagonal(dim1=-2, dim2=-1) > 0)
