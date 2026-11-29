import torch


def test_each_position_gets_scores_after_both_blocks(answer):
    ids = torch.tensor([[0, 2, 1], [1, 0, 2]])
    table = torch.tensor([[0., 2.], [1., 2.], [2., 2.]])
    blocks = [lambda x: 2 * x, lambda x: x + torch.tensor([1., -1.])]

    def centre(x):
        return x - x.mean(dim=-1, keepdim=True)

    def readout(x):
        return torch.stack([x[..., 0], x[..., 1], 2 * x[..., 0]], dim=-1)

    # Token 0 follows [0, 2] -> [0, 4] -> [1, 3] -> [-1, 1] -> [-1, 1, -2].
    scores = answer(ids, lambda i: table[i], blocks, centre, readout)
    expected = torch.tensor([[[-1., 1., -2.], [1., -1., 2.], [0., 0., 0.]],
                             [[0., 0., 0.], [-1., 1., -2.], [1., -1., 2.]]])
    assert scores.shape == (2, 3, 3)
    torch.testing.assert_close(scores, expected)


def test_causal_block_preserves_earlier_scores(answer):
    table = torch.tensor([[1.], [2.], [4.]])
    # A sum over the prefix is a small block that sees only the past and present.
    blocks = [lambda x: x.cumsum(dim=1)]
    identity = torch.nn.Identity()
    first = answer(torch.tensor([[0, 1, 2]]), lambda i: table[i], blocks, identity, identity)
    changed = answer(torch.tensor([[0, 1, 1]]), lambda i: table[i], blocks, identity, identity)
    torch.testing.assert_close(first, torch.tensor([[[1.], [3.], [7.]]]))
    torch.testing.assert_close(changed, torch.tensor([[[1.], [3.], [5.]]]))


def test_gradients_reach_the_input_embedding(answer):
    table = torch.nn.Embedding.from_pretrained(torch.tensor([[1.], [2.]]), freeze=False)
    ids = torch.tensor([[1, 1]])
    scores = answer(ids, table, [lambda x: x * 3], torch.nn.Identity(), lambda x: -x)
    scores.sum().backward()
    # Each of the two occurrences contributes -3 to that token's weight.
    torch.testing.assert_close(table.weight.grad, torch.tensor([[0.], [-6.]]))
