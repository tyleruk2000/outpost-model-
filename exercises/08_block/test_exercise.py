import torch
from torch import nn


def test_second_branch_reads_the_updated_stream(answer):
    x = torch.tensor([[[1., 3.]]])
    # eps=0 gives exact [-1, 1] for this token, whose variance is non-zero.
    norm1 = nn.LayerNorm(2, elementwise_affine=False, eps=0.)
    norm2 = nn.LayerNorm(2, eps=0.)
    with torch.no_grad():
        norm2.weight.fill_(2.)
        norm2.bias.fill_(1.)

    def attention(row):
        return 2 * row.flip(-1)

    def feed_forward(row):
        return 3 * row

    # Attention adds [2, -2], leaving [3, 1]. The second norm gives [3, -1].
    expected = torch.tensor([[[12., -2.]]])
    torch.testing.assert_close(answer(x, norm1, attention, norm2, feed_forward), expected)


def test_zero_updates_carry_the_stream_and_its_gradient_through(answer):
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()
    norm = nn.LayerNorm(4)
    out = answer(x, norm, torch.zeros_like, norm, torch.zeros_like)
    torch.testing.assert_close(out, x)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
