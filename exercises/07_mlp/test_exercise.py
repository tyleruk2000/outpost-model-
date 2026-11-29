import torch
from torch import nn


def test_widen_bend_and_project_one_token(answer):
    x = torch.tensor([[[2., -2.]]])
    fc, proj = nn.Linear(2, 8), nn.Linear(8, 2)
    with torch.no_grad():
        fc.weight.zero_()
        fc.bias.zero_()
        fc.weight[6, 0], fc.weight[7, 1] = 1., 1.
        fc.bias[6], fc.bias[7] = -1., 1.
        proj.weight.zero_()
        proj.weight[:, 6:] = torch.tensor([[1., -1.], [1., 1.]])
        proj.bias.copy_(torch.tensor([1., 2.]))

    # GELU(1) is about 0.841345 and GELU(-1) about -0.158655.
    expected = torch.tensor([[[2., 2.6826895]]])
    torch.testing.assert_close(answer(x, fc, proj), expected)


def test_each_token_is_transformed_independently(answer):
    fc, proj = nn.Linear(3, 12), nn.Linear(12, 3)
    x = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
    out = answer(x, fc, proj)
    assert out.shape == (2, 3, 3)
    for batch in range(2):
        for position in range(3):
            token = x[batch:batch + 1, position:position + 1]
            alone = answer(token, fc, proj)
            torch.testing.assert_close(out[batch, position], alone[0, 0])
