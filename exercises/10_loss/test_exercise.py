import math

import torch


def test_mean_over_tokens_and_sequences(answer):
    # The probabilities of the four correct tokens are 3/4, 1/2, 1/4 and 1/2.
    logits = torch.tensor([[[0., math.log(3)], [0., 0.]],
                           [[math.log(3), 0.], [0., 0.]]])
    targets = torch.tensor([[1, 0], [1, 1]])
    expected = -(math.log(.75) + math.log(.5) + math.log(.25) + math.log(.5)) / 4
    measured = answer(logits, targets)
    assert measured.shape == ()
    torch.testing.assert_close(measured, torch.tensor(expected))


def test_large_scores_give_finite_loss_and_gradients(answer):
    # Equal scores give equal odds, even far from zero. Raising the correct
    # score should reduce loss, which makes its gradient negative.
    logits = torch.tensor([[[1000., 1000.], [-1000., -1000.]]], requires_grad=True)
    measured = answer(logits, torch.tensor([[1, 0]]))
    torch.testing.assert_close(measured, torch.tensor(math.log(2)))
    measured.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[[.25, -.25], [-.25, .25]]]))
