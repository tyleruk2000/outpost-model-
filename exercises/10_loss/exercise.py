from torch import Tensor


def loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Return the mean next-token cross-entropy as a differentiable scalar tensor.

    logits (B, T, V) holds V raw scores at each position. targets (B, T)
    already holds the id of the token that comes next at each position.
    Average the negative natural log probabilities of those ids over all
    B times T predictions. The result should stay finite for large scores.
    """
    raise NotImplementedError("Measure how much probability the model gave the targets.")
