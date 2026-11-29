"""Exercise 3. Turn token ids and their positions into vectors."""

import torch
from torch import Tensor, nn


def embeddings(ids: Tensor, token_table: nn.Embedding, position_table: nn.Embedding) -> Tensor:
    """Return one vector of width C for every id in a batch of B sequences of length T.

    At [b, t], add row ids[b, t] of the (V, C) token table and row t of the
    (context length, C) position table. Positions start at 0 in each sequence.
    The result has shape (B, T, C). Keep both tables connected to autograd so
    the model can learn the rows it used.
    """
    raise NotImplementedError("Look up and add the two embeddings in exercise 03.")
