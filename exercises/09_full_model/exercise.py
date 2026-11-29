from collections.abc import Callable, Iterable

from torch import Tensor


def full_model(
    ids: Tensor,
    embed: Callable[[Tensor], Tensor],
    blocks: Iterable[Callable[[Tensor], Tensor]],
    norm: Callable[[Tensor], Tensor],
    readout: Callable[[Tensor], Tensor],
) -> Tensor:
    """Return raw next-token scores (B, T, V) at every input position.

    Embed the integer ids (B, T) to give a stream (B, T, C). Pass that stream
    through each supplied block in order, then through the final norm. Each
    preserves the shape. Apply the readout to score all V tokens and keep
    the scores connected to the weights so the model can be trained.
    """
    raise NotImplementedError("Connect the embeddings, blocks, final norm and readout.")
