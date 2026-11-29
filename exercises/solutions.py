"""Exercise answers adapted from the teaching code in modellab."""

from collections.abc import Callable, Iterable
from importlib import import_module
import math
import os
from types import SimpleNamespace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from modellab.model.gpt import MLP
from modellab.model.sampling import adjust, sample
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import compute_gradients


FUNCTIONS = {
    "01_char_tokeniser": "char_tokeniser",
    "02_bpe_merge_step": "merge_step",
    "03_embeddings": "embeddings",
    "04_one_attention_head": "attention_head",
    "05_causal_mask": "causal_mask",
    "06_multi_head_attention": "multi_head_attention",
    "07_mlp": "mlp",
    "08_block": "block",
    "09_full_model": "full_model",
    "10_loss": "loss",
    "11_training_step": "training_step",
    "12_sampling": "sample_token",
}


def load_answer(folder):
    """Find the exercise's public function in its learner file or in this module."""
    module = __name__ if os.environ.get("EXERCISE_SOLUTIONS") == "lab" else f"{folder}.exercise"
    return getattr(import_module(module), FUNCTIONS[folder])


def load_answers():
    """Collect the twelve functions by name so the script can connect them."""
    return SimpleNamespace(**{name: load_answer(folder) for folder, name in FUNCTIONS.items()})


def char_tokeniser(text: str) -> CharTokeniser:
    """Train the lab's character tokeniser on the supplied text."""
    return CharTokeniser.train(text)


def merge_step(ids: list[int], new_id: int) -> tuple[tuple[int, int] | None, list[int]]:
    """Run one iteration of the lab's BPE trainer on one chunk seen once."""
    counts = BPETokeniser._count_pairs([ids], [1])
    if not counts:
        return None, list(ids)
    pair = min(counts, key=lambda pair: (-counts[pair], pair))
    if counts[pair] < 2:
        return None, list(ids)
    return pair, BPETokeniser._merge_pair(ids, pair, new_id)


def embeddings(ids: Tensor, token_table: nn.Embedding, position_table: nn.Embedding) -> Tensor:
    """Apply the two lookups from GPT.forward starting at position zero."""
    positions = torch.arange(ids.shape[1], device=ids.device)  # (T,)
    return token_table(ids) + position_table(positions)  # (B, T, C)


def attention_head(
    q: Tensor, k: Tensor, v: Tensor, mask: Callable[[Tensor], Tensor] | None = None
) -> tuple[Tensor, Tensor]:
    """Apply the score, softmax and mixing steps from CausalSelfAttention.forward to one head."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, T, T)
    if mask is not None:
        scores = mask(scores)
    weights = torch.softmax(scores, dim=-1)  # (B, T, T), one row per query
    return weights @ v, weights  # (B, T, D), (B, T, T)


def causal_mask(scores: Tensor) -> Tensor:
    """Use the lab's position comparison for a window with no cached keys."""
    positions = torch.arange(scores.shape[-1], device=scores.device)
    allowed = positions.unsqueeze(0) <= positions.unsqueeze(1)  # (T, T)
    return scores.masked_fill(~allowed, float("-inf"))


def multi_head_attention(
    x: Tensor, qkv: nn.Linear, proj: nn.Linear, n_heads: int,
    head: Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]],
) -> Tensor:
    """Split and rejoin CausalSelfAttention's projections around the supplied head."""
    width = x.shape[-1]
    q, k, v = qkv(x).split(width, dim=-1)  # each (B, T, C)
    # The lab processes the head axis in parallel. Call the single-head answer for each slice.
    gathered = []
    for q_head, k_head, v_head in zip(
        q.chunk(n_heads, dim=-1), k.chunk(n_heads, dim=-1), v.chunk(n_heads, dim=-1)
    ):
        values, _ = head(q_head, k_head, v_head)  # (B, T, D)
        gathered.append(values)
    return proj(torch.cat(gathered, dim=-1))  # (B, T, C)


def mlp(x: Tensor, fc: nn.Linear, proj: nn.Linear) -> Tensor:
    """Run the lab's MLP forward pass with the caller's two trainable layers."""
    return MLP.forward(SimpleNamespace(fc=fc, proj=proj), x)


def block(
    x: Tensor, norm1: Callable[[Tensor], Tensor], attention: Callable[[Tensor], Tensor],
    norm2: Callable[[Tensor], Tensor], feed_forward: Callable[[Tensor], Tensor],
) -> Tensor:
    """Apply Block.forward's two residual additions with dropout off."""
    x = x + attention(norm1(x))  # (B, T, C)
    return x + feed_forward(norm2(x))  # (B, T, C)


def full_model(
    ids: Tensor,
    embed: Callable[[Tensor], Tensor],
    blocks: Iterable[Callable[[Tensor], Tensor]],
    norm: Callable[[Tensor], Tensor],
    readout: Callable[[Tensor], Tensor],
) -> Tensor:
    """Follow GPT.forward and GPT.unembed with the exercise's supplied layers."""
    stream = embed(ids)  # (B, T, C)
    for block in blocks:
        stream = block(stream)  # (B, T, C)
    return readout(norm(stream))  # (B, T, V)


def loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Apply GPT.forward's cross-entropy to one row per token."""
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def training_step(
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
) -> float:
    """Adapt the model and separate loss to the lab's forward/backward step."""
    def scores_and_loss(ids, next_ids):
        scores = model(ids)  # (B, T, V)
        return scores, loss_fn(scores, next_ids)

    _, measured = compute_gradients(scores_and_loss, optimiser, inputs, targets)
    optimiser.step()
    return measured.item()


def sample_token(
    logits: Tensor, temperature: float, top_k: int | None, generator: torch.Generator
) -> int:
    """Apply the two parts of the lab sampler to one position's scores."""
    return sample(adjust(logits, temperature, top_k), generator)
