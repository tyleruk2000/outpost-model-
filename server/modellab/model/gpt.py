"""A small GPT: the decoder-only transformer behind GPT-2, written out in full.

Read this file top to bottom to see how a language model turns token ids into a guess
at the next token. With the default switches, for a batch of B sequences of T tokens each:

1. Embeddings. Each token id is looked up in a table to get a vector of C numbers,
   and a second table adds a vector for each position (first token, second token...).
   The result, one vector per token, is called the residual stream.
2. Blocks, repeated n_layer times. Each block reads the residual stream, works out
   something useful, and adds it back in:
   - attention lets each token gather information from the tokens before it;
   - the MLP (a small two-layer network) then works on each token on its own.
3. Unembedding. A final layer norm, then a projection from C numbers back to one
   score (a "logit") per vocabulary entry. The highest scores are the model's best
   guesses for the token that comes next.

Training compares those guesses with the token that really came next (the loss, at
the end of `GPT.forward`) and nudges every weight to make the right token likelier.

Shapes in the comments use these letters:
    B  batch size: how many sequences are processed at once
    T  sequence length: how many tokens each sequence has
    C  embedding width (`n_embd`): how many numbers describe each token
    H  number of attention heads (`n_head`)
    D  head size, C // H: how many numbers each head works with
    V  vocabulary size: how many different tokens there are

Two kinds of marker comment tie this file to the app, and `source/excerpts.py` reads
them: `# [excerpt: NAME]` ... `# [/excerpt]` mark a region a screen shows, and a
trailing `[step: ID]` names the Walkthrough step that line performs (both are left out
of the code the app shows).
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from modellab.model.edits import NO_EDITS, Edits, LayerEdits


@dataclass
class GPTConfig:
    """The numbers that fix a model's shape: its vocabulary, depth, width and context."""

    vocab_size: int  # V: how many different token ids the tokeniser can produce
    n_layer: int  # how many blocks are stacked one after another
    n_head: int  # H: how many attention heads each block has
    n_embd: int  # C: the width of the residual stream
    block_size: int  # the longest sequence the model can read at once (its context)
    dropout: float = 0.0  # the fraction of activations zeroed during training

    # Switches that each leave one part of the architecture out ("break it"). Every
    # part is there by default; training a model without one is the clearest way to
    # see what that part is for. Each is a plain `if` where the part is built or used.
    use_position: bool = True  # add a position embedding to each token
    use_causal_mask: bool = True  # stop each token from attending to later tokens
    use_residual: bool = True  # add each layer's output to the residual stream
    use_layer_norm: bool = True  # normalise the stream before each layer and at the end
    use_mlp: bool = True  # give each block an MLP after its attention
    tie_weights: bool = True  # score next tokens with the token embedding table itself


# Starting points for the Train screen. The parameter counts are for a vocabulary of
# about a hundred tokens; nearly all the parameters are in the blocks, and a block
# holds about 12 * C * C of them, so width matters far more than vocabulary here.
PRESETS: dict[str, dict] = {
    "tiny": dict(n_layer=2, n_head=2, n_embd=64, block_size=64),  # about 0.1 M
    "small": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),  # about 0.8 M
    "medium": dict(n_layer=6, n_head=6, n_embd=288, block_size=256),  # about 6 M
}


@dataclass
class Capture:
    """What the Explore views want to see from inside one forward pass.

    Create one empty, pass it to `GPT.forward`, and read it afterwards. Everything in
    it is detached from autograd and copied to the CPU, so holding on to it costs no
    memory on an accelerator and cannot affect training.
    """

    tok_emb: Tensor | None = None  # (B, T, C): the token embedding of each input token
    pos_emb: Tensor | None = None  # (T, C): the position embedding of each position, if any
    # One per layer, (B, H, T, T): how much each token (row) attends to each earlier
    # token (column). With a cache the columns cover every cached token too.
    attn: list[Tensor] = field(default_factory=list)
    # n_layer + 1 entries, (B, T, C): the residual stream after the embeddings, then
    # after each block. Feeding any of them to `GPT.unembed` is the "logit lens".
    resid: list[Tensor] = field(default_factory=list)

    # Opt in only for a size-checked teaching capture. Non-finite masked scores
    # are represented by the corresponding boolean exclusion in the evidence.
    detailed: bool = False
    scaled_scores: list[Tensor] = field(default_factory=list)
    excluded: list[Tensor] = field(default_factory=list)
    # A single-sequence inspector can retain one head/query row. The detailed
    # Explore trace leaves this unset and retains its usual complete matrices.
    selected_attention: tuple[int, int] | None = None

    def attention_values(self, values: Tensor, *, exclusions: bool = False) -> Tensor:
        """Retain attention scores or the exclusion mask, optionally for one query row."""
        selected = self.selected_attention
        if selected is not None:
            head, query = selected
            values = values[0, head, query]
        result = _keep(torch.isneginf(values) if exclusions else values)
        return result.clone() if selected is not None else result


# Per layer, the keys and values computed so far, each (B, H, T_so_far, D).
#
# When generating, each new token only needs its own query, key and value: the keys
# and values of earlier tokens do not change (a token never looks at what comes after
# it), so they can be kept from the previous step instead of being recomputed.
KVCache = list[tuple[Tensor, Tensor]]


def _keep(tensor: Tensor) -> Tensor:
    """A copy for a `Capture`: cut off from autograd, and on the CPU."""
    return tensor.detach().cpu()


# [excerpt: embeddings]
def embed_tokens(
    idx: Tensor, tok_emb: nn.Embedding, pos_emb: nn.Embedding | None, start: int = 0,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return the stream (B, T, C), token vectors (B, T, C) and position vectors (T, C),
    or None for the position vectors when that table is switched off.
    """
    tok = tok_emb(idx)  # (B, T, C) [step: tok_emb]
    # A model built without positions starts with the token vectors alone.
    if pos_emb is None:
        return tok, tok, None
    # Position vectors distinguish occurrences of the same token at different places.
    # A cached prompt already holds the positions before start.
    positions = torch.arange(start, start + idx.shape[1], device=idx.device)  # (T,)
    pos = pos_emb(positions)  # (T, C) [step: pos_emb]
    # Broadcast the same position vectors over every sequence in the batch.
    x = tok + pos  # (B, T, C) [step: add_emb]
    return x, tok, pos


# [/excerpt]


# [excerpt: attention]
def attention_scores(q: Tensor, k: Tensor) -> Tensor:
    """Compare queries (..., T, D) with keys (..., T_total, D) in each head."""
    # Dividing by sqrt(D) keeps wider heads from producing huge scores that
    # put nearly all the attention on one token after softmax.
    D = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (..., T, T_total) [step: scores]
    return scores


def causal_mask(scores: Tensor) -> Tensor:
    """Hide later keys in scores (..., T, T_total), including when earlier keys are cached."""
    T, T_total = scores.shape[-2:]
    # Query row i follows all cached keys, so it can see columns 0 to T_total - T + i.
    # Comparing positions also works on GPU backends without a boolean tril operation.
    offset = T_total - T
    rows = torch.arange(T, device=scores.device).unsqueeze(1)  # (T, 1)
    cols = torch.arange(T_total, device=scores.device).unsqueeze(0)  # (1, T_total)
    allowed = cols <= rows + offset  # (T, T_total)
    # Minus infinity becomes exactly zero under softmax.
    scores = scores.masked_fill(~allowed, float("-inf"))  # (..., T, T_total) [step: mask]
    return scores


class CausalSelfAttention(nn.Module):
    """Lets each token gather information from itself and the tokens before it.

    Every token makes three vectors from its residual stream:
      - a query: "what am I looking for?"
      - a key: "what do I contain?"
      - a value: "what will I pass on if someone attends to me?"
    The dot product of one token's query with another's key says how well they match.
    The scores are turned into weights that sum to 1 (the attention pattern), and each
    token's output is the weighted average of the values it attends to.

    There are several heads, each with its own smaller queries, keys and values, so
    different heads can look for different things (the previous token, the start of
    the word, a matching bracket...) at the same time.
    """

    def __init__(self, config: GPTConfig):
        """Make the layers for one attention step of `config`'s width and head count."""
        super().__init__()
        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.causal = config.use_causal_mask
        # One layer makes the queries, keys and values for all heads at once: it is
        # the same as three separate C -> C layers, side by side.
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Mixes the heads' outputs back together into one vector per token. Its
        # output is added to the residual stream, so it is a "residual projection".
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None = None, edits: LayerEdits = NO_EDITS,
        capture: Capture | None = None,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Attend over `x` (B, T, C), after any cached `past` keys and values, with
        any heads (or the bias) that `edits` switches off replaced.

        Returns the output (B, T, C), the attention pattern before dropout
        (B, H, T, T_total), and the keys and values for every position so far, for
        the cache.
        """
        B, T, C = x.shape
        H, D = self.n_head, self.head_size

        q, k, v = self.qkv(x).split(C, dim=-1)  # each (B, T, C) [step: qkv]
        # Split the C numbers of each token into H heads of D numbers, and move the
        # head dimension forward so each head is a separate (T, D) matrix.
        q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        k = k.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
        v = v.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)

        # With a cache, the new tokens' keys and values go after the earlier ones, so
        # the new tokens can attend to everything that came before them.
        if past is not None:
            past_k, past_v = past
            k = torch.cat([past_k, k], dim=2)  # (B, H, T_total, D)
            v = torch.cat([past_v, v], dim=2)  # (B, H, T_total, D)

        scores = attention_scores(q, k)  # (B, H, T, T_total)

        if capture is not None and capture.detailed:
            capture.scaled_scores.append(capture.attention_values(scores))

        # Break it: without the mask every token can see the tokens after it.
        # The model can learn to read the next token straight from the training text,
        # but has no such token to read when generating a continuation.
        if self.causal:
            scores = causal_mask(scores)  # (B, H, T, T_total)

        # Softmax turns each row of scores into weights between 0 and 1 that sum to 1.
        if capture is not None and capture.detailed:
            capture.excluded.append(capture.attention_values(scores, exclusions=True))
        pattern = F.softmax(scores, dim=-1)  # (B, H, T, T_total) [step: softmax]

        # Each token's output is its weighted average of the values. Dropout here
        # randomly ignores some links between tokens while training, so the model
        # cannot come to rely on any single one.
        out = self.attn_dropout(pattern) @ v  # (B, H, T, D) [step: mix]
        out = edits.edit_heads(out)  # (B, H, T, D): unchanged unless an edit names a head (edits.py)

        # Put the heads side by side again, then mix them.
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.proj(out)  # (B, T, C) [step: proj]
        # Unchanged, unless an edit takes this layer's bias back out (edits.py).
        out = edits.edit_attn_bias(out, self.proj.bias)  # (B, T, C)
        return out, pattern, (k, v)


# [/excerpt]


# [excerpt: mlp]
class MLP(nn.Module):
    """A small two-layer network applied to each token on its own.

    Attention moves information between tokens; the MLP is where each token works on
    what it has gathered. Much of what a model "knows" is thought to be stored in
    these weights.
    """

    def __init__(self, config: GPTConfig):
        """Make the two layers: widen to 4 * C, then back to C."""
        super().__init__()
        # Widening to four times the width gives the network room to compute many
        # features at once; four is the ratio GPT-2 used.
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        # Its output is added to the residual stream: a "residual projection".
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x: Tensor) -> Tensor:
        """Transform each token's vector in `x` (B, T, C) independently."""
        x = self.fc(x)  # (B, T, 4C) [step: mlp_up]
        # GELU is a smooth version of "keep positive numbers, zero negative ones".
        # Without a bend like this, two linear layers would be no more powerful
        # than one.
        x = F.gelu(x)  # (B, T, 4C) [step: gelu]
        x = self.proj(x)  # (B, T, C) [step: mlp_down]
        return x


# [/excerpt]


def _layer_norm(config: GPTConfig) -> nn.Module:
    """A layer norm of the stream's width, or, with the switch off, a layer that passes
    its input on unchanged."""
    # Break it: without layer norm nothing holds the size of the numbers steady, so
    # training is fragile, and a learning rate that suits the full model can diverge.
    if not config.use_layer_norm:
        return nn.Identity()
    return nn.LayerNorm(config.n_embd)


# [excerpt: block]
class Block(nn.Module):
    """One transformer block: attention, then the MLP if enabled.

    With residual connections each output is added to the stream. Information from
    the embeddings can flow straight through and a block can learn a correction.
    With `use_residual` off, each output replaces the current stream.
    """

    def __init__(self, config: GPTConfig):
        """Make the block's two layer norms, its attention and its MLP."""
        super().__init__()
        self.ln_1 = _layer_norm(config)  # a LayerNorm over C, or a pass-through with use_layer_norm off
        self.attn = CausalSelfAttention(config)
        self.ln_2 = _layer_norm(config)  # a LayerNorm over C, or a pass-through with use_layer_norm off
        # Break it: a block can be built with attention only, to see what the MLP adds.
        self.mlp = MLP(config) if config.use_mlp else None
        self.dropout = nn.Dropout(config.dropout)
        self.residual = config.use_residual

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None = None, edits: LayerEdits = NO_EDITS,
        capture: Capture | None = None,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Update the residual stream `x` (B, T, C), with any heads or MLP that
        `edits` switches off replaced.

        Returns the new residual stream (B, T, C), the attention pattern, and the
        keys and values for the cache (see `CausalSelfAttention.forward`).
        """
        # When enabled, layer norm subtracts the mean, divides by sqrt(variance + epsilon),
        # then applies a learned scale and shift before attention reads the vector.
        attn_out, pattern, kv = self.attn(self.ln_1(x), past, edits, capture=capture)  # (B, T, C) [step: ln1]
        attn_out = self.dropout(attn_out)  # (B, T, C)
        # Break it: without the residual connection each output replaces the stream
        # instead of being added to it. Training like that shows why the connection is
        # there: everything from the embeddings must pass through every layer, and the
        # gradient has no short path back to the first ones.
        x = (x + attn_out) if self.residual else attn_out  # (B, T, C) [step: add_attn, replace_attn]
        if self.mlp is not None:  # Break it: None in an attention-only block
            # `edit_mlp` passes the output on unchanged unless an edit names this MLP (edits.py).
            mlp_out = edits.edit_mlp(self.dropout(self.mlp(self.ln_2(x))))  # (B, T, C) [step: ln2]
            x = (x + mlp_out) if self.residual else mlp_out  # (B, T, C) [step: add_mlp, replace_mlp]
        return x, pattern, kv


# [/excerpt]


# [excerpt: loss]
def next_token_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """Return the average negative log probability of the correct token at each position."""
    # The loss is zero for a model that is always certain and correct.
    # Cross-entropy scores a uniform guess over V tokens at ln(V), about 4.6 for
    # a vocabulary of 100. Training pushes it down by raising the target probabilities.
    # Give cross_entropy one row of raw scores per guess. It applies log-softmax itself.
    flat_logits = logits.flatten(0, 1)  # (B*T, V)
    flat_targets = targets.flatten()  # (B*T,)
    return F.cross_entropy(flat_logits, flat_targets)  # a single number


# [/excerpt]


class GPT(nn.Module):
    """The whole model: embeddings, a stack of blocks, and the unembedding."""

    def __init__(self, config: GPTConfig):
        """Make every layer for `config` and give the weights their starting values."""
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(
                f"The width ({config.n_embd}) must divide evenly into "
                f"{config.n_head} heads."
            )
        self.config = config

        # Two lookup tables: one vector per token id, and one per position.
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)  # (V, C)
        # Without this table the token carries no explicit position vector. A causal
        # mask can still give clues to order by changing which tokens each one sees.
        self.pos_emb = None
        if config.use_position:
            self.pos_emb = nn.Embedding(config.block_size, config.n_embd)  # (block_size, C)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = _layer_norm(config)  # a LayerNorm over C, or a pass-through with use_layer_norm off
        # The output projection turns a C-wide vector into one score per token.
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: the output projection uses the token embedding table itself.
        # A token's embedding then serves both to read it in and to score it as the
        # next token, so tokens used alike end up alike both ways, and the model has
        # V * C fewer numbers to learn. Break it: untied, the projection has its own
        # V * C weights, to see what tying saves.
        if config.tie_weights:
            self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Start every weight as small random numbers, as GPT-2 does.

        Small random weights make an untrained model guess every token about equally,
        and different weights let different parts learn different things.
        """
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        # Every block adds two outputs to the residual stream, so with many blocks the
        # stream would grow large. Shrinking the layers that write to it by
        # 1 / sqrt(2 * n_layer) keeps its size about the same however deep the model.
        scale = 1 / math.sqrt(2 * self.config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=0.02 * scale)
            if block.mlp is not None:  # None in a block built with attention only
                nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=0.02 * scale)

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        capture: Capture | None = None,
        cache: KVCache | None = None,
        edits: Edits | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Score every possible next token after each position of `idx` (B, T).

        - `targets` (B, T), the true next token at each position, adds the loss.
        - `capture`, an empty `Capture`, is filled with what happened inside.
        - `cache`, an empty list on the first call, makes later calls take only the
          new tokens in `idx`; it is updated in place with every layer's keys and
          values. Positions carry on from the number of tokens already cached.
        - `edits`, an `Edits`, replaces the outputs of the heads, MLPs and attention
          biases it names.

        Returns the logits (B, T, V) and the loss, or None without `targets`.
        """
        T = idx.shape[1]
        # Without the mask a token's keys and values depend on the tokens after it,
        # so the ones kept from an earlier step go out of date: a cache would be wrong.
        if cache is not None and not self.config.use_causal_mask:
            raise ValueError("A model without the causal mask cannot use the key-value cache.")
        # A mean over positions needs every position at once, not just the new ones.
        if cache is not None and edits is not None:
            raise ValueError("Edits cannot be combined with the key-value cache.")
        past_length = cache[0][0].shape[2] if cache else 0
        if past_length + T > self.config.block_size:
            raise ValueError(
                f"{past_length + T} tokens is more than this model's context of "
                f"{self.config.block_size}."
            )

        x, tok, pos = embed_tokens(idx, self.tok_emb, self.pos_emb, past_length)
        x = self.dropout(x)  # (B, T, C)

        if capture is not None:
            capture.tok_emb = _keep(tok)
            capture.pos_emb = _keep(pos) if pos is not None else None
            capture.resid.append(_keep(x))

        for layer, block in enumerate(self.blocks):
            past = cache[layer] if past_length > 0 else None
            layer_edits = edits.layer(layer) if edits is not None else NO_EDITS
            x, pattern, kv = block(x, past, layer_edits, capture=capture)  # (B, T, C)
            if cache is not None:
                # The first call fills the cache; later calls replace each layer's
                # entry with the longer one that now includes the new tokens.
                if len(cache) > layer:
                    cache[layer] = kv
                else:
                    cache.append(kv)
            if capture is not None:
                capture.attn.append(_keep(pattern))
                capture.resid.append(_keep(x))

        logits = self.unembed(x)  # (B, T, V)

        loss = None
        if targets is not None:
            loss = next_token_loss(logits, targets)

        return logits, loss

    # [excerpt: unembed]
    def unembed(self, resid: Tensor) -> Tensor:
        """Turn residual-stream vectors (B, T, C) into next-token scores (B, T, V).

        This is the last step of every forward pass. It can also be applied to the
        residual stream part-way through the model (the "logit lens"), to see what
        the model would guess if it stopped at that layer.
        """
        # The final layer norm puts the stream back to a steady size, like the
        # layer norms inside each block.
        x = self.ln_f(resid)  # (B, T, C) [step: ln_f]
        # Each score is the dot product of the vector with one token's embedding
        # (when the weights are tied): the more alike they are, the likelier that token.
        logits = self.head(x)  # (B, T, V) [step: unembed]
        return logits

    # [/excerpt]

    def parameter_count(self) -> int:
        """How many numbers the model learns. The tied embedding is counted once."""
        return sum(parameter.numel() for parameter in self.parameters())
