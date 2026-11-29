"""Train a small next-token model with the twelve exercise answers on the lab's sample text."""

from functools import partial

import torch
from torch import nn

from modellab.datasets.store import SAMPLE_PATH
from modellab.model.gpt import GPT, GPTConfig
from modellab.training.loop import get_batch, make_optimiser
from solutions import load_answers

CONTEXT = 16


class ExerciseGPT(nn.Module):
    """Reuse the lab's trainable tables and layers. The exercise answers do the forward pass."""

    def __init__(self, vocab_size, answers):
        super().__init__()
        self.answers = answers
        config = GPTConfig(vocab_size=vocab_size, block_size=CONTEXT, n_layer=2, n_head=2, n_embd=32)
        self.weights = GPT(config)

    def embed(self, ids):
        """Look up token and position vectors with exercise 3."""
        return self.answers.embeddings(ids, self.weights.tok_emb, self.weights.pos_emb)

    def apply_block(self, layer, stream):
        """Connect the mask, single head, several heads and MLP to exercise 8."""
        def head(q, k, v):
            return self.answers.attention_head(q, k, v, self.answers.causal_mask)

        def attention(x):
            return self.answers.multi_head_attention(
                x, layer.attn.qkv, layer.attn.proj, self.weights.config.n_head, head
            )

        def feed_forward(x):
            return self.answers.mlp(x, layer.mlp.fc, layer.mlp.proj)

        return self.answers.block(stream, layer.ln_1, attention, layer.ln_2, feed_forward)

    def forward(self, ids):
        """Score the next token at each input position with exercise 9."""
        blocks = [partial(self.apply_block, layer) for layer in self.weights.blocks]
        return self.answers.full_model(ids, self.embed, blocks, self.weights.ln_f, self.weights.head)


def main():
    """Train for twenty CPU updates, then sample a continuation from the start of the text."""
    torch.set_num_threads(1)
    torch.manual_seed(24)
    generator = torch.Generator().manual_seed(24)
    answers = load_answers()
    text = SAMPLE_PATH.read_text(encoding="utf-8")

    # Train on the character IDs after one pair merge. The new token gets the next unused ID.
    chars = answers.char_tokeniser(text)
    new_id = chars.vocab_size
    pair, merged_ids = answers.merge_step(chars.encode(text), new_id)
    ids = torch.tensor(merged_ids, dtype=torch.long)
    model = ExerciseGPT(chars.vocab_size + int(pair is not None), answers)
    optimiser = make_optimiser(model, learning_rate=0.003, weight_decay=0.1)
    for step in range(1, 21):
        inputs, targets = get_batch(ids, batch_size=8, block_size=CONTEXT, generator=generator)
        loss = answers.training_step(model, optimiser, inputs, targets, answers.loss)
        print(f"step {step}  loss {loss:.4f}")

    sampled = merged_ids[:6]
    model.eval()
    with torch.no_grad():
        for _ in range(32):
            # Keep the newest context window and read the scores after its last token.
            window = torch.tensor([sampled[-CONTEXT:]])
            logits = model(window)[0, -1]  # (V,)
            sampled.append(answers.sample_token(logits, 0.8, 8, generator))

    character_ids = []
    for token in sampled:
        if token == new_id and pair is not None:
            character_ids.extend(pair)
        else:
            character_ids.append(token)
    print(f"Sample: {chars.decode(character_ids)}")


if __name__ == "__main__":
    main()
