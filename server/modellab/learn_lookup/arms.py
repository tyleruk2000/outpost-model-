"""Train and ask the lab's own small GPTs, and search the notes, for the four arms.

Every step uses the lab's existing code: the GPT in `model/gpt.py`, the batches,
optimiser and update in `training/loop.py`, the sampler in `model/sampling.py`, the
knowledge-base lab's prompt layout (`knowledge/prompts.py`) and its BM25 search
(`knowledge/lexical.py`). Nothing here is written to disk: the trained weights live
only for the run, and the record keeps their SHA-256 and size.
"""

from collections.abc import Callable
from dataclasses import dataclass
import copy
import hashlib
import time

import torch

from modellab.knowledge import lexical
from modellab.knowledge.prompts import assemble_text
from modellab.model.gpt import GPT, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import GLOBAL_RNG_LOCK, get_batch, make_optimiser, training_step

# How often a loss value is kept for the record's loss curve (every this many updates).
LOSS_EVERY = 10


@dataclass(frozen=True)
class Recipe:
    """Every setting of one comparison. The record keeps all of them."""

    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    # 256 characters holds a whole practice piece (instructions, passage, question and
    # answer, about 150), so most training windows that contain an answer also contain
    # the passage it was read from.
    block_size: int = 256
    practice_items: int = 3000
    practice_seed: int = 0
    base_steps: int = 1500
    base_batch: int = 16
    base_rate: float = 3e-3
    notes_steps: int = 150
    notes_batch: int = 8
    notes_rate: float = 1e-3
    # Windows of the notes are shorter than the model's context, so each update reads a
    # different stretch of the 267-character notes rather than all of it in one place.
    notes_window: int = 64
    scratch_rate: float = 3e-3
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    passages: int = 1
    max_new_tokens: int = 24

    def shape(self, vocab_size: int) -> GPTConfig:
        """The model shape every arm shares."""
        return GPTConfig(vocab_size=vocab_size, n_layer=self.n_layer, n_head=self.n_head,
                         n_embd=self.n_embd, block_size=self.block_size)


def tokeniser(texts: list[str]) -> CharTokeniser:
    """One character tokeniser for every arm, built from the training texts only."""
    return CharTokeniser.train("".join(texts))


def new_model(recipe: Recipe, vocab_size: int, seed: int) -> GPT:
    """A GPT with fresh random weights drawn from `seed`."""
    # Building a model draws from PyTorch's shared generator; the lab's lock keeps
    # another thread from drawing in between (training/loop.py GLOBAL_RNG_LOCK).
    with GLOBAL_RNG_LOCK:
        torch.manual_seed(seed)
        return GPT(recipe.shape(vocab_size))


def copy_model(model: GPT) -> GPT:
    """An independent copy, so training the copy leaves the original's weights unchanged."""
    return copy.deepcopy(model)


def weights_digest(model: GPT) -> tuple[str, int]:
    """SHA-256 of every weight in name order, and their size in bytes as 32-bit floats."""
    digest = hashlib.sha256()
    size = 0
    for name, tensor in sorted(model.state_dict().items()):
        raw = tensor.detach().to(torch.float32).contiguous().numpy().tobytes()
        digest.update(name.encode())
        digest.update(raw)
        size += len(raw)
    return digest.hexdigest(), size


def parameters(model: GPT) -> int:
    """How many numbers the model learns (tied tables counted once)."""
    return sum(p.numel() for p in model.parameters())


def train(model: GPT, ids: list[int], *, steps: int, batch: int, rate: float, recipe: Recipe, seed: int,
          window: int, check_stop: Callable[[], None], progress: Callable[[int], None]) -> dict:
    """Next-token training on `ids` for `steps` updates; returns what was measured.

    Each update reads `batch` random windows of `window` tokens and their targets,
    the same tokens shifted one place (training/loop.py get_batch), then takes one
    AdamW step at a constant rate."""
    if len(ids) <= window:
        raise ValueError(f"The training text has {len(ids)} tokens; a window needs more than {window}.")
    data = torch.tensor(ids)  # (N,)
    generator = torch.Generator().manual_seed(seed)
    optimiser = make_optimiser(model, rate, recipe.weight_decay)
    model.train()
    losses, wall, cpu = [], time.perf_counter(), time.process_time()
    for step in range(1, steps + 1):
        check_stop()
        inputs, targets = get_batch(data, batch, window, generator)  # (B, T), (B, T)
        loss, _ = training_step(model, optimiser, inputs, targets, rate, recipe.grad_clip)
        if step % LOSS_EVERY == 0 or step in (1, steps):
            losses.append([step, loss])
        progress(step)
    model.eval()
    return {"steps": steps, "batch": batch, "rate": rate, "window": window, "tokens_seen": steps * batch * window,
            "text_tokens": len(ids), "losses": losses,
            "wall_ms": (time.perf_counter() - wall) * 1000, "process_cpu_ms": (time.process_time() - cpu) * 1000}


class Passage:
    """One note as a search candidate: the knowledge-base lab's search reads `id` and `text`."""

    def __init__(self, name: str, text: str):
        self.id, self.text = name, text


def search(notes: list[dict], question: str, recipe: Recipe) -> dict:
    """BM25 over the notes of one snapshot, each note one passage; the top `passages` go into the input."""
    started = time.perf_counter()
    candidates = [Passage(note["name"], note["text"]) for note in notes]
    corpus = lexical.index(candidates)
    terms, rows = lexical.rank_bm25(corpus, candidates, question, lambda: None, lambda *_: None)
    texts = {item.id: item.text for item in candidates}
    ranked = [{"name": row.chunk_id, "score": row.score, "rank": row.rank, "text": texts[row.chunk_id]}
              for row in rows]
    chosen = [row for row in ranked if row["rank"] is not None][:recipe.passages]
    return {"ranked": ranked, "chosen": chosen, "terms": [term.term for term in terms if term.document_frequency],
            "wall_ms": (time.perf_counter() - started) * 1000}


def prompt(question: str, passages: list[dict]) -> str:
    """The exact input text: the knowledge-base lab's layout, with or without passages."""
    text, _ = assemble_text(question, [{"id": item["name"], "text": item["text"]} for item in passages])
    return text


def ask(model: GPT, tok: CharTokeniser, text: str, recipe: Recipe, check_stop: Callable[[], None]) -> dict:
    """Continue `text` greedily (the most likely token each time) until a line break or the token limit."""
    ids = tok.encode(text)
    # A longer input keeps its newest tokens: the model reads at most block_size at once.
    kept = ids[-recipe.block_size:]
    started, out, reason = time.perf_counter(), [], "length"
    with torch.inference_mode():
        for event in generate(model, tok, kept, max_new_tokens=recipe.max_new_tokens, temperature=1.0, top_k=1, seed=0):
            check_stop()
            out.append(event["token"]["id"])
            if event["token"]["text"] == "\n":
                reason = "line_break"
                break
    return {"output": tok.decode(out), "input_tokens": len(ids), "dropped_input_tokens": len(ids) - len(kept),
            "unknown_input_tokens": sum(1 for i in ids if i == tok.unknown_id),
            "output_tokens": len(out), "stopped": reason, "wall_ms": (time.perf_counter() - started) * 1000}
