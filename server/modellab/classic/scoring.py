"""Score every model on the same held-back rows, the same way.

Each scorer gives, for every held-back position, the chance that the next piece
starts a word *and* the chance that it does not. Keeping both, rather than taking
1 − chance, matters for the N-gram and GPT scores: their chances are sums over many
vocabulary entries, and subtracting a sum that rounds to 1.0 from 1 would give 0 and
an infinite loss where the model actually gave a small but real chance.
"""

import math
import time

import numpy as np

from modellab.classic.logistic import log_loss_from_scores, sigmoid

# The threshold for counting an answer right: "yes" when the chance is above one half.
THRESHOLD = 0.5


def metrics(yes: np.ndarray, no: np.ndarray, target: np.ndarray) -> dict:
    """Mean log loss, accuracy and the four counts of the confusion table.

    `yes` and `no` are each row's chance of each answer (R,); `target` the answers.
    """
    yes = np.asarray(yes, dtype=np.float64)  # (R,)
    no = np.asarray(no, dtype=np.float64)  # (R,)
    target = np.asarray(target)  # (R,)
    losses = np.where(target == 1, -np.log(yes), -np.log(no))  # (R,) nats per row
    said_yes = yes > THRESHOLD
    return {
        "log_loss": float(losses.mean()),
        "accuracy": float((said_yes == (target == 1)).mean()),
        "true_yes": int((said_yes & (target == 1)).sum()), "false_yes": int((said_yes & (target == 0)).sum()),
        "true_no": int((~said_yes & (target == 0)).sum()), "false_no": int((~said_yes & (target == 1)).sum()),
    }


def from_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(yes, no) chances from scores, each computed directly so neither rounds to 0."""
    return sigmoid(scores), sigmoid(-np.asarray(scores, dtype=np.float64))


def score_metrics(scores: np.ndarray, target: np.ndarray) -> dict:
    """`metrics` for a model that gives scores (logits); its log loss is computed stably."""
    yes, no = from_scores(scores)
    result = metrics(yes, no, target)
    result["log_loss"] = log_loss_from_scores(scores, target)
    return result


# [excerpt: classic_ngram_word_start]
def ngram_word_start(model, ids: list[int], starts: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The count model's chance of a word-start piece at positions 1 ... count.

    Its chance for one ID is (count + α) / (row total + α × V). Adding that up over
    every ID that starts a word gives (Σ counts of those IDs + α × S) / (row total + α × V),
    with S the number of such IDs. The "no" chance adds up the other V − S IDs the
    same way.
    """
    start_ids = np.flatnonzero(starts)  # (S,)
    start_set = set(start_ids.tolist())
    size, alpha, short = model.vocab_size, model.alpha, model.order - 1
    yes, no = np.empty(count), np.empty(count)
    for i in range(1, count + 1):
        history = tuple(ids[max(0, i - short):i])
        row = model.rows.get(history)
        total = row.total if row else 0
        seen_start = sum(n for target, n in row.counts.items() if target in start_set) if row else 0
        denominator = total + alpha * size
        yes[i - 1] = (seen_start + alpha * len(start_ids)) / denominator
        no[i - 1] = (total - seen_start + alpha * (size - len(start_ids))) / denominator
    return yes, no
# [/excerpt]


def gpt_word_start(gpt, ids: list[int], starts: np.ndarray, *, check_stop, batches) -> tuple[np.ndarray, np.ndarray]:
    """A saved GPT's chance of a word-start piece at positions 1 ... len(ids) − 1.

    Each position sees up to the GPT's full context of preceding IDs. The softmax
    turns the last position's scores into chances over the whole vocabulary; the
    chances of the word-start IDs are added up, and those of the others separately.
    `batches` yields ranges of positions small enough to score together.
    """
    # Imported here: examples/classic_models runs the other scorers without PyTorch.
    import torch

    history = gpt.model.config.block_size
    mask = torch.as_tensor(starts.astype(bool))  # (V,)
    yes, no = [], []
    for batch in batches:
        check_stop()
        windows = [ids[max(0, i - history):i] for i in batch]
        logits = gpt.forward_logits_batch(windows, bounded_cpu=True)  # each (T_i, V)
        last = torch.stack([window[-1] for window in logits]).double()  # (b, V)
        chances = last.softmax(dim=-1)  # (b, V)
        yes.extend(chances[:, mask].sum(dim=-1).tolist())
        no.extend(chances[:, ~mask].sum(dim=-1).tolist())
    return np.array(yes), np.array(no)


def timed(work):
    """Run `work()` and return (its result, the seconds it took on this machine's clock)."""
    began = time.perf_counter()
    value = work()
    return value, time.perf_counter() - began


def share_baseline(train_target: np.ndarray, held_target: np.ndarray) -> dict:
    """The floor every model should beat: give every held-back row the training share of "yes"."""
    share = float(np.clip(np.mean(train_target), 1e-12, 1 - 1e-12))
    yes = np.full(len(held_target), share)
    return metrics(yes, 1 - yes, held_target) | {"share": share, "log_odds": math.log(share / (1 - share))}
