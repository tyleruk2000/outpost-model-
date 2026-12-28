"""The GPT arm's two answer modes: free (greedy) and held to the word list (a beam of 3).

Both are given `typed>` and write one character at a time, in eval mode with no gradient,
many typed words at once (each step one forward pass over every live line, padded at the
end with id 0, which the causal mask keeps from changing any earlier position).

- **Free** (`free`): the likeliest character each step, until `.` or `MAX_ANSWER`
  characters. Its answer can be any string; "" (it wrote `.` at once) is nothing, and an
  answer in no word list is counted as "not a word".
- **Held** (`held`): only characters that keep an offerable word possible are allowed, and
  `.` only after a whole offerable word or at once (the empty answer, nothing, is one of
  the beam's choices). The `BEAM` likeliest partial answers by summed log-probability are
  kept each step; it ends when the kept ones are all finished. Its answer is the likeliest
  finished one; it can never be a word outside the list.
"""

import torch

from .examples import END, SEPARATOR
from .train import PAD, TOKENISER

BEAM = 3
MAX_ANSWER = 32
CHUNK = 512
END_ID = TOKENISER.encode(END)[0]


def _last_logits(model, texts: list[str]) -> torch.Tensor:
    """Log-probabilities (N, V) of the next character after each text."""
    rows = []
    for start in range(0, len(texts), CHUNK):
        part = texts[start:start + CHUNK]
        encoded = [TOKENISER.encode(text) for text in part]
        width = max(len(ids) for ids in encoded)
        idx = torch.full((len(part), width), PAD, dtype=torch.long)
        for row, ids in enumerate(encoded):
            idx[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        logits, _ = model(idx)
        last = torch.tensor([len(ids) - 1 for ids in encoded])
        rows.append(torch.log_softmax(logits[torch.arange(len(part)), last], dim=-1))
    return torch.cat(rows) if rows else torch.empty(0, TOKENISER.vocab_size)


def free(model, typed: list[str]) -> dict[str, str]:
    """Each typed word's greedy answer ("" for nothing)."""
    was = model.training
    model.eval()
    answers = {word: "" for word in typed}
    live = list(dict.fromkeys(typed))
    written = {word: "" for word in live}
    with torch.no_grad():
        for _ in range(MAX_ANSWER):
            if not live:
                break
            logp = _last_logits(model, [word + SEPARATOR + written[word] for word in live])
            best = logp.argmax(-1).tolist()
            still = []
            for word, choice in zip(live, best):
                if choice == END_ID:
                    continue
                written[word] += TOKENISER.decode([choice]) if choice != PAD else ""
                if choice == PAD:
                    continue
                still.append(word)
            live = still
    model.train(was)
    answers.update(written)
    return answers


class Allowed:
    """The characters that keep an offerable word possible after a partial answer."""

    def __init__(self, offerable):
        self.words = set(offerable)
        self.next: dict[str, set[int]] = {}
        for word in self.words:
            for i in range(len(word)):
                self.next.setdefault(word[:i], set()).add(TOKENISER.encode(word[i])[0])
        self.next.setdefault("", set())

    def ids(self, partial: str) -> list[int]:
        found = set(self.next.get(partial, ()))
        if partial == "" or partial in self.words:
            found.add(END_ID)
        return sorted(found)


def held(model, typed: list[str], allowed: Allowed, beam: int = BEAM) -> dict[str, list[tuple[str, float]]]:
    """Each typed word's finished answers held to the list, likeliest first (at most `beam`), with summed
    log-probabilities; "" is nothing."""
    was = model.training
    model.eval()
    unique = list(dict.fromkeys(typed))
    beams = {word: [("", 0.0, False)] for word in unique}
    with torch.no_grad():
        for _ in range(MAX_ANSWER + 1):
            live = [(word, text, score) for word in unique for text, score, done in beams[word] if not done]
            if not live:
                break
            logp = _last_logits(model, [word + SEPARATOR + text for word, text, _ in live])
            pools: dict[str, list] = {word: [entry for entry in beams[word] if entry[2]] for word in unique}
            for row, (word, text, score) in enumerate(live):
                for choice in allowed.ids(text):
                    value = score + float(logp[row, choice])
                    if choice == END_ID:
                        pools[word].append((text, value, True))
                    elif len(text) < MAX_ANSWER:
                        pools[word].append((text + TOKENISER.decode([choice]), value, False))
            for word in unique:
                if any(not done for _, _, done in beams[word]):
                    beams[word] = sorted(pools[word], key=lambda entry: (-entry[1], entry[0]))[:beam]
    model.train(was)
    return {word: [(text, score) for text, score, done in sorted(beams[word], key=lambda e: (-e[1], e[0])) if done]
            for word in unique}


def held_offers(model, typed: list[str], allowed: Allowed) -> dict[str, str | None]:
    """Each typed word's held offer: the likeliest finished answer, None when it is nothing."""
    found = held(model, typed, allowed)
    return {word: (ranked[0][0] or None) if ranked else None for word, ranked in found.items()}


def free_offers(model, typed: list[str]) -> dict[str, str | None]:
    """Each typed word's free offer: its greedy answer, None when it is nothing."""
    return {word: (text or None) for word, text in free(model, typed).items()}
