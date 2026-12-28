"""The copying task: a text the lab writes, the pairs it writes, and a linear probe.

Each line of the text is some different random letters, a bar, and the same letters
again, so the second half can be predicted only from the first. Two forms:

- **fixed**: every line has 8 letters, so the letter to copy is always 9 positions back;
- **varying**: 4 to 12 letters, so the distance back changes from line to line.

The letters of one line are all different (drawn without replacement), so "the letter
after this one" is never ambiguous. A person makes the dataset on "Swap one activation"
(`POST /api/interventions/copying-dataset`) and trains it through Train like any run.

The **written pairs** are the same in both forms: a clean prompt of a newline, 8 different
letters, the bar and the first 3 letters again (13 characters, 13 tokens with a character
tokeniser), and a corrupted prompt with the fourth letter (position 4) changed to a letter
not in the line. The newline is there because every line of the text the model trained on
follows one: without it, a run that had learnt to copy (fixed form, seed 2, 2,000 updates at
0.001) named the clean answer after 3 of 50 written pairs, and after all 50 with it (review of
phase 4, 28 December 2026). The answers are the two fourth letters: what a model that copies
writes next. Because every pair has the same shape, a position means the same thing in
every pair, which is what lets a probe be trained across pairs.

The **linear probe** is a multinomial logistic regression trained to name the letter at
position 4 (the fourth letter) from one site's activations of the clean prompts. High accuracy on pairs it
was not trained on shows the letter can be read there by a straight cut through the
vectors; it does not show the model uses it there. Beside it, the same probe trained on
shuffled labels (the control) shows what a probe of this size reads from nothing.
"""

import random
import re
import time
from dataclasses import dataclass

import torch
from torch import Tensor

from modellab.interventions.hooks import residual_rows

FORMS = ("fixed", "varying")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
BAR = "|"
LINES = 20_000
FIXED_LETTERS = 8
VARYING_LETTERS = (4, 12)
# What Train's link fills in besides the dataset, tokeniser and seed: the Tiny preset's other
# defaults, with these updates and learning rate. Measured through Train on the CPU by the
# phase 4 review (28 December 2026; the design's "Review of phase 4" has every run): with
# Train's default learning rate of 0.003, 2,000 updates of the fixed form learnt to copy in 3
# of 9 different runs (the rest stayed at a validation loss of about 2.94, passing none of the 50
# written pairs); at 0.001, in 5 of 5 (seeds 0 to 4, 1.2 to 13.3 minutes each at load averages
# of 13 to 45), once the written pairs began with a newline (`TRIES`). The varying form, 6,000
# updates at 0.001: 5 of 5 (seeds 0 to 4, 2.0 to 3.5 minutes at load 4 to 13); it was not tried
# at 0.003 with the written pairs as they are now.
SUGGESTED = {"fixed": {"steps": 2_000, "learning_rate": 0.001},
             "varying": {"steps": 6_000, "learning_rate": 0.001}}
SUGGESTED_STEPS = {form: settings["steps"] for form, settings in SUGGESTED.items()}
# The lab's own tries of the suggested settings, and of Train's default learning rate, that the
# page reports: runs that learnt to copy (at least 45 of the 50 written pairs usable) of runs tried.
TRIES = {
    "fixed": {"suggested": {"learnt": 5, "runs": 5},
              "default_learning_rate": {"learning_rate": 0.003, "learnt": 3, "runs": 9}},
    "varying": {"suggested": {"learnt": 5, "runs": 5}, "default_learning_rate": None},
}
STUCK_LOSS = 2.94  # the validation loss a fixed-form run that did not learn stayed at, in those tries

PAIR_LETTERS = 8
COPIED = 3  # letters of the copy already written in a pair's prompt
LEAD = "\n"  # a written prompt starts a line, as every line of the text does after the first
CHANGED_LETTER = 3  # the letter a written pair changes: its fourth
CHANGED = len(LEAD) + CHANGED_LETTER  # that letter's position in the prompt
PROMPT_LENGTH = len(LEAD) + PAIR_LETTERS + 1 + COPIED

CHECK_SEED = 0  # "Check a pair the lab writes": the first pair of this seed
AVERAGE_SEED, AVERAGE_PAIRS = 1, 50
PROBE_TRAIN_SEED, PROBE_TRAIN = 2, 1_500
PROBE_TEST_SEED, PROBE_TEST = 3, 400
PROBE_STEPS = 300
PROBE_LEARNING_RATE = 0.05
PROBE_SEED = 0
CHANCE = 1 / len(LETTERS)

_TITLES = {"fixed": "fixed length", "varying": "varying length (4 to 12 letters)"}
_TITLE = re.compile(r"Copying task, (fixed length|varying length \(4 to 12 letters\)), seed (\d{1,9}), "
                    r"([0-9,]{1,7}) lines")


def _line(rng: random.Random, count: int) -> str:
    letters = "".join(rng.sample(LETTERS, count))
    return f"{letters}{BAR}{letters}"


def copying_text(form: str, seed: int, lines: int = LINES) -> str:
    """The copying text of `form` for `seed`: `lines` lines, each ending in a newline."""
    if form not in FORMS:
        raise ValueError(f"There is no copying form {form!r}.")
    rng = random.Random(f"copying-{form}-{seed}")
    low, high = (FIXED_LETTERS, FIXED_LETTERS) if form == "fixed" else VARYING_LETTERS
    return "".join(_line(rng, rng.randint(low, high)) + "\n" for _ in range(lines))


def dataset_title(form: str, seed: int, lines: int = LINES) -> str:
    """The dataset's name and its text source's title, from which the lab reads the form back."""
    return f"Copying task, {_TITLES[form]}, seed {seed}, {lines:,} lines"


def parse_title(title: str) -> tuple[str, int, int] | None:
    """(form, seed, lines) from a title `dataset_title` wrote, or None.

    A title alone is not trusted: `provenance` also checks the dataset's text against the
    text the lab writes for these values.
    """
    found = _TITLE.fullmatch(title)
    if found is None:
        return None
    form = next(name for name, words in _TITLES.items() if words == found.group(1))
    try:
        lines = int(found.group(3).replace(",", ""))
    except ValueError:
        return None
    if f"{lines:,}" != found.group(3):
        return None
    return form, int(found.group(2)), lines


@dataclass(frozen=True)
class WrittenPair:
    """A clean and a corrupted prompt that differ in their fourth letter, and the two answers."""

    clean: str
    corrupted: str
    clean_answer: str
    corrupted_answer: str


def _pairs(rng: random.Random, count: int, exclude: set[str]) -> list[WrittenPair]:
    found: list[WrittenPair] = []
    while len(found) < count:
        letters = rng.sample(LETTERS, PAIR_LETTERS + 1)
        first, other = letters[:PAIR_LETTERS], letters[PAIR_LETTERS]
        changed = [*first]
        changed[CHANGED_LETTER] = other
        clean = LEAD + "".join(first) + BAR + "".join(first[:COPIED])
        corrupted = LEAD + "".join(changed) + BAR + "".join(changed[:COPIED])
        if clean in exclude or corrupted in exclude:
            continue
        exclude.update((clean, corrupted))
        found.append(WrittenPair(clean, corrupted, first[CHANGED_LETTER], other))
    return found


def written_shape(clean: str, corrupted: str) -> bool:
    """Whether two prompts have the shape of a written pair: a newline, 8 different letters,
    the bar and the first 3 again, the corrupted prompt the same but for its fourth letter,
    which is a letter not in the clean line. Only for such a pair does a position mean what
    it means in the probe's training pairs, so only beside its maps is the probe drawn."""
    head = len(LEAD)
    if len(clean) != PROMPT_LENGTH or len(corrupted) != PROMPT_LENGTH:
        return False

    def letters(prompt: str) -> str | None:
        first = prompt[head:head + PAIR_LETTERS]
        if (prompt[:head] != LEAD or prompt[head + PAIR_LETTERS] != BAR or prompt[head + PAIR_LETTERS + 1:] != first[:COPIED]
                or not set(first) <= set(LETTERS) or len(set(first)) != PAIR_LETTERS):
            return None
        return first

    a, b = letters(clean), letters(corrupted)
    if a is None or b is None:
        return False
    differs = [i for i in range(PAIR_LETTERS) if a[i] != b[i]]
    return differs == [CHANGED_LETTER] and b[CHANGED_LETTER] not in a


def position_labels() -> list[str]:
    """What each position of a written pair holds: "line start", "letter 1" … "bar", "copy 1" …"""
    return (["line start"] * len(LEAD)
            + [f"letter {i + 1}" + (" (changed)" if i == CHANGED_LETTER else "") for i in range(PAIR_LETTERS)]
            + ["bar"] + [f"copy {i + 1}" for i in range(COPIED)])


def written_pairs(seed: int, count: int, *, exclude: set[str] | None = None) -> list[WrittenPair]:
    """`count` written pairs for `seed`, none of whose prompts is in `exclude` or repeated."""
    return _pairs(random.Random(f"copying-pairs-{seed}"), count, set(exclude or ()))


def probe_splits() -> tuple[list[WrittenPair], list[WrittenPair]]:
    """The probe's training and test pairs: other seeds than the averaged pairs, and no
    prompt shared between any two of the three sets."""
    taken = {prompt for pair in written_pairs(AVERAGE_SEED, AVERAGE_PAIRS) for prompt in (pair.clean, pair.corrupted)}
    train = written_pairs(PROBE_TRAIN_SEED, PROBE_TRAIN, exclude=taken)
    taken |= {prompt for pair in train for prompt in (pair.clean, pair.corrupted)}
    return train, written_pairs(PROBE_TEST_SEED, PROBE_TEST, exclude=taken)


# [excerpt: linear_probe]
def probe_accuracies(train_x: Tensor, train_y: Tensor, test_x: Tensor, test_y: Tensor, *,
                     shuffle: bool = False, classes: int = len(LETTERS), steps: int = PROBE_STEPS,
                     seed: int = PROBE_SEED, check_stop=None, progress=None) -> list[dict]:
    """Train one linear probe per site on (train_x, train_y) and score each on the held-out
    test pairs. `train_x` is (sites, pairs, numbers); each site has a probe of its own.

    A probe is one linear layer (a weight per input number and letter, and a bias per
    letter) followed by a softmax: a multinomial logistic regression. Its inputs are
    standardised with its training set's mean and spread. All sites are trained together
    in one batch, but each loss term and each Adam update touches only its own site's
    weights, so every probe learns from its own site alone. With `shuffle`, the training
    labels are shuffled first (the control): a probe then has nothing true to learn, so
    its test accuracy shows what chance and the probe's own size give.
    """
    generator = torch.Generator().manual_seed(seed)
    labels = train_y[torch.randperm(len(train_y), generator=generator)] if shuffle else train_y
    mean, spread = train_x.mean(1, keepdim=True), train_x.std(1, keepdim=True)
    spread = torch.where(spread > 0, spread, torch.ones_like(spread))  # a constant number stays 0
    x, held_out = (train_x - mean) / spread, (test_x - mean) / spread
    sites = x.shape[0]
    weight = (torch.randn(sites, x.shape[2], classes, generator=generator) * 0.01).requires_grad_()
    bias = torch.zeros(sites, 1, classes, requires_grad=True)
    optimiser = torch.optim.Adam([weight, bias], lr=PROBE_LEARNING_RATE)
    with torch.enable_grad():
        for step in range(steps):
            if check_stop is not None and step % 25 == 0:
                check_stop()
            optimiser.zero_grad()
            scores = torch.bmm(x, weight) + bias  # (sites, pairs, letters)
            # Summed over sites, so each site's gradient is that of its own mean loss.
            loss = torch.nn.functional.cross_entropy(scores.transpose(1, 2), labels.expand(sites, -1),
                                                     reduction="none").mean(1).sum()
            loss.backward()
            optimiser.step()
            if progress is not None:
                progress(step + 1)
    with torch.no_grad():
        right = ((torch.bmm(held_out, weight) + bias).argmax(-1) == test_y).sum(1).tolist()
    return [{"right": int(r), "tested": len(test_y), "accuracy": r / len(test_y)} for r in right]
# [/excerpt]


def probe_accuracy(train_x: Tensor, train_y: Tensor, test_x: Tensor, test_y: Tensor, **options) -> dict:
    """`probe_accuracies` for one site: `train_x` is (pairs, numbers)."""
    return probe_accuracies(train_x[None], train_y, test_x[None], test_y, **options)[0]


def letter_ids(tokeniser) -> dict[str, int] | None:
    """Each letter's, the bar's and the newline's one token id in `tokeniser`, or None if any is not one known token."""
    unknown = getattr(tokeniser, "unknown_id", None)
    found = {}
    for character in LETTERS + BAR + LEAD:
        ids = tokeniser.encode(character)
        if len(ids) != 1 or ids[0] == unknown:
            return None
        found[character] = ids[0]
    if any(tokeniser.encode(pair.clean) != [found[c] for c in pair.clean] for pair in written_pairs(CHECK_SEED, 3)):
        return None  # pieces that join letters: a pair would not line up letter for letter
    return found


def probe_map(model, ids: dict[str, int], check_stop=None, progress=None) -> dict:
    """The probe's held-out accuracy at every residual site (layer, position), with its control.

    Trained on the clean prompts of `PROBE_TRAIN` written pairs and scored on `PROBE_TEST`
    others (`probe_splits`); the label is the clean prompt's letter at position `CHANGED`.
    `progress(steps_done)` is called after each Adam step, of `2 * PROBE_STEPS` (the probe,
    then its control).
    """
    started = time.perf_counter()
    train, test = probe_splits()

    def encode(pairs):
        return [[ids[c] for c in pair.clean] for pair in pairs]

    letter = {c: i for i, c in enumerate(LETTERS)}
    train_y = torch.tensor([letter[pair.clean_answer] for pair in train])
    test_y = torch.tensor([letter[pair.clean_answer] for pair in test])
    train_a = residual_rows(model, encode(train), check_stop)
    test_a = residual_rows(model, encode(test), check_stop)
    layers = train_a.shape[0]

    def by_site(activations):  # (layers, pairs, T, C) -> (layers * T, pairs, C), a copy outside inference mode
        return activations.permute(0, 2, 1, 3).reshape(layers * PROMPT_LENGTH, activations.shape[1], -1).clone()

    x, held = by_site(train_a), by_site(test_a)
    found = probe_accuracies(x, train_y, held, test_y, check_stop=check_stop,
                             progress=None if progress is None else progress)
    shuffled = probe_accuracies(x, train_y, held, test_y, shuffle=True, check_stop=check_stop,
                                progress=None if progress is None else lambda done: progress(PROBE_STEPS + done))

    def grid(results):
        return [[results[layer * PROMPT_LENGTH + p]["accuracy"] for p in range(PROMPT_LENGTH)]
                for layer in range(layers)]

    accuracy, control = grid(found), grid(shuffled)
    return {"accuracy": accuracy, "control": control, "chance": CHANCE, "label_position": CHANGED,
            "train": {"pairs": len(train), "seed": PROBE_TRAIN_SEED}, "test": {"pairs": len(test), "seed": PROBE_TEST_SEED},
            "steps": PROBE_STEPS, "learning_rate": PROBE_LEARNING_RATE, "probe_seed": PROBE_SEED,
            "control_kind": "shuffled labels", "seconds": time.perf_counter() - started}


def _split_sha256(form: str, seed: int, lines: int) -> str:
    """The SHA-256 of the training split the lab's dataset builder makes of this text."""
    import hashlib

    from modellab.datasets.store import split_texts

    train, _ = split_texts([copying_text(form, seed, lines)])
    return hashlib.sha256(train.encode()).hexdigest()


def provenance(config: dict) -> dict | None:
    """The copying form, seed and lines a run was trained on, read from its own record of
    what it trained on (`config["trained_on"]`), or None for any other run.

    The dataset's name says the form, seed and lines; the lab writes that text again and
    checks that its training split's SHA-256 is the one the run recorded, so a dataset
    merely named like the copying task is not taken for it.
    """
    trained = config.get("trained_on") if isinstance(config, dict) else None
    if not isinstance(trained, dict) or not isinstance(trained.get("dataset_name"), str):
        return None
    hashes = trained.get("text_sha256")
    recorded = hashes.get("train") if isinstance(hashes, dict) else None
    found = parse_title(trained["dataset_name"])
    if found is None or not isinstance(recorded, str):
        return None
    form, seed, lines = found
    if lines != LINES or _split_sha256(form, seed, lines) != recorded:
        return None
    return {"form": form, "seed": seed, "lines": lines, "dataset_id": trained.get("dataset_id"),
            "suggested_steps": SUGGESTED_STEPS[form], "suggested_learning_rate": SUGGESTED[form]["learning_rate"],
            "trained_with": {"steps": config.get("steps"), "learning_rate": config.get("learning_rate"),
                             "seed": config.get("seed")},
            "tries": TRIES[form], "stuck_loss": STUCK_LOSS}


def check_pair() -> dict:
    """"Check a pair the lab writes": the first written pair of `CHECK_SEED`."""
    pair = written_pairs(CHECK_SEED, 1)[0]
    return {"clean": pair.clean, "corrupted": pair.corrupted, "clean_answer": pair.clean_answer,
            "corrupted_answer": pair.corrupted_answer, "seed": CHECK_SEED, "changed": CHANGED}


def make_dataset(data_dir, bus, form: str, seed: int) -> dict:
    """The copying dataset for (form, seed) with a character tokeniser fitted on it, made
    through the lab's own dataset and tokeniser stores. One already made with the same
    text, and its ready character tokeniser, is used again rather than made twice."""
    from modellab.datasets.sources import TextSource
    from modellab.datasets.store import create_dataset, list_datasets, split_text_sha256
    from modellab.tokenisers.store import create_tokeniser, list_tokenisers

    if form not in FORMS:
        raise ValueError(f"There is no copying form {form!r}.")
    title = dataset_title(form, seed)
    text = copying_text(form, seed)
    expected = _split_sha256(form, seed, LINES)
    dataset = None
    for info in list_datasets(data_dir):
        if info.name != title or info.status != "ready" or info.private:
            continue
        try:
            if split_text_sha256(data_dir, info, "train") == expected:
                dataset = info
                break
        except (OSError, KeyError, TypeError):
            continue
    made = dataset is None
    if dataset is None:
        dataset = create_dataset(data_dir, title, sources=[TextSource(type="text", title=title, text=text)], bus=bus)
    tokeniser = next((t for t in list_tokenisers(data_dir) if t.dataset_id == dataset.id and t.type == "char"
                      and t.status == "ready"), None)
    if tokeniser is None:
        tokeniser = create_tokeniser(data_dir, bus, dataset.id, "char", None)
    return {"form": form, "seed": seed, "lines": LINES, "bytes": len(text.encode()), "title": title,
            "dataset_id": dataset.id, "tokeniser_id": tokeniser.id, "vocab_size": tokeniser.vocab_size,
            "made": made, "steps": SUGGESTED_STEPS[form], "learning_rate": SUGGESTED[form]["learning_rate"],
            "tries": TRIES[form], "stuck_loss": STUCK_LOSS}
