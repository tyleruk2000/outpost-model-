"""Every arm on the same cases: development, the authored test (once, through `evaluate.authored_for_scoring`), completion.

**The arms** (`Arms`): the rule; the counted model of each split trained (`counted-new`,
`counted-known`), its edit counts from that split's training slips; and the GPT of each
split and seed, held to the list (`held-new-0` …) and free (`free-new-0` …). Each GPT's
offers are made for every typed word at once (`answer.held_offers`, `answer.free_offers`)
and then looked up, so an arm answers a word the same way wherever it appears.

**The primary comparisons** (`PRIMARY`, the design's rule written before any run): the
counted model of the new-words split against the rule, and the GPT held to the list on
the new-words split against the rule at each seed. The others (`SECONDARY`) are reported
with the same verdicts and never make the conclusion sentence.

**Completion** (`completion`): every prefix of 2 letters up to one short of each test word
(each a case, `"complete: " + prefix` in the look count), answered by the rule's prefix
index and the counted three-gram model of the new-words split; correct at 1 and at 3, and
letters saved (the word's length minus the fewest letters typed before it is the first
answer; 0 when it never is). The GPT is not asked to complete in this build (see the
design's "as built" notes).

**Time per answer** (`timing`): batch of 1, each development case once after 5 warm-up
answers, `time.perf_counter`, with PyTorch's thread count and the load before and after.
"""

import statistics
import time
from dataclasses import asdict

import torch

from modellab.evaluation import stats

from . import answer, counted, evaluate, examples, rule
from .words import WordList, split

PRIMARY = ("counted-new", "held-new")
SECONDARY = ("free-new", "counted-known", "held-known", "free-known")
OUTPOST_SLIPS = (
    {"query": "purifiy water", "slip": "purifiy", "meant": "purify",
     "source": "Outpost's own tests, written by its developer (as recorded on 25 December)"},
    {"query": "change car vattery", "slip": "vattery", "meant": "battery",
     "source": "Outpost's own tests, written by its developer (as recorded on 25 December)"},
    {"query": "warfarn", "slip": "warfarn", "meant": "warfarin",
     "source": "Outpost's own tests, written by its developer (as recorded on 25 December)"},
    {"query": "levothyroxin", "slip": "levothyroxin", "meant": "levothyroxine",
     "source": "Outpost's own tests, written by its developer (as recorded on 25 December)"},
    {"query": "how to navigate with a compose", "slip": "compose", "meant": "compass",
     "source": "the owner's own typing in Outpost (as recorded on 25 December)"},
)
WARM_UP = 5
SEEDS = (0, 1, 2)


def channel_for(lines: list[str], listed: WordList) -> counted.NoisyChannel:
    """The counted corrector whose edit counts are the training slips of these lines (not `word>word.`, not nothing)."""
    pairs = [(answer_word, typed) for typed, answer_word in map(examples.parse, lines)
             if answer_word and typed != answer_word]
    return counted.NoisyChannel(listed, counted.ChannelCounts.fit(pairs))


def completer_for(lines: list[str], listed: WordList) -> counted.Completer:
    """The three-gram completer counted over the training words of these lines (their answers)."""
    trained = sorted({answer_word for _, answer_word in map(examples.parse, lines) if answer_word})
    return counted.Completer(trained, listed)


class Arms:
    """Every arm's offer for a typed word, made once for all the words it will be asked."""

    def __init__(self, listed: WordList, lines: dict[str, list[str]], models: dict[tuple[str, int], object]):
        self.listed = listed
        self.channels = {name: channel_for(text, listed) for name, text in lines.items()}
        self.models = models
        self.allowed = answer.Allowed(listed.offerable)
        self.cache: dict[str, dict[str, str | None]] = {}

    def names(self) -> list[str]:
        found = ["rule", *(f"counted-{name}" for name in self.channels)]
        for split_name, seed in sorted(self.models):
            found += [f"held-{split_name}-{seed}", f"free-{split_name}-{seed}"]
        return found

    def prepare(self, typed) -> None:
        """Make every arm's offers for these typed words (the GPT's in one batched pass per model and mode)."""
        typed = sorted(set(typed))
        rule_offers = self.cache.setdefault("rule", {})
        for word in typed:
            if word not in rule_offers:
                rule_offers[word] = rule.correct(word, self.listed)
        for name, channel in self.channels.items():
            found = self.cache.setdefault(f"counted-{name}", {})
            for word in typed:
                if word not in found:
                    found[word] = channel.offer(word)
        for (split_name, seed), model in self.models.items():
            held_name, free_name = f"held-{split_name}-{seed}", f"free-{split_name}-{seed}"
            missing = [word for word in typed if word not in self.cache.get(held_name, {})]
            if missing:
                self.cache.setdefault(held_name, {}).update(answer.held_offers(model, missing, self.allowed))
                self.cache.setdefault(free_name, {}).update(answer.free_offers(model, missing))

    def propose(self, name: str):
        offers = self.cache[name]
        return lambda typed: offers[typed]


def triggered(items, listed: WordList) -> set[str]:
    """Every word of the items' queries that triggers."""
    return {word for item in items for word in split(item["query"]) if listed.triggers(word)}


def median_seed(rights: dict[int, int]) -> int:
    """The seed whose count is the median (the middle by count, then the lower seed)."""
    ordered = sorted(rights, key=lambda seed: (rights[seed], -seed))
    return ordered[(len(ordered) - 1) // 2]


def development_scores(arms: Arms, cases) -> dict:
    """Every arm on the development cases, with the rule's count for the line across the curve."""
    arms.prepare(case.slip for case in cases)
    return {name: evaluate.development(cases, arms.propose(name)) for name in arms.names()}


def _seeds(arms: Arms, kind: str, split_name: str) -> list[str]:
    return [f"{kind}-{split_name}-{seed}" for s, seed in sorted(arms.models) if s == split_name]


def test_scores(arms: Arms, items, dev: dict) -> dict:
    """Every arm on the authored items: scores, each against the rule, and the verdicts by the fixed rule."""
    arms.prepare(triggered(items, arms.listed))
    found = {name: evaluate.answers(items, arms.listed, arms.propose(name)) for name in arms.names()}
    scores = {name: evaluate.score(items, found[name]) for name in found}
    against = {name: evaluate.paired(items, found[name], found["rule"]) for name in found if name != "rule"}
    rule_dev = dev["rule"]["rate"]["k"]
    verdicts = {}
    for comparison in (*PRIMARY, *SECONDARY):
        kind, _, split_name = comparison.partition("-")
        names = [comparison] if kind == "counted" else _seeds(arms, kind, split_name)
        names = [name for name in names if name in against]
        if not names:
            continue
        verdicts[comparison] = {
            "arms": names,
            "verdicts": [against[name]["verdict"] for name in names],
            "development_margins": [dev[name]["rate"]["k"] - rule_dev for name in names],
            "conclusion": evaluate.conclusion([against[name] for name in names],
                                              [dev[name]["rate"]["k"] - rule_dev for name in names]),
            "primary": comparison in PRIMARY,
        }
        if kind != "counted":
            rights = {int(name.rsplit("-", 1)[1]): scores[name]["slips"]["k"] for name in names}
            if sorted(rights) != list(SEEDS):
                # The rule needs seeds 0, 1 and 2: with fewer, nothing can be shown better.
                verdicts[comparison]["conclusion"] = "not shown"
                verdicts[comparison]["note"] = "the pass rule needs seeds 0, 1 and 2"
            verdicts[comparison]["median_seed"] = median_seed(rights)
            verdicts[comparison]["range"] = [min(rights.values()), max(rights.values())]
    beyond = {}
    for name in found:
        if name.startswith("held-"):
            beyond[name] = sum(1 for item in items if item["part"] == "slip" and found[name][item["id"]]["right"]
                               and rule.distance(item["slip"], item["word"]) > rule.limit_for(item["slip"]))
    per_item = {item["id"]: {name: found[name][item["id"]]["offers"] for name in found} for item in items}
    return {"scores": scores, "against_rule": against, "verdicts": verdicts, "right_beyond_limit": beyond,
            "per_item": per_item}


def completion_cases(test_words) -> list[dict]:
    """Every prefix of 2 letters up to one short of each test word, as cases."""
    return [{"prefix": word[:n], "word": word} for word in test_words for n in range(2, len(word))]


def completion(listed: WordList, test_words, completer: counted.Completer) -> dict:
    """The rule's prefix index and the counted three-gram on the test words' prefixes."""
    cases = completion_cases(test_words)
    index = rule.PrefixIndex(listed)
    arms = {"rule": lambda prefix: index.complete(prefix, 3), "counted-new": lambda prefix: completer.complete(prefix, 3)}
    result = {"cases": len(cases), "words": len(test_words), "arms": {}}
    for name, complete in arms.items():
        offered = {case["prefix"]: complete(case["prefix"]) for case in cases}
        at1 = sum(1 for case in cases if offered[case["prefix"]][:1] == [case["word"]])
        at3 = sum(1 for case in cases if case["word"] in offered[case["prefix"]])
        saved = []
        for word in test_words:
            first = next((n for n in range(2, len(word)) if offered[word[:n]][:1] == [word]), None)
            saved.append(len(word) - first if first is not None else 0)
        result["arms"][name] = {
            "at_1": asdict(stats.rate(at1, len(cases), unit="cases")),
            "at_3": asdict(stats.rate(at3, len(cases), unit="cases")),
            "letters_saved": {"mean": statistics.fmean(saved) if saved else None, "min": min(saved, default=None),
                              "max": max(saved, default=None), "words_never_first": saved.count(0)},
        }
    return result


def outpost_slips(arms: Arms) -> list[dict]:
    """The five slips this repository records from Outpost, with each arm's offer, unscored."""
    arms.prepare(word for entry in OUTPOST_SLIPS for word in split(entry["query"]) if arms.listed.triggers(word))
    rows = []
    for entry in OUTPOST_SLIPS:
        triggers = arms.listed.triggers(entry["slip"])
        rows.append({**entry, "meant_listed": arms.listed.count(entry["meant"]),
                     "triggers": triggers,
                     "offers": {name: arms.cache[name].get(entry["slip"]) if triggers else None
                                for name in arms.names()}})
    return rows


def timing(arms: Arms, cases, model_key: tuple[str, int] | None, load) -> dict:
    """Time per answer, batch of 1, for the rule, the counted model and one GPT seed held and free."""
    typed = [case.slip for case in cases]
    channel = next(iter(arms.channels.values()))
    calls = {"rule": lambda word: rule.correct(word, arms.listed), "counted": channel.offer}
    if model_key is not None:
        model = arms.models[model_key]
        calls["held"] = lambda word: answer.held_offers(model, [word], arms.allowed)
        calls["free"] = lambda word: answer.free_offers(model, [word])
    found = {"threads": torch.get_num_threads(), "load_before": load(), "cases": len(typed), "warm_up": WARM_UP,
             "arms": {}}
    for name, call in calls.items():
        for word in typed[:WARM_UP]:
            call(word)
        times = []
        for word in typed:
            started = time.perf_counter()
            call(word)
            times.append((time.perf_counter() - started) * 1000)
        found["arms"][name] = {"median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times),
                               "n": len(times)}
    found["load_after"] = load()
    return found
