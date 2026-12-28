"""Constrained decoding: forcing a model to write valid JSON by masking its logits.

A model trained on prose has no reason to write JSON. Constrained decoding does not
change the model; it changes the draw. Before each token is picked:

1. The grammar's machine (`json_grammar.py`) is in some state, from the text so far.
2. The *allowed set* is every token of the vocabulary whose text, fed character by
   character from that state, keeps the text a valid beginning of a document. A token
   may be several characters (a word, or a run of bytes), so every one of its
   characters must pass, not only the first.
3. The *mask* gives every other token a score of minus infinity, added to the logits.
   Softmax turns minus infinity into a probability of exactly 0, so whatever the
   settings, the draw can only land on an allowed token.
4. The model's own probabilities are kept beside the masked ones: "what it wanted"
   against "what it was allowed", and the share of its probability the mask removed.

Two more rules make every forced reply finish:

- **The budget, in tokens.** A reply has at most `N` new tokens. The machine has finitely
  many states (see `json_grammar.py`), so the fewest tokens of *this* vocabulary that take
  each state to a complete document can be worked out ahead of time, by a search
  backwards from the complete states (`distance`). With `s` steps left, a token is
  allowed only if `1 + distance(next state) <= s`. If a reply could be finished in `N`
  tokens at the start, this keeps it so at every step, so the allowed set is never empty
  and no forced reply is cut off.
- **The end.** Generation stops when the top-level object closes: nothing may follow
  it, so a forced reply may be shorter than `N`. A free reply (no mask) runs to `N`, since
  lab models have no end token.

Feasibility is checked first: a vocabulary may be unable to write a document at all (a
character vocabulary trained on text without `{`; a word vocabulary without the word
`count`), and then nothing is run and the reason is named.

Checking every token at every step is the honest simple method (`transitions_simple`).
The lesson's method walks a trie of the vocabulary's texts, so tokens that begin the
same way (`{"`, `{"n`, `{"name`) share the work of feeding their common beginning, and
a branch the machine refuses is never walked further (`transitions`). Allowed sets are
remembered per state for the whole job; a test holds the two methods equal.

"Valid" is not "correct": a forced reply is always valid JSON of the shape, and can
still hold the wrong values. `free_value`, `forced_value`, `has_shape` and `is_right`
are the separate checkers the lesson counts with; none of them uses the grammar.
"""

import json
import time
from collections import deque

import torch
from torch import Tensor

from modellab.inference import json_grammar
from modellab.inference.json_grammar import DEAD, State
from modellab.model import sampling
from modellab.model.gpt import GPT, KVCache
from modellab.tokenisers.base import Tokeniser

# How many of the likeliest tokens each step lists, wanted and allowed.
LISTED = 5


class NoAllowedToken(RuntimeError):
    """The allowed set is empty. With a feasible start this cannot happen (see the
    module's docstring), so it is a bug, and the job stops naming the state rather
    than apply softmax to a row of minus infinity."""


class NotFeasible(ValueError):
    """This vocabulary cannot write a complete document of this shape in the tokens given."""


def token_texts(tokeniser: Tokeniser) -> list[str | None]:
    """Each id's text, or None for a token that can never be allowed (the unknown token,
    and any token with no text).

    A byte-pair token is read as its text: a token of plain ASCII bytes is exactly its
    characters, and a token holding part of a character, or any byte of 128 or more,
    shows as the replacement character, which is not ASCII, so the grammar refuses it.
    Character and word tokens are their text: `decode` joins pieces with nothing between.
    """
    texts: list[str | None] = []
    for id_ in range(tokeniser.vocab_size):
        text = tokeniser.token_text(id_)
        texts.append(None if id_ == tokeniser.unknown_id or not text else text)
    return texts


def _trie(texts: list[str | None]) -> list:
    """The vocabulary's texts as a trie: each node is `[children by character, ids ending here]`."""
    root: list = [{}, []]
    for id_, text in enumerate(texts):
        if text is None:
            continue
        node = root
        for character in text:
            node = node[0].setdefault(character, [{}, []])
        node[1].append(id_)
    return root


class Constraint:
    """A grammar and a vocabulary together: the allowed set at each state, the fewest
    tokens from each state to a whole document, and the feasibility check."""

    def __init__(self, grammar, texts: list[str | None]):
        """`grammar` is a `json_grammar` grammar; `texts` is each token id's text (`token_texts`)."""
        self.grammar = grammar
        self.texts = list(texts)
        self.vocab_size = len(self.texts)
        self._root = _trie(self.texts)
        # Remembered for the job: per state, its allowed tokens grouped by the state each
        # leads to (a few next states, many ids), and how long the first visit took.
        self._groups: dict[State, dict[State, list[int]]] = {}
        self._visit_ms: dict[State, float] = {}
        self._distance: dict[State, int] | None = None
        self._explored: dict[State, tuple[State, int] | None] = {}
        self._from_start: list[State] = []

    # The allowed set

    def _walk(self, state: State) -> dict[State, list[int]]:
        """Feed the trie from `state`: each branch's characters once, a refused branch never further."""
        feed = self.grammar.feed
        groups: dict[State, list[int]] = {}
        pending = [(self._root, state)]
        while pending:
            node, current = pending.pop()
            for character, child in node[0].items():
                following = feed(current, character)
                if following is DEAD:
                    continue  # no token beginning this way can be allowed
                if child[1]:
                    groups.setdefault(following, []).extend(child[1])
                if child[0]:
                    pending.append((child, following))
        return groups

    def _grouped(self, state: State) -> dict[State, list[int]]:
        groups = self._groups.get(state)
        if groups is None:
            started = time.perf_counter_ns()
            groups = self._walk(state)
            self._visit_ms[state] = (time.perf_counter_ns() - started) / 1e6
            self._groups[state] = groups
        return groups

    def transitions(self, state: State) -> dict[int, State]:
        """Every token the grammar allows from `state` (ignoring the budget), with the
        state it leads to: by the trie, remembered per state."""
        return {id_: following for following, ids in self._grouped(state).items() for id_ in ids}

    def transitions_simple(self, state: State) -> dict[int, State]:
        """The same as `transitions`, by the simple method: every token's characters fed
        from `state`, one token at a time, nothing shared or remembered."""
        allowed = {}
        for id_, text in enumerate(self.texts):
            if text is None:
                continue
            current = state
            for character in text:
                current = self.grammar.feed(current, character)
                if current is DEAD:
                    break
            if current is not DEAD:
                allowed[id_] = current
        return allowed

    def allowed_ids(self, state: State) -> list[int]:
        """The ids the grammar allows from `state`, ignoring the budget, in id order."""
        return sorted(self.transitions(state))

    def first_visit_ms(self, state: State) -> float | None:
        """How long the trie walk took the first time `state` was visited (None if never)."""
        return self._visit_ms.get(state)

    # The fewest tokens to a whole document

    def _explore(self, root: State) -> None:
        """Visit every state the vocabulary reaches from `root`, then work out each one's
        distance by a breadth-first search backwards from the complete states."""
        if root in self._explored:
            return
        self._explored[root] = None
        queue = deque([root])
        while queue:
            state = queue.popleft()
            for following, ids in self._grouped(state).items():
                if following not in self._explored:
                    # How a reply first got there (for the feasibility message).
                    self._explored[following] = (state, ids[0])
                    queue.append(following)
        arrivals: dict[State, set[State]] = {}
        for state in self._explored:
            for following in self._grouped(state):
                arrivals.setdefault(following, set()).add(state)
        distance = {state: 0 for state in self._explored if self.grammar.complete(state)}
        queue = deque(distance)
        while queue:
            state = queue.popleft()
            for earlier in arrivals.get(state, ()):
                if earlier not in distance:
                    distance[earlier] = distance[state] + 1
                    queue.append(earlier)
        self._distance = distance

    def distance(self, state: State) -> int | None:
        """The fewest tokens of this vocabulary that take `state` to a whole document, or
        None if no sequence of them can."""
        if self._distance is None:
            self._explore(self.grammar.start())
            # In the order a breadth-first search reached them, for the feasibility message.
            self._from_start = list(self._explored)
        if state not in self._explored:
            self._explore(state)
        return self._distance.get(state)

    # [excerpt: allowed_set]
    def allowed(self, state: State, steps_left: int) -> dict[int, State]:
        """The budget rule: the tokens allowed from `state` with `steps_left` steps to go,
        each with its next state. A token is kept only if its next state can still reach
        a whole document in the steps that remain after it."""
        allowed = {}
        for following, ids in self._grouped(state).items():
            fewest = self.distance(following)
            if fewest is not None and 1 + fewest <= steps_left:
                for id_ in ids:
                    allowed[id_] = following
        if not allowed:
            raise NoAllowedToken(
                f"No token is allowed in state {self.grammar.describe(state)!r} with {steps_left} tokens left; "
                "the feasibility check should have prevented this."
            )
        return allowed
    # [/excerpt: allowed_set]

    def _example_text(self, state: State) -> str:
        """The text of the first token sequence that reached `state` from the start."""
        pieces = []
        while self._explored.get(state) is not None:
            state, id_ = self._explored[state]
            pieces.append(self.texts[id_])
        return "".join(reversed(pieces))

    def feasibility(self, max_new_tokens: int) -> dict:
        """Can this vocabulary write a whole document in `max_new_tokens` tokens, and if
        not, why not. `fewest_tokens` is the distance from the start (None if no number
        of tokens can); when none can, `stuck_after` is the text of a reply that got as
        close to finishing as any can, and `missing` the character the shortest way to
        finish it begins with, if no allowed token there begins with it."""
        start = self.grammar.start()
        fewest = self.distance(start)
        verdict = {"feasible": fewest is not None and fewest <= max_new_tokens, "fewest_tokens": fewest,
                   "stuck_after": None, "missing": None, "message": None}
        if fewest is not None:
            if fewest > max_new_tokens:
                verdict["message"] = (
                    f"A reply of this shape needs at least {fewest} tokens of this vocabulary; "
                    f"the limit is {max_new_tokens}."
                )
            return verdict
        # The reachable state nearest a whole document, in characters; the first found on a tie.
        closest = min(self._from_start, key=lambda state: len(self.grammar.shortest_completion(state)))
        finish = self.grammar.shortest_completion(closest)
        stuck_after = self._example_text(closest)
        allowed_texts = [self.texts[id_] for id_ in self.transitions(closest)]
        missing = finish[0] if not any(text.startswith(finish[0]) for text in allowed_texts) else None
        verdict.update(stuck_after=stuck_after, missing=missing)
        if missing == "{" and not stuck_after and not any(text and text.startswith("{") for text in self.texts):
            verdict["message"] = "No token of this vocabulary begins with `{`, so no reply from this model can be JSON."
        elif missing is not None:
            where = f"follow `{stuck_after}`" if stuck_after else "begin a reply"
            verdict["message"] = (
                f"No token of this vocabulary can {where} with `{missing}`, which the shortest way to finish it "
                f"(`{finish}`) begins with, so no reply from this model can be a complete document of this shape."
            )
        else:
            verdict["message"] = (
                "No sequence of this vocabulary's tokens finishes a document of this shape: the closest a reply "
                f"can get is `{stuck_after}`, and the shortest way to finish from there is `{finish}`."
            )
        return verdict


# [excerpt: mask]
def mask(allowed_ids: list[int], vocab_size: int) -> Tensor:
    """The mask (V,): 0 for each allowed id, minus infinity for every other. Added to the
    logits, it leaves the allowed tokens' scores as they were and gives the rest a
    probability of exactly 0 after softmax."""
    if not allowed_ids:
        raise ValueError("A mask needs at least one allowed token; softmax of a row of minus infinity is not a number.")
    row = torch.full((vocab_size,), float("-inf"))
    row[torch.tensor(allowed_ids)] = 0.0
    return row
# [/excerpt: mask]


# The loop: forced and free replies


def encode_prompt(tokeniser: Tokeniser, text: str) -> dict:
    """The prompt's ids, and the positions where the vocabulary lacked a character (the
    unknown token), so a page can show them."""
    ids = tokeniser.encode(text)
    unknown = tokeniser.unknown_id
    return {"ids": ids, "unknown_positions": [index for index, id_ in enumerate(ids) if unknown is not None and id_ == unknown]}


def _sync(device: torch.device) -> None:
    # MPS queues work and returns at once; waiting for it makes a clock reading true.
    if device.type == "mps":
        torch.mps.synchronize()


def _elapsed_ms(started: int) -> float:
    return (time.perf_counter_ns() - started) / 1e6


def _forward(model: GPT, sequence: list[int], cache: KVCache | None) -> tuple[Tensor, float]:
    """The next token's logits (V,) as float32 on the CPU, and the milliseconds the model
    call took. With a cache only the positions after the cached ones are run, as
    `sampling._next_logits` does; without one (a model with no causal mask) the whole text."""
    device = next(model.parameters()).device
    cached = cache[0][0].shape[2] if cache else 0
    idx = torch.tensor([sequence[cached:]], device=device)  # (1, T_new)
    _sync(device)
    started = time.perf_counter_ns()
    with torch.no_grad():
        logits, _ = model(idx) if cache is None else model(idx, cache=cache)  # (1, T_new, V)
    last = logits[0, -1].float().cpu()  # (V,)
    _sync(device)
    return last.clone(), _elapsed_ms(started)


def _listed(order: Tensor, probs: Tensor, tokeniser: Tokeniser) -> list[dict]:
    return [{"id": int(id_), "text": tokeniser.token_text(int(id_)), "prob": float(probs[id_])} for id_ in order]


def _check_room(model: GPT, prompt: list[int], max_new_tokens: int) -> None:
    if not prompt:
        raise ValueError("A reply needs at least one prompt token.")
    if len(prompt) + max_new_tokens > model.config.block_size:
        raise ValueError(
            f"{len(prompt)} prompt tokens and {max_new_tokens} new ones are more than this model's context of "
            f"{model.config.block_size}; the lesson stays inside it."
        )


def forced_reply(
    model: GPT,
    tokeniser: Tokeniser,
    constraint: Constraint,
    prompt: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
) -> dict:
    """Write a reply after `prompt` that the grammar allows, at most `max_new_tokens` tokens.

    Each step: the forward pass; the allowed set (the grammar's tokens less any the
    budget rule removes, counted as `budget_removed`) and the mask, timed
    as `mask_ms`; the lab's own temperature, top-k and draw on the masked logits (all
    three timed as `pick_ms`, the mask included); and what the model wanted (its
    likeliest tokens before the mask, at temperature 1) against what it was allowed.
    Stops when the top-level object closes. Raises `NotFeasible` before any step if the
    vocabulary cannot finish a document in the tokens given.
    """
    _check_room(model, prompt, max_new_tokens)
    verdict = constraint.feasibility(max_new_tokens)
    if not verdict["feasible"]:
        raise NotFeasible(verdict["message"])
    model.eval()
    # As `sampling.generate`: the random numbers come from their own generator on the
    # CPU, so a seed means the same draws on every device, forced or free.
    generator = torch.Generator().manual_seed(seed)
    cache: KVCache | None = [] if model.config.use_causal_mask else None
    grammar = constraint.grammar
    state = grammar.start()
    sequence, tokens, steps = list(prompt), [], []
    for index in range(max_new_tokens):
        if grammar.complete(state):
            break  # the object has closed: nothing may follow it
        logits, forward_ms = _forward(model, sequence, cache)

        # The mask, then the lab's own settings and draw on the masked logits.
        started = time.perf_counter_ns()
        allowed = constraint.allowed(state, max_new_tokens - index)
        ids = sorted(allowed)
        masked = logits + mask(ids, constraint.vocab_size)  # (V,)
        mask_ms = _elapsed_ms(started)
        probs = sampling.adjust(masked, temperature, top_k)  # (V,): 0 for every token not allowed
        token = sampling.sample(probs, generator)
        pick_ms = _elapsed_ms(started)
        # Tokens the grammar allows here that the budget rule took away: 0 until the
        # steps left run short.
        budget_removed = sum(map(len, constraint._grouped(state).values())) - len(ids)
        if token not in allowed:
            raise NoAllowedToken(f"The draw picked token {token}, which is not allowed in state {grammar.describe(state)!r}.")

        # What the model wanted (its own probabilities) against what it was allowed.
        own = torch.softmax(logits, dim=-1)  # (V,), temperature 1, no cuts
        id_tensor = torch.tensor(ids)  # in id order
        allowed_share = float(own[id_tensor].sum())
        wanted = torch.topk(own, min(LISTED, constraint.vocab_size))
        # The allowed tokens by their probability after the mask and settings, then by
        # score, then by id: two stable sorts, as `sampling.candidates` orders tokens.
        by_logit = id_tensor[torch.sort(logits[id_tensor], descending=True, stable=True).indices]
        ranked = by_logit[torch.sort(probs[by_logit], descending=True, stable=True).indices][:LISTED]
        steps.append({
            "index": index,
            "token": token,
            "text": tokeniser.token_text(token),
            "state": grammar.describe(state),
            "vocab_size": constraint.vocab_size,
            "allowed_count": len(ids),
            "budget_removed": budget_removed,
            "forced": len(ids) == 1,
            "allowed_share": allowed_share,
            "removed_share": 1.0 - allowed_share,
            "wanted": _listed(wanted.indices, own, tokeniser),
            "allowed_top": [dict(entry, model_prob=float(own[entry["id"]]))
                            for entry in _listed(ranked, probs, tokeniser)],
            "forward_ms": forward_ms,
            "mask_ms": mask_ms,
            "first_visit_ms": constraint.first_visit_ms(state),
            "pick_ms": pick_ms,
        })
        state = allowed[token]
        sequence.append(token)
        tokens.append(token)
    complete = grammar.complete(state)
    return {
        "tokens": tokens,
        "text": tokeniser.decode(tokens),
        "steps": steps,
        "complete": complete,
        "cut_off": not complete,
        "stopped": "complete" if complete else "limit",
    }


def free_reply(
    model: GPT,
    tokeniser: Tokeniser,
    prompt: list[int],
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
) -> dict:
    """The same loop with no mask: the model's own draw for `max_new_tokens` tokens, with
    the same seed and settings as a forced reply, so the two can be compared."""
    _check_room(model, prompt, max_new_tokens)
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    cache: KVCache | None = [] if model.config.use_causal_mask else None
    sequence, tokens, steps = list(prompt), [], []
    for index in range(max_new_tokens):
        logits, forward_ms = _forward(model, sequence, cache)
        started = time.perf_counter_ns()
        token = sampling.sample(sampling.adjust(logits, temperature, top_k), generator)
        steps.append({"index": index, "token": token, "forward_ms": forward_ms, "pick_ms": _elapsed_ms(started)})
        sequence.append(token)
        tokens.append(token)
    return {"tokens": tokens, "text": tokeniser.decode(tokens), "steps": steps}


# The checkers: valid, shaped, right. None of them uses the grammar.

_LEADING_SPACE = " \t\n\r"


def free_value(reply: str) -> dict | None:
    """A free reply's JSON object, or None. Leading spaces, tabs and line breaks are
    removed; then the first JSON value is read from the next character, and the reply
    counts only if that value is an object. Text after the object is allowed (the model
    is not marked down for writing on). Reading the first value alone would count a
    reply beginning "3 apples" as the number 3. `NaN`, `Infinity` and `-Infinity`, which
    Python's `json` reads but JSON does not have, make a reply not valid."""
    text = reply.lstrip(_LEADING_SPACE)
    try:
        value, _ = json.JSONDecoder(parse_constant=_not_json).raw_decode(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _not_json(constant: str):
    raise ValueError(f"{constant} is not JSON")


def forced_value(reply: str) -> dict | None:
    """A forced reply's JSON object, read whole (`json.loads`), or None."""
    try:
        value = json.loads(reply, parse_constant=_not_json)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


_TYPES = {json_grammar.TEXT: str, json_grammar.WHOLE_NUMBER: int, json_grammar.TRUE_FALSE: bool}


def has_shape(value: dict | None, fields: list[tuple[str, str]] | None) -> bool:
    """Whether `value` has the shape: exactly the keys in `fields` (in any order), each of
    its kind (text a string, a whole number an integer and not true or false, true or
    false a boolean). With `fields` None ("any JSON object"), any object has the shape."""
    if not isinstance(value, dict):
        return False
    if fields is None:
        return True
    if set(value) != {key for key, _ in fields}:
        return False
    return all(type(value[key]) is _TYPES[kind] for key, kind in fields)


def is_right(value: dict | None, expected: dict) -> bool:
    """Whether `value` is the card's record: exactly the card's keys (an extra key is not
    the record, so "right" counts only replies that also have the shape), text exactly
    equal, numbers equal as integers (so 3.0 and true are not 3)."""
    if not isinstance(value, dict) or set(value) != set(expected):
        return False
    return all(type(value[key]) is type(want) and value[key] == want for key, want in expected.items())


def tally(free: list[str], forced: list[dict], fields: list[tuple[str, str]] | None,
          cards: list[dict] | None) -> dict:
    """Counts over `S` replies each way: valid, shaped and right (None when there are no
    cards, as with the person's own prompt), and forced replies cut off by the limit.
    `free` holds the free replies' texts; `forced` the forced replies (`text`, `complete`);
    `cards[i]` is the expected values for reply `i`. A right reply is also shaped and
    valid, so the three counts nest."""
    def counts(values: list[dict | None]) -> dict:
        right = None if cards is None else sum(
            has_shape(value, fields) and is_right(value, card) for value, card in zip(values, cards, strict=True))
        return {"valid": sum(value is not None for value in values),
                "shaped": sum(has_shape(value, fields) for value in values), "right": right}

    forced_counts = counts([forced_value(reply["text"]) for reply in forced])
    forced_counts["cut_off"] = sum(not reply["complete"] for reply in forced)
    return {"replies": len(free), "free": counts([free_value(text) for text in free]), "forced": forced_counts}
