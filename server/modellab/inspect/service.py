"""Inspection: run one prompt through a trained model and report what happened inside.

Explore shows the stages of a forward pass in the order data flows through them:

1. **Tokens**: the prompt cut into tokens. A prompt longer than the model's context is
   cut to its last tokens, as generation would; characters the tokeniser never saw
   are listed, since the model reads them all as one "unknown" token.
2. **Embeddings**: each token's vector, each position's vector, and their sum, which
   is what enters the first block (a model with no position table has only the first).
3. **Attention**: how much the chosen token looks at each earlier token, for every
   head in every layer; and one head's whole token-to-token pattern.
4. **Layers**: how big the residual stream is after each block, and the "logit
   lens": the model's top guesses if it had to answer straight after each block,
   with the final answer's rank and probability traced back through every stage.
5. **Odds**: the likeliest next tokens at the chosen position, before and after
   temperature and top-k reshape them.

Any of these can be seen with parts of the model switched off (an *ablation*): heads,
MLPs or whole blocks, replaced by zeros or by their average over the prompt. Every
part then shows the edited model, and the odds also show the unedited model's, to
compare. `inspect/attribution.py` says how much each part added to one answer.

Everything runs on the CPU: it is one forward pass, and keeping it off the
accelerator leaves that to a training run that may be using it.

The vocabulary map and nearest neighbours need only the embedding table, so they work
for any kind of model, including one that cannot write text.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.errors import LabError
from modellab.kinds.base import ComponentAdapter, ModelAdapter, require_ability, require_generating
from modellab.kinds.registry import load_adapter
from modellab.model.edits import Ablation, Component
from modellab.model.sampling import Candidate, adjust, candidates
from modellab.tokenisers.base import Token
from modellab.tokenisers.prompt import prompt_ids

PARTS = ("embeddings", "attention_row", "attention_layer", "layers", "odds")

# What each part needs `ModelAdapter.forward` to capture, besides the logits.
_PART_NEEDS = {
    "embeddings": {"tok_emb", "pos_emb"},
    "attention_row": {"attn"},
    "attention_layer": {"attn"},
    "layers": {"resid"},
    "odds": set(),
}

# The parts that need next-token scores, which only a generating model has.
_GENERATING_PARTS = {"layers", "odds"}

LENS_GUESSES = 5  # how many guesses the logit lens shows for each layer
ODDS_SHOWN = 20  # how many candidates the odds panel shows
DECIMALS = 4  # every float in a response is rounded to this many places
DEFAULT_NEIGHBOURS = 10
MAX_NEIGHBOURS = 50

MAX_SWITCHED_OFF = 200  # the most components one request may switch off, before blocks are expanded

DEVICE = "cpu"


def _rounded(values: Tensor) -> list:
    """`values` as nested lists of floats rounded to `DECIMALS` places, ready for JSON."""
    # In double precision: a float32 such as 0.1234 is really 0.12340000271..., and
    # would reach JSON with all those digits.
    return torch.round(values.double(), decimals=DECIMALS).tolist()


def _rounded_candidates(found: list[Candidate]) -> list[Candidate]:
    return [
        Candidate(id=c["id"], text=c["text"], logit=round(c["logit"], DECIMALS), prob=round(c["prob"], DECIMALS))
        for c in found
    ]


def _rank(scores: Tensor, probs: Tensor, id: int) -> int:
    """Where token `id` comes (1 for first) when `probs` (V,) are listed as `candidates`
    lists them: most likely first, ties by raw score, then by lowest id."""
    p, s = probs[id], scores[id]
    ids = torch.arange(probs.shape[0])
    before = (probs > p) | ((probs == p) & ((scores > s) | ((scores == s) & (ids < id))))
    return int(before.sum()) + 1


def _check_layer_and_head(adapter: ModelAdapter, layer: int, head: int) -> None:
    arch = adapter.describe()
    if not 0 <= layer < arch["n_layer"]:
        raise LabError(
            "bad_layer",
            f"There is no layer {layer}; this model's layers are numbered 0 to {arch['n_layer'] - 1}.",
            "Choose one of the model's layers.",
        )
    if not 0 <= head < arch["n_head"]:
        raise LabError(
            "bad_layer",
            f"There is no head {head}; each layer's heads are numbered 0 to {arch['n_head'] - 1}.",
            "Choose one of the layer's heads.",
        )


def resolve_prompt(
    adapter: ModelAdapter, text: str | None, ids: list[int] | None, position: int | None
) -> tuple[list[int], bool, int]:
    """The prompt's token ids as the model reads them, whether they were cut, and the
    chosen token's index: `(ids, truncated, position)`.

    The model reads at most `block_size` tokens, so a longer prompt is cut to its last
    ones: what comes next depends on the end of the text. `position` None is the last
    token. Raises `bad_prompt`, `bad_token`, `empty_prompt` or `bad_position`.
    """
    arch = adapter.describe()
    ids = prompt_ids(adapter.tokeniser, arch["vocab_size"], text, ids)
    truncated = len(ids) > arch["block_size"]
    ids = ids[-arch["block_size"] :]
    T = len(ids)
    if position is None:
        position = T - 1
    if not 0 <= position < T:
        raise LabError(
            "bad_position",
            f"There is no token {position}; the prompt's tokens are numbered 0 to {T - 1}.",
            "Choose one of the prompt's tokens.",
        )
    return ids, truncated, position


def _bad_ablation(message: str) -> LabError:
    return LabError("bad_ablation", message, "Choose heads, MLPs and blocks this model has.")


# What each mode puts in place of a switched-off part, as the echo of an ablation says it.
MODE_NOTES = {
    "zero": "Each part switched off adds zero to the residual stream: it is gone.",
    "mean": (
        "Each part switched off adds its average output over the prompt instead of its "
        "output at each token. A block's attention bias is the same at every token, so "
        "its average is itself: a block switched off this way keeps its attention bias, "
        "and adds the block's average output, not nothing."
    ),
}


def switch_off(adapter: ComponentAdapter, requested: dict) -> tuple[Ablation, dict]:
    """The adapter's `Ablation` for what a person asked to switch off, and that
    ablation as understood, to show back: `{"mode", "components", "count", "note"}`,
    `note` saying in a sentence what the mode puts in place of each part.

    `requested` is `{"components": [...], "mode": "zero" | "mean"}`, each component
    `{"kind": "head", "layer", "head"}`, `{"kind": "mlp", "layer"}` or
    `{"kind": "block", "layer"}`. A block becomes all its heads, its attention bias and
    its MLP: zeroing the heads alone would leave the output projection's bias, which
    the projection adds whatever the heads say, so the block would not be quite gone.
    In "mean" mode each part is replaced by its average over the prompt, and the
    attention bias, the same at every position, is its own average: a block switched
    off in "mean" mode is the block's average output, not no block.
    A component named twice (a head, and the block it is in) is switched off once.

    Raises `bad_ablation` for a layer or head the model does not have, a head missing
    from a head or given for an MLP or a block, or an MLP in a model without them.
    """
    arch = adapter.describe()
    n_layer, n_head = arch["n_layer"], arch["n_head"]
    # A block of a model built without MLPs is only its heads and attention bias.
    has_mlps = arch["has_mlp"]
    expanded: list[Component] = []
    for component in requested["components"]:
        kind, layer, head = component["kind"], component["layer"], component.get("head")
        if not 0 <= layer < n_layer:
            raise _bad_ablation(f"There is no layer {layer}; this model's layers are numbered 0 to {n_layer - 1}.")
        if kind == "head":
            if head is None:
                raise _bad_ablation(f"Say which head of layer {layer} to switch off.")
            if not 0 <= head < n_head:
                raise _bad_ablation(f"There is no head {head}; each layer's heads are numbered 0 to {n_head - 1}.")
            expanded.append(Component(kind="head", layer=layer, head=head))
            continue
        if head is not None:
            raise _bad_ablation(
                f"An MLP has no heads, but head {head} was given."
                if kind == "mlp"
                else f"A whole block is switched off at once, so it takes no head, but head {head} was given."
            )
        if kind == "mlp" and not has_mlps:
            raise _bad_ablation("This model was built without MLP layers, so it has no MLP to switch off.")
        if kind == "block":
            expanded += [Component(kind="head", layer=layer, head=h) for h in range(n_head)]
            expanded.append(Component(kind="attn_bias", layer=layer, head=None))
        if has_mlps:
            expanded.append(Component(kind="mlp", layer=layer, head=None))

    # Each component once, in the order first named.
    seen: set[tuple] = set()
    unique: list[Component] = []
    for component in expanded:
        key = (component["kind"], component["layer"], component["head"])
        if key not in seen:
            seen.add(key)
            unique.append(component)
    ablation = Ablation(components=unique, mode=requested["mode"])
    understood = {
        "mode": requested["mode"],
        "components": unique,
        "count": len(unique),
        "note": MODE_NOTES[requested["mode"]],
    }
    return ablation, understood


def check_head(adapter: ModelAdapter, head: int) -> None:
    """Raise `bad_layer` (as for a layer) if the model has no attention head `head`."""
    _check_layer_and_head(adapter, 0, head)


def inspect(
    data_dir: Path,
    run_id: str,
    step: int | None,
    text: str | None,
    position: int | None,
    parts: list[str],
    layer: int = 0,
    head: int = 0,
    temperature: float = 1.0,
    top_k: int | None = None,
    ids: list[int] | None = None,
    ablation: dict | None = None,
) -> dict:
    """Run `text` through `run_id`'s checkpoint at `step` (None for the latest) and
    return the `parts` asked for, at token `position` (None for the last token).
    Instead of `text`, `ids` gives the prompt as token ids, used as they are.

    With an `ablation` (as `switch_off` takes it), every part comes from the model with
    those components switched off; the result then has `ablation`, what was switched
    off as understood, and `odds` also has `baseline`, the raw odds without it.

    Always returns `tokens`, `arch`, `truncated`, `unknown` (the indexes of tokens the
    tokeniser could not represent) and `position`. Raises `bad_prompt`, `bad_token`, `empty_prompt`,
    `bad_position`, `bad_layer`, `not_a_generator`, `capture_unavailable`,
    `ability_unavailable` or `bad_ablation`, besides the errors of `load_adapter`.
    """
    if text == "" and ids is None:
        raise LabError("empty_prompt", "The prompt is empty.", "Type some text to run through the model.")
    adapter = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True)
    arch = adapter.describe()
    tokeniser = adapter.tokeniser

    # 1. Tokens.
    ids, truncated, position = resolve_prompt(adapter, text, ids, position)
    # Checked before the forward pass, so a request that cannot be answered costs nothing.
    if "attention_layer" in parts:
        _check_layer_and_head(adapter, layer, head)
    generating = require_generating(adapter) if _GENERATING_PARTS & set(parts) else None

    # Switching parts off needs a model that can be split into them.
    edited, understood = None, None
    if ablation is not None:
        edited = require_ability(adapter, "components")
        edited_ablation, understood = switch_off(edited, ablation)

    want = set().union(*(_PART_NEEDS[part] for part in parts))
    captured = adapter.forward(ids, want) if edited is None else edited.forward(ids, want, edited_ablation)
    # A kind need not capture everything the GPT can; say so rather than fail later.
    # A position table is optional: a model may have none (one that encodes position
    # another way), and the embeddings part then shows the token vectors alone.
    optional = {"pos_emb"}
    missing = sorted(
        name for name in want | ({"logits"} if generating else set()) if name not in captured and name not in optional
    )
    if missing:
        raise LabError(
            "capture_unavailable",
            f"The panels asked for need {', '.join(missing)}, which this {arch['kind']} model does not report.",
            "Choose a panel this model supports.",
        )

    result: dict = {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
        "arch": arch,
        "truncated": truncated,
        "unknown": [index for index, id in enumerate(ids) if id == tokeniser.unknown_id],
        "position": position,
    }
    if understood is not None:
        result["ablation"] = understood

    # 2. Embeddings: what each token is, where it is, and what goes into the first block.
    if "embeddings" in parts:
        token_vectors = captured["tok_emb"]  # (T, C)
        position_vectors = captured.get("pos_emb")  # (T, C), or None with no position table
        result["embeddings"] = {
            "token": _rounded(token_vectors),
            "position": None if position_vectors is None else _rounded(position_vectors),
            "sum": None if position_vectors is None else _rounded(token_vectors + position_vectors),  # (T, C)
        }

    # 3. Attention. Each pattern's row t says how much token t looks at each token; a
    # token cannot look ahead, so the row is zero after t.
    if "attention_row" in parts:
        # n_layer of (H, T, T) -> (L, H, T): the chosen token's row, in every head.
        result["attention_row"] = [_rounded(pattern[:, position, :]) for pattern in captured["attn"]]
    if "attention_layer" in parts:
        result["attention_layer"] = _rounded(captured["attn"][layer][head])  # (T, T)

    # 4. Layers. The residual stream is the running total every block adds to.
    if "layers" in parts:
        streams = torch.stack(captured["resid"])  # (L + 1, T, C)
        # The logit lens: turn the stream at the chosen token into next-token scores,
        # as if the model stopped after this block.
        stage_scores = [generating.unembed(stream[position]).float() for stream in captured["resid"]]  # L + 1 of (V,)
        stage_probs = [F.softmax(scores, dim=-1) for scores in stage_scores]  # L + 1 of (V,)
        lens = [
            _rounded_candidates(candidates(scores, probs, tokeniser, LENS_GUESSES))
            for scores, probs in zip(stage_scores, stage_probs, strict=True)
        ]
        # The final answer is the last stage's top guess: after the last block the
        # lens is the model's own output. Its rank at every stage shows where it forms,
        # even at stages where it is far outside the five guesses listed.
        answer_id = lens[-1][0]["id"]
        result["layers"] = {
            "resid_norm": _rounded(streams.norm(dim=-1)),  # (L + 1, T): each vector's length
            "lens": lens,
            "answer": {
                "token": Token(id=answer_id, text=tokeniser.token_text(answer_id)),
                "trace": [
                    {"rank": _rank(scores, probs, answer_id), "prob": round(float(probs[answer_id]), DECIMALS)}
                    for scores, probs in zip(stage_scores, stage_probs, strict=True)
                ],
            },
        }

    # 5. Odds: the model's own probabilities, then as sampling would reshape them.
    if "odds" in parts:
        logits = captured["logits"][position].float()  # (V,)
        result["odds"] = {
            "raw": _rounded_candidates(candidates(logits, F.softmax(logits, dim=-1), tokeniser, ODDS_SHOWN)),
            "adjusted": _rounded_candidates(
                candidates(logits, adjust(logits, temperature, top_k), tokeniser, ODDS_SHOWN)
            ),
        }
        if edited is not None:
            # The whole model's own odds, to set beside the edited model's.
            whole = adapter.forward(ids, set())["logits"][position].float()  # (V,)
            result["odds"]["baseline"] = _rounded_candidates(
                candidates(whole, F.softmax(whole, dim=-1), tokeniser, ODDS_SHOWN)
            )
    return result


def encode(data_dir: Path, run_id: str, step: int | None, text: str) -> dict:
    """`text` cut into tokens by the tokeniser of `run_id`'s model (whoever made it):
    `{"tokens", "unknown"}`, `unknown` being the indexes of the unknown token. Whole,
    not cut to the model's context."""
    tokeniser = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True).tokeniser
    ids = tokeniser.encode(text)
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
        "unknown": [index for index, id in enumerate(ids) if id == tokeniser.unknown_id],
    }


def vocab(data_dir: Path, run_id: str, step: int | None) -> list[Token]:
    """Every token of `run_id`'s model, in id order."""
    adapter = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True)
    tokeniser = adapter.tokeniser
    return [Token(id=id, text=tokeniser.token_text(id)) for id in range(adapter.describe()["vocab_size"])]


def vocab_map(data_dir: Path, run_id: str, step: int | None) -> list[dict]:
    """Every token's embedding squashed to a point in 2-D: `[{"id", "text", "x", "y"}]`.

    This is principal component analysis (PCA). The table is centred on its average
    row, and the two directions along which the rows spread out most are found from
    its singular value decomposition; each token's point is how far its row lies
    along each of them. Tokens the model treats alike land close together.
    """
    adapter = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True)
    points = _rounded(pca_points(adapter.embedding_table())[0])  # (V, 2)
    tokeniser = adapter.tokeniser
    return [{"id": id, "text": tokeniser.token_text(id), "x": x, "y": y} for id, (x, y) in enumerate(points)]


def pca_points(table: Tensor) -> tuple[Tensor, float]:
    """Each row of an embedding table (V, C) as a point in 2-D, as `vocab_map` draws
    it: `(points (V, 2), explained)`, `explained` being the fraction of the rows'
    spread (their variance about the average row) the two axes hold together.
    """
    table = table.float()  # (V, C)
    centred = table - table.mean(dim=0, keepdim=True)  # (V, C)
    # The rows of `directions` are the directions of greatest spread, widest first;
    # each singular value squared is the spread along its direction.
    _, spreads, directions = torch.linalg.svd(centred, full_matrices=False)  # (min(V, C),), (min(V, C), C)
    axes = torch.zeros(2, table.shape[1])  # (2, C)
    found = min(2, directions.shape[0])
    axes[:found] = directions[:found]
    # A direction and its opposite are equally good answers, and the SVD may return
    # either. Fixing each axis so its largest entry is positive keeps the picture
    # from flipping between requests.
    for axis in axes:
        if axis[axis.abs().argmax()] < 0:
            axis.neg_()
    variance = spreads.double().square()  # (min(V, C),)
    total = float(variance.sum())
    explained = float(variance[:found].sum()) / total if total > 0 else 1.0
    return centred @ axes.T, explained  # (V, 2)


def neighbours(data_dir: Path, run_id: str, step: int | None, token_id: int, k: int = DEFAULT_NEIGHBOURS) -> list[dict]:
    """The `k` tokens (at most `MAX_NEIGHBOURS`) whose embeddings point most nearly the
    same way as `token_id`'s: `[{"id", "text", "similarity"}]`, most similar first.

    Similarity is the cosine of the angle between two rows of the embedding table: 1
    for the same direction, 0 for unrelated, -1 for opposite. Raises `bad_token`.
    """
    adapter = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True)
    table = adapter.embedding_table().float()  # (V, C)
    V = table.shape[0]
    if not 0 <= token_id < V:
        raise LabError(
            "bad_token",
            f"There is no token {token_id}; this vocabulary's ids run from 0 to {V - 1}.",
            "Choose a token from the vocabulary.",
        )
    # Scaled to length 1, the dot product of two rows is the cosine between them.
    unit = F.normalize(table, dim=-1)  # (V, C)
    similarity = unit @ unit[token_id]  # (V,)
    # A stable sort lists tied tokens lowest id first; the token itself is left out.
    order = [int(id) for id in torch.sort(similarity, descending=True, stable=True).indices if id != token_id]
    tokeniser = adapter.tokeniser
    return [
        {"id": id, "text": tokeniser.token_text(id), "similarity": round(float(similarity[id]), DECIMALS)}
        for id in order[: min(k, MAX_NEIGHBOURS)]
    ]
