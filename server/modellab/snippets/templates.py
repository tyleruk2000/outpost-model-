"""The programs: one function per panel, writing the Python that prints what it shows.

Each template takes a `Filled` (every value already checked by `routes.py`) and
returns `(code, expects)`: the program, about 25 lines or fewer, and a sentence saying
what it prints. A program
- starts with a comment saying how to run it as a saved file from the repository's
  `server` folder and opens the data folder the lab is using, named in the code;
- imports only `modellab.lab`, `torch` and `math`, and reaches everything else through
  the loaded model (`gpt.blocks[0].attn`...), so it shows the model's own code at work;
- does the panel's arithmetic in the panel's order, with one comment per idea, and
  prints lines of the form `label: value`, `value` a Python literal (numbers rounded
  to 4 places, as the server rounds them).

Values reach the code only through the literal helpers below (`_int`, `_float`,
`_ints`, `_str`, `_word`): each refuses anything but the type it formats, and a
string is written as its `repr()`, which Python reads back as exactly that string
whatever quotes, backslashes, newlines or braces it holds.

The tests (`tests/test_snippets.py`) run every template against a trained run and
compare what it prints with the route the panel calls.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

# How the panels' prompts reach a program: as the text itself when it is this short,
# else as its token ids (a long text would bury the code).
MAX_TEXT_CHARS = 2_000
SHORT_LIST = 88  # keep long input data on a single, horizontally scrollable line


# The literal helpers: the only way a value reaches a program.


def _int(value: int) -> str:
    """A whole number as Python source."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"Not a whole number: {value!r}")
    return str(value)


def _float(value: float) -> str:
    """A finite number as Python source."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError(f"Not a finite number: {value!r}")
    return repr(float(value))


def _ints(values: list[int]) -> str:
    """Whole numbers as a list; keep a long prompt together on one source line."""
    items = [_int(value) for value in values]
    flat = "[" + ", ".join(items) + "]"
    if len(values) > 4096 and max(values) <= 255 and min(values) >= 0:
        return f"list(bytes.fromhex({_str(bytes(values).hex())}))"
    if len(flat) <= SHORT_LIST:
        return flat
    return f"list(map(int, {_str(' '.join(items))}.split()))"


def _str(value: str) -> str:
    """A string as Python source: its `repr()`, which reads back as exactly `value`."""
    if not isinstance(value, str):
        raise TypeError(f"Not a string: {value!r}")
    return repr(value)


def _word(value: str, allowed: tuple[str, ...]) -> str:
    """One of a few known words as a Python string."""
    if value not in allowed:
        raise ValueError(f"Not one of {allowed}: {value!r}")
    return repr(value)


@dataclass(frozen=True)
class Filled:
    """Everything a template may write into a program, checked by `routes.py`."""

    data_dir: str  # the lab's data folder
    run_id: str  # twelve hex digits
    step: int  # the step loaded (0 for the fresh weights One step can start from)
    saved: str  # what the step is: "checkpoint", "snapshot" or "fresh"
    # The model's shape and switches, and the run's own settings.
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    vocab_size: int
    use_position: bool
    use_causal_mask: bool
    use_residual: bool
    use_layer_norm: bool
    use_mlp: bool
    text: str | None  # the prompt as text, when it is to be written out; else None
    ids: list[int]  # the prompt's ids as the panels read them, cut to the context
    whole_ids: list[int]  # the prompt's ids, whole
    position: int  # the chosen token, in `ids`
    layer: int = 0
    head: int = 0
    temperature: float = 1.0
    top_k: int | None = None
    candidate: int | None = None
    measure: str = "logit"
    selected: int | None = None
    run2: str | None = None
    step2: int | None = None
    # {"components": [{"kind", "layer", "head"?}], "mode"}, as Explore sends it.
    ablation: dict | None = None
    seed: int | None = None
    operation: str | None = None
    neuron: int | None = None
    reference_step: int | None = None
    map_tokens: int = 0
    use_cache: bool = False
    new_tokens: int = 20
    forced: dict[int, int] = field(default_factory=dict)
    train_steps: int = 1
    weight: dict | None = None  # {"parameter", "index"}
    steps: list[int] = field(default_factory=list)
    # "Swap one activation": {"corrupted_ids", "answers": [clean, corrupted], "kind", "positions"};
    # the clean prompt is `ids`, the layer `layer` and, for a head, the head `head`.
    patch: dict | None = None
    eval_batches: int = 20
    batch_size: int = 0
    run_seed: int = 0


def _what(f: Filled) -> str:
    """The comment on the line that loads the step (made of known words and numbers only)."""
    return {"checkpoint": "its checkpoint at step", "snapshot": "its snapshot at step"}[f.saved] + f" {f.step}"


RUN_THIS = (
    "# In Terminal, from the server folder of this Model lab checkout, run uv run --offline --no-sync python <filename>.py. "
    "This program opens the lab data folder named below."
)


def _head(f: Filled, *, maths: bool = False) -> list[str]:
    """The first lines of every program: how to run it, and the step loaded."""
    lines = [
        RUN_THIS,
        "import math" if maths else None,
        "import torch",
        "from modellab.lab import open_lab",
        f"lab = open_lab({_str(f.data_dir)})",
        f"loaded = lab.load({_str(f.run_id)}, step={_int(f.step)})  # {_what(f)}",
        "gpt = loaded.model  # the hand-written GPT of modellab/model/gpt.py",
    ]
    return [line for line in lines if line is not None]


def _prompt(f: Filled, *, cut: bool = True, position: bool = True) -> list[str]:
    """The prompt as the panel reads it, and the chosen token."""
    if f.text is not None:
        if cut:
            line = (f"ids = loaded.encode({_str(f.text)})[-gpt.config.block_size:]"
                    "  # the prompt as token ids, cut to the context as Explore cuts it")
        else:
            line = f"ids = loaded.encode({_str(f.text)})  # the text as token ids"
    else:
        ids = f.ids if cut else f.whole_ids
        line = f"ids = {_ints(ids)}  # the prompt's {len(ids)} token ids, as the panel reads them"
    lines = [line]
    if position:
        lines.append(f"p = {_int(f.position)}  # the chosen token, counting from 0")
    return lines


_LIKELIEST = [
    "name = loaded.tokeniser.token_text  # a token id's text",
    "def likeliest(probs, scores, k=20):  # most likely first, ties by score then id, as the panel lists them",
    "    return sorted(range(len(probs)), key=lambda i: (-probs[i], -scores[i], i))[:k]",
]


def _code(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


def _inspection(f: Filled, lines: list[str], *, maths: bool = False) -> str:
    """Inspect without leaving the learner's Python session in a different gradient mode."""
    return _code([*_head(f, maths=maths), "with torch.no_grad():", *["    " + line for line in lines]])


def tokens(f: Filled) -> tuple[str, str]:
    """The Tokens panel: the prompt as ids, how many, and the chosen one."""
    lines = [
        *_prompt(f),
        'print("ids:", ids)  # what the model is given: one id per token',
        'print("tokens:", (len(ids), gpt.config.block_size))  # how many, of the context it can read',
        'print("chosen:", (p, ids[p], loaded.tokeniser.token_text(ids[p])))  # its index, id and text',
    ]
    return _inspection(f, lines), (
        "Prints the prompt's token ids, how many there are beside the model's context, and the chosen token's "
        "index, id and text: the Tokens panel's list and facts."
    )


def embeddings(f: Filled) -> tuple[str, str]:
    """The Embeddings panel: the chosen token's row, its position's row, and their sum."""
    lines = [*_prompt(f), 'r4 = lambda vector: [round(x, 4) for x in vector.tolist()]  # 4 places, as the panel']
    lines.append("token = gpt.tok_emb.weight[ids[p]]  # (C,): row ids[p] of the token table")
    lines.append('print("token:", r4(token))')
    if f.use_position:
        lines += [
            "position = gpt.pos_emb.weight[p]  # (C,): row p of the position table",
            'print("position:", r4(position))',
            'print("sum:", r4(token + position))  # what enters the first block',
        ]
        said = "the token's row of the token table, its position's row and their sum"
    else:
        lines.append("# This model was built without a position table: the token's row is what enters the first block.")
        said = "the token's row of the token table (this model has no position table)"
    return _inspection(f, lines), f"Prints {said}, {f.n_embd} numbers each, as the Embeddings panel's strips show them."


def neighbours(f: Filled) -> tuple[str, str]:
    """The Embeddings panel's nearest neighbours of the chosen token."""
    lines = [
        *_prompt(f),
        "table = gpt.tok_emb.weight  # (V, C): one row per token",
        "unit = torch.nn.functional.normalize(table, dim=-1)  # each row scaled to length 1",
        "similarity = unit @ unit[ids[p]]  # (V,): the cosine of the angle with the chosen token's row",
        "order = torch.sort(similarity, descending=True, stable=True).indices  # most alike first, ties by id",
        "nearest = [int(i) for i in order if i != ids[p]][:10]  # the token itself left out",
        'print("nearest:", [(loaded.tokeniser.token_text(i), round(float(similarity[i]), 4)) for i in nearest])',
    ]
    return _inspection(f, lines), "Prints up to 10 other tokens, ordered by cosine similarity to the chosen embedding."


def vocab_map(f: Filled) -> tuple[str, str]:
    """The vocabulary map: every token's row of the table as a point in 2-D (PCA)."""
    lines = [
        *_prompt(f),
        "table = gpt.tok_emb.weight  # (V, C)",
        "centred = table - table.mean(dim=0, keepdim=True)  # each row less the average row",
        "_, _, directions = torch.linalg.svd(centred, full_matrices=False)  # the directions of widest spread first",
        "axes = torch.zeros(2, table.shape[1])  # a missing second direction has coordinate zero",
        "axes[:len(directions[:2])] = directions[:2]",
        "for axis in axes:  # a direction and its opposite are equally good: keep each one's largest entry positive",
        "    if axis[axis.abs().argmax()] < 0:",
        "        axis.neg_()",
        "points = centred @ axes.T  # (V, 2): how far each row lies along each axis",
        'print("point:", [round(v, 4) for v in points[ids[p]].tolist()])  # the chosen token on the map',
        "name = loaded.tokeniser.token_text",
        'print("points:", [(i, name(i), round(x, 4), round(y, 4)) for i, (x, y) in enumerate(points.tolist())])',
    ]
    return _inspection(f, lines), "Prints the chosen token’s coordinates and every vocabulary point in ID order (id, token text, x, y)."


def attention_row(f: Filled) -> tuple[str, str]:
    """The Attention panel: how much the chosen token looks at each token, in one head."""
    lines = [
        *_prompt(f),
        f"layer, head = {_int(f.layer)}, {_int(f.head)}  # counted from 0",
        "logits, capture = loaded.forward(ids)  # capture.attn: one (1, H, T, T) pattern per layer",
        "row = capture.attn[layer][0, head, p]  # (T,): token p's weights on every token, summing to 1",
        "shown = torch.round(row.double(), decimals=4).tolist()  # rank the weights the panel displays",
        "winner = shown.index(max(shown))  # earliest position in a displayed tie",
        'print("attention:", shown)',
        'print("strongest:", (winner, ids[winner], loaded.tokeniser.token_text(ids[winner])))',
        "# capture.attn[layer][0, head] is the head's whole (T, T) pattern, every token's row.",
    ]
    return _inspection(f, lines), (
        f"Prints how much the chosen token looks at each of the prompt's tokens in layer {f.layer}, head "
        f"{f.head} (both counted from 0), and the token it looks at most. Ties in the displayed weights go to the earliest position."
    )


def attention_grid(f: Filled) -> tuple[str, str]:
    """Compare shows the chosen position’s row in every head of both checkpoints."""
    lines = [
        *_prompt(f),
        "_, capture = loaded.forward(ids)",
        "for layer, weights in enumerate(capture.attn):  # (1, heads, positions, positions)",
        "    for head, row in enumerate(weights[0, :, p, :]):",
        '        print(f"layer {layer} head {head}:", torch.round(row.double(), decimals=4).tolist())',
    ]
    return _inspection(f, lines), "Prints the chosen token’s attention weights in every layer and head, counted from zero."


def logit_lens(f: Filled) -> tuple[str, str]:
    """The Layers panel: the logit lens, the model's guess if it stopped after each block."""
    lines = [
        *_prompt(f),
        "name = loaded.tokeniser.token_text",
        "_, capture = loaded.forward(ids)  # one stream after the embeddings, then after each block",
        "answer = int(gpt.unembed(capture.resid[-1][0, p]).argmax())",
        "for stage, stream in enumerate(capture.resid):",
        "    scores = gpt.unembed(stream[0, p])  # (V,): apply the final norm and output layer here",
        "    probs = torch.softmax(scores, dim=-1)",
        "    order = torch.argsort(scores, descending=True, stable=True).tolist()  # equal scores in id order",
        '    print(f"stage {stage} guesses:", [(i, name(i), probs[i].item()) for i in order[:5]])',
        '    print(f"stage {stage} answer:", (answer, order.index(answer) + 1, probs[answer].item()))',
        "    sizes = stream[0].norm(dim=-1)  # (T,): the length of each position’s vector",
        '    print(f"stage {stage} size:", (sizes[p].item(), sizes.mean().item()))',
    ]
    return _inspection(f, lines), (
        "Prints every stage’s ordered guesses (id, text, probability), the final answer’s id, rank and probability, "
        "and the residual stream’s size at the chosen token and averaged over the prompt."
    )


def _off(ablation: dict) -> str:
    """The parts switched off, as a Python list of dicts."""
    parts = []
    for part in ablation["components"]:
        kind = _word(part["kind"], ("head", "mlp", "block"))
        item = f"{{'kind': {kind}, 'layer': {_int(part['layer'])}"
        if part.get("head") is not None:
            item += f", 'head': {_int(part['head'])}"
        parts.append(item + "}")
    return "[" + ", ".join(parts) + "]"


def _switch_off_lines(f: Filled) -> list[str]:
    mode = _word(f.ablation["mode"], ("zero", "mean"))
    return [
        f"off = {_off(f.ablation)}  # layers and heads counted from 0",
        f"edits = loaded.switch_off(off, mode={mode})  # as Explore switches them off",
    ]


def _adjust_lines(f: Filled, scores: str, out: str) -> list[str]:
    """`out` = the probabilities sampling uses, from `scores`, as `sampling.adjust` makes them."""
    lines = []
    if f.top_k and f.top_k < f.vocab_size:
        lines += [
            f"kept = torch.topk({scores}, {_int(f.top_k)}).indices  # top-k: only the {f.top_k} highest scores",
            f"filtered = {scores} + torch.full_like({scores}, float(\"-inf\")).index_fill(0, kept, 0.0)",
        ]
        scores = "filtered"  # retain the original scores to break ties in the probability table
    if f.temperature < 1e-4:
        lines.append(f"{out} = torch.zeros_like({scores}).index_fill(0, {scores}.argmax().view(1), 1.0)"
                     "  # temperature 0: greedy, all on the top score")
    else:
        lines.append(f"{out} = torch.softmax({scores} / {_float(f.temperature)}, dim=-1)  # temperature divides every score")
    return lines


def odds(f: Filled) -> tuple[str, str]:
    """The Odds panel: the likeliest next tokens, raw and as temperature and top-k reshape them."""
    lines = [*_prompt(f), *_LIKELIEST]
    if f.ablation:
        lines += _switch_off_lines(f)
        lines.append("logits, _ = loaded.forward(ids, capture=False, edits=edits)  # (1, T, V), parts switched off")
    else:
        lines.append("logits, _ = loaded.forward(ids, capture=False)  # (1, T, V)")
    lines += [
        "scores = logits[0, p]  # (V,): one score per token, for the token after p",
        "raw = torch.softmax(scores, dim=-1)",
        'print("raw:", [(i, name(i), round(raw[i].item(), 4)) for i in likeliest(raw.tolist(), scores.tolist())])',
        *_adjust_lines(f, "scores", "adjusted"),
        'print("adjusted:", [(i, name(i), round(adjusted[i].item(), 4)) for i in likeliest(adjusted.tolist(), scores.tolist())])',
    ]
    said = " with the parts switched off" if f.ablation else ""
    settings = f"temperature {f.temperature:g}" + (f" and top-k {f.top_k}" if f.top_k else "")
    return _inspection(f, lines), (
        f"Prints up to 20 next tokens, most likely first,{said} with their probabilities: raw, then at {settings}, "
        "as the Odds panel lists them. Compare shows the first ten raw candidates."
    )


def ablation(f: Filled) -> tuple[str, str]:
    """Switching off: the odds with the parts switched off, beside the whole model's."""
    lines = [
        *_prompt(f),
        *_LIKELIEST,
        *_switch_off_lines(f),
        "def top(probs, scores):",
        "    return [(i, name(i), round(probs[i].item(), 4)) for i in likeliest(probs.tolist(), scores.tolist())]",
        "whole = loaded.forward(ids, capture=False)[0][0, p]",
        'print("whole model:", top(torch.softmax(whole, dim=-1), whole))',
        "scores = loaded.forward(ids, capture=False, edits=edits)[0][0, p]",
        'print("switched off:", top(torch.softmax(scores, dim=-1), scores))',
        *_adjust_lines(f, "scores", "adjusted"),
        'print("adjusted:", top(adjusted, scores))',
    ]
    return _inspection(f, lines), (
        "Prints the whole model's raw odds, then the raw and temperature-adjusted odds with parts switched off, "
        "including up to 20 candidates under each setting, most likely first."
    )


def attribution(f: Filled) -> tuple[str, str]:
    """Attribution: how much each part of the model pushed one candidate's score."""
    lines = [*_prompt(f)]
    if f.candidate is None:
        lines.append("candidate = int(loaded.forward(ids, capture=False)[0][0, p].argmax())  # the likeliest next token")
    else:
        lines.append(f"candidate = {_int(f.candidate)}  # the candidate next token's id")
    lines += [
        "parts = loaded.adapter.components(ids)  # what every part adds to the residual stream, (…, T, C)",
        'scale = parts["final_scale"]  # the final layer norm, held at the scale it had',
        'out = parts["unembedding"][candidate]  # (C,): the candidate\'s row of the output layer',
        'added = {"embeddings": parts["embed"][p]}',
        "for layer in range(gpt.config.n_layer):",
        "    for head in range(gpt.config.n_head):",
        '        added[f"layer {layer} head {head}"] = parts["heads"][layer, head, p]',
        '    added[f"layer {layer} attention bias"] = parts["attn_bias"][layer, p]',
    ]
    if f.use_mlp:
        lines.append('    added[f"layer {layer} MLP"] = parts["mlps"][layer, p]')
    if f.measure == "logit_minus_mean":
        lines.append('out = out - parts["unembedding"].mean(dim=0)  # subtract the mean push across the vocabulary')
    lines.append("for label, vector in added.items():")
    if f.use_layer_norm:
        lines.append("    vector = vector - vector.mean()  # the norm takes the mean away, part by part")
    lines.append('    print(f"{label}:", round(float(vector / scale["std"][p] * scale["weight"] @ out), 4))')
    if f.measure == "logit_minus_mean":
        return _inspection(f, lines), (
            "Prints each part’s push on this token minus its average push across the vocabulary. "
            "The bars are relative contributions. Their sum leaves out the final bias and the mean score."
        )
    lines += [
        'print("bias:", round(float(parts["final_bias_logits"][candidate]), 4))  # the norm\'s bias, once',
        'print("logit:", round(float(loaded.forward(ids, capture=False)[0][0, p, candidate]), 4))  # the sum of all the above',
    ]
    parts = "every head and attention bias" + (" and every MLP" if f.use_mlp else "")
    return _inspection(f, lines), (
        f"Prints each part's direct push on the candidate's score (the embeddings, {parts}), the final norm's "
        "bias, and the real score they add up to: the Attribution panel's bars."
    )


def surprise(f: Filled) -> tuple[str, str]:
    """Surprise: how unexpected the model finds each token of a text, read in windows."""
    lines = [
        *_prompt(f, cut=False, position=False),
        "def report(model, prefix):",
        "    rows = model.score_tokens(ids)  # earliest window containing a prediction for each token",
        '    losses = [r["loss"] for r in rows]  # minus the natural log of the actual token’s probability',
        "    scored = [i for i, loss in enumerate(losses) if loss is not None]",
        "    mean = math.fsum(losses[i] for i in scored) / len(scored)",
        '    print(prefix + "mean loss:", mean)  # nats per scored token',
        '    print(prefix + "losses in nats:", [None if v is None else round(v, 4) for v in losses])',
    ]
    if f.selected is not None:
        lines += [
            f"    i = {_int(f.selected)}  # the chosen token, counting from zero",
            '    bits = losses[i] / math.log(2) if losses[i] is not None else None',
            '    print(prefix + "chosen:", dict(rows[i], index=i, bits=bits))  # loss in nats, prob as a share of one',
        ]
    lines += [
        '    if prefix == "":',
        '        print("perplexity:", math.exp(mean))',
        '        print("uniform loss:", math.log(model.config.vocab_size))',
        '        worst = sorted(scored, key=lambda i: -round(losses[i], 4))[:10]  # the panel ranks displayed losses',
        '        print("most surprising:", [(i, rows[i]["token"]["text"], losses[i]) for i in worst])',
        '    return mean, losses',
        'mean, losses = report(loaded, "")',
    ]
    compared = ""
    if f.run2 is not None:
        sign = -1 if f.run2 == f.run_id and f.step2 < f.step else 1
        direction = "later minus earlier" if f.run2 == f.run_id else "second run minus first run"
        lines += [
            f'other = lab.load({_str(f.run2)}, step={_int(f.step2)})',
            'mean2, losses2 = report(other, "second ")',
            f'print("mean change in nats:", {sign} * (mean2 - mean))  # {direction}',
        ]
        if f.selected:
            i = _int(f.selected)
            lines.append(f'print("chosen change in nats:", {sign} * (round(losses2[{i}], 4) - round(losses[{i}], 4)))')
        compared = f" The change in nats is {direction}."
    chosen = (" The first token has no preceding prediction." if f.selected == 0 else
              " The chosen row gives its token, probability, rank, expected token, context and loss in nats and bits."
              if f.selected is not None else "")
    return _inspection(f, lines, maths=True), (
        "Prints each token’s loss and the mean in nats, perplexity, uniform loss and up to ten scored tokens, "
        "highest loss first." + chosen + compared
    )


def neuron_calculation(f: Filled) -> tuple[str, str]:
    """The selected neuron's complete input and weight row at one token."""
    lines = [
        *_prompt(f),
        f"layer, neuron = {_int(f.layer)}, {_int(f.neuron)}  # counted from zero",
        "_, capture = loaded.forward(ids)",
        "block = gpt.blocks[layer]",
        "stream = capture.resid[layer]  # (1, T, C): what entered this block",
        "attention = block.attn(block.ln_1(stream))[0]",
        "features = block.ln_2(stream + attention if block.residual else attention)",
        "inputs = features[0, p]",
        "weights = block.mlp.fc.weight[neuron]",
        "products = inputs * weights",
        "linear = block.mlp.fc(features)",
        "activated = torch.nn.functional.gelu(linear)",
        'print("inputs:", inputs.tolist())',
        'print("weights:", weights.tolist())',
        'print("products:", products.tolist())',
        'print("weighted_sum:", products.sum().item())',
        'print("bias:", block.mlp.fc.bias[neuron].item())',
        'print("pre_activation:", linear[0, p, neuron].item())',
        'print("activation:", activated[0, p, neuron].item())',
    ]
    return _inspection(f, lines), (
        f"Prints all {f.n_embd} inputs, weights and products for neuron {f.neuron} in layer {f.layer}, "
        "then the product sum, bias, actual linear result and GELU output."
    )


def neuron(f: Filled) -> tuple[str, str]:
    """Neurons: the MLP neurons most active at the chosen token, and what one of them writes."""
    add = "x + " if f.use_residual else ""
    lines = [
        *_prompt(f),
        f"layer = {_int(f.layer)}  # counted from 0",
        "logits, capture = loaded.forward(ids)",
        "block = gpt.blocks[layer]",
        "x = capture.resid[layer]  # (1, T, C): the stream entering the block",
        f"x = {add}block.attn(block.ln_1(x))[0]  # after its attention",
        "acts = torch.nn.functional.gelu(block.mlp.fc(block.ln_2(x)))[0, p]  # (4C,): every neuron, after GELU",
        "top = acts.topk(min(20, len(acts)))",
        'print("most active:", [(int(n), round(float(a), 4)) for a, n in zip(top.values, top.indices)])',
    ]
    if f.neuron is not None:
        lines += [
            f"column = block.mlp.proj.weight[:, {_int(f.neuron)}]  # (C,): the MLP output for one unit of neuron {f.neuron}'s activation",
        ]
        if f.use_layer_norm:
            lines += [
                "column = column - column.mean()  # centre, apply the learned scale, hold the positive divisor at one",
                "effect = gpt.head.weight @ (column * gpt.ln_f.weight)  # (V,): simplified projection onto token scores",
            ]
        else:
            lines.append("effect = gpt.head.weight @ column  # (V,): simplified projection onto token scores")
        lines += [
            "k = min(10, len(effect))",
            "highest = effect.topk(k)",
            "lowest = effect.topk(k, largest=False)",
            'print("positive projections:", [(loaded.tokeniser.token_text(int(i)), float(v)) for v, i in zip(*highest) if v > 0])',
            'print("negative projections:", [(loaded.tokeniser.token_text(int(i)), float(v)) for v, i in zip(*lowest) if v < 0])',
        ]
    said = ""
    if f.neuron is not None:
        said = f", then up to ten positive and ten negative token-score projections for one unit of neuron {f.neuron}'s activation"
        said += ". This readout omits later computations"
        if not f.use_residual and f.layer < f.n_layer - 1:
            said += ". With residual connections off, this earlier block has no direct additive path to the final stream"
    return _inspection(f, lines), (
        f"Prints the {min(20, 4 * f.n_embd)} neurons of layer {f.layer} (counted from 0) most active at the chosen "
        f"token, with their activations{said}."
    )


# The Walkthrough's steps, in the order the forward pass takes them (see `inspect/trace.py`).
OPERATIONS = (
    "tok_emb", "pos_emb", "add_emb",
    "ln1", "qkv", "scores", "mask", "softmax", "mix", "proj", "add_attn", "replace_attn",
    "ln2", "mlp_up", "gelu", "mlp_down", "add_mlp", "replace_mlp",
    "ln_f", "unembed", "softmax_out",
)
EMBEDDING_OPERATIONS = ("tok_emb", "pos_emb", "add_emb")
HEAD_OPERATIONS = ("qkv", "scores", "mask", "softmax", "mix")
BLOCK_OPERATIONS = ("ln1", *HEAD_OPERATIONS, "proj", "add_attn", "replace_attn",
                    "ln2", "mlp_up", "gelu", "mlp_down", "add_mlp", "replace_mlp")


def _trace_body(f: Filled) -> list[str]:
    """The lines from the start of the step's block (or the model) up to the step, ending with `out`."""
    op = f.operation
    if op == "tok_emb":
        return ["out = gpt.tok_emb.weight[ids[p]]  # row ids[p] of the token table"]
    if op == "pos_emb":
        return ["out = gpt.pos_emb.weight[p]  # row p of the position table"]
    if op == "add_emb":
        return ["out = gpt.tok_emb.weight[ids[p]] + gpt.pos_emb.weight[p]  # token plus position: the stream starts"]
    if op == "ln_f":
        return ["out = gpt.ln_f(capture.resid[-1])[0, p]  # the final layer norm"]
    if op in ("unembed", "softmax_out"):
        lines = ["scores = gpt.unembed(capture.resid[-1])[0, p]  # (V,): one score per token"]
        if op == "softmax_out":
            lines.append("probs = torch.softmax(scores, dim=-1)  # at temperature 1")
        return lines
    lines = [
        f"layer, head = {_int(f.layer)}, {_int(f.head)}  # counted from 0",
        "block = gpt.blocks[layer]",
        "x = capture.resid[layer]  # (1, T, C): the stream entering the block",
    ]
    if op == "ln1":
        return [*lines, "out = block.ln_1(x)[0, p]"]
    if op in HEAD_OPERATIONS:
        lines += [
            "T, C, H = len(ids), gpt.config.n_embd, gpt.config.n_head",
            "D = C // H  # each head's size",
            "q, k, v = block.attn.qkv(block.ln_1(x))[0].split(C, dim=-1)  # each (T, C)",
            "q, k, v = (t.view(T, H, D)[:, head] for t in (q, k, v))  # each (T, D): this head's",
        ]
        if op == "qkv":
            return lines
        lines.append("scores = q[p] @ k.T / math.sqrt(D)  # (T,): token p's query against every key")
        if op == "scores":
            return [*lines, "out = scores"]
        if f.use_causal_mask:
            lines.append('scores[p + 1:] = float("-inf")  # the causal mask: no looking ahead')
        if op == "mask":
            return [*lines, "out = scores"]
        lines.append("weights = torch.softmax(scores, dim=-1)  # (T,): summing to 1")
        if op == "softmax":
            return [*lines, "out = weights"]
        return [*lines, "out = weights @ v  # (D,): the weighted average of the values"]
    add = "x + " if f.use_residual else ""
    lines.append("attn_out = block.attn(block.ln_1(x))[0]  # (1, T, C): the attention's output")
    if op == "proj":
        return [*lines, "out = attn_out[0, p]"]
    lines.append(f"x = {add}attn_out  # the stream after attention")
    if op in ("add_attn", "replace_attn"):
        return [*lines, "out = x[0, p]"]
    if op == "ln2":
        return [*lines, "out = block.ln_2(x)[0, p]"]
    lines.append("up = block.mlp.fc(block.ln_2(x))  # (1, T, 4C): widened")
    if op == "mlp_up":
        return [*lines, "out = up[0, p]"]
    lines.append("active = torch.nn.functional.gelu(up)  # the bend")
    if op == "gelu":
        return [*lines, "out = active[0, p]"]
    lines.append("down = block.mlp.proj(active)  # (1, T, C): back to the stream's width")
    if op == "mlp_down":
        return [*lines, "out = down[0, p]"]
    return [*lines, f"out = ({add}down)[0, p]  # the stream after the block"]


def trace_step(f: Filled) -> tuple[str, str]:
    """The Walkthrough: one step of the forward pass, for the chosen token."""
    op = f.operation
    maths = op in HEAD_OPERATIONS and op != "qkv"
    lines = [*_prompt(f), "logits, capture = loaded.forward(ids)  # capture.resid: the stream before each block",
             *_trace_body(f)]
    if op == "qkv":
        lines += [f'print("{name}:", [round(v, 4) for v in {name[0]}[p].tolist()])' for name in ("query", "key", "value")]
        said = "the chosen token's query, key and value in this head"
    elif op in ("unembed", "softmax_out"):
        values = "scores" if op == "unembed" else "probs"
        lines += [
            *_LIKELIEST[:1],
            "top = sorted(range(len(scores)), key=lambda i: (-scores[i].item(), i))[:50]  # the Walkthrough lists up to 50",
            f'print("top:", [(name(i), round({values}[i].item(), 4)) for i in top])',
        ]
        said = "up to 50 next-token " + ("scores" if op == "unembed" else "probabilities") + ", highest first"
    else:
        lines.append('print("out:", [round(v, 4) for v in out.tolist()])')
        said = "the step's output for the chosen token (minus infinity where the mask hides a score)"
    return _inspection(f, lines, maths=maths), f"Prints {said}, as the Walkthrough shows it."


def generate(f: Filled) -> tuple[str, str]:
    """Step through: generation, one token at a time, with the panel's seed."""
    lines = [
        *_prompt(f, cut=False, position=False),
        f"options = dict(max_new_tokens={_int(f.new_tokens)}, seed={_int(f.seed or 0)},",
        f"               temperature={_float(f.temperature)}, top_k={_int(f.top_k) if f.top_k else 'None'}, use_cache={f.use_cache!r})",
    ]
    if f.ablation:
        mode = _word(f.ablation["mode"], ("zero", "mean"))
        lines.append(f"options['ablation'] = dict(components={_off(f.ablation)}, mode={mode})")
    if f.forced:
        forced = ", ".join(f"{_int(k)}: {_int(v)}" for k, v in sorted(f.forced.items()))
        lines.append(f"options['forced'] = {{{forced}}}  # step to the token chosen there")
    lines += [
        "steps = list(loaded.generate(ids, **options))  # the same sampler Step through uses",
        'written = [step["token"]["id"] for step in steps]',
        'print("new tokens:", written)',
        'print("text:", repr(loaded.decode(written)))',
        'print("cache used:", [step["cache_used"] for step in steps])',
    ]
    return _inspection(f, lines), "Prints the generated token ids, their decoded text and whether each step used the cache."


def one_step(f: Filled) -> tuple[str, str]:
    """One step: a training step from a checkpoint, by hand."""
    seed = "" if f.seed is None else f"seed={_int(f.seed)}"
    if f.saved == "fresh":
        start, description = "None", "the weights a new run starts from"
    else:
        start, description = _int(f.step), "the weights and AdamW as the checkpoint left them"
    lines = [
        RUN_THIS,
        "import torch",
        "from modellab.lab import open_lab",
        "",
        f"lab = open_lab({_str(f.data_dir)})",
        f"trainer = lab.trainer({_str(f.run_id)}, step={start})  # {description}",
        "model, optimiser = trainer.model, trainer.optimiser  # a copy of the model, in training mode",
        f"for k in range({_int(f.train_steps)}):",
        f"    inputs, targets = trainer.next_batch({seed})  # (B, T) each: targets are the inputs shifted by one",
        "    optimiser.zero_grad(set_to_none=True)",
        "    with torch.enable_grad():  # training needs gradients, whatever ran before this",
        "        logits, loss = model(inputs, targets)  # forward: the guesses and the loss",
        "        loss.backward()  # backward: every weight's gradient",
        "    grads = [w.grad for w in model.parameters() if w.grad is not None]",
        "    norm = sum(g.pow(2).sum() for g in grads).sqrt().item()  # their combined size",
        "    if 0 < trainer.grad_clip < norm:  # clipping: scale them all down together",
        "        for g in grads: g.mul_(trainer.grad_clip / (norm + 1e-6))",
    ]
    if f.weight is not None:
        weight = f"model.get_parameter({_str(f.weight['parameter'])})[{', '.join(_int(i) for i in f.weight['index'])}]"
        lines.append(f"    before = {weight}.item()")
    lines += [
        "    for group in optimiser.param_groups:",
        "        group[\"lr\"] = trainer.learning_rate(trainer.step + k + 1)",
        "    optimiser.step()  # AdamW moves every weight",
        "model.eval()  # dropout off, to measure",
        "with torch.no_grad():",
        "    after = model(inputs, targets)[1].item()  # the same batch, once the weights have moved",
        'print("loss:", round(loss.item(), 4))  # the last step\'s, before its update',
        'print("gradient size:", round(norm, 4))  # before clipping',
        'print("loss after:", round(after, 4))',
    ]
    said = ""
    if f.weight is not None:
        lines.append(f'print("weight:", (round(before, 6), round({weight}.item(), 6)))  # before and after')
        said = f", and the weight {f.weight['parameter']}{list(f.weight['index'])} before and after the update"
    return _code(lines), (
        f"Prints the last step's loss, the gradients' combined size before clipping and the loss on the same batch "
        f"after the update{said}: One step's figures for step {f.step + f.train_steps}."
    )


def loss_curve(f: Filled) -> tuple[str, str]:
    """The run's loss chart: an evaluation's training and validation losses, measured again."""
    lines = [
        "config = loaded.run.config",
        'B, T = config["batch_size"], config["block_size"]',
        'for split in ["train", "val"]:',
        "    ids = lab.text(loaded.run.id, split)  # (N,): the split as token ids",
        '    generator = torch.Generator().manual_seed(config["seed"] + 1)  # every evaluation reads the same windows',
        "    losses = []",
        f"    for _ in range({_int(f.eval_batches)}):  # batches per evaluation",
        "        starts = torch.randint(0, len(ids) - T, (B,), generator=generator)  # (B,) random windows",
        "        inputs = torch.stack([ids[s : s + T] for s in starts])  # (B, T)",
        "        targets = torch.stack([ids[s + 1 : s + 1 + T] for s in starts])  # (B, T): one place on",
        "        losses.append(gpt(inputs, targets)[1].item())",
        '    print(f"{split} loss:", round(sum(losses) / len(losses), 4))',
    ]
    return _inspection(f, lines), (
        f"Prints the training and validation losses recomputed on CPU for the recorded evaluation at step {f.step}. "
        "The chart holds the values recorded during training. It does not print the faint update-batch line: that is "
        "the loss of the batch each update trained on, recorded as it trained. It can be recomputed only for an update "
        "that starts from a saved full checkpoint, with One step from that checkpoint with the run's own batch."
    )


def timeline(f: Filled) -> tuple[str, str]:
    """The timeline's attention view: one head's row for the chosen token at each saved step."""
    lines = [
        *_prompt(f),
        f"layer, head = {_int(f.layer)}, {_int(f.head)}  # counted from 0",
        f"for step in {_ints(f.steps)}:",
        f"    _, capture = lab.load({_str(f.run_id)}, step=step).forward(ids)",
        "    row = capture.attn[layer][0, head, p]  # (T,): token p's weights at this step",
        "    entropy = -sum(w * math.log(w) for w in row.tolist() if w > 0)  # 0: one token; higher: spread out",
        '    print(f"step {step}:", ([round(w, 4) for w in row.tolist()], round(entropy, 4)))',
    ]
    return _inspection(f, lines, maths=True), (
        "Prints, for each step, the head's attention row for the chosen token and its entropy: the timeline's "
        "frames."
    )


def timeline_map(f: Filled) -> tuple[str, str]:
    """Turn this frame to the very reference the timeline selected, as one whole map."""
    lines = [
        "points, spread = loaded.embedding_map()  # the two principal axes of the embedding table",
        f"reference = lab.load(loaded.run.id, step={_int(f.reference_step)}).embedding_map()[0]",
        "points, reference = points.double(), reference.double()",
    ]
    if f.reference_step != f.step:
        lines += [
            "u, _, vt = torch.linalg.svd(points.T @ reference)  # the best rotation or reflection",
            "points = points @ (u @ vt)  # align every token before choosing the ones to show",
        ]
    lines += [
        "size = reference.square().sum().item()",
        "fit = (points - reference).square().sum().item() / size if size else None",
        'print("fit:", round(fit, 4) if fit is not None else None)',
        'print("spread:", round(spread, 4))',
        f'print("points:", [(i, round(x, 4), round(y, 4)) for i, (x, y) in enumerate(points[:{_int(f.map_tokens)}].tolist())])',
    ]
    return _inspection(f, lines), (
        f"Prints each token’s id and coordinates at saved step {f.step}, aligned to step {f.reference_step}, "
        "with the fit and fraction of spread shown. During playback the points between saved steps are interpolated."
    )


def saved_sample(data_dir: str, run_id: str, step: int, regenerate: bool) -> tuple[str, str]:
    """Read the recorded evaluation even when its weights or original sampling settings are unavailable."""
    lines = [
        RUN_THIS,
        "from modellab.lab import open_lab",
        f"lab = open_lab({_str(data_dir)})",
        f"row = lab.evaluation({_str(run_id)}, step={_int(step)})",
        'print("saved sample:", repr(row["sample"]))',
    ]
    if regenerate:
        lines += [
            'settings = row["sample_settings"]  # the settings saved when this evaluation ran',
            f"loaded = lab.load({_str(run_id)}, step={_int(step)})",
            'prompt = loaded.encode(settings["prompt"])',
            'options = {k: settings[k] for k in ("max_new_tokens", "temperature", "top_k", "seed", "use_cache")}',
            'written = [draw["token"]["id"] for draw in loaded.generate(prompt, **options)]',
            'print("regenerated sample:", repr(loaded.decode(written)))',
        ]
        return _code(lines), "Prints the saved text and a fresh continuation using the recorded settings on CPU. Device rounding can change a draw."
    return _code(lines), "Prints the text saved at this evaluation. Generating it again needs recorded settings and accessible GPT weights at that step."


_SITES = {
    "resid": "the residual stream",
    "attn": "what attention adds",
    "mlp": "what the MLP adds",
    "head": "one head's output",
}


def patch(f: Filled) -> tuple[str, str]:
    """Swap one activation: one patched run of the corrupted prompt, its margin and its restored share.

    The site's hook places are `interventions/hooks.py`'s: `gpt.dropout` (the residual
    stream after the embeddings), a block (after it), a block's `attn` and `mlp` (what
    each adds), and a pre-hook on `attn.proj` for one head's columns.
    """
    site = f.patch
    kind = _word(site["kind"], tuple(_SITES)).strip("'")
    layer = f.layer
    if kind == "resid":
        module = "gpt.dropout" if layer == 0 else f"gpt.blocks[{_int(layer - 1)}]"
        where = "after the embeddings" if layer == 0 else f"after block {_int(layer - 1)}"
    else:
        module = f"gpt.blocks[{_int(layer)}]." + {"attn": "attn", "mlp": "mlp", "head": "attn.proj"}[kind]
        where = f"block {_int(layer)}" + (f", head {_int(f.head)}" if kind == "head" else "")
    a, b = site["answers"]
    lines = [
        f"clean = {_ints(f.ids)}  # the clean prompt's token ids",
        f"corrupted = {_ints(site['corrupted_ids'])}  # the corrupted prompt's",
        f"a, b = {_int(a)}, {_int(b)}  # the clean and the corrupted answer's ids",
        f"site, where = {module}, {_ints(site['positions'])}  # {_SITES[kind]}, {where}, at these positions",
    ]
    if kind == "head":
        lines += [
            f"size = gpt.config.n_embd // gpt.config.n_head; cols = slice({_int(f.head)} * size, {_int(f.head + 1)} * size)",
            "def keep(module, inputs):  # a pre-hook: the heads side by side, before the output projection",
            "    kept['clean'] = inputs[0].clone()",
            "def put(module, inputs):",
            "    value = inputs[0].clone()",
            "    value[0, where, cols] = kept['clean'][0, where, cols]  # only this head's columns",
            "    return (value,)",
            "def margin(ids, hook=None):  # the clean answer's score minus the corrupted answer's, at the last position",
            "    handle = site.register_forward_pre_hook(hook) if hook else None",
        ]
    else:
        lines += [
            "first = lambda output: output[0] if isinstance(output, tuple) else output  # a block returns (x, ...)",
            "def keep(module, inputs, output):",
            "    kept['clean'] = first(output).clone()",
            "def put(module, inputs, output):",
            "    value = first(output).clone()",
            "    value[0, where] = kept['clean'][0, where]  # copy the clean run's vectors in",
            "    return (value, *output[1:]) if isinstance(output, tuple) else value",
            "def margin(ids, hook=None):  # the clean answer's score minus the corrupted answer's, at the last position",
            "    handle = site.register_forward_hook(hook) if hook else None",
        ]
    lines += [
        "    scores = gpt(torch.tensor([ids]))[0][0, -1]",
        "    if handle: handle.remove()  # the hook comes off again",
        "    return float(scores[a] - scores[b])",
        "kept = {}",
        "good, bad = margin(clean, keep), margin(corrupted)",
        "patched = margin(corrupted, put)  # the corrupted run with the clean vectors copied in",
        "share = (patched - bad) / (good - bad)  # 0: nothing came back; 1: the clean margin in full",
        'for label, value in [("clean margin", good), ("corrupted margin", bad), ("patched margin", patched), ("restored share", share)]:',
        '    print(f"{label}:", round(value, 6))',
    ]
    return _inspection(f, lines), (
        "Prints the clean, corrupted and patched runs' margins and the restored share, to 6 decimals. The lab "
        "ran the map's patched runs in batches, which can change the last digits; the page prints 3."
    )


TEMPLATES: dict[str, Callable[[Filled], tuple[str, str]]] = {
    "tokens": tokens,
    "embeddings": embeddings,
    "neighbours": neighbours,
    "vocab_map": vocab_map,
    "attention_row": attention_row,
    "attention_grid": attention_grid,
    "logit_lens": logit_lens,
    "odds": odds,
    "ablation": ablation,
    "attribution": attribution,
    "surprise": surprise,
    "neuron": neuron,
    "neuron_calculation": neuron_calculation,
    "trace_step": trace_step,
    "generate": generate,
    "one_step": one_step,
    "loss_curve": loss_curve,
    "timeline": timeline,
    "timeline_map": timeline_map,
    "patch": patch,
}
