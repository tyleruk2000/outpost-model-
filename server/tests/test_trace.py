"""The walkthrough's trace: every operation of one forward pass, in order, for one token.

The trace calls the model's own modules in the order `GPT.forward` does, so these
tests check that it cannot drift from the model: its final answer equals the real
forward pass, its intermediate values equal what a `Capture` records, and every step
points at a line of the model's code that exists.
"""

import math
import re
import time

import pytest
import torch
from test_kinds import DummyKind

from modellab.datasets.store import SAMPLE_PATH
from modellab.inspect.trace import trace
from modellab.kinds import registry
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.model.gpt import GPT, PRESETS, Capture, GPTConfig
from modellab.source import excerpts
from modellab.tokenisers.char import CharTokeniser
from modellab.training.runs import RunStore

TOKENISER = CharTokeniser.train(SAMPLE_PATH.read_text(encoding="utf-8")[:3000])
PROMPT = "To be, or not to be"
BLOCK_STEPS = ["ln1", "qkv", "scores", "mask", "softmax", "mix", "proj", "add_attn",
               "ln2", "mlp_up", "gelu", "mlp_down", "add_mlp"]
ORDER = ["tok_emb", "pos_emb", "add_emb", *BLOCK_STEPS * 2, "ln_f", "unembed", "softmax_out"]
ADDS = {"add_emb", "add_attn", "add_mlp"}


def adapter(**changes) -> GPTAdapter:
    """A tiny GPT with every weight and bias random (a fresh model's biases are zero
    and its norms the identity, which would hide mistakes), in evaluation mode."""
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=TOKENISER.vocab_size, **{**PRESETS["tiny"], **changes})
    model = GPT(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.2)
    return GPTAdapter(model.eval(), TOKENISER)


def ids() -> list[int]:
    return TOKENISER.encode(PROMPT)


def by_id(steps: list[dict], step_id: str) -> list[dict]:
    return [step for step in steps if step["id"] == step_id]


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error_code(response, status: int = 400) -> str:
    assert response.status_code == status, response.json()
    return response.json()["error"]["code"]


def post_trace(lab, run_id: str, **body):
    return lab.client.post("/api/inspect/trace", json={"run_id": run_id, **body})


# The trace and the forward pass


def test_trace_final_output_equals_the_forward_pass(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    for position in (None, 3):
        body = {"text": PROMPT} | ({} if position is None else {"position": position})
        traced = ok(post_trace(lab, run["id"], **body))
        odds = ok(lab.client.post("/api/inspect", json={"run_id": run["id"], "parts": ["odds"], **body}))
        assert traced["tokens"] == odds["tokens"] and traced["position"] == odds["position"]
        assert traced["truncated"] is False
        assert [step["id"] for step in traced["steps"]] == ORDER
        out = traced["steps"][-1]["output"]
        raw = odds["odds"]["raw"]
        assert out["labels"][: len(raw)] == [candidate["text"] for candidate in raw]
        assert out["values"][: len(raw)] == pytest.approx([candidate["prob"] for candidate in raw], abs=1e-3)
        unembed = by_id(traced["steps"], "unembed")[0]["output"]
        assert unembed["values"][: len(raw)] == pytest.approx([candidate["logit"] for candidate in raw], abs=1e-3)


@pytest.mark.parametrize("changes", [
    {}, {"use_position": False}, {"use_causal_mask": False}, {"use_residual": False},
    {"use_layer_norm": False}, {"use_mlp": False}, {"tie_weights": False},
])
def test_intermediate_values_equal_what_capture_records(changes):
    net = adapter(**changes)
    prompt = ids()
    capture = Capture()
    with torch.no_grad():
        logits, _ = net.model(torch.tensor([prompt]), capture=capture)  # (1, T, V)
    H = net.model.config.n_head
    for position in (0, 7, len(prompt) - 1):
        for head in range(H):
            steps = trace(net, prompt, position, head)
            # The attention pattern of every layer, for this head and token.
            for layer, step in enumerate(by_id(steps, "softmax")):
                assert step["layer"] == layer and step["head"] == head
                expected = capture.attn[layer][0, head, position]  # (T,)
                assert step["output"]["values"] == pytest.approx(expected.tolist(), abs=1e-4)
        # The residual stream: after the embeddings, then after each block.
        last_of_block = [step for step in steps if step["id"] in {"add_mlp", "replace_mlp"}] or [
            step for step in steps if step["id"] in {"add_attn", "replace_attn"}
        ]
        streams = [steps[[s["id"] for s in steps].index("add_emb" if net.model.config.use_position else "tok_emb")]]
        streams += last_of_block
        assert len(streams) == len(capture.resid)
        for step, resid in zip(streams, capture.resid, strict=True):
            assert step["output"]["values"] == pytest.approx(resid[0, position].tolist(), abs=1e-4)
        # The final scores, highest first.
        top = torch.sort(logits[0, position], descending=True).values[:50]
        assert by_id(steps, "unembed")[0]["output"]["values"] == pytest.approx(top.tolist(), abs=1e-4)


# Steps and their lines of code


def anchors_in_code() -> set[str]:
    """Every step id named by a `# [step: ...]` marker in the lab's own code."""
    found = set()
    for path in excerpts.PACKAGE_DIR.rglob("*.py"):
        for marker in re.findall(r"#.*\[step: ([\w, ]+)\]\s*$", path.read_text(encoding="utf-8"), re.MULTILINE):
            found |= {name.strip() for name in marker.split(",")}
    return found


def test_every_operation_is_a_step_and_every_anchor_resolves():
    prompt = ids()
    traced = {step["id"] for step in trace(adapter(), prompt, 5, 0)}
    traced |= {step["id"] for step in trace(adapter(use_residual=False), prompt, 5, 0)}
    assert traced == anchors_in_code()
    assert {"replace_attn", "replace_mlp"} <= traced
    for step in [*trace(adapter(), prompt, 5, 0), *trace(adapter(use_residual=False), prompt, 5, 0)]:
        where = excerpts.step_line(step["id"])
        assert (step["excerpt"], step["line"]) == (where["excerpt"], where["line"])
        # The line is real code, not a comment, and it is the line the excerpt shows.
        lines = (excerpts.REPO_ROOT / where["file"]).read_text(encoding="utf-8").splitlines()
        code = lines[where["line"] - 1].split("#")[0].strip()
        assert code, (step["id"], lines[where["line"] - 1])
        excerpt = excerpts.get(where["excerpt"])
        assert excerpt.file == where["file"]
        shown = excerpt.code.splitlines()[where["line"] - excerpt.start_line]
        assert shown.split("#")[0].strip() == code
        assert "[step" not in shown
    with pytest.raises(KeyError):
        excerpts.step_line("no_such_step")


def test_every_step_has_its_fields_and_formula():
    for step in trace(adapter(), ids(), 5, 1):
        assert set(step) == {"id", "title", "formula", "layer", "head", "excerpt", "line", "inputs", "output", "note"}
        assert step["title"] and step["formula"] and step["note"]
        assert step["title"][0].isupper() and step["note"].endswith(".")
        for value in [*step["inputs"], step["output"]]:
            assert set(value) == {"name", "shape", "kind", "values", "row", "labels"}
            assert value["kind"] in {"vector", "matrix", "scalar"}
        # Attention steps are for the chosen head; per-block steps carry their block.
        if step["id"] in {"qkv", "scores", "mask", "softmax", "mix"}:
            assert step["head"] == 1
        else:
            assert step["head"] is None
        assert (step["layer"] is None) == (step["id"] in {"tok_emb", "pos_emb", "add_emb", "ln_f", "unembed", "softmax_out"})
    qkv = by_id(trace(adapter(), ids(), 5, 1), "qkv")[0]["output"]
    D = 64 // 2
    assert qkv["labels"] == ["query", "key", "value"] and qkv["shape"] == [3, D] and len(qkv["values"][0]) == D


def test_residual_adds_are_consistent():
    for step in trace(adapter(), ids(), 9, 0):
        if step["id"] in ADDS:
            a, b = (value["values"] for value in step["inputs"])
            # Each side was rounded to 4 places, so the sum may be out by a little more than 1e-4.
            assert step["output"]["values"] == pytest.approx([x + y for x, y in zip(a, b, strict=True)], abs=1.5e-4)


def test_attention_step_rows_sum_to_one_and_respect_the_mask():
    prompt = ids()
    T = len(prompt)
    for position in (0, 6, T - 1):
        steps = trace(adapter(), prompt, position, 1)
        for step in by_id(steps, "softmax"):
            values = step["output"]["values"]
            assert len(values) == T and step["output"]["labels"] == list(PROMPT)
            assert sum(values) == pytest.approx(1.0, abs=1e-3)
            assert all(value == 0 for value in values[position + 1 :])
        for scores, mask in zip(by_id(steps, "scores"), by_id(steps, "mask"), strict=True):
            masked = mask["output"]["values"]
            # Minus infinity has no JSON form: a masked score is null.
            assert masked[position + 1 :] == [None] * (T - position - 1)
            assert masked[: position + 1] == scores["output"]["values"][: position + 1]
        mix = by_id(steps, "mix")[0]
        values_matrix = next(value for value in mix["inputs"] if value["kind"] == "matrix")
        # The values of the tokens attended to: this one and those before it.
        assert values_matrix["shape"] == [position + 1, 32] and values_matrix["row"] == position
    # Without the mask a token attends to later tokens too.
    unmasked = by_id(trace(adapter(use_causal_mask=False), prompt, 0, 0), "softmax")[0]["output"]["values"]
    assert sum(unmasked[1:]) > 0


@pytest.mark.parametrize(("changes", "absent", "present"), [
    ({"use_mlp": False}, {"ln2", "mlp_up", "gelu", "mlp_down", "add_mlp"}, {"add_attn"}),
    ({"use_position": False}, {"pos_emb", "add_emb"}, {"tok_emb"}),
    ({"use_layer_norm": False}, {"ln1", "ln2", "ln_f"}, {"mlp_up"}),
    ({"use_causal_mask": False}, {"mask"}, {"scores", "softmax"}),
    ({"use_residual": False}, {"add_attn", "add_mlp"}, {"replace_attn", "replace_mlp"}),
])
def test_switched_off_parts_are_omitted(changes, absent, present):
    traced = [step["id"] for step in trace(adapter(**changes), ids(), 4, 0)]
    assert not absent & set(traced) and present <= set(traced)
    # Nothing else goes missing, and the order is kept.
    full = ORDER
    if "replace_attn" in present:
        full = [{"add_attn": "replace_attn", "add_mlp": "replace_mlp"}.get(step, step) for step in full]
    full = [step for step in full if step not in absent]
    assert traced == full


def test_untied_output_matrix_is_said_to_be_separate():
    tied = by_id(trace(adapter(), ids(), 4, 0), "unembed")[0]["note"]
    untied = by_id(trace(adapter(tie_weights=False), ids(), 4, 0), "unembed")[0]["note"]
    assert "separate" in untied and "separate" not in tied


def test_notes_are_built_from_the_numbers():
    prompt = ids()
    steps = trace(adapter(), prompt, 6, 0)
    softmax = by_id(steps, "softmax")[0]
    weights = softmax["output"]["values"]
    best = max(range(len(weights)), key=weights.__getitem__)
    assert f"{weights[best]:.2f}" in softmax["note"] and f"token {best}" in softmax["note"]
    gelu = by_id(steps, "gelu")[0]
    active = sum(value > 0 for value in gelu["output"]["values"])
    assert f"{active} of the 256" in gelu["note"]


def test_layer_norm_of_a_constant_stream_reports_zero_spread_before_learned_adjustment():
    gpt = adapter(use_position=False)
    layer_norm = gpt.model.blocks[0].ln_1
    with torch.no_grad():
        gpt.model.tok_emb.weight.fill_(2)
        layer_norm.bias.fill_(0.25)
    step = by_id(trace(gpt, ids(), 0, 0), "ln1")[0]
    assert step["inputs"][0]["values"] == [2.0] * gpt.model.config.n_embd
    assert step["output"]["values"] == [0.25] * gpt.model.config.n_embd
    assert "square root of variance plus epsilon" in step["note"]
    assert "spread 0.00 before the learned scale and shift" in step["note"]


@pytest.mark.serial
def test_large_values_are_capped_and_rounded():
    medium = GPTAdapter(GPT(GPTConfig(vocab_size=TOKENISER.vocab_size, **PRESETS["medium"])).eval(), TOKENISER)
    prompt = (TOKENISER.encode(SAMPLE_PATH.read_text(encoding="utf-8")) * 2)[:256]
    started = time.perf_counter()
    steps = trace(medium, prompt, 200, 3)
    assert time.perf_counter() - started < 3
    for step in steps:
        for value in [*step["inputs"], step["output"]]:
            if value["kind"] == "matrix":
                assert len(value["values"]) <= 64 and all(len(row) <= 64 for row in value["values"])
                if value["row"] is not None:
                    assert 0 <= value["row"] < len(value["values"])
            elif value["kind"] == "vector":
                assert len(value["values"]) <= max(4 * 288, 256)
                numbers = [number for number in value["values"] if number is not None]
                assert all(round(number, 4) == number for number in numbers)
    mix = by_id(steps, "mix")[0]
    values_matrix = next(value for value in mix["inputs"] if value["kind"] == "matrix")
    assert values_matrix["shape"] == [201, 48] and len(values_matrix["values"]) == 64
    # The row in use is token 200's, and the rows shown are the tokens around it.
    start = 200 - values_matrix["row"]
    texts = [TOKENISER.token_text(token) for token in prompt]
    assert values_matrix["labels"] == texts[start : start + 64]
    for step_id in ("unembed", "softmax_out"):
        out = by_id(steps, step_id)[0]["output"]
        assert len(out["values"]) == len(out["labels"]) == min(50, TOKENISER.vocab_size) and out["shape"] == [TOKENISER.vocab_size]
    assert not math.isnan(sum(by_id(steps, "softmax_out")[0]["output"]["values"]))


# The route


def test_single_token_prompt_and_truncated_prompt(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    single = ok(post_trace(lab, run["id"], text="T"))
    assert single["position"] == 0 and len(single["tokens"]) == 1 and single["truncated"] is False
    for step in by_id(single["steps"], "softmax"):
        assert step["output"]["values"] == [1.0]
    for step in by_id(single["steps"], "mask"):
        assert "nothing" in step["note"].lower()
    text = ("abcdefghij" * 50)[:500]
    long = ok(post_trace(lab, run["id"], text=text))
    assert long["truncated"] is True and len(long["tokens"]) == 64 and long["position"] == 63
    assert "".join(token["text"] for token in long["tokens"]) == text[-64:]
    by_ids = ok(post_trace(lab, run["id"], ids=[token["id"] for token in long["tokens"]], position=10, head=1))
    assert by_ids["truncated"] is False and by_ids["position"] == 10
    assert by_id(by_ids["steps"], "softmax")[0]["head"] == 1


def test_bad_position_head_and_prompt_are_refused(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    for position in (len(PROMPT), -1):
        assert error_code(post_trace(lab, run["id"], text=PROMPT, position=position)) == "bad_position"
    for head in (2, -1):
        response = post_trace(lab, run["id"], text=PROMPT, head=head)
        assert error_code(response) == "bad_layer" and "head" in response.json()["error"]["message"]
    assert error_code(post_trace(lab, run["id"], text="")) == "empty_prompt"
    assert error_code(post_trace(lab, run["id"], text="a", ids=[1])) == "bad_prompt"
    assert error_code(post_trace(lab, "0123456789ab", text=PROMPT), 404) == "run_not_found"


@pytest.fixture
def dummy_run(trained_lab):
    """A run of the embedding-only dummy kind, which offers no walkthrough."""
    registry.register(DummyKind())
    store = RunStore(trained_lab.data_dir)
    run = store.create("dummy", {"steps": 3})
    torch.save({"table": torch.zeros(26, 4)}, store.checkpoint_path(run.id, 3))
    yield {"id": run.id}
    registry.unregister("dummy")


def test_kind_without_walkthrough_is_refused(trained_lab, dummy_run):
    response = post_trace(trained_lab, dummy_run["id"], text="cab")
    assert error_code(response) == "ability_unavailable"
    assert "walkthrough" in response.json()["error"]["message"]


# Notes, formulas and displayed slices


def test_the_largest_score_is_among_the_tokens_it_may_see():
    prompt = ids()
    for position in (1, 2, 5):
        for step in by_id(trace(adapter(), prompt, position, 0), "scores"):
            visible = step["output"]["values"][: position + 1]
            assert f"{max(visible):.2f}" in step["note"] and "may see" in step["note"]
            assert f"token {visible.index(max(visible))})" in step["note"]
    # Without the mask the whole row is searched.
    for step in by_id(trace(adapter(use_causal_mask=False), prompt, 2, 0), "scores"):
        row = step["output"]["values"]
        assert f"the largest score, {max(row):.2f}, is against" in step["note"] and "may see" not in step["note"]
        assert f"token {row.index(max(row))})" in step["note"]


@pytest.mark.parametrize(("prompt", "position"), [(ids()[:1], 0), (ids(), 0)])
def test_a_token_that_sees_only_itself_is_described_plainly(prompt, position):
    steps = trace(adapter(), prompt, position, 0)
    for step in steps:
        assert not re.search(r"\b1 (scores|tokens|heads)\b", step["note"]), step["note"]
    for step_id in ("scores", "softmax", "mix"):
        assert "only itself" in by_id(steps, step_id)[0]["note"]
    assert by_id(steps, "mix")[0]["note"] == "It can see only itself, so its output is its own value."
    mask = by_id(steps, "mask")[0]["note"]
    assert ("only token" in mask) if len(prompt) == 1 else ("only its score against itself remains" in mask)


@pytest.mark.parametrize(("length", "position", "expected"), [
    (19, 0, ("The 18 scores against later tokens become minus infinity, so they get no weight; "
             "only its score against itself remains.")),
    (19, 17, "The score against the one later token becomes minus infinity, so it gets no weight; 18 scores remain."),
    (19, 18, "Nothing is masked: no token comes after token 18, so all 19 scores remain."),
    (2, 0, ("The score against the one later token becomes minus infinity, so it gets no weight; "
            "only its score against itself remains.")),
    (1, 0, "Nothing is masked: this is the only token, so its one score remains."),
])
def test_the_mask_note_counts_what_is_masked_and_what_remains(length, position, expected):
    prompt = ids()[:length]
    assert len(prompt) == length
    masks = by_id(trace(adapter(), prompt, position, 0), "mask")
    assert masks
    for step in masks:
        assert step["note"] == expected


def _normalised(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# Steps whose formula is a fragment of its line, not the whole of it: the layer norm
# inside a block is applied in the argument of the next call
# (`self.attn(self.ln_1(x), ...)`, `self.mlp(self.ln_2(x))`), so its formula is the call alone.
FRAGMENTS = {"ln1", "ln2"}
# A line shared by an add and its replacement: `x = (x + out) if self.residual else out`.
_SHARED = re.compile(r"^(\w+) = \((.+)\) if self\.residual else (.+)$")


def formula_in_its_line(step: dict, where: dict) -> bool:
    """Whether a step's formula is the code on the line `where` marks: the whole line;
    for a shared add or replace line, the branch the step takes; for a fragment, a call in it."""
    lines = (excerpts.REPO_ROOT / where["file"]).read_text(encoding="utf-8").splitlines()
    code = _normalised(lines[where["line"] - 1].split("#")[0])
    formula = _normalised(step["formula"])
    if step["id"] in FRAGMENTS:
        return " = " not in formula and formula in code
    if shared := _SHARED.match(code):
        name, added, replaced = shared.groups()
        return formula == f"{name} = {replaced if step['id'].startswith('replace_') else added}"
    return formula == code


def test_each_formula_is_the_code_on_its_line():
    steps = [*trace(adapter(), ids(), 5, 0), *trace(adapter(use_residual=False), ids(), 5, 0)]
    for step in steps:
        assert formula_in_its_line(step, excerpts.step_line(step["id"])), (step["id"], step["formula"])
    # Two markers swapped would point each formula at the other's line, and fail.
    for one, other in [("qkv", "scores"), ("proj", "mlp_down"), ("ln1", "ln2"), ("softmax", "softmax_out"),
                       ("add_attn", "add_mlp")]:
        first = next(step for step in steps if step["id"] == one)
        assert not formula_in_its_line(first, excerpts.step_line(other)), (one, other)
    # A false formula on the right line fails too: the add is not the replacement.
    add = next(step for step in steps if step["id"] == "add_attn")
    assert not formula_in_its_line({**add, "formula": "x = attn_out"}, excerpts.step_line("add_attn"))
    replace = next(step for step in steps if step["id"] == "replace_mlp")
    assert not formula_in_its_line({**replace, "formula": "x = x + mlp_out"}, excerpts.step_line("replace_mlp"))
    proj = next(step for step in steps if step["id"] == "proj")
    assert not formula_in_its_line({**proj, "formula": "x = self.proj(out)"}, excerpts.step_line("proj"))


def test_the_displayed_slices_are_the_chosen_head_and_token():
    net = adapter()
    prompt = ids()
    capture = Capture()
    with torch.no_grad():
        net.model(torch.tensor([prompt]), capture=capture)
    D = 64 // 2
    for position, head in ((4, 1), (len(prompt) - 1, 0)):
        steps = trace(net, prompt, position, head)
        for layer, (scores, mask) in enumerate(zip(by_id(steps, "scores"), by_id(steps, "mask"), strict=True)):
            query = torch.tensor(scores["inputs"][0]["values"])  # (D,)
            keys = scores["inputs"][1]
            assert keys["row"] == position and len(keys["values"]) == len(prompt)  # all rows shown (T < 64)
            recomputed = torch.tensor(keys["values"]) @ query / math.sqrt(D)  # (T,)
            assert scores["output"]["values"] == pytest.approx(recomputed.tolist(), rel=1e-3, abs=2e-3)
            masked = torch.tensor([-math.inf if x is None else x for x in mask["output"]["values"]])
            expected = capture.attn[layer][0, head, position]  # (T,)
            assert torch.softmax(masked, dim=-1).tolist() == pytest.approx(expected.tolist(), abs=1e-3)


def test_a_model_in_training_mode_is_refused():
    net = adapter()
    net.model.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        trace(net, ids(), 0, 0)
