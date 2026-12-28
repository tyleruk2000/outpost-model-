"""A section's child: measure one section of the lesson on one model, then exit
(`python -B -P -m modellab.inference.worker`).

It imports PyTorch and the lab's model code, writes `protocol.READY`, and only then reads
its request and the model's 32-bit weights from standard input (the parent sends nothing
before the ready byte). It never opens the data folder. It sets its own thread count
(`torch.set_num_threads`), so the lab's server process never changes its own, and moves
the model to the chosen device. Then it runs the section's own function from
`cache_lab.py`, `batched.py`, `sampling_lab.py` or `constrained.py`, unchanged, and
writes its result as JSON.

Section 9 needs the run's token texts, not its tokeniser: the parent sends each id's
text (`Tokeniser.token_text`) and the unknown token's id, and the child joins token texts
for a reply's text. The parent decodes every reply again with the run's own tokeniser
before anything is counted (`jobs.py`), so a byte-pair reply that splits a character
across tokens is read as the tokeniser reads it.
"""

import json
import math
import os
import sys
import time

import torch

from modellab.edge import variants
from modellab.edge.host import load_average
from modellab.edge.worker import max_rss, watch_parent
from modellab.inference import batched, cache_lab, constrained, json_grammar, sampling_lab
from modellab.inference.protocol import ERRORS, LENGTHS, MAX_MODEL_BYTES, MAX_REPLY_BYTES, MAX_REQUEST_BYTES, READY
from modellab.model.gpt import GPTConfig

SECTIONS = (2, 3, 5, 6, 8, 9)
DEVICES = ("cpu", "mps")
THREADS = (1, 4)
CONFIG_FIELDS = ("vocab_size", "n_layer", "n_head", "n_embd", "block_size", "use_position", "use_causal_mask",
                 "use_residual", "use_layer_norm", "use_mlp", "tie_weights")


class Failure(Exception):
    """A fixed error code for the parent."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code if code in ERRORS else "inference_failed"


class TokenTexts:
    """Section 9's stand-in for the run's tokeniser: each id's text as the parent sent it.

    `constrained.token_texts` reads `vocab_size`, `unknown_id` and `token_text`; the loops
    read `token_text` and `decode`. `decode` joins the texts, which is what a character or
    word tokeniser's own `decode` does; the parent decodes every reply again with the real
    tokeniser, so a byte-pair reply is read as its tokeniser reads it."""

    def __init__(self, texts: list[str], unknown_id: int | None):
        """`texts[i]` is token `i`'s text; `unknown_id` is the unknown token's id, or None."""
        self.texts = texts
        self.vocab_size = len(texts)
        self.unknown_id = unknown_id

    def token_text(self, id_: int) -> str:
        """Token `id_`'s text, as the parent read it from the run's tokeniser."""
        return self.texts[id_]

    def decode(self, ids: list[int]) -> str:
        """The tokens' texts joined with nothing between."""
        return "".join(self.texts[id_] for id_ in ids)


def _read(stream, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise Failure("inference_request")
    return data


def _int(value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise Failure("inference_request")
    return value


def _number(value, low: float, high: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise Failure("inference_request")
    return float(value)


def _ids(value, vocab_size: int, block_size: int) -> list[int]:
    if not isinstance(value, list) or not 1 <= len(value) <= block_size:
        raise Failure("inference_request")
    return [_int(token, 0, vocab_size - 1) for token in value]


def _top_k(value, vocab_size: int) -> int | None:
    return None if value is None else _int(value, 1, vocab_size)


def config_from(fields: dict) -> GPTConfig:
    """The model's shape from the request, checked: every field present and of its type."""
    if not isinstance(fields, dict) or set(fields) != set(CONFIG_FIELDS):
        raise Failure("inference_request")
    for name in CONFIG_FIELDS[:5]:
        _int(fields[name], 1, 1 << 20)
    if any(type(fields[name]) is not bool for name in CONFIG_FIELDS[5:]):
        raise Failure("inference_request")
    if fields["n_embd"] % fields["n_head"] or 4 * fields["vocab_size"] * fields["n_embd"] > MAX_MODEL_BYTES:
        raise Failure("inference_request")
    return GPTConfig(dropout=0.0, **fields)


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _section_9(model, inputs: dict, config: GPTConfig) -> dict:
    """Forced and free replies for each prompt, with seeds 0 to S − 1, and the check before them."""
    texts, unknown = inputs.get("token_texts"), inputs.get("unknown_id")
    if (not isinstance(texts, list) or len(texts) != config.vocab_size
            or any(not isinstance(text, str) for text in texts)):
        raise Failure("inference_request")
    if unknown is not None:
        _int(unknown, 0, config.vocab_size - 1)
    prompts = inputs.get("prompts")
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 64:
        raise Failure("inference_request")
    prompts = [_ids(prompt, config.vocab_size, config.block_size) for prompt in prompts]
    grammar_spec = inputs.get("grammar")
    if not isinstance(grammar_spec, dict) or grammar_spec.get("kind") not in ("shape", "any"):
        raise Failure("inference_request")
    if grammar_spec["kind"] == "any":
        grammar = json_grammar.ObjectGrammar()
    else:
        fields = grammar_spec.get("fields")
        if not isinstance(fields, list) or any(not isinstance(field, list) or len(field) != 2 for field in fields):
            raise Failure("inference_request")
        try:
            grammar = json_grammar.ShapeGrammar([(str(key), str(kind)) for key, kind in fields])
        except ValueError as error:
            raise Failure("inference_request") from error
    new_tokens = _int(inputs.get("max_new_tokens"), 1, config.block_size)
    temperature = _number(inputs.get("temperature"), 0.0, 2.0)
    top_k = _top_k(inputs.get("top_k"), config.vocab_size)
    if any(len(prompt) + new_tokens > config.block_size for prompt in prompts):
        raise Failure("inference_refused")

    tokeniser = TokenTexts(texts, unknown)
    started = time.perf_counter_ns()
    constraint = constrained.Constraint(grammar, constrained.token_texts(tokeniser))
    feasibility = constraint.feasibility(new_tokens)
    preparation_ms = cache_lab.elapsed_ms(started)
    replies = []
    if feasibility["feasible"]:
        settings = {"max_new_tokens": new_tokens, "temperature": temperature, "top_k": top_k}
        for seed, prompt in enumerate(prompts):
            load_before = load_average()
            started = time.perf_counter_ns()
            forced = constrained.forced_reply(model, tokeniser, constraint, prompt, seed=seed, **settings)
            forced_wall_ms = cache_lab.elapsed_ms(started)
            load_between = load_average()
            started = time.perf_counter_ns()
            free = constrained.free_reply(model, tokeniser, prompt, seed=seed, **settings)
            free_wall_ms = cache_lab.elapsed_ms(started)
            replies.append({"seed": seed, "forced": forced | {"wall_ms": forced_wall_ms},
                            "free": free | {"wall_ms": free_wall_ms},
                            "load_before": load_before, "load_between": load_between, "load_after": load_average()})
    return {"machine": cache_lab.machine(model), "feasibility": feasibility, "preparation_ms": preparation_ms,
            "replies": replies}


def run_section(request: dict, model) -> dict:
    """Run the request's section on `model` (already on its device) and return its result."""
    config = model.config
    inputs, section = request.get("inputs"), request.get("section")
    repetitions = request.get("repetitions")
    if not isinstance(inputs, dict):
        raise Failure("inference_request")
    vocab, block = config.vocab_size, config.block_size
    if section == 9:
        return _section_9(model, inputs, config)
    if section != 8:  # sections 8 and 9 repeat by seeds, not repetitions
        repetitions = _int(repetitions, 1, 10)
    if section == 6:
        prompts = inputs.get("prompts")
        if not isinstance(prompts, list) or not 1 <= len(prompts) <= 16:
            raise Failure("inference_request")
        sizes = inputs.get("batch_sizes")
        if not isinstance(sizes, list) or not sizes or any(type(size) is not int or size not in (1, 2, 4, 8, 16)
                                                           for size in sizes):
            raise Failure("inference_request")
        return batched.batching(
            model, [_ids(prompt, vocab, block) for prompt in prompts], batch_sizes=sizes,
            prompt_length=_int(inputs.get("prompt_length"), 1, block),
            reply_length=_int(inputs.get("reply_length"), 1, block),
            uneven_prompts=inputs.get("uneven_prompts") is True, uneven_replies=inputs.get("uneven_replies") is True,
            repetitions=repetitions)
    prompt = _ids(inputs.get("prompt"), vocab, block)
    if section == 2:
        return cache_lab.first_and_second(model, prompt, repetitions=repetitions)
    if section == 3:
        return cache_lab.reply_both_ways(
            model, prompt, max_new_tokens=_int(inputs.get("max_new_tokens"), 1, block),
            temperature=_number(inputs.get("temperature"), 0.0, 2.0), top_k=_top_k(inputs.get("top_k"), vocab),
            seed=_int(inputs.get("seed"), 0, 2**31 - 1), repetitions=repetitions)
    if section == 5:
        return cache_lab.changed_prompt(model, prompt, position=_int(inputs.get("position"), 0, block - 1),
                                        replacement=_int(inputs.get("replacement"), 0, vocab - 1),
                                        repetitions=repetitions)
    if section == 8:
        settings = inputs.get("settings")
        if not isinstance(settings, list) or not 1 <= len(settings) <= 4:
            raise Failure("inference_request")
        checked = []
        for setting in settings:
            if not isinstance(setting, dict) or set(setting) != {"temperature", "top_k", "top_p"}:
                raise Failure("inference_request")
            top_p = _number(setting["top_p"], 0.0, 1.0)
            if top_p <= 0:
                raise Failure("inference_request")
            checked.append({"temperature": _number(setting["temperature"], 0.0, 2.0),
                            "top_k": _top_k(setting["top_k"], vocab), "top_p": top_p})
        return sampling_lab.seed_sweep(model, prompt, settings=checked, seeds=_int(inputs.get("seeds"), 1, 64),
                                       max_new_tokens=_int(inputs.get("max_new_tokens"), 1, block))
    raise Failure("inference_request")


def _run(ready_at: float) -> bytes:
    stream = sys.stdin.buffer
    request_size, model_size = LENGTHS.unpack(_read(stream, LENGTHS.size))
    if not 1 <= request_size <= MAX_REQUEST_BYTES or not 1 <= model_size <= MAX_MODEL_BYTES:
        raise Failure("inference_request")
    try:
        request = json.loads(_read(stream, request_size))
    except ValueError as error:
        raise Failure("inference_request") from error
    raw = _read(stream, model_size)
    if stream.read(1) or not isinstance(request, dict) or request.get("section") not in SECTIONS:
        raise Failure("inference_request")
    received_ms = (time.perf_counter() - ready_at) * 1000
    device, threads = request.get("device"), request.get("threads")
    if device not in DEVICES or type(threads) is not int or threads not in THREADS:
        raise Failure("inference_request")
    if device == "mps" and not torch.backends.mps.is_available():
        raise Failure("inference_no_device")
    config = config_from(request.get("config"))
    # This process's own thread count; the server's is never changed.
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    try:
        model = variants.build_model(raw, "f32", config)
    except variants.VariantError as error:
        raise Failure("inference_unreadable") from error
    del raw
    model = model.to(device)
    _sync(device)
    built_ms = (time.perf_counter() - started) * 1000
    started, cpu = time.perf_counter(), time.process_time()
    try:
        result = run_section(request, model)
    except (ValueError, constrained.NotFeasible) as error:
        # The parent checks every setting before it starts a child, so this is a setting
        # the parent let through: a fault, named by a fixed code.
        raise Failure("inference_refused") from error
    child = {"received_ms": received_ms, "model_built_ms": built_ms,
             "section_seconds": time.perf_counter() - started, "cpu_seconds": time.process_time() - cpu,
             "threads": torch.get_num_threads(), "torch": torch.__version__, "max_rss": max_rss()}
    try:
        data = json.dumps({"section": request["section"], "result": result, "child": child},
                          allow_nan=False, separators=(",", ":")).encode()
    except ValueError as error:
        raise Failure("inference_nonfinite") from error
    if len(data) > MAX_REPLY_BYTES:
        raise Failure("inference_budget")
    return data


def main() -> None:
    """Write the ready byte, read the request and the weights, run the section, write the result."""
    watch_parent(os.getppid())
    # Everything it needs is imported by now: the parent's limit for the work starts here.
    sys.stdout.buffer.write(READY)
    sys.stdout.buffer.flush()
    ready_at = time.perf_counter()
    try:
        result = _run(ready_at)
    except Failure as error:
        result = json.dumps({"error": error.code}).encode()
    except Exception:
        # Only a fixed code crosses the process boundary on failure.
        result = b'{"error":"inference_failed"}'
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
