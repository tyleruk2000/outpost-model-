"""One section's job: check the request, open the saved step, measure the section in a child, keep its record.

A job measures one section of the lesson (2, 3, 5, 6, 8 or 9; section 1 is drawn from
section 3's record, section 4 is part of it, and section 7 is one forward pass the routes
make in the server). It:

1. checks the request against each section's caps (`SECTIONS`), before anything opens;
2. opens the saved GPT step on the CPU through the lab's checkpoint reader
   (`kinds/gpt_kind.load_verified_gpt`, with the edge bench's size bound), and the run's
   held-back windows (`edge/quality.open_held_back`) for its prompts, unless the person
   typed one;
3. works out the section's work and its time limit (`limits.py`), refuses a record the
   store could not keep (naming the oldest), and makes the record's staging folder;
4. sends the child (`host.py`, `worker.py`) the settings and the model's 32-bit weights;
   the child sets its own thread count and device and runs the section's own function;
5. for section 9, decodes every reply again with the run's own tokeniser and counts
   valid, shaped and right with the separate checkers (`constrained.tally`);
6. writes the record, or, if the person pressed Stop, the limit passed or anything failed,
   keeps nothing.

The machine's load average is read before and after, the overlap flags while the child
runs (the edge bench's: a training run, the knowledge-base lab), and both go in the record.
"""

import math
import os
import platform
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch

from modellab.edge import bench, quality, variants
from modellab.edge.host import STARTUP_SECONDS, load_average
from modellab.edge.protocol import MAX_WEIGHT_BYTES
from modellab.errors import LabError
from modellab.inference import cache_lab, cards, constrained, host, json_grammar, limits, store, worker
from modellab.kinds.gpt_kind import load_verified_gpt
from modellab.model.gpt import GPTConfig
from modellab.training.runs import RunStore

DEVICES = ("cpu", "mps")
THREADS = (1, 4)
MAX_PROMPT_CHARACTERS = 2000
# Repetitions after one warm-up of each way, as the design sets them (sections 8 and 9
# repeat by seeds instead).
REPETITIONS = {2: 5, 3: 5, 5: 5, 6: 3}

# Each section's settings: their defaults and caps. The caps keep the longest section a
# person can start to a few minutes on this machine; they were set before the limits
# were measured (the design's phase 4 "as built" notes): section 8 at 32 seeds x 4
# settings x 240 tokens on Medium took 987 s at four threads in process, too long for
# one button, so its reply is capped at 64 tokens; section 6 at half a Medium context
# took 491 s, so its prompts and replies are capped at 64 tokens; section 3's reply is
# capped at 128 tokens (the uncached step's growth with position still shows to the
# context's end, since the prompt may fill the rest).
MAX_REPLY_3 = 128
MAX_PROMPT_6, MAX_REPLY_6 = 64, 64
BATCH_SIZES = (1, 2, 4, 8, 16)
MAX_SETTINGS_8, MAX_SEEDS_8, MAX_REPLY_8 = 4, 32, 64
MAX_CARDS_9, MAX_REPLY_9 = 32, 64
DEFAULT_SETTINGS_8 = ({"temperature": 0.0, "top_k": None, "top_p": 1.0},
                      {"temperature": 0.7, "top_k": None, "top_p": 1.0},
                      {"temperature": 1.0, "top_k": None, "top_p": 1.0},
                      {"temperature": 1.0, "top_k": None, "top_p": 0.9})
SHAPES_9 = ("record", "any", "fields")
KINDS_9 = json_grammar.KINDS

# The time limit: a fixed allowance plus three times the work at the rates measured
# (`limits.RATES`, see there).
BASE_SECONDS = 60.0
MARGIN = 3.0
# The longest limit a section may have: settings whose limit passes it are refused before
# the child starts, saying what to make smaller. Every case measured at the caps above
# has a limit under it on the device it was measured on (the longest, 1,586 s, is
# section 6 on Medium on MPS, which measured 226 s; `limits.RATES`), so it refuses only
# what is larger than anything measured there, where the rates would be guesses: for
# example section 3 at its caps with the prompt filling a 1,024-token context on twelve
# layers. Every section's defaults plan under it on every preset at every vocabulary a
# run of it can have and still open here, on the CPU at one and four threads and on MPS
# (a test holds this); the longest is section 6 on MPS, 1,586 s. (Medium with 8,192
# tokens, measured on random models, cannot open here: its weights pass 32 MiB.)
MAX_LIMIT_SECONDS = 1800.0
SMALLER = {2: "a run with a smaller context", 3: "a shorter reply", 5: "a shorter prompt",
           6: "fewer or smaller batch sizes, or shorter prompts and replies",
           8: "fewer settings or seeds, or a shorter reply", 9: "fewer record cards or a shorter reply"}

# What the record's numbers mean, in the words the page may show (none says "valid JSON":
# the forced replies are valid for this lesson's grammar, which is narrower).
GAP = ("The largest difference between the two ways' scores for the same token at the same step, beside the "
       "largest score at that step. The server's tests hold it under 0.00001 on random Tiny and Small models; a "
       "trained run's larger scores can give a larger gap, so it is shown as measured, never as equal.")
MEANINGS = {
    3: {"same": GAP, "tokens_equal": "Whether the uncached run, fed the cached run's tokens, drew the same token "
                                     "at every step.", "parted_at": "The first step where they drew different "
                                                                     "tokens, or none."},
    5: {"worst_gap": "The largest difference between the rebuilt and the reused prompt's scores for the first new "
                     "token, beside the largest score. It need not be exactly 0, since the two add up rows of "
                     "different lengths; it is shown as measured.", "difference": "Per layer and position, the largest difference between the original "
                                               "and the changed prompt's stored keys (and values), as measured."},
    6: {"same": GAP.replace("two ways'", "batched and the one-at-a-time replies'"),
        "tokens_equal": "Whether every reply written alone drew the same greedy tokens as in the batch; on a trained "
                        "run a near tie can tip a pick, so this is measured, not assumed."},
    9: {
        "allowed_share": "The model's own probability (softmax at temperature 1, no cuts) on the tokens allowed at "
                         "this step.",
        "wanted": "The five likeliest tokens by the model's own probability (temperature 1, no cuts), before the mask.",
        "allowed_top": "The five likeliest allowed tokens after the mask and the settings, each with the model's own "
                       "probability beside it.",
        "budget_removed": "Tokens the grammar allowed at this step that the budget rule took away, so that the reply "
                          "can still finish within its tokens.",
        "mask_ms": "The budget rule and the mask, with each state's allowed set remembered.",
        "first_visit_ms": "The walk of the vocabulary's trie the first time this state was met (done while the "
                          "fewest tokens to finish were worked out, before the first step).",
        "wall_ms": "The whole reply's time. A forced reply's includes listing the wanted and allowed tokens (sorts "
                   "of the allowed set at every step), so it is not the cost of the mask.",
        "forced_valid": "Complete for this lesson's grammar and read whole as an object by Python's json module.",
        "free_valid": "Begins, after spaces, tabs and line breaks, with an object Python's json module reads; text "
                      "after it is allowed, since lab models have no end token.",
        "shaped": "Has exactly the shape's keys, each of its kind (checked apart from the grammar).",
        "right": "Holds the card's name and count exactly; counted only among shaped replies. Not checked for a typed "
                 "prompt or a shape of your own.",
    },
}


def _refuse(code: str, message: str, hint: str, status: int = 422) -> LabError:
    return LabError(code, message, hint, status=status)


def devices() -> list[str]:
    """The devices a section can run on here: the CPU, and MPS where PyTorch has it."""
    return bench.devices()


def _whole(value, name: str, low: int, high: int, default: int | None = None) -> int | None:
    if value is None:
        return default
    if type(value) is not int or not low <= value <= high:
        raise _refuse("inference_bad_request", f"{name} must be a whole number from {low:,} to {high:,}.",
                      f"Choose {name.lower()} again.")
    return value


def _number(value, name: str, low: float, high: float, default: float) -> float:
    if value is None:
        return default
    if type(value) not in (int, float) or not low <= value <= high:
        raise _refuse("inference_bad_request", f"{name} must be a number from {low:g} to {high:g}.",
                      f"Choose {name.lower()} again.")
    return float(value)


def _top_p(value, default: float = 1.0) -> float:
    top_p = _number(value, "Top-p", 0.0, 1.0, default)
    if top_p <= 0:
        raise _refuse("inference_bad_request", "Top-p must be above 0 and at most 1.", "Choose top-p again.")
    return top_p


def _keys(settings: dict, allowed: set[str]) -> None:
    unknown = set(settings) - allowed
    if unknown:
        raise _refuse("inference_bad_request",
                      f"This section does not take these settings: {', '.join(sorted(unknown))}.", "Leave them out.")


def check_body(body: dict) -> dict:
    """The job request, checked for its form (each setting's type and cap); the model's own bounds come later.

    `section`, `run_id`, `step` (None: the last), `device`, `threads`, `text` (None: the
    held-back text), `confirm_private` and the section's `settings`."""
    section = body.get("section")
    if type(section) is not int or section not in limits.SECTIONS:
        raise _refuse("inference_bad_request", "The section must be 2, 3, 5, 6, 8 or 9.", "Choose a section.")
    run_id = body.get("run_id")
    if not isinstance(run_id, str) or not store.RUN_ID_PATTERN.fullmatch(run_id):
        raise _refuse("inference_bad_request", "Choose a saved GPT run.", "Choose a run.")
    step = _whole(body.get("step"), "The step", 0, 10**18)
    device, threads = body.get("device", "cpu"), body.get("threads", 1)
    if device not in DEVICES:
        raise _refuse("inference_bad_request", "The device must be the CPU or MPS.", "Choose a device.")
    if device not in devices():
        raise _refuse("inference_device_unavailable", "MPS is not available on this computer.", "Choose the CPU.", 409)
    if type(threads) is not int or threads not in THREADS:
        raise _refuse("inference_bad_request", "Threads must be 1 or 4.", "Choose 1 or 4 threads.")
    text = body.get("text")
    if text is not None and (not isinstance(text, str) or not text or len(text) > MAX_PROMPT_CHARACTERS):
        raise _refuse("inference_bad_request", f"A prompt must be text of 1 to {MAX_PROMPT_CHARACTERS:,} characters.",
                      "Shorten the prompt, or leave it out for the run's held-back text.")
    settings = body.get("settings") or {}
    if not isinstance(settings, dict):
        raise _refuse("inference_bad_request", "The settings must be an object.", "Choose the settings again.")
    return {"section": section, "run_id": run_id, "step": step, "device": device, "threads": threads,
            "text": text, "confirm_private": body.get("confirm_private") is True,
            "settings": _check_settings(section, settings)}


def _check_settings(section: int, settings: dict) -> dict:
    """Each section's settings with their defaults; lengths that depend on the model are checked in `prepare`."""
    if section == 2:
        _keys(settings, set())
        return {}
    if section == 3:
        _keys(settings, {"prompt_length", "max_new_tokens", "temperature", "top_k", "seed"})
        return {"prompt_length": _whole(settings.get("prompt_length"), "The prompt length", 1, 1 << 16),
                "max_new_tokens": _whole(settings.get("max_new_tokens"), "The reply length", 1, MAX_REPLY_3, 64),
                "temperature": _number(settings.get("temperature"), "The temperature", 0.0, 2.0, 0.0),
                "top_k": _whole(settings.get("top_k"), "Top-k", 1, 1 << 20),
                "seed": _whole(settings.get("seed"), "The seed", 0, 2**31 - 1, 0)}
    if section == 5:
        _keys(settings, {"prompt_length", "position", "replacement"})
        return {"prompt_length": _whole(settings.get("prompt_length"), "The prompt length", 1, 1 << 16),
                "position": _whole(settings.get("position"), "The position", 0, 1 << 16),
                "replacement": _whole(settings.get("replacement"), "The replacement token", 0, 1 << 20)}
    if section == 6:
        _keys(settings, {"batch_sizes", "prompt_length", "reply_length", "uneven_prompts", "uneven_replies"})
        sizes = settings.get("batch_sizes", list(BATCH_SIZES))
        if (not isinstance(sizes, list) or not sizes or len(set(sizes)) != len(sizes)
                or any(type(size) is not int or size not in BATCH_SIZES for size in sizes)):
            raise _refuse("inference_bad_request", "Batch sizes are chosen from 1, 2, 4, 8 and 16, each once.",
                          "Choose the batch sizes again.")
        for name in ("uneven_prompts", "uneven_replies"):
            if type(settings.get(name, False)) is not bool:
                raise _refuse("inference_bad_request", "Uneven lengths are on or off.", "Choose again.")
        return {"batch_sizes": sorted(sizes),
                "prompt_length": _whole(settings.get("prompt_length"), "The prompt length", 1, MAX_PROMPT_6),
                "reply_length": _whole(settings.get("reply_length"), "The reply length", 1, MAX_REPLY_6),
                "uneven_prompts": settings.get("uneven_prompts", False),
                "uneven_replies": settings.get("uneven_replies", False)}
    if section == 8:
        _keys(settings, {"settings", "seeds", "max_new_tokens", "prompt_length"})
        chosen = settings.get("settings", [dict(entry) for entry in DEFAULT_SETTINGS_8])
        if not isinstance(chosen, list) or not 1 <= len(chosen) <= MAX_SETTINGS_8:
            raise _refuse("inference_bad_request", f"Choose 1 to {MAX_SETTINGS_8} settings.", "Choose again.")
        checked = []
        for entry in chosen:
            if not isinstance(entry, dict):
                raise _refuse("inference_bad_request", "Each setting is an object.", "Choose again.")
            _keys(entry, {"temperature", "top_k", "top_p"})
            checked.append({"temperature": _number(entry.get("temperature"), "The temperature", 0.0, 2.0, 1.0),
                            "top_k": _whole(entry.get("top_k"), "Top-k", 1, 1 << 20),
                            "top_p": _top_p(entry.get("top_p"))})
        return {"settings": checked, "seeds": _whole(settings.get("seeds"), "Seeds", 2, MAX_SEEDS_8, 16),
                "max_new_tokens": _whole(settings.get("max_new_tokens"), "The reply length", 1, MAX_REPLY_8),
                "prompt_length": _whole(settings.get("prompt_length"), "The prompt length", 1, 1 << 16)}
    _keys(settings, {"shape", "fields", "cards", "max_new_tokens", "temperature", "top_k"})
    shape = settings.get("shape", "record")
    if shape not in SHAPES_9:
        raise _refuse("inference_bad_request", "The shape is the record, any object, or fields of your own.",
                      "Choose a shape.")
    fields = None
    if shape == "fields":
        fields = settings.get("fields")
        if (not isinstance(fields, list) or not 1 <= len(fields) <= json_grammar.MAX_FIELDS
                or any(not isinstance(field, dict) or set(field) != {"key", "kind"} for field in fields)):
            raise _refuse("inference_bad_request", f"Choose 1 to {json_grammar.MAX_FIELDS} keys, each with a kind.",
                          "Choose the keys again.")
        try:
            json_grammar.ShapeGrammar([(field["key"], field["kind"]) for field in fields])
        except (ValueError, TypeError) as error:
            raise _refuse("inference_bad_request", str(error), "Choose the keys again.") from error
        fields = [{"key": field["key"], "kind": field["kind"]} for field in fields]
    elif "fields" in settings:
        raise _refuse("inference_bad_request", "Keys are chosen only with a shape of your own.", "Leave them out.")
    return {"shape": shape, "fields": fields, "cards": _whole(settings.get("cards"), "Replies", 1, MAX_CARDS_9, 16),
            "max_new_tokens": _whole(settings.get("max_new_tokens"), "The reply length", 1, MAX_REPLY_9),
            "temperature": _number(settings.get("temperature"), "The temperature", 0.0, 2.0, 1.0),
            "top_k": _whole(settings.get("top_k"), "Top-k", 1, 1 << 20)}


def grammar_fields(settings: dict) -> list[tuple[str, str]] | None:
    """Section 9's shape as `(key, kind)` pairs, or None for any JSON object."""
    if settings["shape"] == "any":
        return None
    if settings["shape"] == "record":
        return list(cards.SHAPE)
    return [(field["key"], field["kind"]) for field in settings["fields"]]


class Rows:
    """Where a section's prompts come from: the run's held-back windows, or the person's text."""

    def __init__(self, source: str, rows: list[list[int]]):
        """`rows` are token id lists, each at least as long as any prompt cut from it."""
        self.source, self.rows = source, rows

    def first(self, length: int) -> list[int]:
        """The first row's first `length` tokens."""
        return self.rows[0][:length]

    def longest(self) -> int:
        """How many tokens the shortest row holds (every prompt is cut from one row)."""
        return min(len(row) for row in self.rows)


def _too_short(needed: int, had: int, rows: Rows) -> LabError:
    where = "The prompt" if rows.source == "typed" else "This run's held-back windows"
    return _refuse("inference_prompt_too_short", f"{where} has {had} tokens; this section needs {needed}.",
                   "Type a longer prompt, or leave it out for the run's held-back text.")


def prepare(request: dict, config: GPTConfig, tokeniser, rows: Rows | None) -> tuple[dict, dict, dict]:
    """The child's inputs for the section, the settings with the model's own bounds applied, and the prompt kept.

    Refuses settings this model cannot run (a prompt and reply longer than its context, a
    position past the prompt), in words, before the child starts."""
    section, settings = request["section"], dict(request["settings"])
    block, vocab = config.block_size, config.vocab_size

    def need(length: int) -> list[int]:
        if rows.longest() < length:
            raise _too_short(length, rows.longest(), rows)
        return rows.first(length)

    def fits(total: int, what: str) -> None:
        if total > block:
            raise _refuse("inference_too_long",
                          f"{what} would take {total} tokens, more than this model's context of {block}.",
                          "Choose a shorter prompt or reply.")

    if settings.get("top_k") is not None and settings["top_k"] > vocab:
        raise _refuse("inference_bad_request", f"Top-k must be at most the vocabulary's {vocab} tokens.",
                      "Choose top-k again.")
    if section == 2:
        prompt = need(block - 2)
        return {"prompt": prompt}, settings, {"source": rows.source, "ids": prompt}
    if section == 3:
        settings["prompt_length"] = settings["prompt_length"] or min(32, block // 2)
        fits(settings["prompt_length"] + 1, "The prompt and one new token")
        # The reply is cut to fit the context, as the design says.
        settings["max_new_tokens"] = min(settings["max_new_tokens"], block - settings["prompt_length"])
        prompt = need(settings["prompt_length"])
        return ({"prompt": prompt, **{key: settings[key] for key in ("max_new_tokens", "temperature", "top_k", "seed")}},
                settings, {"source": rows.source, "ids": prompt})
    if section == 5:
        settings["prompt_length"] = settings["prompt_length"] or min(32, block)
        fits(settings["prompt_length"], "The prompt")
        prompt = need(settings["prompt_length"])
        position = settings["position"] if settings["position"] is not None else len(prompt) // 2
        if position >= len(prompt):
            raise _refuse("inference_bad_request", f"The position must be from 0 to {len(prompt) - 1}.",
                          "Choose a token of the prompt.")
        replacement = settings["replacement"] if settings["replacement"] is not None else (prompt[position] + 1) % vocab
        if replacement >= vocab or replacement == prompt[position]:
            raise _refuse("inference_bad_request", "The replacement must be another token of this vocabulary.",
                          "Choose another token.")
        settings.update(position=position, replacement=replacement)
        return ({"prompt": prompt, "position": position, "replacement": replacement}, settings,
                {"source": rows.source, "ids": prompt})
    if section == 6:
        half = block // 2
        settings["prompt_length"] = settings["prompt_length"] or min(MAX_PROMPT_6, half)
        settings["reply_length"] = settings["reply_length"] or min(MAX_REPLY_6, half)
        fits(settings["prompt_length"] + settings["reply_length"], "The prompt and the reply")
        length = settings["prompt_length"]
        if rows.longest() < length:
            raise _too_short(length, rows.longest(), rows)
        count = max(settings["batch_sizes"])
        # Held-back windows give one prompt each; a typed prompt is the same text in every row.
        prompts = [rows.rows[index % len(rows.rows)][:length] for index in range(count)]
        return ({"prompts": prompts, **{key: settings[key] for key in (
            "batch_sizes", "prompt_length", "reply_length", "uneven_prompts", "uneven_replies")}}, settings,
            {"source": rows.source, "rows": prompts})
    if section == 8:
        settings["prompt_length"] = settings["prompt_length"] or max(1, min(16, block // 4))
        settings["max_new_tokens"] = settings["max_new_tokens"] or max(1, min(48, block - settings["prompt_length"]))
        fits(settings["prompt_length"] + settings["max_new_tokens"], "The prompt and the reply")
        prompt = need(settings["prompt_length"])
        return ({"prompt": prompt, **{key: settings[key] for key in ("settings", "seeds", "max_new_tokens")}},
                settings, {"source": rows.source, "ids": prompt})
    # Section 9: the record cards, or the person's own prompt for every reply.
    if request["text"] is None:
        made = cards.cards(seed=0, count=settings["cards"])
        encoded = [constrained.encode_prompt(tokeniser, card["prompt"]) for card in made]
        kept = {"source": "record cards",
                "cards": [{"prompt": card["prompt"], "values": card["values"], "ids": entry["ids"],
                           "unknown_positions": entry["unknown_positions"]} for card, entry in zip(made, encoded)]}
        prompts = [entry["ids"] for entry in encoded]
    else:
        entry = constrained.encode_prompt(tokeniser, request["text"])
        if not entry["ids"]:
            raise _refuse("inference_bad_request", "The prompt has no tokens this run's tokeniser knows.",
                          "Type another prompt.")
        prompts = [entry["ids"]] * settings["cards"]
        kept = {"source": "typed", "ids": entry["ids"], "unknown_positions": entry["unknown_positions"]}
    longest = max(len(prompt) for prompt in prompts)
    room = block - longest
    if room < 1:
        what = "The prompt" if request["text"] is not None else "The longest record card"
        raise _refuse("inference_too_long", f"{what} is {longest} tokens, which leaves no room for a reply in this "
                                            f"model's context of {block}.",
                      "Type a shorter prompt." if request["text"] is not None
                      else "Choose a run with a longer context, or type a shorter prompt.")
    settings["max_new_tokens"] = min(settings["max_new_tokens"] or MAX_REPLY_9, room)
    fields = grammar_fields(settings)
    grammar = {"kind": "any"} if fields is None else {"kind": "shape", "fields": [list(field) for field in fields]}
    texts = [tokeniser.token_text(index) for index in range(vocab)]
    return ({"prompts": prompts, "token_texts": texts, "unknown_id": tokeniser.unknown_id, "grammar": grammar,
             **{key: settings[key] for key in ("max_new_tokens", "temperature", "top_k")}}, settings, kept)


# The time limit


def limit_seconds(section: int, config: GPTConfig, inputs: dict, device: str, threads: int) -> tuple[float, dict]:
    """The child's work limit in seconds for this section, model and inputs, and the work it rests on."""
    counted = limits.work(section, config, inputs, REPETITIONS.get(section, 0)).counts()
    limit = BASE_SECONDS + MARGIN * limits.predicted_seconds(device, threads, section, counted)
    if limit > MAX_LIMIT_SECONDS:
        where = "MPS" if device == "mps" else f"the CPU at {threads} thread{'s' if threads > 1 else ''}"
        raise _refuse("inference_too_long",
                      f"These settings would need a time limit of about {math.ceil(limit / 60)} minutes on {where} "
                      f"with this model, more than the {MAX_LIMIT_SECONDS / 60:.0f} minutes a section may take.",
                      f"Choose {SMALLER[section]}.")
    return limit, counted


def timeout_error(section: int, limit: float, load: list[float] | None) -> LabError:
    """The words for a section stopped at its limit: whether the machine was busy, from the load read then."""
    cores = os.cpu_count() or 1
    if load is None:
        busy = "This computer does not report its load, so whether other work slowed it is not known."
    elif load[0] > cores:
        busy = (f"The machine was busy: its load average was {load[0]:g} against {cores} hardware threads, so other "
                "processes were waiting for the processor and slowed the section.")
    else:
        busy = (f"The machine was not busy (load average {load[0]:g} against {cores} hardware threads), so this "
                "section needs more time than its limit allows here.")
    return LabError("inference_timeout", f"Section {section} ran past its time limit of {limit:,.0f} seconds and was "
                                         f"stopped; nothing was kept. {busy}",
                    "Choose smaller settings, or try again when the computer is less busy.", status=503)


# Opening the run


def _run_for(runs: RunStore, run_id: str):
    try:
        run = runs.get(run_id, measure=False, recover_placed=False)
    except LabError as error:
        raise _refuse("inference_run_unavailable", "That run is not in the lab.", "Choose a saved GPT run.",
                      404) from error
    if run.kind != "gpt" or not run.steps_available:
        raise _refuse("inference_not_gpt", "This run is not a saved lab GPT.", "Train a GPT on Train first.", 409)
    return run


def _step_for(run, step: int | None) -> int:
    step = run.steps_available[-1] if step is None else step
    if step not in run.steps_available:
        raise _refuse("inference_step_unavailable", f"Step {step} of this run is not saved.", "Choose a saved step.",
                      404)
    return step


def _consent(run, confirm_private: bool) -> None:
    if bench.is_private(run) and not confirm_private:
        raise _refuse("private_training_data", "This run was trained on private data.",
                      "Confirm that you want to use its private data here.", 403)


def open_step(data_dir: Path, run_id: str, step: int | None, confirm_private: bool):
    """The run, the step, and the loaded model and tokeniser (on the CPU), after the private-data question."""
    runs = RunStore(Path(data_dir))
    run = _run_for(runs, run_id)
    step = _step_for(run, step)
    _consent(run, confirm_private)
    adapter = load_verified_gpt(runs, run, step, expected_evidence=run.config["input_evidence"],
                                max_checkpoint_bytes=bench.MAX_CHECKPOINT_BYTES)
    model = adapter.model.eval()
    if 4 * model.parameter_count() > MAX_WEIGHT_BYTES:
        raise _refuse("inference_model_too_large", "This model's 32-bit weights are larger than the lesson's 32 MiB "
                                                   "limit (the speed, size and quality bench's).",
                      "Choose a smaller model.", 413)
    return run, step, adapter


def held_back_rows(data_dir: Path, run, should_stop=None) -> tuple[list[list[int]] | None, str | None]:
    """The run's held-back windows as token rows (each one more than the context long), or the reason there are none."""
    held, _shared, reason = quality.open_held_back(data_dir, run, should_stop=should_stop)
    if held is None:
        return None, reason
    windows = held.windows.reshape(-1, held.windows.shape[-1])  # (batches x B, T + 1)
    return [[int(token) for token in row] for row in windows[:16]], None


def prompt_rows(request: dict, tokeniser, held: tuple[list[list[int]] | None, str | None]) -> Rows | None:
    """Section 9 with cards needs no rows; otherwise the typed prompt, or the held-back windows."""
    if request["section"] == 9:
        return None
    if request["text"] is not None:
        ids = [int(token) for token in tokeniser.encode(request["text"])]
        if not ids:
            raise _refuse("inference_bad_request", "The prompt has no tokens this run's tokeniser knows.",
                          "Type another prompt.")
        return Rows("typed", [ids])
    rows, reason = held
    if rows is None:
        raise _refuse("inference_no_held_back", f"{reason} Type a prompt instead.",
                      "Type a prompt, or choose another run.", 409)
    return Rows("held-back text", rows)


def architecture(config: GPTConfig) -> dict:
    """The model's shape and switches, as the child is sent them."""
    return {field: getattr(config, field) for field in worker.CONFIG_FIELDS}


def plan(data_dir: Path, body: dict) -> dict:
    """The settings as the section will run them and the time limit, before Measure, without opening the save.

    The model's shape comes from the run's settings and its tokeniser (as the edge bench's
    plan reads them); prompts from the held-back text are counted by length only."""
    from modellab.tokenisers.store import load_tokeniser

    request = check_body(body)
    data_dir = Path(data_dir)
    run = _run_for(RunStore(data_dir), request["run_id"])
    step = _step_for(run, request["step"])
    config = bench.run_config(data_dir, run)
    if config is None:
        raise _refuse("inference_size_unknown", "This run's tokeniser is no longer in the lab, so its section cannot "
                                                "be planned before its save is opened.", "Choose another run.", 409)
    tokeniser = load_tokeniser(data_dir, run.config["tokeniser_id"])
    longest = config.block_size + 1
    rows = prompt_rows(request, tokeniser, ([[0] * longest] * 16, None))
    inputs, settings, _ = prepare(request, config, tokeniser, rows)
    limit, counted = limit_seconds(request["section"], config, inputs, request["device"], request["threads"])
    return {"section": request["section"], "run_id": run.id, "step": step, "device": request["device"],
            "threads": request["threads"], "settings": settings, "limit_seconds": limit, "work": counted,
            "startup_seconds": STARTUP_SECONDS, "room": store.room_problem(data_dir)}


# The job


def _tally(result: dict, settings: dict, tokeniser, prompt: dict) -> None:
    """Section 9: each reply decoded by the run's tokeniser, its checks, the counts and the step times' spread."""
    if not result["replies"]:
        result["tally"] = None
        return
    fields = grammar_fields(settings)
    values = ([card["values"] for card in prompt["cards"]]
              if prompt["source"] == "record cards" and settings["shape"] == "record" else None)
    free_texts, forced = [], []
    for index, reply in enumerate(result["replies"]):
        for way in ("forced", "free"):
            reply[way]["text"] = tokeniser.decode(reply[way]["tokens"])
        forced_value = constrained.forced_value(reply["forced"]["text"])
        free_value = constrained.free_value(reply["free"]["text"])
        reply["checks"] = {
            "forced": {"valid": forced_value is not None, "shaped": constrained.has_shape(forced_value, fields),
                       "right": None if values is None else (constrained.has_shape(forced_value, fields)
                                                              and constrained.is_right(forced_value, values[index]))},
            "free": {"valid": free_value is not None, "shaped": constrained.has_shape(free_value, fields),
                     "right": None if values is None else (constrained.has_shape(free_value, fields)
                                                            and constrained.is_right(free_value, values[index]))}}
        free_texts.append(reply["free"]["text"])
        forced.append({"text": reply["forced"]["text"], "complete": reply["forced"]["complete"]})
    result["tally"] = constrained.tally(free_texts, forced, fields, values)
    steps = [step for reply in result["replies"] for step in reply["forced"]["steps"]]
    free_steps = [step for reply in result["replies"] for step in reply["free"]["steps"]]
    result["summary"] = {
        "forced_forward_ms": cache_lab.spread([step["forward_ms"] for step in steps]),
        "forced_mask_ms": cache_lab.spread([step["mask_ms"] for step in steps]),
        "forced_pick_ms": cache_lab.spread([step["pick_ms"] for step in steps]),
        "free_forward_ms": cache_lab.spread([step["forward_ms"] for step in free_steps]),
        "free_pick_ms": cache_lab.spread([step["pick_ms"] for step in free_steps]),
    }


def make_record(data_dir: Path, body: dict, job, *, observe=None) -> dict:
    """Measure one section and keep its record; complete `job` with the record and return it.

    `observe`, if given, returns `{"training": bool, "knowledge": bool}`: whether a training
    run or the knowledge-base lab is working now. It is read at every stage and about once
    a second while the child runs, and the record says whether either was seen at any point.
    """
    request = check_body(body)
    data_dir = Path(data_dir)
    overlap = {"training": False, "knowledge": False}
    last_look = [0.0]

    def look() -> None:
        last_look[0] = time.monotonic()
        seen = {key: bool(value) for key, value in observe().items()} if observe is not None else {}
        for key, value in seen.items():
            overlap[key] = overlap.get(key, False) or value

    def stage(name: str, **facts) -> None:
        job.check_stop()
        look()
        job.progress(name, 0, 0, **facts)

    def check_stop() -> None:
        job.check_stop()
        if time.monotonic() - last_look[0] >= 1.0:
            look()

    section = request["section"]
    stage("opening", section=section)
    problem = store.room_problem(data_dir)
    if problem:
        raise _refuse("inference_no_room", problem, "Delete a measurement in Storage.", 409)
    run, step, adapter = open_step(data_dir, request["run_id"], request["step"], request["confirm_private"])
    config = adapter.model.config
    stage("reading held-back text", section=section)
    needs_rows = section != 9 and request["text"] is None
    held = held_back_rows(data_dir, run, should_stop=job.stop.is_set) if needs_rows else (None, None)
    rows = prompt_rows(request, adapter.tokeniser, held)
    inputs, settings, prompt = prepare(request, config, adapter.tokeniser, rows)
    limit, counted = limit_seconds(section, config, inputs, request["device"], request["threads"])
    child_request = {"section": section, "config": architecture(config), "device": request["device"],
                     "threads": request["threads"], "repetitions": REPETITIONS.get(section, 0), "inputs": inputs}
    model_file, _ = variants.make_file(adapter.model, "f32", {"made_by": "Model lab", "run": run.id,
                                                               "step": str(step)})
    record_id = uuid.uuid4().hex
    with store.staging(data_dir, record_id) as making:
        stage("measuring", section=section, limit_seconds=limit)
        load_before = load_average()
        started = datetime.now(UTC)
        try:
            measured = host.run_section(child_request, model_file, check_stop=check_stop, timeout=limit)
        except LabError as error:
            if error.code == "inference_timeout":
                raise timeout_error(section, limit, load_average()) from error
            raise
        load_after = load_average()
        result = measured.report["result"]
        if section == 9:
            _tally(result, settings, adapter.tokeniser, prompt)
        kept_inputs = {key: value for key, value in inputs.items() if key != "token_texts"}
        record = {
            "version": store.VERSION, "id": record_id, "section": section,
            "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "started_at": started.isoformat(timespec="seconds"),
            "run": {"run_id": run.id, "step": step, "private": bench.is_private(run),
                    "architecture": architecture(config), "parameters": adapter.model.parameter_count(),
                    "dataset_id": run.config.get("dataset_id"), "tokeniser_id": run.config.get("tokeniser_id")},
            "device": request["device"], "threads": request["threads"], "settings": settings, "prompt": prompt,
            "repetitions": REPETITIONS.get(section), "warmup": section in REPETITIONS,
            "conditions": {"load_before": load_before, "load_after": load_after, "cpu_count": os.cpu_count(),
                           "python": platform.python_version(), "torch": torch.__version__,
                           "machine": platform.machine(), "platform": sys.platform, "overlap": overlap},
            "limit": {"seconds": limit, "work": counted, "base_seconds": BASE_SECONDS, "margin": MARGIN,
                      "rates": limits.rates(request["device"], request["threads"], request["section"]),
                      "startup_seconds": STARTUP_SECONDS},
            "child": {"started_to_ready_ms": measured.started_to_ready_ms,
                      "ready_to_reply_ms": measured.ready_to_reply_ms, **measured.report["child"]},
            # What the child was sent, but the vocabulary's token texts (section 9), which
            # are the run's tokeniser's own.
            "inputs": kept_inputs,
            "meanings": MEANINGS.get(section, {}),
            "result": result,
        }
        stage("saving", section=section, limit_seconds=limit)
        size = len(store.encode(record))
        if size > store.MAX_RECORD_BYTES:
            raise store.too_large(size)
        # Saving and Stop have one winner: the job's lock is held while `record.json` is
        # written and renamed into place, so a Stop either comes first (nothing is kept)
        # or finds the job completed.
        job.complete(record, publish=lambda: store.publish(making, record))
    return record
