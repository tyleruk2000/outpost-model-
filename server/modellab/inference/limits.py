"""How much work a section's child does, worked out before it starts, and its time limit.

A section's child is stopped if it runs longer than its limit, counted from its ready
byte. The limit grows with the work: each section's loops are counted here from the
model's shape and the settings, as the section's own function will run them
(`cache_lab.py`, `batched.py`, `sampling_lab.py`, `constrained.py`; a test counts the real
calls on a small model and holds these counts equal). The work has six parts, each with
a rate measured on the owner's Mac (see `RATES`):

- `forward_calls`: one call of the model, whatever its size: the fixed cost of a step
  outside the blocks (the embedding, the last norm and head, and the Python around them);
- `block_calls`: one block of the model run once on one call, whatever its length: the
  fixed cost of a step (Python, and the dozens of small operations a block makes);
- `multiply_adds`: the matrix products, as `cache_lab.multiply_adds` counts them, for
  every row a batched call runs;
- `picks`: one pick of a next token, whatever the vocabulary: its fixed cost;
- `pick_entries`: each pick reads every token of the vocabulary once (`sampling.adjust`,
  top-p's sort, `sampling.sample`), so a pick costs the vocabulary's size;
- `mask_entries`: a forced step of section 9 also builds the mask over the vocabulary
  and lists the likeliest tokens, wanted and allowed (two sorts of the allowed set).

The limit is `BASE_SECONDS` plus `MARGIN` times the work at the rates measured.
"""

from modellab.inference import batched, cache_lab
from modellab.model.gpt import GPTConfig

SECTIONS = (2, 3, 5, 6, 8, 9)


class Work:
    """Counts of a section's work: block calls, multiply-adds, pick and mask entries."""

    def __init__(self, config: GPTConfig):
        """Empty counts for a model of `config`."""
        self.config = config
        self.calls = 0
        self.positions = 0
        self.picks = 0
        self.block_calls = 0
        self.multiply_adds = 0
        self.pick_entries = 0
        self.mask_entries = 0

    def call(self, new_positions: int, keys: int, rows: int = 1) -> None:
        """One forward call of `rows` rows, each running `new_positions` positions against `keys` keys."""
        self.calls += 1
        self.positions += rows * new_positions
        self.block_calls += self.config.n_layer
        self.multiply_adds += rows * cache_lab.multiply_adds(self.config, new_positions=new_positions,
                                                             keys=keys)["total"]

    def pick(self, count: int = 1) -> None:
        """`count` picks, each over the whole vocabulary."""
        self.picks += count
        self.pick_entries += count * self.config.vocab_size

    def reply(self, prompt_length: int, new_tokens: int, *, cached: bool = True) -> None:
        """One reply of `new_tokens` steps after a prompt of `prompt_length`, picked each step."""
        for step in range(new_tokens):
            if cached:
                self.call(prompt_length if step == 0 else 1, prompt_length + step)
            else:
                self.call(prompt_length + step, prompt_length + step)
            self.pick()

    def counts(self) -> dict:
        """The counts as a plain dict, for the record."""
        return {"forward_calls": self.calls, "positions": self.positions, "picks": self.picks,
                "block_calls": self.block_calls, "multiply_adds": self.multiply_adds,
                "pick_entries": self.pick_entries, "mask_entries": self.mask_entries}


def work(section: int, config: GPTConfig, inputs: dict, repetitions: int) -> Work:
    """The work section `section` will do on a model of `config` with the child's `inputs`."""
    counted = Work(config)
    runs = 1 + repetitions  # one warm-up of each way, then the repetitions
    if section == 2:
        for length in cache_lab.prompt_lengths(config.block_size):
            for _ in range(runs):
                counted.reply(length, 2)
                counted.reply(length, 2, cached=False)
    elif section == 3:
        length, new_tokens = len(inputs["prompt"]), inputs["max_new_tokens"]
        for _ in range(runs):
            counted.reply(length, new_tokens)
            counted.reply(length, new_tokens, cached=False)
    elif section == 5:
        length, position = len(inputs["prompt"]), inputs["position"]
        counted.call(length, length)
        for _ in range(runs):
            counted.call(length, length)
            counted.call(length - position, length)
    elif section == 6:
        for size in inputs["batch_sizes"]:
            lengths = (batched.spread_lengths(inputs["prompt_length"], size) if inputs["uneven_prompts"]
                       else [inputs["prompt_length"]] * size)
            replies = (batched.spread_lengths(inputs["reply_length"], size) if inputs["uneven_replies"]
                       else [inputs["reply_length"]] * size)
            width, steps = max(lengths), max(replies)
            for _ in range(runs):
                for step in range(steps):  # together: the prefill, then one column a step
                    counted.call(width if step == 0 else 1, width + step, rows=size)
                    counted.pick(size)
                for length, reply in zip(lengths, replies, strict=True):  # each reply alone
                    counted.reply(length, reply)
    elif section == 8:
        length = len(inputs["prompt"])
        for _ in range(len(inputs["settings"]) * inputs["seeds"]):
            counted.reply(length, inputs["max_new_tokens"])
    elif section == 9:
        # At most this: a forced reply stops when its object closes, a free one runs to N.
        for prompt in inputs["prompts"]:
            counted.reply(len(prompt), inputs["max_new_tokens"])  # forced
            counted.mask_entries += inputs["max_new_tokens"] * config.vocab_size
            counted.reply(len(prompt), inputs["max_new_tokens"])  # free
    else:
        raise ValueError(f"Section {section} has no job.")
    return counted


# Seconds per unit of work, per device and thread count and per section, fitted from the
# child's own runs on the owner's Mac on 28 December 2026 (`python -m
# modellab.inference.worker`, as a job runs it): every section at its caps on random
# models of six shapes at one thread (Tiny, Small, Medium, Medium with 8,192 tokens, two
# layers with a 1,024-token context, twelve layers; loads 51 to 83 on 12 hardware
# threads), and Tiny, Small and Medium on MPS (loads 30 to 82) and at four threads
# (loads 32 to 55). For each section the rates minimise how far the slowest-measured
# cases are over-predicted, then are raised until no case took longer than its predicted
# work. MPS and four threads were measured up to Medium only, so their predicted time is
# the larger of their own and the one thread's (`predicted_seconds`). On MPS the fit
# is a fixed cost a call or a pick: Tiny took as long as Medium there. The slowest at one thread: section 2, 4.5 s (Medium); 3,
# 78 s (the long context); 5, 1.3 s; 6, 454 s (Medium with 8,192 tokens); 8, 154 s
# (Medium); 9, 72 s (Medium). At four threads, Medium: 2, 6.7 s; 3, 99 s; 6, 224 s; 8,
# 352 s; 9, 81 s. On MPS: 3, 75 s (Tiny); 6, 226 s (Medium); 8, 183 s (Tiny); 9, 74 s
# (Tiny). The same case measured twice differed by up to 2.7 times (twelve layers,
# section 6: 70 s and 26 s at loads of 66 and 65), so with `jobs.BASE_SECONDS` and
# `jobs.MARGIN` the limits are 3.0 to 12.2 times what the 27 cases of more than a minute
# took, and more for short ones.
RATES = {
    "cpu-1": {
        2: {"forward_calls": 0.00938, "block_calls": 8.44e-08, "multiply_adds": 7.79e-11, "picks": 1.33e-06, "pick_entries": 3.62e-12, "mask_entries": 7.25e-12},
        3: {"forward_calls": 0.0269, "block_calls": 2.92e-05, "multiply_adds": 1.42e-10, "picks": 8.22e-06, "pick_entries": 3.41e-09, "mask_entries": 1.24e-07},
        5: {"forward_calls": 0.0193, "block_calls": 8.42e-05, "multiply_adds": 1.62e-10, "picks": 2.92e-05, "pick_entries": 1.99e-09, "mask_entries": 2.07e-09},
        6: {"forward_calls": 0.00251, "block_calls": 0.000854, "multiply_adds": 5.44e-10, "picks": 1.16e-05, "pick_entries": 1.82e-06, "mask_entries": 1.1e-09},
        8: {"forward_calls": 0.000135, "block_calls": 0.000275, "multiply_adds": 5.51e-10, "picks": 0.00234, "pick_entries": 4.75e-07, "mask_entries": 4.69e-09},
        9: {"forward_calls": 3.73e-06, "block_calls": 0.00249, "multiply_adds": 2.87e-10, "picks": 1.81e-06, "pick_entries": 2.46e-10, "mask_entries": 3.51e-11},
    },
    "cpu-4": {
        2: {"forward_calls": 0.00198, "block_calls": 0.000101, "multiply_adds": 9.57e-11, "picks": 0.00198, "pick_entries": 1.98e-05, "mask_entries": 1.01e-09},
        3: {"forward_calls": 0.000774, "block_calls": 0.000826, "multiply_adds": 1.18e-10, "picks": 0.000114, "pick_entries": 1.43e-05, "mask_entries": 1.13e-09},
        5: {"forward_calls": 0.00657, "block_calls": 2.5e-05, "multiply_adds": 5.09e-11, "picks": 6.08e-06, "pick_entries": 3.65e-10, "mask_entries": 5.08e-10},
        6: {"forward_calls": 0.00412, "block_calls": 1.31e-05, "multiply_adds": 1.02e-09, "picks": 2.25e-06, "pick_entries": 1.13e-09, "mask_entries": 6.43e-10},
        8: {"forward_calls": 6.15e-06, "block_calls": 0.000862, "multiply_adds": 1.79e-09, "picks": 6.65e-07, "pick_entries": 3.69e-10, "mask_entries": 7e-11},
        9: {"forward_calls": 6.87e-05, "block_calls": 0.00131, "multiply_adds": 1.35e-09, "picks": 8.9e-05, "pick_entries": 6.87e-10, "mask_entries": 1.97e-08},
    },
    "mps": {
        2: {"forward_calls": 0.0305, "block_calls": 0.000428, "multiply_adds": 4.67e-11, "picks": 0.0305, "pick_entries": 4.28e-09, "mask_entries": 4.28e-09},
        3: {"forward_calls": 0.0988, "block_calls": 0.0, "multiply_adds": 0.0, "picks": 0.0, "pick_entries": 0.0, "mask_entries": 0.0},
        5: {"forward_calls": 0.0594, "block_calls": 0.0, "multiply_adds": 0.0, "picks": 0.0, "pick_entries": 0.0, "mask_entries": 0.0},
        6: {"forward_calls": 0.0552, "block_calls": 0.0, "multiply_adds": 0.0, "picks": 0.0, "pick_entries": 0.0, "mask_entries": 0.0},
        8: {"forward_calls": 0.0, "block_calls": 0.0, "multiply_adds": 0.0, "picks": 0.0297, "pick_entries": 0.0, "mask_entries": 0.0},
        # A fixed cost a pick, as section 8's: the mask is built on the CPU from scores
        # moved there (`constrained._forward`), so its cost a vocabulary entry is the
        # one thread's, which `predicted_seconds` also takes. (A first fit put the whole
        # cost on mask entries, measured only at 100 tokens, which refused section 9's
        # defaults on MPS for any vocabulary of 2,000 tokens or more.)
        9: {"forward_calls": 0.0, "block_calls": 0.0, "multiply_adds": 0.0, "picks": 0.0320, "pick_entries": 0.0, "mask_entries": 0.0},
    },
}


def rate_key(device: str, threads: int) -> str:
    """Which measured rates apply: MPS (whatever the CPU's threads), or the CPU at its thread count."""
    return "mps" if device == "mps" else f"cpu-{threads}"


# Measured only up to Medium: the one thread's rates, fitted on larger shapes too, are a floor.
UP_TO_MEDIUM = ("cpu-4", "mps")


def rates(device: str, threads: int, section: int) -> dict:
    """The rates a limit uses for `section` on `device` at `threads`, by rate key: its own,
    and the one thread's for a device measured only up to Medium."""
    key = rate_key(device, threads)
    keys = (key, "cpu-1") if key in UP_TO_MEDIUM else (key,)
    return {name: dict(RATES[name][section]) for name in keys}


def predicted_seconds(device: str, threads: int, section: int, counted: dict) -> float:
    """The seconds the counted work is predicted to take: the largest over `rates`."""
    return max(sum(counted[kind] * rate for kind, rate in table.items())
               for table in rates(device, threads, section).values())
