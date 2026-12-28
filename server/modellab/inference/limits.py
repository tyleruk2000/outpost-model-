"""How much work a section's child does, worked out before it starts, and its time limit.

A section's child is stopped if it runs longer than its limit, counted from its ready
byte. The limit grows with the work: each section's loops are counted here from the
model's shape and the settings, as the section's own function will run them
(`cache_lab.py`, `batched.py`, `sampling_lab.py`, `constrained.py`; a test counts the real
calls on a small model and holds these counts equal). The work has four parts, each with
a rate measured on the owner's Mac (see `RATES`):

- `block_calls`: one block of the model run once on one call, whatever its length: the
  fixed cost of a step (Python, and the dozens of small operations a block makes);
- `multiply_adds`: the matrix products, as `cache_lab.multiply_adds` counts them, for
  every row a batched call runs;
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


# Seconds per unit of work, per device and thread count and per section. The CPU at one
# thread is fitted from the child's measurements (the next commit gives the figures); the
# CPU at 4 threads and MPS use the same rates until theirs are measured.
_CPU_1 = {
    2: {"block_calls": 0.00266, "multiply_adds": 3.64e-11, "pick_entries": 1.32e-09, "mask_entries": 1.32e-09},
    3: {"block_calls": 0.00212, "multiply_adds": 3.96e-11, "pick_entries": 1.52e-09, "mask_entries": 1.52e-09},
    5: {"block_calls": 0.00432, "multiply_adds": 1.57e-09, "pick_entries": 4.32e-08, "mask_entries": 4.32e-08},
    6: {"block_calls": 0.00194, "multiply_adds": 3.81e-10, "pick_entries": 4.21e-06, "mask_entries": 1.59e-09},
    8: {"block_calls": 0.000104, "multiply_adds": 6.01e-10, "pick_entries": 2.85e-05, "mask_entries": 1.04e-09},
    9: {"block_calls": 0.00181, "multiply_adds": 7.49e-10, "pick_entries": 1.41e-09, "mask_entries": 1.41e-09},
}
RATES = {"cpu-1": _CPU_1, "cpu-4": _CPU_1, "mps": _CPU_1}


def rate_key(device: str, threads: int) -> str:
    """Which measured rates apply: MPS (whatever the CPU's threads), or the CPU at its thread count."""
    return "mps" if device == "mps" else f"cpu-{threads}"


def rates(device: str, threads: int, section: int) -> dict:
    """The seconds per unit of each kind of work for `section` on `device` at `threads`."""
    return dict(RATES[rate_key(device, threads)][section])
