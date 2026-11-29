"""Run every guided experiment for real and record what happens.

Each catalogue entry in `server/modellab/training/experiments.py` promises the learner
an effect: the variant's loss ends higher, its samples are worse, it jumps about. This
script trains each entry's baseline and variant with the lab's own training loop
(`train_gpt`), on the built-in sample text, for three seeds, and saves the numbers to
`docs/experiments-results.json`. The wording in the catalogue, `docs/experiments.md`
and the slow test `server/tests/test_experiment_effects.py` are written from them.

Run it from the server folder, so it uses the server's environment:

    cd server
    uv run python ../scripts/calibrate_experiments.py                 # every experiment
    uv run python ../scripts/calibrate_experiments.py --only no_mlp   # one (or several, comma-separated)
    uv run python ../scripts/calibrate_experiments.py --resume        # keep runs already in the file
    uv run python ../scripts/calibrate_experiments.py --report        # print the table, train nothing
    uv run python ../scripts/calibrate_experiments.py --out /tmp/mine.json   # write elsewhere

Without `--out` the script updates `docs/experiments-results.json`, replacing the runs
of the experiments it trains (with `--resume`, only those not already there).

Losses are reproducible by seed on the CPU (with the same PyTorch and thread count);
times depend on the machine and whatever else it is doing, so treat them as rough.
Runs that two experiments share (the same settings and seed, such as the plain Tiny
baseline) are trained once and reused.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "server"))

import torch  # noqa: E402

from modellab.config import apply_torch_threads, torch_threads  # noqa: E402
from modellab.datasets.shards import TokenSource, dtype_for  # noqa: E402
from modellab.datasets.store import SAMPLE_PATH, split_texts  # noqa: E402
from modellab.kinds import registry  # noqa: E402
from modellab.kinds.base import TrainContext  # noqa: E402
from modellab.tokenisers.bpe import BPETokeniser  # noqa: E402
from modellab.tokenisers.char import CharTokeniser  # noqa: E402
from modellab.tokenisers.encode_process import ShardWriter  # noqa: E402
from modellab.training import experiments  # noqa: E402
from modellab.model.gpt import GPT  # noqa: E402
from modellab.training.loop import EVAL_BATCHES, get_batch, model_config, read_checkpoint, train_gpt  # noqa: E402
from modellab.training.runs import RunStore  # noqa: E402

RESULTS_PATH = REPO_ROOT / "docs" / "experiments-results.json"
SEEDS = [0, 1, 2]
# How many of the first steps' losses each run keeps in full, for warm-up bumps.
EARLY_STEPS = 100


class Data:
    """The built-in sample split as the lab splits it, with a character tokeniser and,
    for the experiment that needs one, a byte-pair tokeniser, both trained on the
    training split only (as the lab trains them)."""

    def __init__(self):
        train_text, val_text = split_texts([SAMPLE_PATH.read_text(encoding="utf-8")])
        self.train_text, self.val_text = train_text, val_text
        self.words = set(re.findall(r"[a-z]+", train_text.lower()))
        self._tokenisers = {"char": CharTokeniser.train(train_text)}

    def tokeniser(self, name: str):
        """The character tokeniser, or the byte-pair one (the lab's default size), trained on first use."""
        if name not in self._tokenisers:
            self._tokenisers[name] = BPETokeniser.train(self.train_text)
        return self._tokenisers[name]


def word_share(sample: str, words: set[str]) -> float:
    """The share of the words in `sample` that occur somewhere in the training text.

    A rough measure of whether a sample reads like the text: a model writing real
    words scores near 1, one writing letter soup near 0. Only words of two or more
    letters count, since almost any single letter is a word somewhere.
    """
    found = [word for word in re.findall(r"[a-z]+", sample.lower()) if len(word) >= 2]
    if not found:
        return 0.0
    return sum(word in words for word in found) / len(found)


def largest_rise(losses: list[float]) -> tuple[float, int]:
    """The largest amount by which a step's loss rose above the lowest loss before it,
    and that step (1-based). A smooth fall gives a rise near the batch-to-batch noise;
    a spike or a blow-up gives a large one."""
    best_rise, best_step, lowest = 0.0, 0, math.inf
    for index, loss in enumerate(losses):
        if loss - lowest > best_rise:
            best_rise, best_step = loss - lowest, index + 1
        lowest = min(lowest, loss)
    return best_rise, best_step


def block_grad_norms(layers: list[dict], n_layer: int) -> list[float]:
    """The size of each block's gradient (all its parameters as one vector), first block first."""
    totals = [0.0] * n_layer
    for layer in layers:
        match = re.match(r"blocks\.(\d+)\.", layer["name"])
        if match and layer["grad_norm"] is not None:
            totals[int(match.group(1))] += layer["grad_norm"] ** 2
    return [math.sqrt(total) for total in totals]


def run_key(config: dict) -> str:
    """A name for a run's settings, so runs two experiments share are trained once."""
    text = json.dumps({k: v for k, v in sorted(config.items()) if k not in ("dataset_id",)}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# The splits are trained on from shards of this many ids, mapped from disk as the lab's
# runs read them: small, so windows run across shard boundaries as on a large dataset.
SHARD_TOKENS = 4096


def as_shards(ids: torch.Tensor, folder: Path, vocab_size: int) -> TokenSource:
    """The ids written as binary shards in `folder` and mapped back (`datasets/shards.py`)."""
    folder.mkdir(parents=True, exist_ok=True)
    dtype = dtype_for(vocab_size)
    writer = ShardWriter(folder, "split", dtype, SHARD_TOKENS, {})
    values = ids.tolist()
    for start in range(0, len(values), 1000):
        writer.add(start + 1000, values[start : start + 1000])
    return TokenSource.open(folder, writer.close(), dtype, map_above=0)


def train(config: dict, data: Data, workdir: Path) -> dict:
    """Train one run with the lab's loop, on its splits' shards, and summarise what it did."""
    tokeniser = data.tokeniser(config["tokeniser_id"])
    val_ids = torch.tensor(tokeniser.encode(data.val_text))
    shards = workdir / "shards" / run_key(config)
    train_ids = as_shards(torch.tensor(tokeniser.encode(data.train_text)), shards / "train", tokeniser.vocab_size)
    val_source = as_shards(val_ids, shards / "val", tokeniser.vocab_size)
    store = RunStore(workdir)
    run = store.create("gpt", config)
    rows: list[dict] = []
    ctx = TrainContext(
        run=run,
        store=store,
        data_dir=workdir,
        tokeniser=tokeniser,
        train_ids=train_ids,
        val_ids=val_source,
        device="cpu",
        report=rows.append,  # nothing is written to metrics.jsonl: only the rows are needed
        wait_if_paused=lambda: None,
        should_stop=lambda: False,
        resume_step=None,
    )
    started = time.perf_counter()
    broke_at = None
    try:
        train_gpt(ctx)
    except Exception as error:  # a LabError("loss_not_finite") when training breaks down
        if getattr(error, "code", None) != "loss_not_finite":
            raise
        broke_at = len([row for row in rows if row["type"] == "run.step"]) + 1
    seconds = time.perf_counter() - started
    summary = summarise(rows, config, data, len(val_ids), seconds, broke_at)
    if broke_at is None:
        checkpoint = store.checkpoint_path(run.id, config["steps"])
        summary |= loss_by_position(checkpoint, val_ids, config)
    return summary


def loss_by_position(checkpoint: Path, val_ids, config: dict) -> dict:
    """The trained model's validation loss at the last position of each window, and
    at every other position, on the same windows the lab's evaluation measures.

    The last position is where generating always predicts from, so a model that does
    well everywhere but there writes badly however low its average loss.
    """
    saved = read_checkpoint(checkpoint)
    model = GPT(model_config(config, saved["config"]["vocab_size"]))
    model.load_state_dict(saved["model"])
    model.eval()
    generator = torch.Generator().manual_seed(config["seed"] + 1)  # as `evaluate` seeds it
    last, others = [], []
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            inputs, targets = get_batch(val_ids, config["batch_size"], config["block_size"], generator)  # (B, T)
            logits, _ = model(inputs)  # (B, T, V)
            losses = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), targets, reduction="none"
            )  # (B, T): each position's loss
            last.append(losses[:, -1].mean().item())
            others.append(losses[:, :-1].mean().item())
    return {
        "val_loss_last_position": round(sum(last) / len(last), 4),
        "val_loss_other_positions": round(sum(others) / len(others), 4),
    }


def summarise(rows: list[dict], config: dict, data: Data, val_tokens: int, seconds: float, broke_at) -> dict:
    """The numbers the experiments are judged by, from a run's reported rows."""
    steps = [row for row in rows if row["type"] == "run.step"]
    evals = [row for row in rows if row["type"] == "run.eval"]
    losses = [row["loss"] for row in steps]
    grad_norms = [row["grad_norm"] for row in steps]
    rise, rise_step = largest_rise(losses)
    early_rise, early_rise_step = largest_rise(losses[:EARLY_STEPS])
    clip = config["grad_clip"]
    summary = {
        "broke_at": broke_at,
        "steps_done": len(steps),
        "seconds": round(seconds, 1),
        "early_losses": [round(loss, 4) for loss in losses[:EARLY_STEPS]],
        "largest_rise": round(rise, 4),
        "largest_rise_step": rise_step,
        "early_rise": round(early_rise, 4),
        "early_rise_step": early_rise_step,
        "grad_norm_max": round(max(grad_norms), 4) if grad_norms else None,
        "grad_norm_max_step": grad_norms.index(max(grad_norms)) + 1 if grad_norms else None,
        "grad_norm_median": round(statistics.median(grad_norms), 4) if grad_norms else None,
        # How often clipping at the lab's default (1.0) would act, whatever this run's setting.
        "share_over_1": round(sum(norm > 1.0 for norm in grad_norms) / len(grad_norms), 4) if grad_norms else None,
        "share_clipped": round(sum(clip > 0 and norm > clip for norm in grad_norms) / len(grad_norms), 4)
        if grad_norms
        else None,
        "curve": [[row["step"], round(row["train_loss"], 4), round(row["val_loss"], 4)] for row in evals],
    }
    if evals:
        last = evals[-1]
        best = min(evals, key=lambda row: row["val_loss"])
        # The validation text's length in characters over its length in tokens turns a
        # loss per token into a loss per character, which compares across tokenisers.
        per_char = val_tokens / len(data.val_text)
        summary |= {
            "train_loss": round(last["train_loss"], 4),
            "val_loss": round(last["val_loss"], 4),
            "val_loss_per_char": round(last["val_loss"] * per_char, 4),
            "best_val_loss": round(best["val_loss"], 4),
            "best_val_step": best["step"],
            "val_rise_from_best": round(last["val_loss"] - best["val_loss"], 4),
            "sample": last["sample"],
            "word_share": round(word_share(last["sample"], data.words), 4),
            "block_grad_norms_first_eval": [
                round(x, 5) for x in block_grad_norms(evals[0]["layers"], config["n_layer"])
            ],
            "block_grad_norms_last_eval": [round(x, 5) for x in block_grad_norms(last["layers"], config["n_layer"])],
        }
    return summary


def configs_for(entry: dict, seed: int) -> tuple[dict, dict]:
    """The baseline's and variant's settings exactly as the lab builds them, with this seed.
    The tokeniser ids are the names `Data.tokeniser` knows."""
    base, variant = experiments.build_configs(entry, "sample", "char", "bpe", {})
    return {**base, "seed": seed}, {**variant, "seed": seed}


# Checking a measured effect. Each kept entry's `measured["check"]` says which number
# to compare and by how much the variant must differ from the baseline:
#   {"metric": "val_loss", "op": "ratio_above", "value": 1.1}   variant > baseline * 1.1
#   {"metric": ..., "op": "ratio_below", "value": 0.5}          variant < baseline * 0.5
#   {"metric": ..., "op": "diff_above", "value": 0.2}           variant > baseline + 0.2
#   {"metric": ..., "op": "diff_below", "value": -0.2}          variant < baseline - 0.2
#   {"metric": ..., "op": "variant_above", "value": 1.0}        variant > 1.0 (baseline unused)
#   {"metric": ..., "op": "baseline_above", "value": 0.5}       baseline > 0.5 (variant unused)
#   {"metric": ..., "op": "close", "value": 0.1}                |variant - baseline| < 0.1
# A check may hold a list of these, all of which must hold.

# Numbers worked out from a run's summary rather than stored in it.
DERIVED = {
    # The validation loss at the first evaluation (step 50 by default): how far a run
    # got in its first steps.
    "first_val_loss": lambda run: run["curve"][0][2] if run.get("curve") else None,
    # The lowest validation loss, per character (see `val_loss_per_char`).
    "best_val_loss_per_char": lambda run: run["best_val_loss"] * run["val_loss_per_char"] / run["val_loss"]
    if run.get("val_loss")
    else None,
    # The gradient reaching the first block at the first evaluation.
    "first_block_grad_first_eval": lambda run: run["block_grad_norms_first_eval"][0]
    if run.get("block_grad_norms_first_eval")
    else None,
    # The gradient reaching the last block at the first evaluation.
    "last_block_grad_first_eval": lambda run: run["block_grad_norms_first_eval"][-1]
    if run.get("block_grad_norms_first_eval")
    else None,
}

# How many decimals a measured number is kept to in the catalogue.
DIGITS = {
    "seconds": 1,
    "word_share": 2,
    "share_over_1": 2,
    "first_block_grad_first_eval": 5,
    "last_block_grad_first_eval": 5,
}


def measured_numbers(results: dict, catalogue_id: str, names: list[str]) -> dict:
    """The catalogue's `measured["numbers"]` for these metrics, from the saved runs:
    for each, the baseline's and the variant's mean over the seeds, lowest and highest."""
    pairs = [(results["runs"][b], results["runs"][v]) for b, v in results["experiments"][catalogue_id]["pairs"]]
    numbers = {}
    for name in names:
        digits = DIGITS.get(name, 3)
        numbers[name] = {}
        for role, index in (("baseline", 0), ("variant", 1)):
            values = [metric(pair[index], name) for pair in pairs]
            numbers[name][role] = [round(statistics.mean(values), digits), round(min(values), digits),
                                   round(max(values), digits)]
    return numbers


def metric(run: dict, name: str) -> float:
    """A run's number by name; a run that broke down counts as an infinite loss."""
    value = DERIVED[name](run) if name in DERIVED else run.get(name)
    return math.inf if value is None else value


def check_holds(check: dict | list, baseline: dict, variant: dict) -> bool:
    """Whether the measured effect `check` holds between these two runs."""
    if isinstance(check, list):
        return all(check_holds(one, baseline, variant) for one in check)
    b, v, value = metric(baseline, check["metric"]), metric(variant, check["metric"]), check["value"]
    return {
        "ratio_above": lambda: v > b * value,
        "ratio_below": lambda: v < b * value,
        "diff_above": lambda: v > b + value,
        "diff_below": lambda: v < b + value,
        "variant_above": lambda: v > value,
        "baseline_above": lambda: b > value,
        "close": lambda: abs(v - b) < value,
    }[check["op"]]()


def machine() -> dict:
    """Where the numbers came from."""
    model_name = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model_name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": model_name,
        "cpus": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def load_results(path: Path = RESULTS_PATH) -> dict:
    """The saved results: {"runs": {key: run}, "experiments": {id: {"seeds", "pairs"}}}."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"runs": {}, "experiments": {}}


def save_results(results: dict, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def spread(values: list[float]) -> str:
    finite = [value for value in values if math.isfinite(value)]
    if len(finite) < len(values):
        return f"broke in {len(values) - len(finite)} of {len(values)}"
    return f"{statistics.mean(values):.3f} ({min(values):.3f}–{max(values):.3f})"


REPORTED = ["train_loss", "val_loss", "first_val_loss", "val_loss_per_char", "best_val_loss_per_char", "word_share",
            "largest_rise", "early_rise", "grad_norm_max", "share_over_1", "val_rise_from_best",
            "val_loss_last_position", "val_loss_other_positions", "first_block_grad_first_eval", "seconds"]


def report(results: dict, ids: list[str]) -> None:
    """Print each experiment's numbers: the mean over seeds and the range."""
    for entry in experiments.CATALOGUE:
        if entry["id"] not in ids or entry["id"] not in results["experiments"]:
            continue
        pairs = [(results["runs"][b], results["runs"][v]) for b, v in results["experiments"][entry["id"]]["pairs"]]
        print(f"\n== {entry['id']}")
        for name in REPORTED:
            base = [metric(b, name) for b, _ in pairs]
            variant = [metric(v, name) for _, v in pairs]
            print(f"  {name:20} baseline {spread(base):32} variant {spread(variant)}")
        broke = [v["broke_at"] for _, v in pairs]
        if any(broke):
            print(f"  variant broke down at steps {broke}")
        check = (entry.get("measured") or {}).get("check")
        if check is not None:
            held = [check_holds(check, b, v) for b, v in pairs]
            print(f"  check {json.dumps(check)}: holds in {sum(held)} of {len(held)} seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", help="comma-separated experiment ids (default: all)")
    parser.add_argument("--resume", action="store_true", help="reuse runs already saved in the results file")
    parser.add_argument("--report", action="store_true", help="print the saved numbers and train nothing")
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_PATH,
        help="the results file to read and update (default: docs/experiments-results.json, whose runs for the "
        "experiments chosen are replaced)",
    )
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="comma-separated seeds (default 0,1,2)")
    args = parser.parse_args()

    registry.register_builtin()  # the catalogue reads the GPT's settings from the registry
    known = [entry["id"] for entry in experiments.CATALOGUE]
    ids = args.only.split(",") if args.only else known
    unknown = sorted(set(ids) - set(known))
    if unknown:
        parser.error(f"no such experiment: {', '.join(unknown)}")
    results = load_results(args.out)
    if args.report:
        report(results, ids)
        return

    apply_torch_threads(torch_threads())  # as the lab does: MODELLAB_THREADS, else half the CPUs
    here = machine()  # stored with each run, so runs from different machines stay told apart
    seeds = [int(seed) for seed in args.seeds.split(",")]
    data = Data()
    done_now: set[str] = set()  # runs trained in this invocation, reused without --resume too
    with tempfile.TemporaryDirectory() as workdir:
        for entry in experiments.CATALOGUE:
            if entry["id"] not in ids:
                continue
            pairs = []
            for seed in seeds:
                pair = []
                for role, config in zip(("baseline", "variant"), configs_for(entry, seed), strict=True):
                    key = run_key(config)
                    if key not in done_now and not (args.resume and key in results["runs"]):
                        print(f"{entry['id']} {role} seed {seed} ...", end=" ", flush=True)
                        summary = train(config, data, Path(workdir))
                        results["runs"][key] = {"config": config, "machine": here, **summary}
                        save_results(results, args.out)
                        print(f"val {summary.get('val_loss')} in {summary['seconds']} s", flush=True)
                    done_now.add(key)
                    pair.append(key)
                pairs.append(pair)
            results["experiments"][entry["id"]] = {"seeds": seeds, "pairs": pairs}
            save_results(results, args.out)
    report(results, ids)


if __name__ == "__main__":
    main()
