"""Evaluate a fixed prefix of the verified held-back IDs, using preceding tokens only."""
import math
from contextlib import ExitStack, contextmanager

import torch

from modellab.datasets import encoded, input_evidence, store as datasets
from modellab.errors import LabError
from modellab.kinds.gpt_kind import FIELDS, evaluation_batch_capacity, load_verified_gpt
from modellab.locations import reserve_locations
from modellab.ngram import limits, store
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import capture_splits, read_lesson_tokeniser
from modellab.training.loop import model_config
from modellab.training.runs import RunStore

TARGETS = 128
MAX_CHECKPOINT_BYTES = 256 * 1024**2
MAX_COMPARISON_MACS = 16_000_000_000


def _check_stop(should_stop):
    if should_stop and should_stop():
        raise FitCancelled


def _budget(detail):
    return LabError("ngram_evaluation_budget", detail,
                    "Choose a smaller verified GPT or score the N-gram model on its own.", 413)


def evaluation_batches(config, history_limit, count):
    """Bound every window in a batch at its longest length, including the last batch."""
    first = 1
    while first <= count:
        last = first
        if evaluation_batch_capacity(config, min(first, history_limit)) < 1:
            raise _budget("One GPT window exceeds the logit or attention size limit.")
        while last < count:
            next_length = min(last + 1, history_limit)
            if last - first + 2 > evaluation_batch_capacity(config, next_length):
                break
            last += 1
        yield range(first, last + 1)
        first = last + 1


def _check_work(config, short, count):
    if config.block_size < short:
        raise LabError("ngram_context", "The saved GPT context is shorter than the N-gram history.",
                       f"Choose a verified GPT with room for at least {short} tokens.", 409)
    if not config.use_causal_mask:
        raise LabError("ability_unavailable", "This GPT was trained without a causal mask.",
                       "Choose a verified causal GPT.", 409)
    # Count multiply-accumulates for Q/K/V and output, the optional 4C MLP,
    # attention scores plus weighted values, and the vocabulary projection.
    c = config.n_embd
    per_token = config.n_layer * (12 if config.use_mlp else 4) * c * c + c * config.vocab_size
    total = 0
    for limit in (short, config.block_size):
        for batch in evaluation_batches(config, limit, count):
            for index in batch:
                length = min(index, limit)
                total += length * (per_token + 2 * config.n_layer * c * length)
    if total > MAX_COMPARISON_MACS:
        raise _budget(f"The two GPT scores need {total:,} matrix multiply-accumulates; "
                      f"the comparison limit is {MAX_COMPARISON_MACS:,}.")


def _admit_saved(config, model, count):
    """Check the decoded step's architecture before allocating any model parameters."""
    for field in FIELDS:
        name = field["name"]
        if name in {"block_size", "n_embd", "n_head", "n_layer"}:
            value = config.get(name)
            if type(value) is not int or not 1 <= value <= field["max"]:
                raise _budget(f"The saved GPT has an unsupported {name} setting.")
    if (type(config.get("vocab_size")) is not int or config["vocab_size"] != model.vocab_size
            or config["n_embd"] % config["n_head"]):
        raise _budget("The saved GPT width, head count or vocabulary is inconsistent.")
    shape = model_config(config, model.vocab_size)
    _check_work(shape, model.order - 1, count)
    c = shape.n_embd
    # Upper bound on float32 parameter bytes during construction, including
    # both embedding matrices before tying and biases and normalisation scales.
    cells = 2 * shape.vocab_size * c + shape.block_size * c + 2 * c
    cells += shape.n_layer * ((12 if shape.use_mlp else 4) * c * c + 13 * c)
    if 4 * cells > MAX_CHECKPOINT_BYTES:
        raise _budget("The saved architecture exceeds the comparison's model memory budget.")


def score_gpt_targets(gpt, ids: list[int], history: int, *, check_stop, progress=lambda _: None):
    """Measure each next ID from bounded batches of its actual preceding IDs."""
    losses = []
    for batch in evaluation_batches(gpt.model.config, history, len(ids) - 1):
        check_stop()
        windows = [ids[max(0, i - history):i] for i in batch]
        logits = gpt.forward_logits_batch(windows, bounded_cpu=True)
        last = torch.stack([window[-1] for window in logits])
        del logits
        log_probs = last.double().log_softmax(dim=-1)
        values = -log_probs[range(len(batch)), [ids[i] for i in batch]]
        if not torch.isfinite(values).all():
            raise LabError("ngram_invalid_score", "The saved weights produced a non-finite loss.",
                           "Choose another verified GPT step.", 409)
        losses.extend(values.tolist())
        progress(len(losses))
    return losses


def score_targets(model, validation_ids, *, gpt=None, progress=None, should_stop=None):
    """Return mean negative log probabilities and the first eight individual predictions.

    With a GPT, score its short and saved histories independently on the same fixed
    targets. No generated IDs, sampling controls or training-run metrics are used.
    """
    _check_stop(should_stop)
    prefix = validation_ids[:TARGETS + 1]
    ids = prefix.tolist() if hasattr(prefix, "tolist") else list(prefix)
    count = len(ids) - 1
    if count < 1:
        raise input_evidence.mismatch("The held-back split needs at least two tokens.")
    target_digest = input_evidence.token_id_sha256([ids[1:]])
    short = model.order - 1
    histories = {"ngram_short": short}
    if gpt is not None:
        config = gpt.model.config
        if config.vocab_size != model.vocab_size:
            raise input_evidence.mismatch("The GPT and N-gram vocabularies differ.")
        _check_work(config, short, count)
        histories.update(gpt_short=short, gpt_native=config.block_size)
    losses = {key: [] for key in histories}
    total = len(losses) * count
    done = 0
    if progress:
        progress("scoring", done, total)
    # [excerpt: ngram_score]
    for i in range(1, count + 1):
        _check_stop(should_stop)
        probability = model.probability(ids[max(0, i-short):i], ids[i])
        losses["ngram_short"].append(-math.log(probability))
    # [/excerpt]
    done += count
    if progress:
        progress("scoring", done, total)
    if gpt is not None:
        for policy in ("gpt_short", "gpt_native"):
            limit = histories[policy]
            def report(scored):
                if progress:
                    progress("scoring", done + scored, total)

            losses[policy] = score_gpt_targets(gpt, ids, limit, check_stop=lambda: _check_stop(should_stop), progress=report)
            done += count
    _check_stop(should_stop)
    scores = {key: {"history_rule": f"Up to {limit} preceding token{'s' if limit != 1 else ''}",
                    "max_history": limit, "mean_nats_per_target": math.fsum(losses[key]) / count}
              for key, limit in histories.items()}
    examples = [{"index": i, "target_id": ids[i],
                 "history_lengths": {key: min(i, limit) for key, limit in histories.items()},
                 "losses": {key: series[i-1] for key, series in losses.items()}}
                for i in range(1, min(8, count) + 1)]
    return {"first_index": 1, "last_index": count, "target_count": count, "target_id_sha256": target_digest,
            "scores": scores, "examples": examples}


def evaluate_saved(data_dir, model_id, reference, *, progress=lambda stage, done=0, total=0: None, should_stop=None):
    """Verify the original split readers and, optionally, load one matching saved GPT step."""
    _check_stop(should_stop)
    progress("opening_model")
    saved = store.read_model(data_dir, model_id, check_stop=lambda: _check_stop(should_stop))
    return evaluate_baseline(data_dir, saved, reference, progress=progress, should_stop=should_stop)


@contextmanager
def verified_inputs(data_dir, saved, *, progress=lambda stage, done=0, total=0: None, should_stop=None):
    """Open a saved baseline's original train and held-back readers, rechecked against its fingerprints.

    Yields `(streams, measured)`: `streams` maps "train" and "val" to open ID readers,
    and `measured` is the input evidence captured now, equal to the saved evidence.
    The readers close when the block ends. The Classic models screen uses the same
    check so its tables come from exactly the IDs the count model was fitted on.
    """
    def check_stop():
        _check_stop(should_stop)

    check_stop()
    expected = saved.input_evidence
    location = saved.metadata["token_location_id"]
    config = {"dataset_id": expected["dataset_id"], "tokeniser_id": expected["tokeniser_id"],
              "token_location_id": location}
    with ExitStack() as stack:
        dataset = stack.enter_context(datasets.using_dataset(data_dir, config["dataset_id"]))
        stack.enter_context(reserve_locations(data_dir, location))
        progress("checking")
        try:
            checked = capture_splits(data_dir, dataset, check_stop=check_stop,
                                     progress=lambda done, total: progress("checking", done, total))
        except OSError as exc:
            raise input_evidence.mismatch("The original dataset text could not be read.") from exc
        ready = read_lesson_tokeniser(data_dir, config["tokeniser_id"])
        if ready.sha256 != expected["tokeniser_sha256"]:
            raise input_evidence.mismatch("The original tokeniser has changed.")
        streams = {}
        for split, minimum, ceiling in (("train", saved.model.order, limits.MAX_TRAIN_IDS),
                                        ("val", 2, limits.MAX_VAL_IDS)):
            check_stop()
            progress("opening_" + split)
            evidence = expected["splits"][split]
            if checked[split].sha256 != evidence["text_sha256"] or not minimum <= evidence["tokens"] <= ceiling:
                raise input_evidence.mismatch(f"The saved {split} length or original text differs from the required inputs.")
            reader = encoded.open_saved_split(data_dir, dataset, ready, split, location_id=location,
                                              expected=evidence, checked_text=checked[split], check_stop=check_stop)
            stack.callback(reader.close)
            if len(reader) != evidence["tokens"]:
                raise input_evidence.mismatch(f"The {split} reader length differs from the fitted input.")
            streams[split] = reader
        progress("verifying")
        measured = input_evidence.capture_evidence(data_dir, config, ready.raw, streams["train"], streams["val"],
                    should_stop=should_stop, checked_text=checked, max_tokeniser_bytes=limits.MAX_TOKENISER_BYTES,
                    vocab_size=ready.tokeniser.vocab_size)
        if measured != expected:
            raise input_evidence.mismatch("The current source or prepared IDs differ from the N-gram model's fit.")
        del checked
        check_stop()
        yield streams, measured


def evaluate_baseline(data_dir, saved, reference=None, *, progress=lambda stage, done=0, total=0: None,
                      should_stop=None):
    """Score a loaded baseline against its original verified dataset and token files."""
    def check_stop():
        _check_stop(should_stop)

    with verified_inputs(data_dir, saved, progress=progress, should_stop=should_stop) as (streams, measured):
        gpt = None
        if reference is not None:
            progress("opening_reference")
            gpt = load_reference(data_dir, saved, reference, len(streams["val"]), check_stop=check_stop)
        result = score_targets(saved.model, streams["val"], gpt=gpt, progress=progress, should_stop=should_stop)
        return {**result, "model_id": saved.metadata["id"], "reference": reference, "input_evidence": measured}


def load_reference(data_dir, saved, reference, val_tokens, *, check_stop):
    """Load one saved causal GPT step whose recorded inputs equal the baseline's, within the comparison budget."""
    runs = RunStore(data_dir)
    run = runs.get(reference["run_id"], measure=False, recover_placed=False)
    count = min(TARGETS, val_tokens - 1)

    def admit(config):
        check_stop()
        _admit_saved(config, saved.model, count)

    return load_verified_gpt(runs, run, reference["step"], expected_evidence=saved.input_evidence,
                             max_checkpoint_bytes=MAX_CHECKPOINT_BYTES, preflight=admit)
