"""Guided experiments: a baseline run and a variant with one thing changed, to compare.

The catalogue below lists each experiment the Train screen offers: the question it
asks, what to look for and why, where in the lab to look, and the settings of its two
runs as changes to the Tiny preset. Starting one creates both runs at once, tagged
with the experiment and queued in order (the baseline first), and records it under
`<data>/experiments/<id>.json` with a copy of the entry's wording as it was then.

`look_for` and `why` say what happened when every experiment was run for real:
`scripts/calibrate_experiments.py` trained both runs of each, as they are set here,
on the built-in sample with the character tokeniser, for three seeds. `measured`
holds those numbers (the mean over the seeds, then the lowest and highest) and the
`check` that held in all three, which `tests/test_experiment_effects.py` asserts on
one seed. `docs/experiments.md` has the full story of each.
"""

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict

from modellab.errors import LabError
from modellab.kinds import registry

# Every experiment trains the hand-written GPT.
KIND = "gpt"

# The settings an experiment's request may not change: the request names them itself.
OWN_SETTINGS = {"dataset_id", "tokeniser_id", "token_location_id", "checkpoint_location_id"}

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# Where a comparison of the two runs is read. The Compare view arrives with the web
# screens; its name here is what the experiment page links to.
COMPARE_LOSS = "Runs → Compare: the loss chart (training and validation)"
COMPARE_SAMPLES = "Runs → Compare: the samples side by side"

# How every experiment was measured, unless its entry says otherwise.
MEASURED_ON = (
    "The built-in sample with the character tokeniser (57 characters), each run as the "
    "experiment sets it, seeds 0, 1 and 2."
)


class Experiment(TypedDict):
    """One guided experiment in the catalogue."""

    id: str
    title: str
    question: str  # what the experiment asks, in a sentence
    look_for: str  # what to compare between the two runs
    why: str  # why the difference happens
    where: str  # the screen and panel to open
    base: dict  # changes to the Tiny preset for the baseline run
    variant: dict  # changes to the Tiny preset for the variant run
    needs: list[Literal["variant_tokeniser", "variant_location"]]  # what the request must bring besides a dataset and tokeniser
    # What real runs showed: "summary" (a sentence), "settings" (what was run),
    # "numbers" ({name: {"baseline": [mean, lowest, highest], "variant": [...]}}, over
    # three seeds) and "check" (the difference that held in all three, in the form
    # `scripts/calibrate_experiments.py` reads), or None for an effect that did not.
    measured: dict | None


def _entry(id, title, question, look_for, why, where, base, variant, measured, needs=()) -> Experiment:
    return Experiment(
        id=id,
        title=title,
        question=question,
        look_for=look_for,
        why=why,
        where=where,
        base=base,
        variant=variant,
        needs=list(needs),
        measured=measured,
    )


def _measured(summary: str, numbers: dict, check, settings: str = MEASURED_ON) -> dict:
    return {"summary": summary, "settings": settings, "numbers": numbers, "check": check}


def _pair(baseline: list[float], variant: list[float]) -> dict:
    return {"baseline": baseline, "variant": variant}


# The loss a model gets by guessing every character from how common it is in the
# training text, and nothing else: 3.00 on the built-in sample's validation text.
# Several variants below stall at about this level.

CATALOGUE: list[Experiment] = [
    # The break-it switches: the variant removes one part, everything else as the baseline.
    _entry(
        "no_position", "No position embeddings",
        "How much does the model rely on knowing where each token is?",
        "The variant's validation loss levels off early while the baseline's is still "
        "falling, and its samples are mostly not words. On the built-in sample: 2.26 "
        "for the variant against 1.89 for the baseline after 500 steps, still well below the 3.0 that knowing only how "
        "common each letter is would score.",
        "Attention weighs earlier tokens by what they are, not where they are, so "
        "without position vectors, from the letters alone, attention cannot tell "
        "\"spot\" from \"post\" when the model chooses what follows the t: the same "
        "letters come before it in both. It still "
        "has some indirect hints of order, because the causal mask lets each token see "
        "only the tokens before it, so a token's place changes what it can see. That is "
        "the usual explanation of why it gets as far as it does; this run does not "
        "measure the hints themselves.",
        COMPARE_LOSS,
        {}, {"use_position": False},
        _measured(
            "Validation loss 2.26 for the variant against 1.89 for the baseline in every seed; 9% of the variant's sample "
            "words were real words, against 46% for the baseline.",
            {"val_loss": _pair([1.893, 1.885, 1.902], [2.26, 2.254, 2.268]),
             "word_share": _pair([0.46, 0.37, 0.54], [0.09, 0.03, 0.14])},
            {"metric": "val_loss", "op": "ratio_above", "value": 1.1},
        ),
    ),
    _entry(
        "no_causal_mask", "No causal mask",
        "What happens if every token can see the tokens after it while training?",
        "Both of the variant's losses, training and validation, fall to almost nothing, "
        "most of the way between steps 200 and 300, yet its sample is almost all blank "
        "lines. On the built-in sample: a validation loss of 0.06 for the variant against "
        "1.89 for the baseline. About "
        "two-thirds of what is left comes from the last place in each window: 2.64 "
        "there, against 0.02 everywhere else.",
        "Each target is the next token, so a model that can see the next token learns to "
        "copy it instead of predicting it. The validation loss is measured the same way, "
        "so it can copy there too, except at the last place of each window, where the "
        "next token is not in the window. When it writes, the last token it reads never "
        "has a next one beside it; in training that happened only at the last place of "
        "each window, where it predicted poorly.",
        COMPARE_SAMPLES,
        {}, {"use_causal_mask": False},
        _measured(
            "The variant's training loss and validation loss were both 0.06, against the "
            "baseline's 1.79 and 1.89, in every seed. At the last place of each window the variant's validation loss was "
            "2.64, worse than the baseline's 1.94 there; at every other place, 0.02. "
            "Every sample was 199 new lines and one other character.",
            {"train_loss": _pair([1.793, 1.785, 1.799], [0.059, 0.056, 0.061]),
             "val_loss": _pair([1.893, 1.885, 1.902], [0.061, 0.06, 0.063]),
             "val_loss_last_position": _pair([1.937, 1.9, 1.994], [2.636, 2.571, 2.712]),
             "val_loss_other_positions": _pair([1.893, 1.884, 1.902], [0.02, 0.019, 0.022]),
             "word_share": _pair([0.46, 0.37, 0.54], [0.0, 0.0, 0.0])},
            [{"metric": "val_loss", "op": "ratio_below", "value": 0.2},
             {"metric": "word_share", "op": "diff_below", "value": -0.2},
             {"metric": "val_loss_last_position", "op": "diff_above", "value": 0.3}],
        ),
    ),
    _entry(
        "no_residual", "No residual connections",
        "What do the residual connections do for a deeper model?",
        "The variant's loss falls to about 3.0 in its first 50 steps and stays there: "
        "what guessing each letter from how common it is would score, as if it could "
        "not see the text at all. The baseline's goes on to 1.92. In the variant's "
        "\"Weights and gradients\" view, the first blocks' gradients are almost zero. "
        "Both runs use six layers, because with Tiny's two there is little depth for "
        "the connections to help with.",
        "Two things go wrong, and this experiment cannot tell how much each matters. "
        "Going forwards, each layer replaces the stream instead of adding to it. Each "
        "attention layer averages positions together; stacked without the connections, "
        "they blur every position towards the same vector, so the output stops depending on the input (this is known "
        "as rank collapse; it was not measured here, but a loss of exactly 3.0 is what it "
        "would give). Going backwards, the gradient has no direct path to the first "
        "layers and shrinks at each layer it passes, so the early layers hardly learn "
        "(this was measured).",
        COMPARE_LOSS,
        {"n_layer": 6}, {"n_layer": 6, "use_residual": False},
        _measured(
            "Validation loss 3.00 for the variant against 1.92 for the baseline in every "
            "seed. At step 50 the first block's "
            "gradient was below 0.00001 without the connections, against 0.29 to 0.61 "
            "with them, while the last block's was 0.045 to 0.056 (0.070 to 0.083 with "
            "them).",
            {"val_loss": _pair([1.92, 1.908, 1.931], [3.001, 2.999, 3.004]),
             "first_block_grad_first_eval": _pair([0.47465, 0.28876, 0.61393], [0.0, 0.0, 0.0]),
             "last_block_grad_first_eval": _pair([0.07606, 0.06962, 0.08279], [0.04911, 0.0451, 0.05571])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.5},
        ),
    ),
    _entry(
        "no_layer_norm", "No layer norm",
        "Does the model still train steadily without layer norm?",
        "At this size the variant does not break down, but it learns more slowly: it is "
        "still near 3.0 at step 50, when the baseline is at 2.5, and it ends higher. On "
        "the built-in sample: 2.23 for the variant against 1.78 for the baseline. Both "
        "runs use twice Tiny's learning "
        "rate, a harder test; neither broke down in three tries.",
        "Layer norm keeps each token's vector at a steady size, so every layer sees "
        "inputs of the size it is used to. Without it the sizes drift as the weights "
        "change, and each layer must keep adjusting to them; that is the usual "
        "explanation of why learning is slower. Why it did not break down was not "
        "tested: the warm-up and the gradient clipping, both on in these runs, may be "
        "what keeps it in hand.",
        COMPARE_LOSS,
        {"learning_rate": 6e-3}, {"learning_rate": 6e-3, "use_layer_norm": False},
        _measured(
            "Validation loss 2.23 for the variant against 1.78 for the baseline in every "
            "seed, and 3.00 against 2.53 at step 50, in the same order. Both runs had sudden one-step jumps near step 20 (0.52 to 1.28 in "
            "the variant; 0.81 and 0.86 in two of the baseline's seeds), so steadiness "
            "did not reliably differ.",
            {"val_loss": _pair([1.781, 1.769, 1.789], [2.233, 2.222, 2.241]),
             "first_val_loss": _pair([2.526, 2.517, 2.532], [3.004, 2.999, 3.011]),
             "largest_rise": _pair([0.607, 0.15, 0.861], [0.809, 0.516, 1.284])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.2},
        ),
    ),
    _entry(
        "no_mlp", "Attention only (no MLP)",
        "What does the feed-forward layer in each block add?",
        "The variant still learns, with a higher final loss and far fewer parameters, "
        "and each step takes about half as long. On the built-in sample: 2.34 for the "
        "variant against 1.89 for the baseline, with about 42,000 parameters against "
        "108,000.",
        "Attention moves information between tokens; the feed-forward layer is where each "
        "token works on what it has gathered.",
        COMPARE_LOSS,
        {}, {"use_mlp": False},
        _measured(
            "Validation loss 2.34 (2.27 to 2.40) for the variant against 1.89 for the "
            "baseline in every seed; 41,664 parameters against 107,840, in the same order.",
            {"val_loss": _pair([1.893, 1.885, 1.902], [2.338, 2.265, 2.395])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.2},
        ),
    ),
    _entry(
        "no_weight_tying", "No weight tying",
        "Does sharing the embedding table with the output layer matter at this size?",
        "The variant has more parameters, and its loss differs little from the "
        "baseline's: no more than the runs differ from seed to seed. On the built-in "
        "sample: 1.90 for the variant against 1.89 for the baseline.",
        "Tying lets one table both read a token and score it as the next token. It saves a "
        "vocabulary's worth of weights, a modest share of a small model: here 3,648 (57 "
        "characters times a width of 64) of about 108,000.",
        COMPARE_LOSS,
        {}, {"tie_weights": False},
        _measured(
            "Validation loss 1.90 (1.88 to 1.92) for the variant against 1.89 (1.89 to "
            "1.90) for the baseline; the "
            "difference was 0.03 at most, and in one seed the variant was lower.",
            {"val_loss": _pair([1.893, 1.885, 1.902], [1.903, 1.882, 1.918])},
            {"metric": "val_loss", "op": "close", "value": 0.1},
        ),
    ),
    _entry(
        "no_warmup", "No learning-rate warm-up",
        "Why does the learning rate start small?",
        "Either run may have a sudden one-step jump in its first 20 steps, so a jump "
        "alone is no sign. The difference is what follows: the variant soon stalls near "
        "3.0 for much of its first 100 steps, and ends well above the baseline. On the "
        "built-in sample: 2.38 for the variant against 1.78 for the baseline. Both runs "
        "use twice Tiny's learning rate, "
        "where the start matters more.",
        "AdamW moves every weight by about the learning rate at each step, whatever the "
        "size of its gradient, and at the start its running averages rest on only a "
        "batch or two. At the full rate from step 1, every weight jumps at once, on "
        "very little evidence. Here that left the model where it only knows how common "
        "each letter is, with its gradients almost gone by step 50 (the first block's "
        "0.009 to 0.046, against 0.33 to 0.38 with warm-up), and it took many steps to "
        "get going again. Warming up keeps those first steps small.",
        COMPARE_LOSS,
        {"learning_rate": 6e-3}, {"learning_rate": 6e-3, "warmup_steps": 0},
        _measured(
            "Validation loss 2.38 for the variant against 1.78 for the baseline, and 2.97 "
            "against 2.53 at step 50 in the same order, in every seed. The largest one-step jump in the first 100 steps was 0.29 to "
            "0.87 without warm-up and 0.11 to 0.86 with it: no reliable difference. At "
            "step 50 the first block's gradient was 0.009 to 0.046 without warm-up, "
            "against 0.33 to 0.38 with it.",
            {"val_loss": _pair([1.781, 1.769, 1.789], [2.378, 2.341, 2.415]),
             "first_val_loss": _pair([2.526, 2.517, 2.532], [2.97, 2.896, 3.011]),
             "early_rise": _pair([0.593, 0.108, 0.861], [0.623, 0.287, 0.873]),
             "first_block_grad_first_eval": _pair([0.34735, 0.33041, 0.38091], [0.02169, 0.00896, 0.04631])},
            [{"metric": "val_loss", "op": "diff_above", "value": 0.3},
             {"metric": "first_val_loss", "op": "diff_above", "value": 0.2}],
        ),
    ),
    _entry(
        "no_grad_clip", "No gradient clipping",
        "What does clipping the gradient protect against?",
        "At this size clipping is not rare: the baseline's gradient is over the limit on "
        "about three steps in four (see each run's \"Gradient norm\" chart). "
        "Without it, expect the variant to end a little higher, but not every time. On "
        "the built-in sample two seeds of three ended about 0.2 higher, and one matched "
        "the baseline.",
        "Clipping scales a large gradient down before the optimiser sees it, so one "
        "unusual batch cannot swamp the optimiser's running averages. Why only some "
        "seeds ended higher without it was not tested.",
        COMPARE_LOSS,
        {}, {"grad_clip": 0.0},
        _measured(
            "The baseline's gradient was over 1.0 on 73% to 74% of its steps. Validation "
            "loss without clipping: 2.09, 1.89 and 2.12, against 1.89, 1.90 and 1.89 "
            "with clipping (the baseline).",
            {"val_loss": _pair([1.893, 1.885, 1.902], [2.034, 1.888, 2.12]),
             "share_over_1": _pair([0.74, 0.73, 0.74], [0.59, 0.45, 0.69]),
             "largest_rise": _pair([0.218, 0.136, 0.366], [0.378, 0.141, 0.718])},
            # The loss did not differ in every seed; how often clipping acts did hold.
            {"metric": "share_over_1", "op": "baseline_above", "value": 0.5},
        ),
    ),
    # The classic settings.
    _entry(
        "learning_rate_too_high", "Learning rate too high",
        "What happens when each step is far too big?",
        "The variant's loss falls fast at first, then stalls near 3.0 for a while, then "
        "creeps down, ending well above the baseline's; a step's loss may jump up on "
        "the way. On the built-in "
        "sample: 2.44 (2.10 to 2.61) for the variant against 1.89 for the baseline, and "
        "in one seed of three a single "
        "step jumped to 6.1. None broke down.",
        "Too big a step overshoots the low ground the gradient points to, so each step can "
        "undo the last. The model gets as far as what is easy, how common each letter "
        "is, and makes slow progress beyond it.",
        COMPARE_LOSS,
        {}, {"learning_rate": 0.05},
        _measured(
            "Validation loss 2.61, 2.10 and 2.60 for the variant against 1.89, 1.90 and "
            "1.89 for the baseline. The largest "
            "one-step jump was 0.12 to 2.98 (the baseline's 0.14 to 0.37).",
            {"val_loss": _pair([1.893, 1.885, 1.902], [2.436, 2.098, 2.606]),
             "first_val_loss": _pair([2.587, 2.564, 2.605], [2.843, 2.688, 2.983]),
             "largest_rise": _pair([0.218, 0.136, 0.366], [1.143, 0.121, 2.976])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.1},
        ),
    ),
    _entry(
        "learning_rate_too_low", "Learning rate too low",
        "What happens when each step is far too small?",
        "The variant's loss falls smoothly but slowly, ending well above the baseline's. "
        "On the built-in sample: 2.75 for the variant against 1.89 for the baseline.",
        "Each step moves the weights only a little, so the run ends before they have got far.",
        COMPARE_LOSS,
        {}, {"learning_rate": 1e-4},
        _measured(
            "Validation loss 2.75 for the variant against 1.89 for the baseline in every "
            "seed, with no step's loss in the variant more than 0.09 above the lowest "
            "before it.",
            {"val_loss": _pair([1.893, 1.885, 1.902], [2.752, 2.744, 2.761]),
             "largest_rise": _pair([0.218, 0.136, 0.366], [0.086, 0.081, 0.092])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.5},
        ),
    ),
    _entry(
        "one_head_or_four", "One head against four",
        "Do several narrow attention heads beat one wide one?",
        "The two losses are close; the four-head baseline ends a little lower. On the "
        "built-in sample: 1.90 with four heads against 1.92 with one.",
        "Every head shares out the same width. Several heads can each follow a different "
        "pattern at once, but each is narrower.",
        COMPARE_LOSS,
        {"n_head": 4}, {"n_head": 1},
        _measured(
            "Validation loss 1.90 with four heads against 1.92 with one; four heads were "
            "lower in every seed, by 0.02 to 0.04.",
            {"train_loss": _pair([1.771, 1.763, 1.781], [1.851, 1.843, 1.866]),
             "val_loss": _pair([1.896, 1.888, 1.91], [1.924, 1.913, 1.931])},
            {"metric": "val_loss", "op": "close", "value": 0.1},
        ),
    ),
    _entry(
        "wide_or_deep", "Wide and shallow against narrow and deep",
        "With about the same number of parameters, is it better to be wide or deep?",
        "The baseline (one layer, width 128) and the variant (eight layers, width 48) have "
        "similar sizes. Here the wide one's loss falls further: on the built-in sample, "
        "1.79 for the wide baseline against 2.03 for the deep variant after 500 steps. On the machine these were measured on, the "
        "wide run also took a little under half as long. Whether the deep one catches "
        "up with more steps was not tested.",
        "Width gives each token more room to carry information; depth gives more rounds of "
        "gathering and working on it. A deep narrow model also takes more, smaller sums per "
        "step, which a computer does less efficiently than fewer, bigger ones.",
        COMPARE_LOSS,
        {"n_layer": 1, "n_embd": 128, "n_head": 4}, {"n_layer": 8, "n_embd": 48, "n_head": 4},
        _measured(
            "Validation loss 1.79 for the wide baseline against 2.03 for the deep variant "
            "in every seed (training loss 1.28 against 1.94); 214,016 parameters against "
            "232,080, in the same order; the deep run took about 2.4 times "
            "as long on the machine these were measured on.",
            {"train_loss": _pair([1.285, 1.273, 1.293], [1.936, 1.9, 1.976]),
             "val_loss": _pair([1.792, 1.79, 1.797], [2.031, 2.009, 2.071]),
             "seconds": _pair([17.7, 17.0, 18.3], [42.2, 38.8, 44.4])},
            {"metric": "val_loss", "op": "diff_above", "value": 0.1},
        ),
    ),
    _entry(
        "tiny_context", "A tiny context",
        "What does a model lose when it can only see eight tokens back?",
        "At this size, very little. Both runs learn from the same number of tokens a "
        "step (the variant reads 256 windows of 8 characters, the baseline 32 of 64), "
        "and the variant's loss ends about the same or slightly lower. On the built-in "
        "sample: 1.86 for the variant against 1.89 for the baseline. In these runs 64% of the variant's sample words "
        "were real words, against 46%; a single 200-character sample per run is a rough "
        "measure.",
        "A model can only use what is in its window. With eight characters it sees part "
        "of a word or two, which is enough for spelling. The usual reading is that a "
        "model this small, trained for 500 steps, learns mostly spelling, so the longer "
        "window goes largely unused; that was not measured. The textbook benefit of a "
        "longer context, keeping track of a sentence, is expected with more text, a "
        "bigger model or longer training; that was not tested here. Why "
        "the variant is a little better was not tested; one possibility is that 256 "
        "short windows come from more places in the text than 32 long ones, so each "
        "step's batch is more varied.",
        COMPARE_LOSS,
        # The variant's batch is eight times as many windows, so that both runs learn
        # from 2,048 tokens a step: with Tiny's 32 windows of 8 it would see an eighth
        # as much text, and the comparison would be about that as well.
        {}, {"block_size": 8, "batch_size": 256},
        _measured(
            "Validation loss 1.86 (1.85 to 1.88) for the variant against 1.89 (1.89 to "
            "1.90) for the baseline, lower in every seed by 0.01 to 0.05; 64% of the variant's sample words were real "
            "words, against 46%. With Tiny's batch of 32 windows, so an eighth as much "
            "text, the variant ended higher instead: 2.10 (2.06 to 2.13).",
            {"val_loss": _pair([1.893, 1.885, 1.902], [1.862, 1.85, 1.876]),
             "train_loss": _pair([1.793, 1.785, 1.799], [1.738, 1.73, 1.753]),
             "word_share": _pair([0.46, 0.37, 0.54], [0.64, 0.58, 0.69])},
            # The word share comes from one sample per run, so it is only kept from
            # being much lower, not asserted to be higher.
            [{"metric": "val_loss", "op": "close", "value": 0.1},
             {"metric": "word_share", "op": "diff_above", "value": -0.1}],
        ),
    ),
    _entry(
        "characters_or_byte_pairs", "Characters against byte-pair tokens",
        "How does the way the text is cut into tokens change what the model learns?",
        "A loss per byte-pair token and a loss per character are not on the same scale; "
        "to compare them, multiply the byte-pair loss by the tokens per character (about "
        "a third on the built-in sample). At its best, near step 100, the byte-pair run "
        "does better per character than the character run ever does: 1.68 against "
        "1.89. Then it learns its training text by heart: its training loss falls to "
        "0.38 while its validation loss rises, ending at 2.45 per character. Its samples "
        "are mostly real words, with short phrases from the text.",
        "A byte-pair token is often a whole word or part of one, so each prediction covers "
        "more text. But the training part of the built-in sample is only about 5,600 "
        "byte-pair tokens long, so "
        "in 500 steps the byte-pair run goes through its training text about 180 times "
        "(the character run about 57 times), and its 1,024-token vocabulary adds about "
        "62,000 parameters of embeddings. Both give it the means to learn the sample by "
        "heart. With a dataset many times larger the comparison would be fairer.",
        COMPARE_SAMPLES,
        {}, {},
        _measured(
            "Byte-pair run, per character: lowest validation loss 1.68 (1.67 to 1.70, at "
            "step 100 in every seed), against the character run's 1.89 at the end; 2.45 at "
            "its own end. Per token: training loss 0.38, validation loss 7.33. 76% of its "
            "sample words were real words, against 46%.",
            {"train_loss": _pair([1.793, 1.785, 1.799], [0.379, 0.369, 0.39]),
             "val_loss": _pair([1.893, 1.885, 1.902], [7.332, 7.27, 7.452]),
             "val_loss_per_char": _pair([1.893, 1.885, 1.902], [2.451, 2.431, 2.492]),
             "best_val_loss_per_char": _pair([1.893, 1.885, 1.902], [1.682, 1.671, 1.697]),
             "val_rise_from_best": _pair([0.0, 0.0, 0.0], [2.302, 2.194, 2.435]),
             "word_share": _pair([0.46, 0.37, 0.54], [0.76, 0.69, 0.83])},
            [{"metric": "best_val_loss_per_char", "op": "diff_below", "value": -0.1},
             {"metric": "val_loss_per_char", "op": "diff_above", "value": 0.25},
             {"metric": "val_rise_from_best", "op": "variant_above", "value": 1.0}],
            settings="The built-in sample; the baseline with the character tokeniser, the "
            "variant with a 1,024-token byte-pair tokeniser trained on the training split; "
            "seeds 0, 1 and 2.",
        ),
        needs=["variant_tokeniser"],
    ),
    _entry(
        "overfitting", "Overfitting a tiny dataset",
        "What happens when a model trains too long on too little text, and does dropout help?",
        "Choose a small dataset: the built-in sample is small enough. The baseline's "
        "training loss keeps falling while its validation loss turns and rises; with "
        "dropout the validation loss is at or near its lowest when the run ends. On the built-in "
        "sample the baseline's validation loss is lowest, about 1.80, near step 700, and "
        "rises to 2.23 by step 1,500; with dropout it ends at 1.80.",
        "A model with more room than the text needs can learn the training text by heart, "
        "which does not help with text it has not seen. Dropout makes learning it by heart "
        "harder, so the model learns more slowly but keeps improving on unseen text for "
        "longer.",
        COMPARE_LOSS,
        {"steps": 1500, "dropout": 0.0}, {"steps": 1500, "dropout": 0.2},
        _measured(
            "Baseline: training loss 0.71, validation loss lowest at 1.80 (steps 700 to "
            "750), then 2.23 at the end, in every seed. With dropout: 1.69 and 1.80, "
            "still at or near its lowest at the end. Dropout reached about the same "
            "lowest point, later, without the turn.",
            {"train_loss": _pair([0.714, 0.679, 0.744], [1.694, 1.665, 1.724]),
             "val_loss": _pair([2.233, 2.2, 2.262], [1.799, 1.774, 1.824]),
             "best_val_loss": _pair([1.801, 1.792, 1.812], [1.798, 1.774, 1.824]),
             "val_rise_from_best": _pair([0.432, 0.402, 0.47], [0.001, 0.0, 0.003])},
            [{"metric": "val_rise_from_best", "op": "baseline_above", "value": 0.2},
             {"metric": "val_loss", "op": "diff_below", "value": -0.2}],
        ),
    ),
]


# This comparison is measured on the person's own folders. The calibrated model
# experiments above have recorded outcomes; a folder's speed has to be tried here.
STORAGE_PAIR = _entry(
    "local_against_nas", "Local disk against the NAS",
    "How much time does preparing the same batch take when its token file lives on another drive?",
    "Compare milliseconds per step for preparing data. Check the read mode and the model's forward time beside it.",
    "Small training splits fit in memory. Larger ones use a memory map. The system can keep recently used "
    "parts in memory, even when the original file lives on a network drive. The second run may benefit from this.",
    "Runs → Compare → Time per training step",
    {"measure_phases": True}, {"measure_phases": True}, None, needs=["variant_location"],
)


def find(catalogue_id: str) -> Experiment:
    """The catalogue entry with this id; raises `experiment_not_in_catalogue`."""
    for entry in [*CATALOGUE, STORAGE_PAIR]:
        if entry["id"] == catalogue_id:
            return entry
    raise LabError(
        "experiment_not_in_catalogue",
        f"There is no guided experiment {catalogue_id!r}.",
        "Choose one of the experiments the lab lists.",
        status=404,
    )


def _check_overrides(entry: Experiment, overrides: dict) -> None:
    """Refuse a change to a setting the GPT does not have, to the dataset or tokeniser
    (which the request names on its own), or to a setting the experiment sets itself
    (changing it would undo what the experiment compares). Values are checked with the
    whole config."""
    names = {field["name"] for field in registry.get(KIND).settings()["fields"]}
    for name in overrides:
        if name in entry["base"] or name in entry["variant"]:
            raise LabError(
                "bad_config",
                f"The experiment {entry['title']!r} sets {name} itself: it is part of what the experiment compares.",
                f"Leave {name} out of the changes, or start a run of your own instead.",
            )
        if name in OWN_SETTINGS:
            raise LabError(
                "bad_config",
                f"The setting {name} is given on its own, not among the changes.",
                "Name the dataset and tokenisers in the request itself.",
            )
        if name not in names:
            raise LabError("bad_config", f"There is no setting {name!r}.", "Change only settings the form lists.")


def build_configs(
    entry: Experiment, dataset_id: str, tokeniser_id: str, variant_tokeniser_id: str | None, overrides: dict,
    variant_location_id: str | None = None,
) -> tuple[dict, dict]:
    """The baseline's and the variant's settings: the GPT's defaults, then the Tiny
    preset, then the entry's changes for that run, then the request's `overrides`
    (the same for both, such as a number of steps). The variant uses
    `variant_tokeniser_id` when the entry needs one. Not yet checked."""
    _check_overrides(entry, overrides)
    settings = registry.get(KIND).settings()
    defaults = {field["name"]: field["default"] for field in settings["fields"]}
    # The ordinary Train form opts in. An experiment keeps its existing cadence
    # unless its own request chooses to save the starting weights as well.
    defaults["save_initial"] = False
    tiny = settings["presets"]["tiny"]

    def config(changes: dict, tokeniser: str) -> dict:
        return {**defaults, **tiny, **changes, **overrides, "dataset_id": dataset_id, "tokeniser_id": tokeniser}

    variant_tokeniser = variant_tokeniser_id if "variant_tokeniser" in entry["needs"] else tokeniser_id
    baseline, variant = config(entry["base"], tokeniser_id), config(entry["variant"], variant_tokeniser)
    if "variant_location" in entry["needs"]:
        if not variant_location_id or variant_location_id == "local":
            raise LabError("variant_location_needed", "This pair needs a second storage location.",
                           "Choose a registered folder on another drive.")
        baseline["token_location_id"], variant["token_location_id"] = "local", variant_location_id
    return baseline, variant


class ExperimentStore:
    """The experiments started, one JSON file each under `<data_dir>/experiments/`."""

    def __init__(self, data_dir: Path):
        """A store over `data_dir`; nothing is written until an experiment is recorded."""
        self.root = Path(data_dir) / "experiments"

    @staticmethod
    def new_id() -> str:
        """An id for an experiment about to be started (its runs are tagged with it first)."""
        return uuid.uuid4().hex[:12]

    def record(self, experiment_id: str, entry: Experiment, run_ids: list[str]) -> dict:
        """Store the experiment `experiment_id`, started from `entry`, with its runs, and
        a copy of the entry's wording as it is now (the catalogue's may change later)."""
        record = {
            "id": experiment_id,
            "catalogue_id": entry["id"],
            "title": entry["title"],
            "created_at": datetime.now(UTC).isoformat(timespec="microseconds"),
            "run_ids": run_ids,
            "question": entry["question"],
            "look_for": entry["look_for"],
            "why": entry["why"],
            "where": entry["where"],
        }
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{experiment_id}.json"
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(temporary, path)
        return record

    def remove(self, experiment_id: str) -> None:
        """Forget a record whose runs could not be made after all."""
        (self.root / f"{experiment_id}.json").unlink(missing_ok=True)

    def get(self, experiment_id: str) -> dict:
        """The experiment with this id; raises `experiment_not_found`."""
        path = self.root / f"{experiment_id}.json"
        if not _ID_PATTERN.fullmatch(experiment_id) or not path.is_file():
            raise LabError(
                "experiment_not_found",
                f"There is no experiment with the id {experiment_id!r}.",
                "Choose an experiment from the list, or start a new one.",
                status=404,
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise LabError(
                "experiment_unreadable",
                f"The experiment {experiment_id}'s file cannot be read ({type(error).__name__}).",
                f"Delete experiments/{experiment_id}.json from the data folder; its runs are not affected.",
                status=500,
            ) from error

    def list(self) -> list[dict]:
        """Every experiment started, newest first; one whose file cannot be read is left out."""
        if not self.root.is_dir():
            return []
        found = []
        for path in self.root.glob("*.json"):
            try:
                found.append(self.get(path.stem))
            except LabError:
                continue
        return sorted(found, key=lambda record: (record["created_at"], record["id"]), reverse=True)
