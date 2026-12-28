"""Find the marked teaching regions in the lab's code, so a screen can show where it happens.

A region is the code between a comment line `# [excerpt: NAME]` and a comment line
`# [/excerpt]`, each on a line of its own. `# [/excerpt]` closes the region opened
most recently; `# [/excerpt: NAME]` closes that one by name, which lets two regions
overlap (both BPE excerpts show the merge helper they share). Markers may be
indented. Marker lines are never part of an excerpt's code, and the code is
dedented, so it reads from the margin.

A line of code inside a region may also end with a step marker: a comment ending
in `[step: ID]`, alone or after a shape comment (`x = tok + pos`, then the comment
`(B, T, C) [step: add_emb]`), naming the operation of the walkthrough that line
performs; one line may name several, separated by a comma and a space. Step markers
anchor the walkthrough to the code; they are taken out of the code an excerpt serves,
so learners never see them. They are found among the file's real comments (with
`tokenize`), so a string or docstring that mentions one is not a marker.
"""

import io
import re
import textwrap
import tokenize
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from modellab.errors import LabError
from modellab.paths import PACKAGE, REPOSITORY

PACKAGE_DIR = PACKAGE  # server/modellab
REPO_ROOT = REPOSITORY

# A short title for each excerpt, as a screen heads it. Every name here is one the web
# app or the docs may ask for, so each must have a region (a test checks it).
TITLES: dict[str, str] = {
    "ngram_fit": "Counting a history and its next token",
    "ngram_probability": "Adding smoothing mass to the saved counts",
    "ngram_score": "Scoring held-back next tokens",
    "classic_table": "Turning token IDs into a table of features",
    "classic_logistic": "Fitting logistic regression by gradient descent",
    "classic_split": "Scoring every cut of one column at once",
    "classic_tree": "Growing a decision tree",
    "classic_boosting": "Adding trees that fix what is still wrong",
    "classic_kmeans": "Grouping rows around k centres",
    "classic_linear": "Solving least squares for a straight-line fit",
    "lora_layer": "A frozen layer with a low-rank adapter",
    "lora_merge": "Folding an adapter into the base weights",
    "weight_average": "Averaging two fine-tunes of one base",
    "quantise_affine": "Storing weights in 8 or 4 bits",
    "classic_ngram_word_start": "Adding up a count model's chances of a word start",
    "download_plan": "Estimating when downloads will finish",
    "storage_speed": "Reading the temporary speed-test file",
    "archive_run": "Copying a run’s saved weights to or from the archive",
    "dataset_reader": "How a source becomes text",
    "parquet_table_reader": "Read one column of a Parquet table",
    "notes_snapshot_entry": "Describe one file of a notes export",
    "notes_snapshot_diff": "Compare two notes snapshots",
    "one_format_rows": "Read the first row of each source",
    "dataset_record": "The columns in a passage record",
    "dataset_split": "Splitting a dataset for training and validation",
    "char_tokeniser": "The character tokeniser",
    "word_tokeniser": "The whole-word tokeniser",
    "bpe_train": "Learning byte-pair merges",
    "bpe_encode": "Encoding text with byte-pair merges",
    "embeddings": "Token and position embeddings",
    "attention": "Causal self-attention",
    "mlp": "The feed-forward layer",
    "block": "A transformer block",
    "unembed": "From vectors back to next-token scores",
    "loss": "The loss: how wrong the guesses were",
    "temperature": "Temperature",
    "top_k": "Top-k",
    "sample": "Picking a token at random",
    "kv_cache": "The key-value cache",
    "generate_loop": "The generation loop",
    "chat_context": "What the model reads in a chat",
    "get_batch": "Drawing a training batch",
    "optimiser": "The optimiser, AdamW",
    "training_step": "One training step",
    "lr_schedule": "The learning-rate schedule",
    "evaluate": "Measuring the validation loss",
    "hardware_sample": "One reading of what the machine is doing",
    "timeline_align": "Turning a map frame to match the reference",
    "thinking_template": "Finding the lines of a chat template that switch thinking",
    "thinking_run": "Timing a reply and keeping each streamed piece",
    "steps_text": "The three ways a training line is written",
    "steps_train": "Training one form and checking held-back answers",
    "steps_run": "Training every form for every seed, then saving the run",
    "learn_lookup_arms": "Training on the notes against looking them up, on the same questions",
    "outpost_byte_table": "Giving every byte a printable stand-in",
    "outpost_bpe": "Encoding text with the model's own merges",
    "outpost_template": "Writing out the Qwen3 chat template, part by part",
    "outpost_context_count": "Crediting each token to the part it came from",
    "outpost_judge": "Judging a reply by Outpost's own rules",
    "outpost_replay": "Replaying a saved request with only the model changed",
    "agents_calculator": "A calculator that reads arithmetic without eval",
    "agents_host_check": "The host checking a tool request before running it",
    "agents_check": "Checking an agent's answer with code",
    "agents_chat_call": "Sending a chat request that carries tools, and keeping both sides",
    "agents_run_call": "One model call inside a budget, saved as evidence",
    "agents_tool_loop": "The tool-use loop",
    "agents_react": "Reading a reason-act-observe reply",
    "agents_team": "A planner, parallel workers, a judge and a single agent",
    "agents_context": "What was in the context of a saved agent call",
    "browser_act": "The host checking a browser action before it happens",
    "browser_step": "One browser action, recorded with the page it led to",
    "browser_loop": "The browser agent's observe-act loop",
    "browser_check": "Checking a browser task on the shop's own state",
    "browser_approval": "Carrying out the click a browser run waits on, once",
    "workflows_chain": "Prompt chaining with a gate after each call",
    "workflows_route": "Routing a question to one specialised prompt",
    "workflows_parallel": "Parallel sections and votes, sent together",
    "workflows_evaluator": "A generator and an evaluator in a loop, graded by code",
    "workflows_approval": "Stopping for a person's approval before a side effect",
    "durable_journal": "A step journal saved in the run's own folder",
    "durable_call": "A model call replayed from the journal or sent and journalled",
    "durable_effect": "Writing a side effect once, with an idempotency key",
    "durable_resume": "Resuming from the journal, or a copy without it",
    "code_mode_walk": "The lab's interpreter walking a program's parse tree",
    "code_mode_loop": "Code mode: a program for each round, run in the lab's interpreter",
    "mcp_handle": "Answering one MCP request without a network",
    "mcp_records_projection": "Choosing what of a run or dataset an MCP tool may return",
    "actor_turn_effect": "An agent's side effect made once, keyed in the file it changes",
    "actor_wake": "One wake: the agent's mailbox handled one message at a time",
    "gateway_key": "The gateway's cache key: everything that can change the reply",
    "gateway_bucket": "A bucket of permits per caller, refilled with time",
    "gateway_handle": "The gateway takes a permit, then looks in its cache",
    "safety_outbox": "The practice send: checks in code, then a line in the run's own outbox",
    "safety_mark": "Marking untrusted text as data, so planted text cannot close the marks",
    "safety_judge": "The judge's steering rules: what the model asked for, whatever the host did",
    "edge_variants": "One trained model in five number formats, and an 8-bit compute copy",
    "edge_ladder": "Timing a cold start in a new process, rung by rung",
    "patch_hooks": "Copying one activation from one run into another",
    "restored_share": "How much of the clean answer a patch brings back",
    "pair_checks": "Checking that a pair of prompts can be patched",
    "distil_funnel": "Cleaning a synthetic set, up to the step that protects the test queries",
    "distil_read_labels": "Reading the teacher's 20 tokens as a distribution over the labels",
    "distil_soft_loss": "Hard and soft targets, and the one loss both use",
    "linear_probe": "Training a linear probe to read a letter from activations",
    "batched_forward": "Several prompts in one forward pass: per-row positions and a mask over the pads",
    "top_p": "Top-p: keep the likeliest tokens until their probability reaches p",
    "json_machine": "The record grammar as a machine: one character at a time, or dead",
    "allowed_set": "The budget rule: only tokens after which the reply can still finish",
    "mask": "The mask: minus infinity for every token the grammar does not allow",
}

REQUIRED: list[str] = list(TITLES)

_OPEN = re.compile(r"^\s*# \[excerpt: (\w+)\]\s*$")
_CLOSE = re.compile(r"^\s*# \[/excerpt(?:: (\w+))?\]\s*$")
# A step marker, at the end of a comment: the one pattern both for reading its ids and
# for taking it out of the code served.
_STEP = re.compile(r"\s*\[step: (\w+(?:, \w+)*)\]\s*$")


@dataclass(frozen=True)
class Excerpt:
    """One region: where it is and its code."""

    name: str
    file: str  # relative to the repository root, with forward slashes
    start_line: int  # 1-based line, in `file`, of the first line of `code`
    code: str  # without step markers
    title: str
    # The walkthrough steps whose lines are in this region: (step id, 1-based line in `file`).
    steps: tuple[tuple[str, int], ...] = ()
    # Populated only when another region marker interrupts the displayed lines.
    line_numbers: tuple[int, ...] = ()


def _step_markers(source: str, file: str) -> dict[int, tuple[list[str], str]]:
    """The step markers in `source`, by 1-based line: the step ids, and the line with
    the marker taken out (with its `#` too, if the comment held nothing else).
    Raises ValueError for a comment that mentions a step but is not a well-formed marker."""
    lines = source.splitlines()
    found: dict[int, tuple[list[str], str]] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT or "[step" not in token.string:
            continue
        number, column = token.start
        marker = _STEP.search(token.string)
        if marker is None:
            raise ValueError(
                f"{file}:{number} has a malformed step marker {token.string!r}; "
                "write `[step: id]` or `[step: id, other_id]` at the end of the comment."
            )
        rest = token.string[: marker.start()].rstrip()  # the comment without the marker
        code = lines[number - 1][:column].rstrip()
        found[number] = (marker.group(1).split(", "), code if rest == "#" else f"{lines[number - 1][:column]}{rest}")
    return found


def _excerpt(
    name: str, file: str, lines: list[tuple[int, str]], titles: dict[str, str], steps: list[tuple[str, int]]
) -> Excerpt:
    """Build one excerpt from its (line number, text) pairs, trimmed of blank lines at
    either end, with the (step id, line number) pairs of the steps it holds."""
    while lines and not lines[0][1].strip():
        lines.pop(0)
    while lines and not lines[-1][1].strip():
        lines.pop()
    if not lines:
        raise ValueError(f"The excerpt {name!r} in {file} has no code.")
    if name not in titles:
        raise ValueError(f"The excerpt {name!r} in {file} has no title; add one to TITLES.")
    code = textwrap.dedent("\n".join(text for _, text in lines))
    start = lines[0][0]
    contiguous = lines[-1][0] - start + 1 == len(lines)
    return Excerpt(name=name, file=file, start_line=start, code=code, title=titles[name], steps=tuple(steps),
                   line_numbers=() if contiguous else tuple(number for number, _ in lines))


def scan(root: Path, package_dir: Path, titles: dict[str, str]) -> dict[str, Excerpt]:
    """Every region in the `.py` files under `package_dir`, by name, each titled from
    `titles`; files are named relative to `root`. Raises ValueError for a name used
    twice, a name without a title, or a broken region, and for a step marker outside
    every region or a step id used twice. A step belongs to the innermost region open
    at its line."""
    found: dict[str, Excerpt] = {}
    step_seen: dict[str, str] = {}  # step id -> "file:line", to report a repeat
    for path in sorted(package_dir.rglob("*.py")):
        file = path.relative_to(root).as_posix()
        # The regions open at this point in the file, in the order they were opened,
        # each with its (line number, text) pairs so far.
        open_regions: dict[str, list[tuple[int, str]]] = {}
        region_steps: dict[str, list[tuple[str, int]]] = {}
        source = path.read_text(encoding="utf-8")
        markers = _step_markers(source, file)
        for number, text in enumerate(source.splitlines(), start=1):
            if opened := _OPEN.match(text):
                name = opened.group(1)
                if name in found or name in open_regions:
                    raise ValueError(f"The excerpt name {name!r} is used twice (again at {file}:{number}).")
                open_regions[name] = []
                region_steps[name] = []
            elif closed := _CLOSE.match(text):
                if not open_regions:
                    raise ValueError(f"{file}:{number} closes an excerpt, but none is open.")
                name = closed.group(1) or list(open_regions)[-1]
                if name not in open_regions:
                    raise ValueError(f"{file}:{number} closes the excerpt {name!r}, which is not open.")
                found[name] = _excerpt(name, file, open_regions.pop(name), titles, region_steps.pop(name))
            else:
                steps, shown = markers.get(number, ([], text))
                for lines in open_regions.values():
                    lines.append((number, shown))
                if steps:
                    if not open_regions:
                        raise ValueError(f"{file}:{number} marks a step outside every excerpt.")
                    for step in steps:
                        if step in step_seen:
                            raise ValueError(f"The step {step!r} is marked twice ({step_seen[step]} and {file}:{number}).")
                        step_seen[step] = f"{file}:{number}"
                        region_steps[list(open_regions)[-1]].append((step, number))
        if open_regions:
            raise ValueError(f"In {file}, the excerpt {list(open_regions)[0]!r} is never closed.")
    return found


@cache
def all_excerpts() -> dict[str, Excerpt]:
    """Every region in the lab's own code, scanned once; `create_app` calls it, so a
    broken region stops the app starting rather than failing a request."""
    return scan(REPO_ROOT, PACKAGE_DIR, TITLES)


def step_line(step_id: str) -> dict:
    """Where the walkthrough step `step_id` happens: `{"excerpt", "file", "line"}`,
    `line` being 1-based in `file` (as an excerpt's `start_line` is). Raises KeyError
    for a step no line is marked with."""
    for excerpt in all_excerpts().values():
        for step, line in excerpt.steps:
            if step == step_id:
                return {"excerpt": excerpt.name, "file": excerpt.file, "line": line}
    raise KeyError(step_id)


def get(name: str) -> Excerpt:
    """The excerpt called `name`; raises `excerpt_not_found` if there is none."""
    excerpt = all_excerpts().get(name)
    if excerpt is None:
        raise LabError(
            "excerpt_not_found",
            f"There is no code excerpt called {name!r}.",
            "Choose one of the excerpts the lab lists.",
            status=404,
        )
    return excerpt
