"""The lesson's calculation on one exact saved GPT step, through the microscope's reader.

`InterventionCalculation` has the three callbacks `checkpoint.evaluation_admission()`
expects. `prepare` checks the lesson's limits and tokenises the pair; `evaluate`
receives a disposable CPU eval model built for this request alone from the verified
weights, and runs the clean and corrupted prompts, then (for a usable pair) every map in
the order residual stream, attention and MLP outputs, heads, one head by position, the
reverse patch, and the ablations; `finish` writes the JSON reply. `run` reads through
the shared saved-state slot with the lesson's own archive limit, 96 MiB, because a
finished Medium run's last step is a full checkpoint of about 73 to 80 MB.

Every hook is on that disposable model and is removed before `evaluate` returns or
raises. `jobs.py` runs a map in the background, `records.py` keeps the maps a person
saves, and `routes.py` serves them.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch

from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.checkpoint import Manifest, Source, StateRequest
from modellab.inspect.checkpoint_decode import MAX_FILE_BYTES
from modellab.inspect.model_prompt_forward import forward_macs, materialise_eval
from modellab.interventions import copying
from modellab.interventions.hooks import Activations, Patch, capture, patched_logits
from modellab.interventions.metric import flips, margin, margins, relative_difference, restored_share
from modellab.interventions.pairs import TOLD_APART, JudgedPair, TokenisedPair, judge_pair, tokenise_pair
from modellab.interventions.suggest import CANDIDATES, suggest_corrupted
from modellab.model.edits import Edits
from modellab.model.gpt import GPT, GPTConfig
from modellab.tokenisers.store import ReadyTokeniser

MAX_ARCHIVE_BYTES = MAX_FILE_BYTES  # 96 MiB: the decoder's own ceiling (design review)
# Measured on 28 December 2026 with Medium full checkpoints written by a one-update run
# through Train (a whole-word tokeniser): tied vocabulary 2,048, 80,028,189 bytes (76.3
# MiB); 8,000, 100,684,381 bytes (96.02 MiB, already over); 8,192, 101,350,685 bytes;
# untied 4,000, 100,627,669 bytes; 4,096, 101,292,565 bytes. So a full checkpoint passes
# 96 MiB before its weights pass `checkpoint.MAX_MODEL_BYTES` (32 MiB: 8,000 tied is
# 31.94 MiB of weights), at about 7,990 tied or 3,990 untied. Neither limit is raised:
# both are the shared reader's, and raising them would let every microscope view read
# files and models larger than it was measured for. Such a step is refused with why and
# what would fit (`too_large_for_weights`, `too_large_for_archive`).
MAX_PATCHED_RUNS = 2_048
MAX_MACS = 400_000_000_000  # multiply-adds over the whole map, from `forward_macs`
MAX_REPLY_BYTES = 1024**2
DIFFERS = 0.05  # "differs": relative difference at least this...
DOES_NOT_MATTER = 0.05  # ...and a restored share under this in size
MAX_REVERSE_CELLS = 2

MODES = ("check", "suggest", "patch", "average")
# "Average over 50 pairs" on a copying-task run: each written pair's residual and heads
# maps, then the probe at every residual site. Tiny at 13 positions is 50 × 43 runs plus
# 100 one-row runs and 1,900 rows for the probe's activations; the limit leaves room for a
# Small copying run (50 × 81 runs) and refuses larger ones by their multiply-adds.
MAX_AVERAGE_RUNS = 8_192
MIN_USABLE_PAIRS = 10  # fewer usable pairs than this: no averages are drawn, the count is shown
MIB = 1024**2

Progress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class InterventionRequest:
    """One saved step, the two prompts, and the answers (None: the model chooses).

    `mode` "check" runs the two prompts only (the pair checks); "suggest" searches one-token
    changes of the clean prompt for a usable corrupted one (`suggest.py`; the corrupted
    text is not read); "patch" draws the maps.
    `reverse_cells` names up to two residual (layer, position) cells for the reverse
    patch; None lets `outlined_cells` choose them from the measured values.
    """

    run_id: str
    step: int
    expected_revision: str
    clean: str
    corrupted: str
    clean_answer: str | None = None
    corrupted_answer: str | None = None
    confirm_private: bool = False
    mode: str = "patch"
    reverse_cells: tuple[tuple[int, int], ...] | None = None
    copying: dict | None = None  # mode "average": the run's copying form and seed (`copying.provenance`)


@dataclass(frozen=True)
class Plan:
    manifest: Manifest
    tokeniser: ReadyTokeniser
    pair: TokenisedPair | None
    letters: dict[str, int] | None = None  # modes "average" and a probed "patch": each letter's and the bar's token id
    # Mode "patch": why the probe is not drawn beside this map (None: it is). "not_copying": the
    # run was not trained on the lab's copying text; "tokeniser": its tokeniser does not read each
    # letter as one token; "other_shape": the pair is not of the written pairs' shape.
    probe_reason: str | None = "not_copying"


def average_run_count(n_layer: int, n_head: int) -> int:
    """Patched runs over the written pairs: each pair's residual and heads maps."""
    return copying.AVERAGE_PAIRS * ((n_layer + 1) * copying.PROMPT_LENGTH + n_layer * n_head)


def probe_work(manifest: Manifest) -> int:
    """Multiply-adds of the probe's training and test prompts (its Adam steps are not counted)."""
    return (copying.PROBE_TRAIN + copying.PROBE_TEST) * forward_macs(manifest.architecture, copying.PROMPT_LENGTH)


def average_work(manifest: Manifest) -> int:
    """Multiply-adds of "Average over 50 pairs": the patched runs, each pair's clean and
    corrupted run, and the probe's training and test prompts."""
    a = manifest.architecture
    rows = (average_run_count(a.n_layer, a.n_head) + 2 * copying.AVERAGE_PAIRS
            + copying.PROBE_TRAIN + copying.PROBE_TEST)
    return rows * forward_macs(a, copying.PROMPT_LENGTH)


def patched_run_count(n_layer: int, n_head: int, length: int, use_mlp: bool = True) -> int:
    """Patched runs in one map: residual (n_layer + 1)·T, attention and MLP outputs
    (2 or 1)·n_layer·T, heads n_layer·n_head, one head by position n_layer·n_head·T."""
    return ((n_layer + 1) * length + (2 if use_mlp else 1) * n_layer * length
            + n_layer * n_head + n_layer * n_head * length)


def _problem(code: str, message: str, hint: str, status: int = 413) -> LabError:
    return LabError(code, message, hint, status=status)


def _runs(manifest: Manifest, length: int) -> int:
    a = manifest.architecture
    # The map, the reverse patch on at most two cells, and two ablations per head.
    return patched_run_count(a.n_layer, a.n_head, length, a.use_mlp) + MAX_REVERSE_CELLS + 2 * a.n_layer * a.n_head


def _labels(tokeniser, ids) -> list[str]:
    return [tokeniser.token_text(token) for token in ids]


def outlined_cells(differences: list[list[float | None]], shares: list[list[float]],
                   changed: tuple[int, ...]) -> list[tuple[int, int]]:
    """Up to two residual cells that differ between the runs (relative difference at least
    `DIFFERS`) where copying restores under `DOES_NOT_MATTER` in size.

    Cells away from the changed positions come first: at a changed position the token's
    own embedding is still in the stream, carried by the residual connection, so a
    difference there is expected in any model. Then the largest difference first.
    """
    found = [
        (position in changed, -(difference or 0.0), layer, position)
        for layer, row in enumerate(differences) for position, difference in enumerate(row)
        if difference is not None and difference >= DIFFERS and abs(shares[layer][position]) < DOES_NOT_MATTER
    ]
    return [(layer, position) for _, _, layer, position in sorted(found)[:MAX_REVERSE_CELLS]]


class InterventionCalculation:
    """The request-local callbacks for `checkpoint.evaluation_admission()`."""

    def __init__(self, request: InterventionRequest, progress: Progress | None = None,
                 planned: Callable[[bool], None] | None = None):
        """`planned(probe)` is told, once `prepare` has read the run's tokeniser, whether a map
        draws the probe beside it, so a job can set its time limit from what will run."""
        if request.mode not in MODES:
            raise _problem("intervention_bad_request", f"There is no mode {request.mode!r}: the modes are "
                           "check, suggest, patch and average.", "Send one of those modes.", status=422)
        if request.reverse_cells is not None and len(request.reverse_cells) > MAX_REVERSE_CELLS:
            raise _problem("intervention_bad_cell", f"At most {MAX_REVERSE_CELLS} cells take the reverse patch; "
                           f"this request names {len(request.reverse_cells)}.",
                           f"Name {MAX_REVERSE_CELLS} cells or fewer, or none to let the lab choose.", status=422)
        self.request = request
        self._progress = progress or (lambda done, total, stage: None)
        self._planned = planned or (lambda probe: None)
        self.sources = (Source(request.run_id, StateRequest(
            step=request.step, expected_revision=request.expected_revision, confirm_private=request.confirm_private)),)

    def prepare(self, manifest: Manifest, tokeniser: ReadyTokeniser) -> Plan:
        a = manifest.architecture
        r = self.request
        if r.mode == "average":
            return self._prepare_average(manifest, tokeniser)
        pair = tokenise_pair(tokeniser.tokeniser, context=a.block_size, clean=r.clean, corrupted=r.corrupted,
                             clean_answer=r.clean_answer, corrupted_answer=r.corrupted_answer)
        letters, reason = self._probe_plan(tokeniser, pair)
        if r.mode == "patch":
            self._planned(letters is not None)
        if pair.usable and r.mode == "patch":
            length = len(pair.clean_ids)
            runs = _runs(manifest, length)
            if runs > MAX_PATCHED_RUNS:
                raise _problem("intervention_budget", f"This map needs {runs:,} runs. The lesson's limit is "
                               f"{MAX_PATCHED_RUNS:,}.", "Use a shorter pair or a smaller saved model.")
            work = runs * forward_macs(a, length) + (probe_work(manifest) if letters is not None else 0)
            if work > MAX_MACS:
                raise _problem("intervention_budget", f"This map needs about {work:,} multiply-adds. The lesson's "
                               f"limit is {MAX_MACS:,}.", "Use a shorter pair or a smaller saved model.")
            for layer, position in r.reverse_cells or ():
                if not (0 <= layer <= a.n_layer and 0 <= position < length):
                    raise _problem(
                        "intervention_bad_cell",
                        f"The reverse-patch cell at layer {layer}, position {position} is not on this map: its "
                        f"layers run from 0 (after the embeddings) to {a.n_layer} and its positions from 0 to "
                        f"{length - 1}.", "Choose cells on the residual stream map, or none to let the lab choose.",
                        status=422)
        return Plan(manifest, tokeniser, pair, letters, reason)

    def _probe_plan(self, tokeniser: ReadyTokeniser, pair: TokenisedPair) -> tuple[dict[str, int] | None, str | None]:
        """The letters' token ids when the probe is drawn beside this pair's map, and why not otherwise.

        Only on a run trained on the lab's copying text, whose tokeniser reads each letter as one
        token, and only for a pair of the written pairs' shape (`copying.written_shape`): the probe
        is trained on written pairs, so only there does a position mean what it meant to the probe.
        """
        r = self.request
        if r.copying is None:
            return None, "not_copying"
        letters = copying.letter_ids(tokeniser.tokeniser)
        if letters is None:
            return None, "tokeniser"
        if not copying.written_shape(r.clean, r.corrupted) or len(pair.clean_ids) != copying.PROMPT_LENGTH:
            return None, "other_shape"
        return letters, None

    def evaluate(self, model: GPT, plan: Plan, check_stop: Callable[[], None]) -> dict:
        started, load = time.perf_counter(), os.getloadavg()
        pair, tokeniser = plan.pair, plan.tokeniser.tokeniser
        manifest = plan.manifest
        identity = {
            "source": {"run_id": manifest.run_id, "step": manifest.step,
                       "revision": manifest.revision, "format": manifest.format},
            "architecture": asdict(manifest.architecture),
            "tokeniser": {"type": manifest.tokeniser.type, "sha256": manifest.tokeniser.sha256},
        }
        if self.request.mode == "suggest":
            return {**identity, **self._suggest(model, plan, check_stop)}
        if self.request.mode == "average":
            reply = {**identity, "copying": self.request.copying, **self._average(model, plan, check_stop)}
            reply["conditions"] = {"threads": torch.get_num_threads(), "load_before": load[0],
                                   "load_after": os.getloadavg()[0], "seconds": time.perf_counter() - started,
                                   "torch": torch.__version__}
            return reply
        reply: dict = {
            **identity,
            "prompts": {"clean": {"ids": list(pair.clean_ids), "pieces": _labels(tokeniser, pair.clean_ids)},
                        "corrupted": {"ids": list(pair.corrupted_ids),
                                      "pieces": _labels(tokeniser, pair.corrupted_ids)},
                        "changed": list(pair.changed)},
        }
        if not pair.usable:
            return {**reply, "usable": False, "checks": [asdict(c) for c in pair.checks]}
        check_stop()
        clean = capture(model, pair.clean_ids, check_stop)
        corrupted = capture(model, pair.corrupted_ids, check_stop)
        _finite(clean.logits, corrupted.logits)
        judged = judge_pair(pair, clean.logits, corrupted.logits, tokeniser)
        reply.update(usable=judged.usable, checks=[asdict(c) for c in judged.checks])
        if judged.answers is not None:
            a, b = judged.answers
            reply["answers"] = {"ids": [a, b], "pieces": [tokeniser.token_text(a), tokeniser.token_text(b)],
                                "chosen_by_model": list(judged.chosen_by_model)}
            reply["margins"] = {"clean": judged.margins[0], "corrupted": judged.margins[1], "gap": judged.gap}
            reply["top"] = [tokeniser.token_text(int(clean.logits.argmax())),
                            tokeniser.token_text(int(corrupted.logits.argmax()))]
        if judged.usable:
            # What Patch every place would run, for the page's count before Start.
            runs = _runs(manifest, len(pair.clean_ids))
            reply["plan"] = {"runs": runs, "multiply_adds": runs * forward_macs(manifest.architecture,
                                                                                 len(pair.clean_ids)),
                             "max_runs": MAX_PATCHED_RUNS, "max_multiply_adds": MAX_MACS,
                             "probe": plan.letters is not None}
        if not judged.usable or self.request.mode == "check":
            return reply
        reply.update(self._maps(model, plan, clean, corrupted, judged, check_stop))
        probe = None
        if plan.letters is not None:
            steps = 2 * copying.PROBE_STEPS  # the probe at every site, then its control
            self._progress(0, steps, "probe")
            probe = {**copying.probe_map(model, plan.letters, check_stop,
                                         progress=lambda finished: self._progress(finished, steps, "probe")),
                     "position_labels": copying.position_labels(), "rows": reply["maps"]["resid"]["rows"]}
        reply["readings"].update(probe=probe, probe_reason=plan.probe_reason)
        reply["conditions"] = {"threads": torch.get_num_threads(), "load_before": load[0],
                               "load_after": os.getloadavg()[0], "seconds": time.perf_counter() - started,
                               "torch": torch.__version__}
        if probe is not None:
            reply["conditions"]["probe_seconds"] = probe["seconds"]
        return reply

    def _suggest(self, model: GPT, plan: Plan, check_stop: Callable[[], None]) -> dict:
        """Search one-token changes of the clean prompt (`suggest.py`); the corrupted text is not read."""
        tokeniser = plan.tokeniser.tokeniser
        ids = plan.pair.clean_ids
        limit = next(check for check in plan.pair.checks if check.name == "within_limit")
        reply: dict = {"prompts": {"clean": {"ids": list(ids), "pieces": _labels(tokeniser, ids)}},
                       "checks": [asdict(limit)]}
        if limit.outcome != "passed":
            return {**reply, "suggestion": None}
        found = suggest_corrupted(model, tokeniser, ids, check_stop)
        best = None
        if found.best is not None:
            a, b = found.best.answers
            best = {"text": found.best.text, "ids": list(found.best.ids), "position": found.best.position,
                    "answers": {"ids": [a, b], "pieces": [tokeniser.token_text(a), tokeniser.token_text(b)]},
                    "gap": found.best.gap}
        return {**reply, "suggestion": {"tried": found.tried, "changed_top": found.changed_top,
                                        "largest_gap": found.largest_gap, "best": best,
                                        "candidates": CANDIDATES, "threshold": TOLD_APART,
                                        "seconds": found.seconds, "threads": torch.get_num_threads()}}

    def _maps(self, model: GPT, plan: Plan, clean: Activations, corrupted: Activations, judged: JudgedPair,
              check_stop: Callable[[], None]) -> dict:
        require_told_apart(judged)
        c = model.config
        ids = plan.pair.corrupted_ids
        T = len(ids)
        everywhere = tuple(range(T))
        a, b = judged.answers
        good, bad = judged.margins
        total = _runs(plan.manifest, T) - MAX_REVERSE_CELLS - 2 * c.n_layer * c.n_head
        done = 0

        def run(rows, stage):
            nonlocal done
            check_stop()
            self._progress(done, total, stage)  # the stage being worked on, before its first batch ends
            logits = patched_logits(model, ids, clean, rows, check_stop)
            _finite(logits)
            raw = margins(logits, a, b)
            done += len(rows)
            self._progress(done, total, stage)
            return raw, [restored_share(m, clean=good, corrupted=bad) for m in raw], flips(logits, a)

        def table(kind, rows, columns, batches, stage):
            measured = [run(batch, stage) for batch in batches]
            return {"kind": kind, "rows": rows, "columns": columns,
                    "margins": [m for m, _, _ in measured], "restored": [s for _, s, _ in measured],
                    "flips": [f for _, _, f in measured]}

        pieces = _labels(plan.tokeniser.tokeniser, ids)
        blocks = [f"block {layer}" for layer in range(c.n_layer)]
        resid = table("resid", ["after embeddings"] + [f"after {name}" for name in blocks], pieces,
                      [[[Patch("resid", layer, (p,))] for p in everywhere] for layer in range(c.n_layer + 1)],
                      "residual stream")
        outputs = [("attn", layer) for layer in range(c.n_layer)]
        if c.use_mlp:
            outputs = [item for layer in range(c.n_layer) for item in (("attn", layer), ("mlp", layer))]
        parts = table("outputs", [f"{'attention' if kind == 'attn' else 'MLP'}, block {layer}"
                                  for kind, layer in outputs], pieces,
                      [[[Patch(kind, layer, (p,))] for p in everywhere] for kind, layer in outputs],
                      "attention and MLP outputs")
        heads = table("heads", blocks, [f"head {h}" for h in range(c.n_head)],
                      [[[Patch("head", layer, everywhere, h)] for h in range(c.n_head)] for layer in range(c.n_layer)],
                      "heads")
        by_position = []
        for layer in range(c.n_layer):
            check_stop()
            rows = [[Patch("head", layer, (p,), h)] for h in range(c.n_head) for p in everywhere]
            raw, shares, flipped = run(rows, "one head by position")
            by_position.extend({"layer": layer, "head": h, "margins": raw[h * T:(h + 1) * T],
                                "restored": shares[h * T:(h + 1) * T], "flips": flipped[h * T:(h + 1) * T]}
                               for h in range(c.n_head))

        differences = [[relative_difference(clean.resid[layer][p], corrupted.resid[layer][p]) for p in everywhere]
                       for layer in range(c.n_layer + 1)]
        D = c.n_embd // c.n_head
        head_differences = [[relative_difference(clean.heads[layer][:, h * D:(h + 1) * D],
                                                 corrupted.heads[layer][:, h * D:(h + 1) * D])
                             for h in range(c.n_head)] for layer in range(c.n_layer)]
        cells = (list(self.request.reverse_cells) if self.request.reverse_cells is not None
                 else outlined_cells(differences, resid["restored"], plan.pair.changed))
        reverse = reverse_patch(model, plan.pair.clean_ids, corrupted, cells, judged, check_stop)
        for item in reverse:
            item["restored"] = resid["restored"][item["layer"]][item["position"]]
            item["both_under"] = abs(item["restored"]) < DOES_NOT_MATTER and abs(item["moved"]) < DOES_NOT_MATTER
        return {"maps": {"resid": resid, "outputs": parts, "heads": heads, "head_by_position": by_position},
                "readings": {"resid_difference": differences, "head_difference": head_differences},
                "reverse": reverse,
                "ablations": ablations(model, plan.pair.clean_ids, judged.answers, check_stop)}

    def _prepare_average(self, manifest: Manifest, tokeniser: ReadyTokeniser) -> Plan:
        a = manifest.architecture
        letters = copying.letter_ids(tokeniser.tokeniser)
        if letters is None:
            raise _problem("intervention_not_copying", "This run's tokeniser does not read every letter and the bar "
                           "as one token each, so the lab's written pairs would not line up letter for letter.",
                           "Make the copying dataset in section 8 and train on it with its character tokeniser.",
                           status=409)
        if a.block_size < copying.PROMPT_LENGTH:
            raise _problem("intervention_not_copying", f"This model reads at most {a.block_size} positions; a "
                           f"written pair is {copying.PROMPT_LENGTH}.", "Train with a longer context.", status=409)
        runs = average_run_count(a.n_layer, a.n_head)
        if runs > MAX_AVERAGE_RUNS:
            raise _problem("intervention_budget", f"Averaging over {copying.AVERAGE_PAIRS} pairs needs {runs:,} "
                           f"patched runs. The lesson's limit is {MAX_AVERAGE_RUNS:,}.",
                           "Average over a smaller saved model, such as the Tiny preset.")
        work = average_work(manifest)
        if work > MAX_MACS:
            raise _problem("intervention_budget", f"Averaging over {copying.AVERAGE_PAIRS} pairs needs about "
                           f"{work:,} multiply-adds. The lesson's limit is {MAX_MACS:,}.",
                           "Average over a smaller saved model, such as the Tiny preset.")
        return Plan(manifest, tokeniser, None, letters)

    def _average(self, model: GPT, plan: Plan, check_stop: Callable[[], None]) -> dict:
        """Each written pair's residual and heads maps, their mean and spread, then the probe."""
        tokeniser = plan.tokeniser.tokeniser
        c = model.config
        T = copying.PROMPT_LENGTH
        everywhere = tuple(range(T))
        per_pair = (c.n_layer + 1) * T + c.n_layer * c.n_head
        total = copying.AVERAGE_PAIRS * per_pair
        done = 0
        resid: list[list[list[float]]] = []
        heads: list[list[list[float]]] = []
        pairs = []
        for written in copying.written_pairs(copying.AVERAGE_SEED, copying.AVERAGE_PAIRS):
            check_stop()
            self._progress(done, total, "written pairs")
            entry = {"clean": written.clean, "corrupted": written.corrupted,
                     "answers": [written.clean_answer, written.corrupted_answer]}
            pair = tokenise_pair(tokeniser, context=c.block_size, clean=written.clean, corrupted=written.corrupted,
                                 clean_answer=written.clean_answer, corrupted_answer=written.corrupted_answer)
            judged = None
            if pair.usable:
                clean = capture(model, pair.clean_ids, check_stop)
                corrupted = capture(model, pair.corrupted_ids, check_stop)
                _finite(clean.logits, corrupted.logits)
                judged = judge_pair(pair, clean.logits, corrupted.logits, tokeniser)
            checks = judged.checks if judged is not None else pair.checks
            entry["failed"] = [check.name for check in checks if check.outcome == "failed"]
            if judged is None or not judged.usable:
                pairs.append({**entry, "usable": False, "gap": None if judged is None else judged.gap})
                done += per_pair  # a refused pair's runs are not run
                continue
            a, b = judged.answers
            good, bad = judged.margins

            def shares(rows):
                logits = patched_logits(model, pair.corrupted_ids, clean, rows, check_stop)
                _finite(logits)
                return [restored_share(m, clean=good, corrupted=bad) for m in margins(logits, a, b)]

            resid_rows = []
            for layer in range(c.n_layer + 1):
                check_stop()
                resid_rows.append(shares([[Patch("resid", layer, (p,))] for p in everywhere]))
                done += T
                self._progress(done, total, "written pairs")
            head_rows = []
            for layer in range(c.n_layer):
                check_stop()
                head_rows.append(shares([[Patch("head", layer, everywhere, h)] for h in range(c.n_head)]))
                done += c.n_head
                self._progress(done, total, "written pairs")
            resid.append(resid_rows)
            heads.append(head_rows)
            pairs.append({**entry, "usable": True, "gap": judged.gap})

        def spread(values, rows, columns, kind):
            found = {"kind": kind, "rows": rows, "columns": columns}
            if len(values) < MIN_USABLE_PAIRS:
                return {**found, "mean": None, "p10": None, "p90": None}
            stacked = torch.tensor(values, dtype=torch.float64)  # (pairs, rows, columns)
            return {**found, "mean": stacked.mean(0).tolist(), "p10": torch.quantile(stacked, 0.1, dim=0).tolist(),
                    "p90": torch.quantile(stacked, 0.9, dim=0).tolist()}

        labels = copying.position_labels()
        blocks = [f"block {layer}" for layer in range(c.n_layer)]
        usable = sum(pair["usable"] for pair in pairs)
        steps = 2 * copying.PROBE_STEPS  # the probe at every site, then its control, trained together
        self._progress(0, steps, "probe")
        probe = copying.probe_map(model, plan.letters, check_stop,
                                  progress=lambda finished: self._progress(finished, steps, "probe"))
        return {"average": {"seed": copying.AVERAGE_SEED, "pairs": len(pairs), "usable": usable,
                            "min_usable": MIN_USABLE_PAIRS, "written": pairs, "position_labels": labels,
                            "resid": spread(resid, ["after embeddings"] + [f"after {name}" for name in blocks],
                                            labels, "resid"),
                            "heads": spread(heads, blocks, [f"head {h}" for h in range(c.n_head)], "heads")},
                "probe": {**probe, "position_labels": labels,
                          "rows": ["after embeddings"] + [f"after {name}" for name in blocks]}}

    def finish(self, arms: tuple[dict, ...]) -> bytes:
        arm, = arms
        raw = json.dumps(arm, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > MAX_REPLY_BYTES:
            raise _problem("intervention_reply_limit", "The result is larger than the 1 MiB reply limit.",
                           "Use a shorter pair or a smaller saved model.")
        return raw


def require_told_apart(judged: JudgedPair) -> None:
    """Refuse to draw any map for a pair the checks refused, however it got here."""
    if not judged.usable or judged.gap is None or not judged.gap >= TOLD_APART:
        raise ValueError("No map is drawn for a pair the model does not tell apart.")


def reverse_patch(model: GPT, clean_ids, corrupted: Activations, cells, judged: JudgedPair,
                  check_stop: Callable[[], None]) -> list[dict]:
    """The other direction, for chosen residual cells: the clean run with the corrupted
    run's vector at (layer, position). `moved` is how far that moves the clean margin,
    as a share of the gap: (margin(patched clean) - margin(clean)) / gap."""
    require_told_apart(judged)
    if not cells:
        return []
    a, b = judged.answers
    good, _ = judged.margins
    rows = [[Patch("resid", layer, (position,))] for layer, position in cells]
    check_stop()
    raw = margins(patched_logits(model, clean_ids, corrupted, rows, check_stop), a, b)
    return [{"layer": layer, "position": position, "margin": m, "moved": (m - good) / judged.gap}
            for (layer, position), m in zip(cells, raw)]


def ablations(model: GPT, clean_ids, answers: tuple[int, int], check_stop: Callable[[], None]) -> list[dict]:
    """The clean run's margin with each head switched off by the lab's own `Edits`
    (zero and mean over the prompt's own positions), as Explore does."""
    a, b = answers
    c = model.config
    found = []
    with torch.inference_mode():
        for layer in range(c.n_layer):
            for head in range(c.n_head):
                entry = {"layer": layer, "head": head}
                for mode in ("zero", "mean"):
                    check_stop()
                    edits = Edits({"components": [{"kind": "head", "layer": layer, "head": head}], "mode": mode}, c)
                    logits, _ = model(torch.tensor([list(clean_ids)]), edits=edits)
                    _finite(logits)
                    entry[mode] = margin(logits[0, -1], a, b)
                found.append(entry)
    return found


def _finite(*tensors: torch.Tensor) -> None:
    if not all(bool(t.isfinite().all()) for t in tensors):
        raise LabError("intervention_nonfinite", "The saved model produced a non-finite score for this pair.",
                       "Choose another saved step or another pair.", status=409)


def _parameters(config: GPTConfig, vocab_size: int) -> int:
    with torch.device("meta"):
        return GPT(replace(config, vocab_size=vocab_size)).parameter_count()


def _per_token(config: GPTConfig) -> int:
    """Numbers each vocabulary entry adds: its embedding row, and its scoring row when untied."""
    return _parameters(config, 3) - _parameters(config, 2)


def _shape(config: GPTConfig) -> str:
    return (f"{config.n_layer} layers {config.n_embd} wide with {'tied' if config.tie_weights else 'untied'} "
            "embeddings")


def too_large_for_weights(config: GPTConfig) -> LabError | None:
    """Why no step of a run of this shape can be read (weights over `MAX_MODEL_BYTES`), or None.

    Worked out from the shape alone, before the saved-state slot is taken, so the refusal
    can say what would fit; the reader refuses the same models with a shorter message.
    """
    count = _parameters(config, config.vocab_size)
    if 4 * count <= checkpoint.MAX_MODEL_BYTES:
        return None
    per = _per_token(config)
    fits = max(0, config.vocab_size - -(-(4 * count - checkpoint.MAX_MODEL_BYTES) // (4 * per)))
    return _problem(
        "intervention_model_too_large",
        f"This model has {count:,} weights, {4 * count / MIB:.1f} MiB as 32-bit numbers. The lab's saved-model "
        f"reader takes at most {checkpoint.MAX_MODEL_BYTES // MIB} MiB of weights, so no step of this run can be "
        f"read here. With {_shape(config)}, a vocabulary of up to {fits:,} tokens fits; this one has "
        f"{config.vocab_size:,}.", "Train a run with a smaller vocabulary or a smaller preset, then patch one of "
        "its steps.")


def too_large_for_archive(config: GPTConfig | None, file_bytes: int, limit: int = MAX_ARCHIVE_BYTES) -> LabError:
    """The lesson's words for a saved file over its archive limit: a full checkpoint holds
    the optimiser's two running averages of every weight beside the weights."""
    words = (f"This saved step's file is {file_bytes / MIB:.2f} MiB; this lesson reads files of at most "
             f"{limit // MIB} MiB. A full checkpoint holds the optimiser's two running averages of every weight "
             "beside the weights, so it is about three times their size.")
    if config is not None:
        weights = 4 * _parameters(config, config.vocab_size)
        # Each vocabulary entry adds its numbers three times over: weights and both averages.
        fits = config.vocab_size - -(-(file_bytes - limit) // (12 * _per_token(config)))
        words += (f" This model's weights are {weights / MIB:.1f} MiB; with {_shape(config)}, a full checkpoint "
                  f"fits with a vocabulary of about {max(fits, 0):,} tokens or fewer (this one has "
                  f"{config.vocab_size:,}).")
    return _problem("intervention_file_too_large", words,
                    "Choose a snapshot step of this run if it has one (it holds the weights only, about a third of "
                    "the size), or train with a smaller vocabulary.")


def run(data_dir, calculation: InterventionCalculation, check_stop: Callable[[], None]) -> bytes:
    """Admit to the shared saved-state slot and calculate on a disposable eval model."""
    with checkpoint.evaluation_admission() as observe:
        return run_admitted(observe, data_dir, calculation, check_stop)


def run_admitted(observe, data_dir, calculation: InterventionCalculation, check_stop: Callable[[], None]) -> bytes:
    """Calculate through an `evaluation_admission()` already held (a job's worker holds it)."""
    return observe(data_dir, calculation.sources, max_archive_bytes=MAX_ARCHIVE_BYTES,
                   prepare=calculation.prepare, materialise=materialise_eval, evaluate=calculation.evaluate,
                   finish=calculation.finish, check_stop=check_stop)
