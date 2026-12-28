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
raises. Phase 2 of the design adds the background job, routes and saved maps.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch

from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.checkpoint import Manifest, Source, StateRequest
from modellab.inspect.checkpoint_decode import MAX_FILE_BYTES
from modellab.inspect.model_prompt_forward import forward_macs, materialise_eval
from modellab.interventions.hooks import Activations, Patch, capture, patched_logits
from modellab.interventions.metric import flips, margin, margins, relative_difference, restored_share
from modellab.interventions.pairs import TOLD_APART, JudgedPair, TokenisedPair, judge_pair, tokenise_pair
from modellab.model.edits import Edits
from modellab.model.gpt import GPT
from modellab.tokenisers.store import ReadyTokeniser

MAX_ARCHIVE_BYTES = MAX_FILE_BYTES  # 96 MiB: the decoder's own ceiling (design review)
MAX_PATCHED_RUNS = 2_048
MAX_MACS = 400_000_000_000  # multiply-adds over the whole map, from `forward_macs`
MAX_REPLY_BYTES = 1024**2
DIFFERS = 0.05  # "differs": relative difference at least this...
DOES_NOT_MATTER = 0.05  # ...and a restored share under this in size
MAX_REVERSE_CELLS = 2

Progress = Callable[[int, int, str], None]


@dataclass(frozen=True)
class InterventionRequest:
    """One saved step, the two prompts, and the answers (None: the model chooses).

    `mode` "check" runs the two prompts only (the pair checks); "patch" draws the maps.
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


@dataclass(frozen=True)
class Plan:
    manifest: Manifest
    tokeniser: ReadyTokeniser
    pair: TokenisedPair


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

    def __init__(self, request: InterventionRequest, progress: Progress | None = None):
        if request.mode not in ("check", "patch"):
            raise ValueError("The mode is check or patch.")
        if request.reverse_cells is not None and len(request.reverse_cells) > MAX_REVERSE_CELLS:
            raise ValueError(f"At most {MAX_REVERSE_CELLS} cells take the reverse patch.")
        self.request = request
        self._progress = progress or (lambda done, total, stage: None)
        self.sources = (Source(request.run_id, StateRequest(
            step=request.step, expected_revision=request.expected_revision, confirm_private=request.confirm_private)),)

    def prepare(self, manifest: Manifest, tokeniser: ReadyTokeniser) -> Plan:
        a = manifest.architecture
        r = self.request
        pair = tokenise_pair(tokeniser.tokeniser, context=a.block_size, clean=r.clean, corrupted=r.corrupted,
                             clean_answer=r.clean_answer, corrupted_answer=r.corrupted_answer)
        if pair.usable and r.mode == "patch":
            length = len(pair.clean_ids)
            runs = _runs(manifest, length)
            if runs > MAX_PATCHED_RUNS:
                raise _problem("intervention_budget", f"This map needs {runs:,} runs. The lesson's limit is "
                               f"{MAX_PATCHED_RUNS:,}.", "Use a shorter pair or a smaller saved model.")
            work = runs * forward_macs(a, length)
            if work > MAX_MACS:
                raise _problem("intervention_budget", f"This map needs about {work:,} multiply-adds. The lesson's "
                               f"limit is {MAX_MACS:,}.", "Use a shorter pair or a smaller saved model.")
        return Plan(manifest, tokeniser, pair)

    def evaluate(self, model: GPT, plan: Plan, check_stop: Callable[[], None]) -> dict:
        started, load = time.perf_counter(), os.getloadavg()
        pair, tokeniser = plan.pair, plan.tokeniser.tokeniser
        reply: dict = {
            "source": {"run_id": plan.manifest.run_id, "step": plan.manifest.step,
                       "revision": plan.manifest.revision, "format": plan.manifest.format},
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
        if not judged.usable or self.request.mode == "check":
            return reply
        reply.update(self._maps(model, plan, clean, corrupted, judged, check_stop))
        reply["conditions"] = {"threads": torch.get_num_threads(), "load_before": load[0],
                               "load_after": os.getloadavg()[0], "seconds": time.perf_counter() - started,
                               "torch": torch.__version__}
        return reply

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


def run(data_dir, calculation: InterventionCalculation, check_stop: Callable[[], None]) -> bytes:
    """Admit to the shared saved-state slot and calculate on a disposable eval model."""
    with checkpoint.evaluation_admission() as observe:
        return observe(data_dir, calculation.sources, max_archive_bytes=MAX_ARCHIVE_BYTES,
                       prepare=calculation.prepare, materialise=materialise_eval, evaluate=calculation.evaluate,
                       finish=calculation.finish, check_stop=check_stop)
