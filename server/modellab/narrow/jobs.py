"""The narrow-model lesson's lab: a person's runs (train, stop, score) and what the page reads.

**One run at a time**, in one thread (`narrow-run`), with its own lock, on the CPU at the
server's thread count. A run trains each split and seed it names with `train.train`, its
curve holding the development cases right (held and free) every 250 updates; it does not
take the lab's model slot (`training/worker.py` and `training/auxiliary.py` are not
called), so a Train run alongside is neither refused nor held back: it is recorded in the
run's conditions. Each split and seed is saved when it finishes; **Stop** ends between
updates and the seed in flight is kept as stopped with its curve, not resumed (the
distillation lesson's decision 13). A run that a stopped lab left queued or training reads
`left_running`, "ended by a restart", at the next start. When every seed has finished,
every arm is scored on the development cases (`dev.json`).

**Reading the authored test** (`score` with part `test`): only for a complete run on the
built-in sample, only through `evaluate.authored_for_scoring` (refused while no frozen
configuration exists), and once: a second read needs a written reason, kept beside the
first in the run's `test_reads.json`. Before any figure is made, one look at each case read
(the 350 authored items and every completion case) is counted in the lab-wide ledger
(`evaluation/looks.py`); a ledger that cannot be written refuses the read. The run keeps
counts only (`test.json`).

**Limits** (the design's, measured in phase 2): the built-in sample's word list (at most
`MAX_WORDS` distinct words); at most `train.MAX_STEPS` updates; at most 3 seeds; at most
`MAX_RUNS` runs kept; `train.MAX_SECONDS` a seed.
"""

import json
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime

import torch

from modellab.errors import LabError
from modellab.evaluation.looks import LookLedger, key

from . import answer, authored, evaluate, examples, experiment, reference, scoring, slips, train
from .store import DEV, MAX_DEV_BYTES, MAX_TEST_BYTES, MAX_TEST_READS_BYTES, TEST, TEST_READS, VERSION, RunStore, new_id
from .words import MAX_LETTERS, sample, split

THREAD = "narrow-run"
MAX_RUNS = 20
MAX_SEEDS = 3
MAX_WORDS = 20_000
MAX_TYPED = 32
FIRST_ROWS = 12
RUNNING = ("queued", "training", "stopping")
FORMS = ("s", "es", "ed", "ing", "er", "ly")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _refused(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


def other_forms(word: str, listed_words) -> list[str]:
    """Listed words that are another form of `word` (it with an ending, or a final y as ies or ied)."""
    found = {word + ending for ending in FORMS}
    if word.endswith("y"):
        found |= {word[:-1] + "ies", word[:-1] + "ied"}
    if word.endswith("e"):
        found |= {word[:-1] + "ing", word + "d"}
    return sorted(found & set(listed_words))


def shown_removals(known: examples.Lines, development: set[str]) -> dict:
    """The known-words split's removals as the page may show them: every count, but a pair (the removed or kept
    slip and the slip it was near) only when the slip it was near is a development slip. A pair near an authored
    slip would show that slip, or a slip one edit from it, before the one read: it is counted and never shown."""
    removals = [{"reason": removal["reason"], "count": removal["count"],
                 "pairs": [pair for pair in removal.get("pairs", []) if pair["protected"] in development]}
                for removal in known.removals]
    return {"removals": removals, "closest": [pair for pair in known.closest if pair["protected"] in development]}


def case_key(text: str, task: str = "correct"):
    """A case's identity in the lab-wide look count: `"correct: " + query` or `"complete: " + prefix`."""
    return key({"question": f"{task}: {text}"})


class NarrowLab:
    """The lesson's runs and its reads of the authored test, for one data folder."""

    def __init__(self, data_dir, *, load: Callable[[], dict] = experiment.machine_load,
                 others: Callable[[], list[str]] = lambda: [], items: Callable[[], list[dict]] | None = None,
                 completion_words: Callable[[], tuple] | None = None,
                 seed_seconds: float = train.MAX_SECONDS, clock: Callable[[], float] = time.monotonic):
        self.data_dir = data_dir
        self.store = RunStore(data_dir)
        self.looks = LookLedger(data_dir)
        self.load = load
        self.others = others
        self.items = items or evaluate.authored_for_scoring
        # The words whose prefixes the read scores for completion: the test words. A test that
        # gives stand-in items gives stand-in words too, so no test scores the test words.
        self.completion_words = completion_words or (lambda: self.split().test)
        self.seed_seconds = seed_seconds
        self.clock = clock
        self._lock = threading.Lock()
        self._held = threading.RLock()  # held while a deletion checks and removes
        self._running: dict | None = None
        self._progress: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._cache: dict = {}
        # The prompted local model, on the development slips only (phase 5); its own lock and thread.
        self.reference = reference.Reference(self)
        self.recover()

    # ---- what the sample gives, made once ----

    def listed(self):
        return sample()

    def split(self):
        if "split" not in self._cache:
            self._cache["split"] = examples.split(self.listed())
        return self._cache["split"]

    def cases(self):
        if "cases" not in self._cache:
            self._cache["cases"] = examples.development_cases(self.listed(), self.split())
        return self._cache["cases"]

    def reference_cases(self) -> list:
        """The development cases the prompted reference arm may be sent: the development cases themselves, which
        hold no word of any query the read scores (`examples.development_cases` leaves those out where the cases
        are made), so no authored slip reaches Ollama."""
        return self.cases()

    def protected(self) -> list[str]:
        """The slips the known-words split keeps out: every authored slip and every development slip made, the 3
        taken out of the development cases on 29 December 2026 included, so the lines are the ones the models were
        trained on (`amendment.json`)."""
        made = examples.development_cases(self.listed(), self.split(), withheld=())
        return [*authored.protected_slips(), *(case.slip for case in made)]

    def lines(self, split_name: str, *, before: bool = False) -> examples.Lines:
        """A split's training lines as a run trains on them now, which leave out every word of a held-out query
        (lab-jr5); `before` gives the lines of 28 December 2026, which the recorded runs were trained on."""
        name = f"lines-{split_name}" + ("-before" if before else "")
        if name not in self._cache:
            protected = self.protected() if split_name == "known" else ()
            self._cache[name] = examples.training_lines(self.listed(), self.split(), split_name, protected=protected,
                                                        withheld=() if before else None)
        return self._cache[name]

    def lines_of(self, record: dict, split_name: str) -> examples.Lines:
        """The lines a run was trained on, by the SHA-256 its record names: the lines of 28 December 2026 for a run
        trained before 29 December 2026, so its counted arms and completer are its own; otherwise today's."""
        named = ((record.get("lines") or {}).get(split_name) or {}).get("sha256")
        if named is not None and named != self.lines(split_name).sha256():
            before = self.lines(split_name, before=True)
            if before.sha256() == named:
                return before
        return self.lines(split_name)

    # ---- state ----

    def recover(self) -> None:
        for run_id in self.store.ids():
            try:
                record = self.store.record(run_id)
            except LabError:
                continue
            if record["state"] in RUNNING:
                record["state"] = "left_running"
                record["error"] = {"code": "narrow_restart", "message": "Ended by a restart: the lab stopped while "
                                   "this run was training. The seeds finished are kept.",
                                   "hint": "Start a new run to train the rest."}
                try:
                    self.store.write_record(record)
                except (OSError, ValueError, LabError):
                    pass

    def busy(self) -> str | None:
        with self._lock:
            if self._running is None:
                return None
            return "A narrow-model run is training" if self._running["kind"] == "training" \
                else "A narrow-model run is being scored"

    def working_on(self, run_id: str) -> str | None:
        with self._lock:
            if self._running is not None and self._running["id"] == run_id:
                return "This run is training" if self._running["kind"] == "training" else "This run is being scored"
        return None

    @contextmanager
    def holding(self):
        """Held by a deletion while it checks and removes; no run starts meanwhile."""
        with self._held:
            yield

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join()
        self.reference.shutdown()

    def reset(self) -> None:
        self._cache.pop("baselines", None)
        self.reference.reset()

    # ---- the overview ----

    def look_summary(self) -> dict:
        """The lab-wide looks at the authored test's cases (and the completion cases), or the server's words."""
        try:
            keys = [case_key(query) for query in authored.queries()]
            completion = [case_key(case["prefix"], "complete") for case in
                          scoring.completion_cases(self.split().test)]
            return {"readable": True, "authored": self.looks.summary(keys), "completion": self.looks.summary(completion)}
        except LabError as error:
            return {"readable": False, "error": {"code": error.code, "message": error.message, "hint": error.hint}}

    def overview(self) -> dict:
        listed = self.listed()
        chosen = self.split()
        new = self.lines("new")
        lines_new = Counter(new.kinds)
        tested = set(chosen.test)
        trained_words = [word for word in listed.counts if word not in tested and word not in set(chosen.dev)]
        forms = {word: other_forms(word, trained_words) for word in chosen.test}
        rows = []
        for text, kind in zip(new.lines, new.kinds):
            if kind in slips.KINDS and len(rows) < FIRST_ROWS:
                typed, word = examples.parse(text)
                rows.append({"word": word, "kind": kind, "slip": typed, "line": text})
        frozen = evaluate.frozen()
        try:
            known = self.lines("known")
            known_part = {"lines": len(known.lines), "kinds": dict(Counter(known.kinds)),
                          **shown_removals(known, {case.slip for case in self.cases()}), "sha256": known.sha256(),
                          "withheld": dict(known.withheld)}
        except (OSError, ValueError, KeyError) as error:
            known_part = {"error": str(error)}
        with self._lock:
            running = dict(self._running) if self._running else None
        return {
            "word_list": {"source": "sample", "passages": listed.passages, "words": len(listed.counts),
                          "offerable": len(listed.offerable), "rare": len(listed.rare), "sha256": listed.sha256()},
            "split": {"test": len(chosen.test), "dev": len(chosen.dev), "train": len(chosen.train),
                      "sha256": examples.split_sha256(chosen), "pinned": list(examples.PINNED),
                      "test_words_with_another_form_in_training": sum(1 for found in forms.values() if found)},
            "kinds": [{"kind": kind, "name": slips.NAMES[kind], "lines": lines_new.get(kind, 0),
                       "dropped": new.dropped.get(kind, 0)} for kind in slips.KINDS],
            "lines": {"new": {"lines": len(new.lines), "kinds": dict(lines_new), "sha256": new.sha256(),
                              "withheld": dict(new.withheld)},
                      "known": known_part},
            "first_rows": rows,
            "dev_cases": len(self.cases()),
            "candidates": list(experiment.CANDIDATES), "choosing_rule": experiment.CHOOSING_RULE,
            "frozen": frozen,
            "authored": authored.summary(),
            "looks": self.look_summary(),
            "limits": {"max_steps": train.MAX_STEPS, "max_seeds": MAX_SEEDS, "max_runs": MAX_RUNS,
                       "seed_seconds": self.seed_seconds, "max_words": MAX_WORDS, "max_typed": MAX_TYPED,
                       "weights_bytes": 428_032},
            "busy": running,
        }

    def baselines(self) -> dict:
        """The rule and the counted model (new-words split) on the development cases, with each case's offers."""
        if "baselines" not in self._cache:
            arms = scoring.Arms(self.listed(), {"new": self.lines("new").lines}, {})
            scored = scoring.development_scores(arms, self.cases())
            self._cache["baselines"] = {
                "cases": [{"id": case.id, "slip": case.slip, "word": case.word, "kind": case.kind,
                           "offers": {name: scored[name]["offers"][case.id] for name in scored}}
                          for case in self.cases()],
                "arms": {name: scored[name]["rate"] for name in scored},
                "by_kind": {name: evaluate.by_kind(self.cases(), scored[name]["outcomes"]) for name in scored},
            }
        return self._cache["baselines"]

    # ---- runs ----

    def runs(self) -> list[dict]:
        found = []
        for record in self.store.records():
            if record.get("damaged"):
                found.append(record)
                continue
            found.append({key_: record.get(key_) for key_ in ("id", "created", "candidate", "state", "seeds",
                                                                "splits", "error")}
                         | {"trained": sorted(record["trained"]), "test_reads": len(self._reads(record["id"])),
                            "lines_from": self.lines_from(record)})
        return found

    def lines_from(self, record: dict) -> str | None:
        """Which training lines a run was trained on, by the SHA-256 its record names: "now" (every word of a
        held-out query left out, lab-jr5), "before" (the lines of 28 December 2026), "other", or None when the record
        names none."""
        named = record.get("lines") or {}
        found = set()
        for split_name, entry in named.items():
            sha = (entry or {}).get("sha256") if isinstance(entry, dict) else None
            if split_name not in examples.SPLITS or sha is None:
                continue
            if sha == self.lines(split_name).sha256():
                found.add("now")
            elif sha == self.lines(split_name, before=True).sha256():
                found.add("before")
            else:
                found.add("other")
        if not found:
            return None
        return found.pop() if len(found) == 1 else "other"

    def get(self, run_id: str) -> dict:
        record = self.store.record(run_id)
        with self._lock:
            progress = dict(self._progress or {}) if self._running and self._running["id"] == run_id else None
        return {**record, "progress": progress, "lines_from": self.lines_from(record),
                "dev": self.store.read_json(run_id, DEV, MAX_DEV_BYTES),
                "test": self.store.read_json(run_id, TEST, MAX_TEST_BYTES), "test_reads": self._reads(run_id)}

    def start(self, body: dict) -> dict:
        frozen = evaluate.frozen()
        default = (frozen or {}).get("candidate", {}).get("name") or experiment.CANDIDATES[0]["name"]
        name = body.get("candidate") or default
        candidate = next((c for c in experiment.CANDIDATES if c["name"] == name), None)
        if candidate is None:
            raise _refused("narrow_run_refused", f"There is no candidate setting {name!r}.",
                           f"Choose one of {', '.join(c['name'] for c in experiment.CANDIDATES)}.", 422)
        seeds = body.get("seeds", MAX_SEEDS)
        if not isinstance(seeds, int) or isinstance(seeds, bool) or not 1 <= seeds <= MAX_SEEDS:
            raise _refused("narrow_run_refused", f"Seeds must be a whole number from 1 to {MAX_SEEDS}.",
                           "Choose fewer seeds.", 422)
        splits = body.get("splits", list(examples.SPLITS))
        if not isinstance(splits, list) or not splits or any(s not in examples.SPLITS for s in splits) \
                or len(set(splits)) != len(splits):
            raise _refused("narrow_run_refused", "The splits are new words, known words, or both.",
                           "Choose new, known or both.", 422)
        steps = body.get("steps")
        if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool)
                                  or not 1 <= steps <= train.MAX_STEPS):
            raise _refused("narrow_run_refused", f"Updates must be a whole number from 1 to {train.MAX_STEPS:,}.",
                           "Choose fewer updates.", 422)
        settings = experiment.candidate_settings(candidate)
        if steps is not None:
            settings["steps"] = steps
        with self._held:
            self._check_can_start()
            if len(self.store.ids()) >= MAX_RUNS:
                raise _refused("narrow_runs_full", f"The lab keeps at most {MAX_RUNS} narrow-model runs.",
                               "Delete a run in Storage first.")
            listed = self.listed()
            if len(listed.counts) > MAX_WORDS:
                raise _refused("narrow_words_full", f"The word list holds more than {MAX_WORDS:,} words.",
                               "Use a smaller word list.", 422)
            ordered = [s for s in examples.SPLITS if s in splits]
            lines = {s: self.lines(s) for s in ordered}
            record = {"v": VERSION, "id": new_id(), "created": _now(), "candidate": candidate["name"],
                      "steps_changed": steps is not None and steps != candidate["steps"], "settings": settings,
                      "seeds": list(range(seeds)), "splits": ordered,
                      "word_list": {"source": "sample", "sha256": listed.sha256()},
                      "split_sha256": examples.split_sha256(self.split()),
                      "lines": {s: {"n": len(lines[s].lines), "sha256": lines[s].sha256()} for s in ordered},
                      "state": "queued", "error": None, "trained": {}, "stopped": {},
                      "conditions": {"threads": torch.get_num_threads(), "load_start": self.load(),
                                     "others": list(self.others()), "load_end": None},
                      "started": _now(), "ended": None}
            return self._launch(record)

    def _check_can_start(self) -> None:
        if self._closed:
            raise _refused("narrow_closed", "The lab is stopping, so no run can start.", "Start the lab again.", 503)
        with self._lock:
            if self._running is not None:
                raise _refused("narrow_busy", "A narrow-model run is going, and the lesson trains one at a time.",
                               "Wait for it to finish, or stop it, then try again.")

    def _launch(self, record: dict) -> dict:
        with self._lock:
            self.store.write_record(record)
            self._running = {"id": record["id"], "kind": "training"}
            self._progress = {"state": "queued", "done": 0, "of": len(record["seeds"]) * len(record["splits"])}
            self._stop.clear()
            reply = {**json.loads(json.dumps(record)), "progress": dict(self._progress)}
            self._thread = threading.Thread(target=self._train, args=(record,), name=THREAD, daemon=True)
            self._thread.start()
        return reply

    def stop(self, run_id: str) -> dict:
        with self._lock:
            if self._running is not None and self._running["id"] == run_id and self._running["kind"] == "training":
                self._progress = {**(self._progress or {}), "state": "stopping"}
                self._stop.set()
        return self.get(run_id)

    def _update(self, **fields) -> None:
        with self._lock:
            self._progress = {**(self._progress or {}), **fields}

    def _train(self, record: dict) -> None:
        state, error = "complete", None
        try:
            record["state"] = "training"
            self.store.write_record(record)
            self._update(state="training")
            cases = self.cases()
            allowed = answer.Allowed(self.listed().offerable)
            check = experiment.dev_check(cases, allowed)

            def check_stop():
                if self._stop.is_set():
                    raise train.Stopped()

            for split_name in record["splits"]:
                lines = self.lines_of(record, split_name).lines
                for seed in record["seeds"]:
                    name = f"{split_name}-{seed}"
                    self._update(split=split_name, seed=seed, step=0, steps=record["settings"]["steps"], curve=[])
                    before = self.load()
                    trained = train.train(lines, seed, record["settings"], check=check, check_stop=check_stop,
                                          max_seconds=self.seed_seconds,
                                          progress=lambda step, curve: self._update(step=step, curve=list(curve)))
                    entry = {key_: value for key_, value in trained.record().items() if key_ != "settings"}
                    entry.update(load_before=before, load_after=self.load(), finished=_now(),
                                 peak_memory_bytes=experiment.peak_memory_bytes())
                    if trained.ended != "complete":
                        record["stopped"][name] = entry
                        self.store.write_record(record)
                        state = "stopped"
                        if trained.ended == "time limit":
                            error = {"code": "narrow_time_limit", "message": "A seed reached its time limit and "
                                     "stopped; the seeds finished are kept.", "hint": "Start a new run."}
                        raise _Ended()
                    entry["weights_bytes"] = self.store.write_weights(record["id"], split_name, seed, trained.model)
                    record["trained"][name] = entry
                    self.store.write_record(record)
                    self._update(done=len(record["trained"]))
            self._update(state="scoring development")
            self.store.write_json(record["id"], DEV, self._dev(record), MAX_DEV_BYTES)
        except _Ended:
            pass
        except LabError as failure:
            state, error = "failed", {"code": failure.code, "message": failure.message, "hint": failure.hint}
        except Exception:  # noqa: BLE001 - a job never leaves its record training, nor the lab busy
            state, error = "failed", {"code": "narrow_failed", "message": "The run stopped on an error; the seeds "
                                      "finished are kept.", "hint": "Start a new run."}
        finally:
            record.update(state=state, error=error, ended=_now())
            record["conditions"]["load_end"] = self.load()
            try:
                self.store.write_record(record)
            except (OSError, ValueError, LabError):
                pass
            with self._lock:
                self._running = None
                self._progress = None

    # ---- the arms of a run ----

    def _models(self, record: dict) -> dict:
        models = {}
        for name in record["trained"]:
            split_name, seed = name.rsplit("-", 1)
            weights = self.store.read_weights(record["id"], split_name, int(seed))
            if weights is None:
                raise _refused("narrow_weights", f"The weights of {name} cannot be read.", "Start a new run.")
            model = train.make_model(record["settings"], int(seed))
            model.load_state_dict(weights)
            model.eval()
            models[(split_name, int(seed))] = model
        return models

    def _arms(self, record: dict) -> scoring.Arms:
        return scoring.Arms(self.listed(), {s: self.lines_of(record, s).lines for s in record["splits"]},
                            self._models(record))

    def _dev(self, record: dict) -> dict:
        arms = self._arms(record)
        scored = scoring.development_scores(arms, self.cases())
        return {"arms": {name: scored[name]["rate"] for name in scored},
                "by_kind": {name: evaluate.by_kind(self.cases(), scored[name]["outcomes"]) for name in scored},
                "cases": [{"id": case.id, "slip": case.slip, "word": case.word, "kind": case.kind,
                           "offers": {name: scored[name]["offers"][case.id] for name in scored}}
                          for case in self.cases()],
                "rights": {name: scored[name]["rate"]["k"] for name in scored}}

    # ---- scoring ----

    def _reads(self, run_id: str) -> list[dict]:
        raw = self.store.read_raw(run_id, TEST_READS, MAX_TEST_READS_BYTES)
        if raw is None:
            return []
        try:
            return json.loads(raw)["reads"]
        except (ValueError, KeyError, TypeError):
            return []

    def score(self, run_id: str, body: dict) -> dict:
        part = body.get("part")
        if part not in ("dev", "test"):
            raise _refused("narrow_score_refused", "Score the development cases (dev) or the authored test (test).",
                           "Choose dev or test.", 422)
        with self._held:
            self._check_can_start()
            record = self.store.record(run_id)
            if record["state"] != "complete":
                raise _refused("narrow_not_complete", "Only a run whose every seed finished can be scored.",
                               "Wait for it to finish, or start a new run.")
            with self._lock:
                self._running = {"id": run_id, "kind": "scoring"}
            try:
                if part == "dev":
                    dev = self._dev(record)
                    self.store.write_json(run_id, DEV, dev, MAX_DEV_BYTES)
                    return self.get(run_id)
                self.read_test(record, body.get("reason"))
                return self.get(run_id)
            finally:
                with self._lock:
                    self._running = None

    def read_test(self, record: dict, reason, *, keep_items: bool = False) -> dict:
        """Read the authored test once for a complete run; the run keeps counts only, and the result is returned
        (with each item's offers by every arm only when `keep_items`, for the lesson's committed record)."""
        run_id = record["id"]
        reads = self._reads(run_id)
        reason = reason.strip() if isinstance(reason, str) else ""
        if reads and not reason:
            raise _refused("narrow_second_read", "This run has read the authored test once already; a second read "
                           "needs a written reason, which is kept beside the first.", "Write why you read it again.")
        if set(record["splits"]) != set(examples.SPLITS) or record["seeds"] != [0, 1, 2]:
            raise _refused("narrow_run_partial", "The authored test is read by a run of both splits at seeds 0, 1 "
                           "and 2, as the pass rule needs.", "Start a run of both splits and three seeds.")
        if evaluate.frozen() is None:  # the gate holds whatever gives the items
            raise evaluate.not_frozen()
        items = self.items()  # `authored_for_scoring` checks the frozen configuration again, and the file's hash
        cases = scoring.completion_cases(self.completion_words())
        keys = [case_key(item["query"]) for item in items] + [case_key(case["prefix"], "complete") for case in cases]
        before = self.looks.summary(keys)
        self.looks.record(keys)  # counted before any figure is made; refused when it cannot be written
        entry = {"at": _now(), "frozen_sha256": experiment.configuration_sha256(evaluate.frozen() or {}),
                 "cases": len(keys)}
        if reason:
            entry["reason"] = reason
        raw = (json.dumps({"about": "Each time this run read the narrow lesson's authored test.",
                           "reads": [*reads, entry]}, indent=1) + "\n").encode("utf-8")
        self.store.write_raw(run_id, TEST_READS, raw, MAX_TEST_READS_BYTES)
        dev = self.store.read_json(run_id, DEV, MAX_DEV_BYTES) or self._dev(record)
        arms = self._arms(record)
        devs = {name: {"rate": {"k": k}} for name, k in dev["rights"].items()}
        result = scoring.test_scores(arms, items, devs)
        per_item = result.pop("per_item")
        result["completion"] = scoring.completion(self.listed(), self.completion_words(),
                                                  scoring.completer_for(self.lines_of(record, "new").lines,
                                                                        self.listed()))
        result["outpost_slips"] = scoring.outpost_slips(arms)
        result["looks_before"] = before
        result["looks_after"] = self.looks.summary(keys)
        result["read"] = len(reads) + 1
        result["timing"] = scoring.timing(arms, self.cases(), ("new", 0), self.load)
        self.store.write_json(run_id, TEST, result, MAX_TEST_BYTES)
        return {**result, "per_item": per_item} if keep_items else result

    def answer(self, run_id: str, word) -> dict:
        """Each arm's offer for one typed word (development use; nothing is kept)."""
        if not isinstance(word, str) or not 0 < len(word) <= MAX_TYPED:
            raise _refused("narrow_answer_refused", f"Type one word of 1 to {MAX_TYPED} characters.",
                           "Type a shorter word.", 422)
        typed = split(word)
        if len(typed) != 1 or len(typed[0]) > MAX_LETTERS:
            raise _refused("narrow_answer_refused", "Type one word of letters.", "Type one word.", 422)
        record = self.store.record(run_id)
        if not record["trained"]:
            raise _refused("narrow_not_complete", "This run has no finished seed to answer with.",
                           "Wait for a seed to finish.")
        arms = self._arms(record)
        listed = self.listed()
        triggers = listed.triggers(typed[0])
        if triggers:
            arms.prepare([typed[0]])
        held = {}
        if triggers:
            for (split_name, seed), model in arms.models.items():
                held[f"held-{split_name}-{seed}"] = answer.held(model, [typed[0]], arms.allowed)[typed[0]]
        return {"word": typed[0], "triggers": triggers, "count": listed.count(typed[0]),
                "offers": {name: arms.cache[name][typed[0]] if triggers else None for name in arms.names()},
                "beams": held}


class _Ended(Exception):
    pass


