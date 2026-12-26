"""The Classic models screen's work: one cancellable job at a time, nothing saved.

A fit reads a saved N-gram model's original training and held-back IDs (rechecked
against its fingerprints, exactly as Score N-gram does), builds the table, fits the
three classic models and scores them, the count model and optionally a saved GPT on
the same held-back positions. Clustering reads a saved GPT's embedding rows. Results
live only in the finished job; nothing is written to the lab's data folder.
"""

import statistics
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from modellab.catalogue import owner as catalogue_owner
from modellab.classic import boosting, kmeans, linear, logistic, scoring, table, tree
from modellab.datasets import encoded
from modellab.errors import LabError
from modellab.ngram import store as ngram_store
from modellab.ngram.core import FitCancelled
from modellab.ngram.evaluation import TARGETS, evaluation_batches, load_reference, verified_inputs
from modellab.ngram.service import Job

# Training rows are the first positions of the training split, up to this many. The
# exact split search sorts each column once per box; past this the fit takes longer
# than a lesson should wait on one CPU thread, and the extra rows change little.
MAX_TRAIN_ROWS = 50_000
TREE_DEPTHS = range(1, tree.MAX_DEPTH + 1)
MAX_CLUSTER_ROWS = 8192
CLUSTER_KS = range(2, kmeans.MAX_K + 1)
# The k a person chooses to look at: the chart palette has eight series colours, and a
# cluster's colour must not be reused for another (DESIGN.md, "Colour by job").
MAX_CHOSEN_K = 8
CLUSTER_PIECES = 24
# Fewer saved runs than this cannot support a fit with three unknowns *and* a few
# runs held back to test it on.
MIN_TIMING_RUNS = 8
HOLD_EVERY = 4


def _busy():
    return LabError("classic_busy", "Another Classic models operation is active.",
                    "Wait for it to finish, or stop it and try again.", 409)


class ClassicService:
    """One background job at a time, its progress, its result and a way to stop it."""

    def __init__(self, data_dir):
        """Serve the lab in `data_dir`; nothing runs until a job is started."""
        self.data_dir = Path(data_dir)
        self._host = catalogue_owner.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.closed = False

    def busy(self) -> bool:
        """True while a job is running."""
        with self.lock:
            return self.worker is not None

    def start(self, stage, work) -> str:
        """Start `work(job)` in a thread and return the job's ID; refuse a second at once."""
        with self.lock:
            if self.closed or self.worker is not None:
                raise _busy()
            job = Job(self.lock, stage, None)
            thread = threading.Thread(target=self._run, args=(job, work), name="classic-" + stage, daemon=True)
            self.job, self.worker = job, thread
            try:
                catalogue_owner.start_thread(thread, host=self._host or catalogue_owner.current())
            except BaseException:
                self.job = self.worker = None
                raise
            return job.id

    def _run(self, job, work):
        outcome, error = "completed", None
        try:
            work(job)
            if not job.completed:
                raise RuntimeError("No result was produced.")
        except (FitCancelled, encoded.EncodeStopped):
            outcome = "cancelled"
        except Exception as exc:
            outcome = "failed"
            error = ({"code": exc.code, "message": exc.message, "hint": exc.hint} if isinstance(exc, LabError)
                     else {"code": "classic_failed", "message": f"The operation failed ({exc}).",
                           "hint": "Check the selected saved model and try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic() - job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id, *, cancel=False) -> dict:
        """The job's state, progress and (when finished) its result; optionally ask it to stop."""
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("classic_job_not_found", "This Classic models job is unavailable.",
                               "Only the most recent operation is kept. Run it again.", 404)
            if cancel and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            return {"elapsed_seconds": time.monotonic() - job.started, **job.status}

    def reset(self):
        """Forget the last job (after the data folder was reset)."""
        with self.lock:
            self.job = None

    def shutdown(self):
        """Stop a running job and wait for its thread."""
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()

    def fit(self, body: dict) -> str:
        """Start a fit of all three models on a saved count model's inputs."""
        return self.start("opening_model", lambda job: job.complete(fit_all(self.data_dir, body, job)))

    def clusters(self, body: dict) -> str:
        """Start k-means on a saved GPT step's embedding rows."""
        return self.start("opening_run", lambda job: job.complete(cluster_run(self.data_dir, body, job)))


def _pieces(tokeniser, vocab_size):
    return [tokeniser.token_text(i) for i in range(vocab_size)]


def _floats(values):
    return [float(v) for v in values]


def fit_all(data_dir, body, job) -> dict:
    """Build the table from verified IDs, fit and score every model; return everything the screen draws."""
    saved = ngram_store.read_model(data_dir, body["model_id"], check_stop=job.check_stop)
    reference = body.get("reference")
    with verified_inputs(data_dir, saved, progress=job.progress, should_stop=job.stop.is_set) as (streams, _):
        train_count = min(len(streams["train"]) - 1, MAX_TRAIN_ROWS)
        held_count = min(TARGETS, len(streams["val"]) - 1)
        train_ids = np.asarray(streams["train"].read(0, train_count + 1), dtype=np.int64)  # (N,)
        held_ids = np.asarray(streams["val"].read(0, held_count + 1), dtype=np.int64)  # (H + 1,)
        gpt = None
        if reference is not None:
            job.progress("opening_reference")
            gpt = load_reference(data_dir, saved, reference, len(streams["val"]), check_stop=job.check_stop)
        train_tokens, val_tokens = len(streams["train"]), len(streams["val"])
    pieces = _pieces(saved.tokeniser, saved.model.vocab_size)
    facts = table.piece_facts(pieces)
    job.progress("building_table")
    train = table.build_table(train_ids, facts, train_count)
    held = table.build_table(held_ids, facts, held_count)
    if train.target.min() == train.target.max():
        raise LabError("classic_one_answer", "Every training row has the same answer, so there is nothing to learn.",
                       "Choose a count model fitted on text with more than one word.", 409)

    job.progress("logistic")
    model, seconds = scoring.timed(lambda: logistic.fit_logistic(train.features, train.target))
    held_scores = model.scores(held.features)
    logistic_result = {
        "mean": _floats(model.mean), "scale": _floats(model.scale), "weights": _floats(model.weights),
        "bias": model.bias, "losses": model.losses, "fit_seconds": seconds,
        "train_log_loss": model.losses[-1], "held": scoring.score_metrics(held_scores, held.target),
        "held_scores": _floats(held_scores), "stored_numbers": 3 * len(table.FEATURES) + 1,
    }

    trees = []
    for depth in TREE_DEPTHS:
        job.check_stop()
        job.progress("tree", depth, len(TREE_DEPTHS))
        nodes, seconds = scoring.timed(lambda depth=depth: tree.fit_tree(train.features, train.target, depth))
        held_yes = tree.predict(nodes, held.features)
        train_yes = tree.predict(nodes, train.features)
        splits = sum(n.feature is not None for n in nodes)
        trees.append({
            "depth": depth, "nodes": tree.describe(nodes), "fit_seconds": seconds,
            "train_log_loss": scoring.metrics(train_yes, 1 - train_yes, train.target)["log_loss"],
            "held": scoring.metrics(held_yes, 1 - held_yes, held.target),
            "stored_numbers": 2 * splits + (len(nodes) - splits),
        })

    rounds, depth = body["boost_rounds"], body["boost_depth"]
    job.progress("boosting", 0, rounds)
    rounds_done = 0

    def stop_and_count():
        nonlocal rounds_done
        job.check_stop()
        job.progress("boosting", rounds_done, rounds)
        rounds_done += 1

    boosted, seconds = scoring.timed(lambda: boosting.fit_boosting(
        train.features, train.target, held.features, held.target, rounds=rounds, max_depth=depth,
        check_stop=stop_and_count))
    boost_scores = boosted.scores(held.features)
    boosting_result = {
        "rounds": rounds, "depth": depth, "learning_rate": boosted.learning_rate, "base_score": boosted.base_score,
        "trees": [tree.describe(nodes) for nodes in boosted.trees], "train_losses": boosted.train_losses,
        "held_losses": boosted.held_losses, "fit_seconds": seconds,
        "held": scoring.score_metrics(boost_scores, held.target), "held_scores": _floats(boost_scores),
        "stored_numbers": 1 + sum(2 * sum(n.feature is not None for n in t) + sum(n.feature is None for n in t)
                                  for t in boosted.trees),
    }

    job.progress("count_model")
    ngram_yes, ngram_no = scoring.ngram_word_start(saved.model, held_ids.tolist(), facts.starts, held_count)
    compare = {"ngram": {
        "order": saved.model.order, "history": saved.model.order - 1,
        "held": scoring.metrics(ngram_yes, ngram_no, held.target), "held_yes": _floats(ngram_yes),
        "fit_seconds": saved.metadata.get("fit_seconds"),
        "stored_numbers": saved.model.context_count + saved.model.pair_count,
    }, "gpt": None}
    if gpt is not None:
        job.progress("gpt", 0, held_count)
        config = gpt.model.config
        yes, no = scoring.gpt_word_start(gpt, held_ids.tolist(), facts.starts, check_stop=job.check_stop,
                                         batches=evaluation_batches(config, config.block_size, held_count))
        compare["gpt"] = {
            "run_id": reference["run_id"], "step": reference["step"], "history": config.block_size,
            "held": scoring.metrics(yes, no, held.target), "held_yes": _floats(yes),
            "stored_numbers": gpt.model.parameter_count(),
        }

    def row(position, ids):
        return {"previous_piece": pieces[int(ids[position - 1])],
                "piece_before_that": pieces[int(ids[position - 2])] if position >= 2 else None,
                "next_piece": pieces[int(ids[position])]}

    return {
        "model_id": saved.metadata["id"], "dataset_id": saved.input_evidence["dataset_id"],
        "dataset_name": saved.metadata.get("dataset_name"), "tokeniser_type": saved.tokeniser.type,
        "vocab_size": saved.model.vocab_size, "reference": reference,
        "features": [{"name": name, "label": table.FEATURE_LABELS[name]} for name in table.FEATURES],
        "word_start_ids": int(facts.starts.sum()),
        "table": {
            "train_tokens": train_tokens, "val_tokens": val_tokens, "train_rows": int(len(train.target)),
            "train_capped": train_tokens - 1 > MAX_TRAIN_ROWS, "max_train_rows": MAX_TRAIN_ROWS,
            "held_rows": int(len(held.target)), "train_yes": int(train.target.sum()), "held_yes": int(held.target.sum()),
            "preview": table.preview(train, train_ids, pieces),
        },
        "held_rows": [{"position": int(p), **row(int(p), held_ids), "features": _floats(f), "target": int(t)}
                      for p, f, t in zip(held.positions, held.features, held.target)],
        "baseline": scoring.share_baseline(train.target, held.target),
        "logistic": logistic_result, "trees": trees, "boosting": boosting_result, "compare": compare,
    }


def _projection(points: np.ndarray, *others: np.ndarray):
    """Principal-component 2-D coordinates for `points` and anything else in the same space.

    Centre on the average row; the two directions of widest spread come from the
    singular value decomposition. Returns (points (V, 2), [others (K, 2)], share of
    the spread the two directions hold).
    """
    mean = points.mean(axis=0)  # (C,)
    centred = points - mean  # (V, C)
    _, spreads, directions = np.linalg.svd(centred, full_matrices=False)
    axes = np.zeros((2, points.shape[1]))  # (2, C)
    found = min(2, len(directions))
    axes[:found] = directions[:found]
    for axis in axes:  # fix each axis's sign so the picture does not flip between requests
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1
    variance = spreads**2
    share = float(variance[:found].sum() / variance.sum()) if variance.sum() > 0 else 1.0
    return centred @ axes.T, [(o - mean) @ axes.T for o in others], share


def _clustered(points, pieces, k, job):
    curve = []
    for size in CLUSTER_KS:
        job.check_stop()
        if size <= len(points):
            curve.append({"k": size, "inertia": kmeans.fit_kmeans(points, size, seed=0).inertia})
    result = kmeans.fit_kmeans(points, k, seed=0)
    distance = kmeans.squared_distances(points, result.centres)  # (V, K)
    groups = []
    for j in range(k):
        members = np.flatnonzero(result.labels == j)
        nearest = members[np.argsort(distance[members, j], kind="stable")][:CLUSTER_PIECES]
        groups.append({"index": j, "size": int(len(members)),
                       "pieces": [{"id": int(i), "text": pieces[i], "distance": float(np.sqrt(distance[i, j]))}
                                  for i in nearest]})
    flat, (centres,), share = _projection(points, result.centres)
    return {"curve": curve, "k": k, "inertia": result.inertia, "iterations": result.iterations, "clusters": groups,
            "points": [{"id": i, "text": pieces[i], "x": float(x), "y": float(y), "cluster": int(c)}
                       for i, ((x, y), c) in enumerate(zip(flat, result.labels))],
            "centres": [{"x": float(x), "y": float(y)} for x, y in centres], "projection_share": share,
            "initial_ids": [int(np.flatnonzero((points == row).all(axis=1))[0]) for row in result.initial]}


def cluster_run(data_dir, body, job) -> dict:
    """k-means on a GPT step's token embedding rows, and on its step 0 rows when saved."""
    from modellab.lab import Lab

    lab = Lab(data_dir)
    run_id, step, k = body["run_id"], body["step"], body["k"]
    job.progress("opening_run")
    loaded = lab.load(run_id, step)
    rows = loaded.adapter.embedding_table().double().numpy()  # (V, C)
    if not k <= len(rows) <= MAX_CLUSTER_ROWS:
        raise LabError("classic_cluster_rows", f"This step has {len(rows):,} embedding rows; k-means here needs "
                       f"{k} to {MAX_CLUSTER_ROWS:,}.", "Choose a smaller k or a model with a smaller vocabulary.", 409)
    pieces = _pieces(loaded.tokeniser, len(rows))
    job.progress("clustering")
    trained = _clustered(rows, pieces, k, job)
    contrast = None
    if step != 0 and 0 in loaded.run.steps_available:
        job.progress("clustering_step_0")
        start = lab.load(run_id, 0).adapter.embedding_table().double().numpy()  # (V, C)
        contrast = _clustered(start, pieces, k, job)
    return {"run_id": run_id, "step": step, "rows": len(rows), "width": int(rows.shape[1]),
            "trained": trained, "untrained": contrast,
            "untrained_missing": None if contrast is not None else (
                "This is step 0 already." if step == 0 else "This run did not keep its step 0 weights.")}


def timing_runs(data_dir) -> dict:
    """Every saved GPT run's measured milliseconds per step, and a least-squares fit when there are enough."""
    from modellab.kinds import registry
    from modellab.lab import Lab
    from modellab.tokenisers.store import get_tokeniser
    from modellab.training.runs import RunStore

    gpt = registry.get("gpt")
    store = RunStore(data_dir)
    rows, skipped = [], []
    for run in sorted(Lab(data_dir).runs(), key=lambda r: r.created_at):
        if run.kind != "gpt":
            continue
        durations = [row["step_duration_s"] for row in store.read_metrics(run.id)
                     if row.get("type") == "run.step" and isinstance(row.get("step_duration_s"), (int, float))]
        if len(durations) < 5:
            skipped.append({"run_id": run.id, "reason": f"{len(durations)} timed steps; at least 5 are needed"})
            continue
        try:
            vocab = get_tokeniser(data_dir, run.config["tokeniser_id"]).vocab_size
        except (LabError, KeyError):
            skipped.append({"run_id": run.id, "reason": "its tokeniser cannot be read, so its size is unknown"})
            continue
        config = run.config
        rows.append({"run_id": run.id, "created_at": run.created_at, "steps_timed": len(durations),
                     "parameters": gpt.parameter_count(config, vocab),
                     "tokens_per_batch": config["batch_size"] * config["block_size"],
                     "device": (run.hardware_summary or {}).get("device") or config.get("device") or "unknown",
                     "ms_per_step": 1000 * statistics.median(durations)})
    devices = [r["device"] for r in rows]
    device = max(set(devices), key=lambda d: (devices.count(d), d)) if devices else None
    usable = [r for r in rows if r["device"] == device]
    result = {"runs": rows, "skipped": skipped, "device": device, "min_runs": MIN_TIMING_RUNS, "fit": None}
    if len(usable) < MIN_TIMING_RUNS:
        return result
    for i, r in enumerate(usable):
        r["held_back"] = i % HOLD_EVERY == HOLD_EVERY - 1
    fit_rows = [r for r in usable if not r["held_back"]]
    held_rows = [r for r in usable if r["held_back"]]

    def x(chosen):
        # Millions of parameters and thousands of tokens, so the weights read as
        # "milliseconds per million parameters" and "per thousand tokens".
        return np.array([[r["parameters"] / 1e6, r["tokens_per_batch"] / 1e3] for r in chosen])  # (R, 2)

    y = np.array([r["ms_per_step"] for r in fit_rows])  # (R,)
    try:
        model = linear.fit_least_squares(x(fit_rows), y)
    except np.linalg.LinAlgError:
        result["fit_refused"] = ("The runs' sizes do not vary independently (for example every run has the same "
                                 "batch), so no single straight-line fit exists.")
        return result
    for chosen in (fit_rows, held_rows):
        for r, predicted in zip(chosen, model.predict(x(chosen))):
            r["predicted_ms"] = float(predicted)
    held_y = np.array([r["ms_per_step"] for r in held_rows])
    result["fit"] = {
        "bias": model.bias, "weights": _floats(model.weights), "fit_runs": len(fit_rows), "held_runs": len(held_rows),
        "held_mean_absolute_ms": float(np.mean(np.abs(held_y - model.predict(x(held_rows))))),
        "held_mean_only_ms": float(np.mean(np.abs(held_y - y.mean()))),
    }
    return result
