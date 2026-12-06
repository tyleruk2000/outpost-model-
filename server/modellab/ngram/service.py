"""One expensive counting lesson operation per app, with cancellable atomic publication."""
import math
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from modellab import retention_host
from modellab.datasets import encoded, input_evidence, store as datasets
from modellab.errors import LabError
from modellab.locations import location_root, reserve_locations
from modellab.ngram import limits, store
from modellab.ngram.core import FitCancelled, fit_counts
from modellab.tokenisers.checked import read_bounded_ready

CHUNK_IDS = 32_768


def limit(message):
    return LabError("ngram_limit", message, "Choose a smaller input for the N-gram lab, then try again.", 400)


def read_lesson_tokeniser(data_dir, tokeniser_id, *, dataset_id=None):
    """Open a ready tokeniser within the lesson's raw and expanded byte limits."""
    def admit(info):
        if dataset_id is not None and info.get("dataset_id") != dataset_id:
            raise LabError("ngram_tokeniser_dataset", "The tokeniser was not trained on the selected dataset.",
                           "Choose a tokeniser trained on this dataset, or train one in Tokenisers.", 409)

    try:
        ready, _ = read_bounded_ready(data_dir, tokeniser_id, max_bytes=limits.MAX_TOKENISER_BYTES,
                                      decode=store.checked_tokeniser, admit=admit)
        return ready
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as exc:
        raise LabError("ngram_tokeniser", f"The tokeniser cannot be opened for this lesson ({exc}).",
                       "Choose another ready character, whole-word or byte-pair tokeniser.", 409) from exc


class Job:
    def __init__(self, lock, stage, model_id):
        self.id = uuid.uuid4().hex
        self.model_id = model_id
        self.lock = lock
        self.stop = threading.Event()
        self.started = time.monotonic()
        self.completed = False
        self.status = {"state": "running", "stage": stage, "done": 0, "total": 0}

    def progress(self, stage, done=0, total=0, **facts):
        with self.lock:
            self.status.update(stage=stage, done=done, total=total, **facts)

    def check_stop(self):
        if self.stop.is_set():
            raise FitCancelled

    def complete(self, result, publish=None):
        """Cancel and publication have one winner. Cleanup precedes final status."""
        with self.lock:
            self.check_stop()
            if publish:
                publish()
            self.completed = True
            self.status["result"] = result


class NgramService:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self._host = retention_host.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.reading = None
        self.closed = False
        self.summaries = {}
        self.catalogue_lock = threading.Lock()

    def busy(self):
        with self.lock:
            return self.worker is not None or self.reading is not None

    def _admit(self):
        if self.closed or self.worker is not None or self.reading is not None:
            raise LabError("ngram_busy", "Another N-gram lab operation is active.",
                           "Wait for it to finish, or stop it and try again.", 409)

    @contextmanager
    def use_model(self, model_id):
        """Hold the operation slot through inspection, export or the last streamed draw."""
        with self.lock:
            self._admit()
            self.reading = model_id
        try:
            yield
        finally:
            with self.lock:
                self.reading = None

    def models(self):
        with self.catalogue_lock:
            return store.list_models(self.data_dir, self.summaries)

    def metadata(self, model_id):
        with self.catalogue_lock:
            return store.metadata(self.data_dir, model_id, self.summaries)

    def in_use(self, model_id) -> bool:
        """Whether a fit, a score or a read is working on this saved model. Read under `lock`."""
        return self.reading == model_id or bool(self.worker and self.job.model_id == model_id)

    def delete(self, model_id):
        """The older route's deletion, with no preview: the same refusals as before, and the
        file removed by the shared helper (`modellab.deletion.remove`: renamed to a hidden
        name, then removed, never through a link), under the helper's lock first."""
        from modellab import deletion

        with deletion._LOCK, self.lock:
            if self.in_use(model_id):
                raise LabError("ngram_busy", "This saved model is in use.", "Stop its operation before deleting it.", 409)
            name = store._filename(model_id)
            with store._read_errors(), store.collection(self.data_dir) as folder:
                if folder.lstat(name) is None:
                    raise FileNotFoundError(name)
            with store._read_errors():
                deletion.remove(self.data_dir, [deletion.Item("ngram model", model_id, model_id, ("ngram", name))])
        self.forget(model_id)

    def forget(self, model_id):
        """Drop a deleted model's cached header."""
        with self.catalogue_lock:
            self.summaries.pop(model_id, None)

    def start(self, stage, work, *, model_id=None):
        """Start a fit or evaluation; work(job) calls complete only with a whole result."""
        with self.lock:
            self._admit()
            job = Job(self.lock, stage, model_id)
            thread = threading.Thread(target=self._run, args=(job, work), name="ngram-" + stage, daemon=True)
            self.job, self.worker = job, thread
            try:
                retention_host.start_thread(thread, host=self._host or retention_host.current())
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
                     else {"code": "ngram_failed", "message": f"The operation failed ({exc}).",
                           "hint": "Check the selected local files and available space, then try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic()-job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id, *, cancel=False):
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("ngram_job_not_found", "This lesson job is unavailable.",
                               "Only the most recent operation is retained.", 404)
            if cancel and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            return {"elapsed_seconds": time.monotonic()-job.started, **job.status}

    def reset(self):
        with self.lock:
            self.job = None
        with self.catalogue_lock:
            self.summaries.clear()

    def shutdown(self):
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()

    def fit(self, config):
        return self.start("checking", lambda job: self._fit(config, job))

    def _fit(self, config, job):
        data_dir = self.data_dir
        order, alpha, location = config["order"], config["alpha"], config["token_location_id"]
        with datasets.using_dataset(data_dir, config["dataset_id"]) as dataset, reserve_locations(data_dir, location):
            ready = read_lesson_tokeniser(data_dir, config["tokeniser_id"], dataset_id=dataset.id)
            with store.collection(data_dir, create=True) as folder:
                if folder.free_bytes() < limits.MAX_ARTIFACT_BYTES + 2 * limits.MAX_SOURCE_BYTES:
                    raise limit("There is insufficient free space for the count file and encoded input.")
                if location != "local":
                    with location_root(data_dir, location) as destination:
                        if destination.free_bytes() < 2 * limits.MAX_SOURCE_BYTES:
                            raise limit("The selected token location has insufficient free space for encoding.")
                checked_text = capture_splits(data_dir, dataset, check_stop=job.check_stop,
                                              progress=lambda done, total: job.progress("checking", done, total))
                if not math.isfinite(alpha * ready.tokeniser.vocab_size):
                    raise limit("The total smoothing mass is too large.")
                with ExitStack() as readers:
                    streams = []
                    for split, ceiling, minimum in (("train", limits.MAX_TRAIN_IDS, order), ("val", limits.MAX_VAL_IDS, 2)):
                        stage = "encoding_" + split
                        job.progress(stage)
                        reader = encoded.token_source(
                            data_dir, dataset.id, ready.id, split, location_id=location, frozen=ready, checked_text=checked_text[split],
                            should_stop=job.stop.is_set,
                            on_progress=lambda done, total, stage=stage: job.progress(stage, done, total),
                        )
                        readers.callback(reader.close)
                        if not minimum <= len(reader) <= ceiling:
                            raise limit(f"The {split} split has {len(reader):,} tokens. Choose {minimum:,} to {ceiling:,}.")
                        streams.append(reader)
                    train, val = streams
                    job.progress("verifying")
                    evidence = input_evidence.capture_evidence(
                        data_dir, config, ready.raw, train, val, should_stop=job.stop.is_set,
                        checked_text=checked_text, max_tokeniser_bytes=limits.MAX_TOKENISER_BYTES,
                        vocab_size=ready.tokeniser.vocab_size,
                    )
                    del checked_text  # the verified readers supply the counting pass from here
                    job.progress("counting", 0, len(train), contexts=0, pairs=0)
                    before = time.monotonic()
                    model = fit_counts((train.read(i, min(i+CHUNK_IDS, len(train))) for i in range(0, len(train), CHUNK_IDS)),
                                       order=order, alpha=alpha, vocab_size=ready.tokeniser.vocab_size,
                                       progress=lambda p: job.progress("counting", p.training_tokens, len(train),
                                                                       contexts=p.context_count, pairs=p.pair_count),
                                       should_stop=job.stop.is_set)
                    duration = time.monotonic() - before
                model_id = uuid.uuid4().hex
                baseline = store.SavedBaseline(model, ready.raw, {"id": model_id, "dataset_name": dataset.name,
                    "dataset_private": dataset.private, "token_location_id": location, "fit_seconds": duration},
                    evidence, ready.tokeniser)
                job.progress("saving", model.training_tokens, model.training_tokens)
                with store.staged_artifact(folder, baseline, job.check_stop) as (temp, _):
                    job.complete({"model_id": model_id},
                                 lambda: folder.rename_exclusive(temp, folder, model_id + ".json"))


def capture_splits(data_dir, dataset, *, check_stop, progress):
    """Freeze both logical splits under one UTF-8 budget, reporting checked characters."""
    if any(type(size) is not int or size < 0 for size in (dataset.train_chars, dataset.val_chars)):
        raise limit("The dataset split lengths are invalid.")
    chars = dataset.train_chars + dataset.val_chars
    if chars > limits.MAX_SOURCE_BYTES:
        raise limit(f"The split metadata exceeds the {limits.MAX_SOURCE_BYTES:,}-byte source limit.")
    done = 0

    def on_piece(chars_checked):
        nonlocal done
        check_stop()
        done += chars_checked
        progress(done, chars)

    remaining = limits.MAX_SOURCE_BYTES
    checked = {}
    for split in ("train", "val"):
        try:
            checked[split] = datasets.CheckedText.read_split(data_dir, dataset, split, remaining, on_piece=on_piece)
        except datasets.TextLimit:
            raise limit(f"The logical UTF-8 source exceeds {limits.MAX_SOURCE_BYTES:,} bytes.") from None
        remaining -= checked[split].utf8_bytes
    return checked
