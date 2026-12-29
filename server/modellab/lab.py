"""Use a model trained in the lab from your own Python, outside the app.

Start Python in the repository's `server` folder (`uv run python`, or a notebook
there) and open the lab's data directory. A run is loaded on the CPU with its own
tokeniser, and its forward pass gives the logits and a `Capture` of what happened
inside: embeddings, every attention pattern and the residual stream after each block.

    from modellab.lab import open_lab

    lab = open_lab()                      # MODELLAB_DATA, or the repository's data folder
    run = lab.runs()[0]                   # the newest run
    model = lab.load(run.id)              # its latest checkpoint; step=... for another
    ids = model.encode("To be, or not")
    logits, capture = model.forward(ids)  # logits (1, T, V)
    next_id = int(logits[0, -1].argmax())
    print(model.decode([next_id]))        # the model's best guess at the next token
    print(capture.attn[0][0, 0])          # layer 0, head 0: (T, T)

`Loaded.switch_off` switches parts of the model off as Explore does, for `forward`;
`Lab.text` gives a run's training or validation text as token ids, and `Lab.trainer`
a run's model and optimiser as a full checkpoint left them, to take training steps by
hand as One step does. Each panel's "Reproduce this in Python" snippet is built on
these alone (`modellab/snippets`).

Importing this module starts no server, no thread and no process, and reads nothing:
the data directory is read only when runs are listed or loaded.
"""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.config import default_data_dir
from modellab.datasets.shards import TokenSource
from modellab.errors import LabError
from modellab.kinds import mapped_weights, registry
from modellab.kinds.base import EmbeddingAdapter
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.model.edits import Edits
from modellab.model.gpt import GPT, Capture, GPTConfig
from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.training.loop import saves_initial_checkpoint
from modellab.training.runs import RunInfo, RunStore, require_full_checkpoint

if TYPE_CHECKING:
    from modellab.training.worker import TrainingWorker

# Everything here runs on the CPU, as Explore does, so it gives the numbers Explore shows.
DEVICE = "cpu"

# The offline worker and its recovery own a canonical data root for the whole call.
_OFFLINE_ROOT_LOCK = threading.Lock()
_OFFLINE_ROOTS: set[Path | tuple[int, int]] = set()


def trainer_checkpoint(run: RunInfo, step: int | None) -> int | None:
    """Resolve a saved training start, with None for a fresh reconstruction.

    An explicit zero selects the checkpoint when the run saves starting weights.
    For other runs, zero with no saved step zero still means a fresh copy.
    """
    if step == 0 and 0 not in run.steps_available and not saves_initial_checkpoint(run.config):
        return None
    if step is not None:
        require_full_checkpoint(run, step)
    return step


@dataclass
class Loaded:
    """One checkpoint (or snapshot) of a GPT run, on the CPU and in evaluation mode.

    `model` is shared with the lab's memory of loaded checkpoints: do not modify it in
    place; use `copy.deepcopy(loaded.model)` to experiment.
    """

    run: RunInfo
    step: int  # the step loaded: the one asked for, or the latest
    # The hand-written model in `model/gpt.py`. It is the same object the lab keeps in
    # its memory of loaded checkpoints, so loading this step again returns it as it is:
    # do not change its weights in place; experiment on `copy.deepcopy(loaded.model)`.
    model: GPT
    tokeniser: Tokeniser
    adapter: GPTAdapter  # what Explore and Chat use: `components`, `mlp_activations`...

    @property
    def config(self) -> GPTConfig:
        """The model's shape and switches: `n_layer`, `n_head`, `n_embd`, `vocab_size`..."""
        return self.model.config

    def encode(self, text: str) -> list[int]:
        """`text` as the model's token ids."""
        return self.tokeniser.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Token `ids` back to text."""
        return self.tokeniser.decode(ids)

    def forward(
        self, ids: list[int] | Tensor, capture: bool = True, edits: Edits | None = None
    ) -> tuple[Tensor, Capture | None]:
        """Run `ids` through the model, with no gradients.

        `ids` is a list of T token ids, or a (B, T) tensor of them. Returns the logits
        (B, T, V) and, with `capture`, the filled `Capture` (else None), with every
        tensor as the model gives it, batch dimension included. `edits`, from
        `switch_off`, runs the model with those parts switched off.
        """
        idx = torch.as_tensor(ids, dtype=torch.long)
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)  # (1, T): a batch of one
        recorded = Capture() if capture else None
        with torch.no_grad():
            logits, _ = self.model(idx, capture=recorded, edits=edits)  # (B, T, V)
        return logits, recorded

    def generate(self, ids: list[int], *, ablation: dict | None = None, **settings) -> Iterator[GenStep]:
        """Generate one step at a time with the same sampler, cache and switches as Explore."""
        from modellab.inspect.service import switch_off

        applied = None
        if ablation is not None:
            expanded, echo = switch_off(self.adapter, ablation)
            if echo["count"]:
                applied = expanded
        return self.adapter.generate(ids, ablation=applied, **settings)

    def score_tokens(self, ids: list[int]) -> list[dict]:
        """Score each token with its earliest overlapping context window, as Surprise does.

        Each row holds the actual token, its loss in nats, probability and rank, the expected
        token and how many earlier tokens the model saw. The first token has no prediction.
        """
        from modellab.inspect.surprise import surprise
        from modellab.kinds.base import require_ability

        return surprise(require_ability(self.adapter, "surprise"), ids)

    def embedding_map(self) -> tuple[Tensor, float]:
        """The vocabulary's 2-D points and fraction of spread shown, before timeline alignment."""
        from modellab.inspect.service import pca_points

        return pca_points(self.adapter.embedding_table())

    def switch_off(self, parts: list[dict], mode: str = "zero") -> Edits:
        """The `Edits` that switch `parts` off, as Explore's "switch off" does, for `forward`.

        Each part is `{"kind": "head", "layer", "head"}`, `{"kind": "mlp", "layer"}` or
        `{"kind": "block", "layer"}` (layers and heads counted from 0); `mode` "zero"
        puts zeros in their place, "mean" their average over the prompt. A block is all
        its heads, its attention bias and its MLP. Raises `bad_ablation` for a part the
        model does not have.
        """
        # Imported here: the inspection code is needed only by those who switch parts off.
        from modellab.inspect.service import switch_off

        ablation, _ = switch_off(self.adapter, {"components": parts, "mode": mode})
        return Edits(ablation, self.config)


class EmbeddingRunError(LabError):
    """A training or Continue failure after the worker knows the actual run ID."""

    def __init__(self, run_id: str, error: LabError):
        super().__init__(error.code, error.message, error.hint, error.status)
        self.run_id = run_id


def _reject_embedding_for_gpt(run: RunInfo) -> None:
    if run.kind in {"embedding", "minilm"}:
        raise LabError("not_a_gpt", f"The run {run.id} is a {registry.get(run.kind).name} model.",
                       "Load a run of the GPT kind.")


class Lab:
    """The runs in one data directory."""

    def __init__(self, data_dir: Path, *, worker: "TrainingWorker | None" = None, explicit_data_dir: bool = True):
        """Open `data_dir`, optionally using the worker owned by this app."""
        self.data_dir = Path(data_dir)
        self._worker = worker
        self._host = catalogue_owner.current(self.data_dir) if worker is not None else None
        self._explicit_data_dir = explicit_data_dir

    @catalogue_runtime.lab_read
    def runs(self) -> list[RunInfo]:
        """Every run, newest first."""
        return RunStore(self.data_dir).list(read_only=catalogue_runtime.reading(self.data_dir))

    @catalogue_runtime.lab_read
    def load(self, run_id: str, step: int | None = None) -> Loaded:
        """The checkpoint or snapshot of `run_id` at `step` (the latest if None), on the CPU.

        Raises `run_not_found` or `checkpoint_not_found`, and `not_a_gpt` for a run of
        another kind of model.
        """

        run = RunStore(self.data_dir).get(run_id, measure=False)
        _reject_embedding_for_gpt(run)
        # The latest step is fixed first, so the step reported is the one loaded even
        # if a training run saves another meanwhile.
        if step is None and run.steps_available:
            step = run.steps_available[-1]
        # The model is handed to the caller's own code, which may read its tensors without a
        # module call, where a mapped model's checks of its file cannot follow: always a
        # copy in memory (`kinds/mapped_weights.py`).
        with mapped_weights.copied_into_memory():
            adapter = registry.load_adapter(self.data_dir, run_id, step, device=DEVICE,
                                            host_owned=self._host is not None)
        if not isinstance(adapter, GPTAdapter):
            raise LabError(
                "not_a_gpt",
                f"The run {run_id} is a {registry.get(run.kind).name} model, not the lab's own GPT.",
                "Load a run of the GPT kind.",
            )
        return Loaded(run=run, step=step, model=adapter.model, tokeniser=adapter.tokeniser, adapter=adapter)

    @contextmanager
    def _training_worker(self):
        if self._worker is not None:
            with self._host.active() if self._host is not None else nullcontext():
                yield self._worker
            return
        if not self._explicit_data_dir:
            raise LabError("embedding_offline_root_required", "Choose an explicit offline working data folder.",
                           "Pass the separate folder to open_lab before starting an encoder.")
        from modellab.config import apply_torch_threads, torch_threads
        from modellab.events import EventBus
        from modellab.training.worker import TrainingWorker, mark_interrupted_runs

        root = self.data_dir.resolve()
        try:
            directory = root.stat()
        except FileNotFoundError:
            identity = root
        else:
            identity = (directory.st_dev, directory.st_ino)
        with _OFFLINE_ROOT_LOCK:
            if identity in _OFFLINE_ROOTS:
                raise LabError("embedding_offline_root_busy", "This offline lab already has an active training call.",
                               "Wait for the current call to finish before using the same folder.", status=409)
            _OFFLINE_ROOTS.add(identity)
        try:
            host = catalogue_owner.elect(self.data_dir)
            try:
                with catalogue_owner.constructing(host):
                    apply_torch_threads(torch_threads())
                    store = RunStore(root)
                    bus = EventBus()
                    worker = TrainingWorker(root, bus, store)
                    mark_interrupted_runs(store)
                with host.active() if host is not None else nullcontext():
                    try:
                        yield worker
                    finally:
                        worker.shutdown()
                        bus.close()
            finally:
                if host is not None:
                    host.close()
        finally:
            with _OFFLINE_ROOT_LOCK:
                _OFFLINE_ROOTS.remove(identity)

    @staticmethod
    def _settle_embedding(worker: "TrainingWorker", run_id: str) -> str:
        try:
            while True:
                run = worker.store.get(run_id, measure=False)
                if run.status in {"finished", "stopped", "failed", "interrupted"}:
                    break
                time.sleep(0.03)
        except KeyboardInterrupt:
            try:
                worker.stop(run_id)
            except LabError:
                # It may have settled before the Stop reached the worker.
                if worker.store.get(run_id, measure=False).status not in {"finished", "stopped", "failed"}:
                    raise
            return Lab._settle_embedding(worker, run_id)

        if run.status in {"finished", "stopped"} and not run.error:
            return run_id
        details = run.error or {"code": "embedding_run_failed", "message": "The encoder did not finish this session."}
        raise EmbeddingRunError(run_id, LabError(details["code"], details["message"], details.get("hint"), status=409))

    def train_embedding(self, pair_bundle_id: str, config: dict) -> str:
        """Admit an encoder on the shared worker and return its actual settled run ID."""
        from modellab.training.worker import admit_run

        if "pair_bundle_id" in config:
            raise LabError("bad_config", "Choose the bundle in the pair_bundle_id argument.",
                           "Supply only encoder settings in config.", status=422)
        with self._training_worker() as worker:
            run = admit_run(worker, "embedding", {**config, "pair_bundle_id": pair_bundle_id})
            return self._settle_embedding(worker, run.id)

    def resume_embedding(self, run_id: str) -> str:
        """Continue the exact latest full encoder step through the same worker."""
        from modellab.training.embedding_saved import require_embedding_kind

        with self._training_worker() as worker:
            try:
                require_embedding_kind(worker.store.get(run_id, measure=False))
                worker.start(run_id, resume=True)
            except LabError as error:
                raise EmbeddingRunError(run_id, error) from error
            return self._settle_embedding(worker, run_id)

    @catalogue_runtime.lab_read
    def load_embedding(self, run_id: str, step: int | None = None, *, confirm_private: bool = False) -> EmbeddingAdapter:
        """Load one exact saved encoder on CPU for embedding manual text."""
        from modellab.kinds.embedding_kind import ScratchEmbeddingAdapter
        from modellab.training.embedding_saved import (
            capture_versions, read_embedding_step, recheck_versions, require_embedding_kind, require_privacy,
        )

        store = RunStore(self.data_dir)
        run = store.get(run_id, measure=False, recover_placed=False)
        require_embedding_kind(run)
        require_privacy(run, confirm_private)
        if step is None:
            if not run.checkpoints:
                raise LabError("checkpoint_not_found", "This run has no full saved steps.", status=404)
            step = run.checkpoints[-1]
        if type(step) is not int:
            raise LabError("invalid_embedding_input", "Choose a whole saved step number.")
        steps = (step,)
        versions = capture_versions(store, run, steps)
        verified = read_embedding_step(store, run, step, expected_version=versions[0])
        recheck_versions(store, run, steps, versions)
        return ScratchEmbeddingAdapter(verified.state.model, verified.inputs.data.tokeniser)

    @catalogue_runtime.lab_read
    def evaluation(self, run_id: str, step: int | None = None) -> dict:
        """Read a saved evaluation row. Without a step, read the latest evaluation."""
        store = RunStore(self.data_dir)
        store.get(run_id, measure=False)
        for row in reversed(store.read_metrics(run_id)):
            if row.get("type") == "run.eval" and (step is None or row["step"] == step):
                return row
        raise LabError("evaluation_not_found", "The run has no saved evaluation at the requested step.",
                       "Choose a step at which the run recorded a sample.", status=404)

    @catalogue_runtime.lab_read
    def text(self, run_id: str, split: str = "train") -> TokenSource:
        """The text `run_id` trained on (`split` "train") or was measured on ("val"), as
        a source of token ids. Read a contiguous slice with source[start:stop]. For
        the first id, use source[:1].item(). Use source.tensor() to read the whole split.

        Raises `run_not_found`, and `dataset_not_found` or `tokeniser_not_found` if what
        the run trained on is no longer in the lab.
        """
        from modellab.datasets.encoded import token_source

        run = RunStore(self.data_dir).get(run_id, measure=False)
        _reject_embedding_for_gpt(run)
        config = run.config
        location = config.get("token_location_id", "local")
        placement = {"location_id": location} if location != "local" else {}
        source = token_source(self.data_dir, config["dataset_id"], config["tokeniser_id"], split,
                              prepared_only=catalogue_runtime.reading(self.data_dir), **placement)
        try:
            catalogue_runtime.hold_mappings(self.data_dir, source)
        except BaseException:
            source.close()
            raise
        return source

    @catalogue_runtime.lab_read
    def trainer(self, run_id: str, step: int | None = None) -> "Trainer":
        """`run_id`'s model and optimiser from its full checkpoint at `step`, with the
        batches it would draw next. Pass None to reconstruct fresh weights from the seed.
        When the run saves starting weights, explicitly requesting step 0 requires its
        full checkpoint. For other runs, step 0 without a saved file means fresh weights.
        The model is a copy of its own, in training mode.

        Raises `run_not_found`, `checkpoint_not_found` for a missing saved step,
        `needs_full_checkpoint` for a step with only a snapshot, and the errors of `text`.
        """
        from modellab.datasets.shards import EpochOrder
        from modellab.tokenisers.store import load_tokeniser
        from modellab.training.loop import (
            make_optimiser,
            model_config,
            restore_checkpoint,
            step_file_version,
        )

        store = RunStore(self.data_dir)
        run = store.get(run_id, measure=False)
        _reject_embedding_for_gpt(run)
        store.require_local(run_id)
        config = run.config
        checkpoint = trainer_checkpoint(run, step)
        tokeniser = load_tokeniser(self.data_dir, config["tokeniser_id"])
        train_ids = self.text(run_id, "train")
        try:
            # Seeded as the training loop seeds a run, so the fresh weights are the run's own
            # first weights, and dropout (if any) draws the numbers One step's draws.
            torch.manual_seed(config["seed"])
            model = GPT(model_config(config, tokeniser.vocab_size))
            optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
            batches = torch.Generator().manual_seed(config["seed"])
            if checkpoint is not None:
                managed = catalogue_runtime.reading(self.data_dir)
                with store.open_step(run, checkpoint, full_checkpoint=True) as saved, saved.for_kind() as path:
                    if managed:
                        version = step_file_version(saved.stat())
                        restore_checkpoint(path, model, optimiser, batches, expected_version=version)
                        with store.open_step(run, checkpoint, full_checkpoint=True) as current:
                            if (step_file_version(current.stat()) != version
                                    or step_file_version(saved.stat()) != version
                                    or current.path != saved.path):
                                raise LabError("checkpoint_changed", "The selected saved step changed while it was being read.",
                                               "Choose its current saved version and try again.", status=409)
                    else:
                        restore_checkpoint(path, model, optimiser, batches)
            model.train()  # dropout on, as in the loop
            epochs = None
            if config.get("sampling") == "epochs":
                epochs = EpochOrder(len(train_ids), config["block_size"], config["batch_size"], config["seed"])
            return Trainer(run=run, step=0 if checkpoint is None else checkpoint, model=model, optimiser=optimiser,
                           tokeniser=tokeniser, train_ids=train_ids, _batches=batches, _epochs=epochs)
        except BaseException:
            train_ids.close()
            raise


@dataclass
class Trainer:
    """A run's model and optimiser at one step, with the batches it would draw next
    (see `Lab.trainer`): take a training step by hand, as `training/loop.py` does."""

    run: RunInfo
    step: int  # the step the weights are at: 0 for the weights a new run starts from
    model: GPT  # a copy of its own, in training mode
    optimiser: torch.optim.AdamW  # as the checkpoint left it
    tokeniser: Tokeniser
    train_ids: TokenSource  # the training split, read in contiguous slices
    _batches: torch.Generator
    _epochs: object | None
    _drawn: int = field(default=0)

    @property
    def grad_clip(self) -> float:
        """The run's limit on the gradients' combined size (0: no clipping)."""
        return self.run.config["grad_clip"]

    def learning_rate(self, step: int) -> float:
        """The learning rate of training step `step` (from 1): warm-up, then decay."""
        from modellab.training.schedule import lr_at

        config = self.run.config
        return lr_at(step, base_lr=config["learning_rate"], warmup_steps=config["warmup_steps"],
                     total_steps=config["steps"])

    def next_batch(self, seed: int | None = None) -> tuple[Tensor, Tensor]:
        """The inputs (B, T) and targets (B, T) of the next step: the windows the run
        itself would draw, or, with `seed`, the k-th batch drawn (k from 0) from a
        generator seeded `seed + k`, as One step's "another batch" draws it."""
        from modellab.training.loop import get_batch

        k, self._drawn = self._drawn, self._drawn + 1
        config = self.run.config
        generator = self._batches if seed is None else torch.Generator().manual_seed(seed + k)
        # A run sampling in epochs reads its windows in its own order, by step number.
        starts = self._epochs.starts(self.step + k + 1) if seed is None and self._epochs else None
        return get_batch(self.train_ids, config["batch_size"], config["block_size"], generator, starts)


def open_lab(data_dir: Path | str | None = None) -> Lab:
    """The lab's runs in `data_dir`, or by default in `MODELLAB_DATA` (if set) or the
    repository's `data` folder: the same place the app keeps them."""
    # Registered here rather than on import; registering again only replaces the entry.
    if not {"gpt", "embedding"} <= {kind.id for kind in registry.all()}:
        registry.register_builtin()
    return Lab(Path(data_dir) if data_dir is not None else default_data_dir(), explicit_data_dir=data_dir is not None)
