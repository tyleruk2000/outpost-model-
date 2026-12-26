"""What the machine is doing while a run trains: processor, memory, GPU and disk.

`sample(device)` takes one reading. While a run trains, a `HardwareSampler` (owned by
the training worker, on its own thread) takes one every `SAMPLE_SECONDS`, and the
worker writes each as a `run.hardware` row to the run's `hardware.jsonl` and publishes
it. The sampler reads nothing of the training thread's but the step it is on, so the
training loop knows nothing about it.

Every probe is wrapped: one the machine does not support, or that fails, gives None
for its figure and never an exception, so a sample always arrives and never stops a
run. Where the figures come from:

- the process and the machine: `psutil` (the lab's processor share, its threads and
  memory; the machine's available and total memory);
- free disk: `shutil.disk_usage` on the filesystem holding the run's folder;
- Apple's GPU (`mps`): PyTorch's own counters. PyTorch has no way to ask how busy
  Apple's GPU is, or how hot (macOS shows how busy in Activity Monitor), so those are
  None, with a note saying so rather than a guess;
- NVIDIA's GPU (`cuda`): memory from PyTorch, and how busy the card is and its
  temperature from `nvidia-smi` if it is installed, asked at most every
  `NVIDIA_SMI_SECONDS`, with a time limit.

A row is a plain dict, so later readings (time per phase of a step, say) can join it
as extra fields without changing what readers of these ones expect.
"""

import functools
import logging
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import psutil

logger = logging.getLogger(__name__)


class _PyTorch:
    """PyTorch, imported the first time a probe reads it.

    The children that read dataset files import this module (through
    `modellab.datasets.builds`) but never read the GPU, and loading PyTorch took most of
    their start-up. See `tests/test_child_imports.py` and `modellab/__main__.py`.
    """

    def __getattr__(self, name):
        import torch

        return getattr(torch, name)


torch = _PyTorch()

# How often the sampler takes a reading while a run trains, and how often it also
# measures the run's folder (a walk of every file, so less often).
DEFAULT_SAMPLE_SECONDS = 2.0
SAMPLE_SECONDS = DEFAULT_SAMPLE_SECONDS
SIZE_SECONDS = 30.0

# `nvidia-smi` is a separate program, so asking it costs a process start: at most once
# per this many seconds, and never longer than its time limit, so a reading never
# waits past the sampler's own interval.
NVIDIA_SMI_SECONDS = 2.0
NVIDIA_SMI_TIMEOUT = 1.0

# The shortest time a processor share is measured over before it means anything.
MIN_CPU_SECONDS = 0.1

# The most rows `GET /api/runs/{id}/hardware` sends: more than a chart can show.
MAX_ROWS = 2000

MPS_NOTE = (
    "PyTorch has no way to ask how busy Apple's GPU is, or how hot, so on a Mac neither is measured. "
    "The lab reads the GPU's memory only, from PyTorch's torch.mps counters: the bytes the lab's tensors occupy, "
    "the bytes the Metal driver has allocated for the lab (cached blocks included) and Metal's recommended limit. "
    "macOS shows how busy the GPU is in Activity Monitor: Window, then GPU History."
)


def _probe[T](read: Callable[..., T], *args) -> T | None:
    """`read(*args)`, or None if it raises: an unsupported or failing probe is a missing
    figure, never a failed sample."""
    try:
        return read(*args)
    except Exception as error:  # any probe may fail on some machine; none may stop a sample
        logger.debug("Hardware probe %s failed: %s", getattr(read, "__name__", read), error)
        return None


# Other modules read a figure the same way (free space before a build or a download).
# The sample below calls it by its private name, which the hardware_sample excerpt shows.
probe = _probe


# The probes. Each reads one thing; `Machine.sample` wraps every call in `_probe`.


def _cpu_percent(process: psutil.Process) -> float:
    """The lab's share of the whole machine's processor time since the last call on
    `process`, from 0 to 100, where 100 is every hardware thread (logical core) busy
    all the time (psutil counts 100 per hardware thread; divided by them here)."""
    return float(process.cpu_percent(interval=None)) / (psutil.cpu_count() or 1)


def _threads(process: psutil.Process) -> int:
    """How many threads the lab's process has: PyTorch's compute threads, and also the
    server's, the event stream's and this sampler's."""
    return int(process.num_threads())


def _cores(logical: bool) -> int:
    """How many hardware threads (`logical`) or physical cores the machine has; a
    processor running two hardware threads on each core has twice as many of the first."""
    count = psutil.cpu_count(logical=logical)
    if count is None:
        raise ValueError("not reported")
    return int(count)


def _rss(process: psutil.Process) -> int:
    """The lab's resident memory: the bytes of RAM its process is holding."""
    return int(process.memory_info().rss)


def _system_memory() -> tuple[int, int]:
    """The machine's memory available to programs without swapping, and its total."""
    memory = psutil.virtual_memory()
    return int(memory.available), int(memory.total)


def _disk_free(path: Path) -> int:
    """Bytes free to the lab on the filesystem holding `path`."""
    return int(shutil.disk_usage(path).free)


@functools.cache
def _find_nvidia_smi() -> str | None:
    """Where `nvidia-smi` is, looked up once: an absolute path, or None. A relative
    entry on the search path (such as the current folder) is never used."""
    found = shutil.which("nvidia-smi")
    return found if found is not None and os.path.isabs(found) else None


def _number(text: str) -> float | None:
    """A figure from `nvidia-smi`'s CSV, or None for "[N/A]" and anything else that is not one."""
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


class NvidiaSmi:
    """Asks `nvidia-smi` how busy a card is and how hot, at most every
    `NVIDIA_SMI_SECONDS`, reusing the last answer in between."""

    def __init__(self) -> None:
        self._asked_at: float | None = None
        self._answer: tuple[float | None, float | None] = (None, None)

    def read(self, card: str) -> tuple[float | None, float | None]:
        """(utilisation in %, temperature in °C) of `card` (a UUID or an index), each
        None when it cannot be read; never raises."""
        now = time.monotonic()
        if self._asked_at is not None and now - self._asked_at < NVIDIA_SMI_SECONDS:
            return self._answer
        self._asked_at = now
        self._answer = _probe(self._ask, card) or (None, None)
        return self._answer

    @staticmethod
    def _ask(card: str) -> tuple[float | None, float | None]:
        program = _find_nvidia_smi()
        if program is None:
            return None, None
        done = subprocess.run(
            [program, "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits", f"--id={card}"],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT,
            check=False,
        )
        if done.returncode != 0:
            return None, None
        lines = done.stdout.strip().splitlines()
        parts = lines[0].split(",") if lines else []
        if len(parts) != 2:
            return None, None
        return _number(parts[0]), _number(parts[1])


def _cuda_index(device: str) -> int:
    """The CUDA device number `device` ("cuda" or "cuda:N") computes on."""
    index = torch.device(device).index
    return index if index is not None else torch.cuda.current_device()


def _cuda_card(index: int) -> str:
    """How `nvidia-smi` names CUDA device `index`: by its UUID, because the two can
    number cards differently (CUDA_VISIBLE_DEVICES renumbers them); the index if
    PyTorch gives no UUID."""
    uuid = str(torch.cuda.get_device_properties(index).uuid)
    if not uuid or uuid == "None":
        return str(index)
    return uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"


def _cuda_total(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).total_memory)


def _mps_gpu() -> dict:
    """Apple's GPU: what PyTorch's tensors hold on it, what Metal has set aside for the
    lab (its tensors and its cache), and what Metal recommends a program use at most."""
    return {
        "kind": "mps",
        "allocated_bytes": _probe(torch.mps.current_allocated_memory),
        "reserved_bytes": _probe(torch.mps.driver_allocated_memory),
        "utilisation": None,
        "temperature_c": None,
        "total_bytes": _probe(torch.mps.recommended_max_memory),
        "note": MPS_NOTE,
    }


class Machine:
    """Takes samples. Some probes keep state between calls (the processor share is
    measured since the last reading; `nvidia-smi` is asked only now and then), so
    each reader keeps its own Machine."""

    def __init__(self) -> None:
        self._process: psutil.Process | None = _probe(psutil.Process)
        if self._process is not None:
            # A processor share is measured since the call before; start the clock now.
            _probe(self._process.cpu_percent, None)
        self._cpu_since = time.monotonic()
        self._nvidia_smi = NvidiaSmi()

    # [excerpt: hardware_sample]
    def sample(self, device: str, disk_path: Path | str = ".") -> dict:
        """One reading of the lab's process, the machine, the GPU that `device` names
        (None on the CPU) and the free disk where `disk_path` is. Any figure that
        cannot be read is None."""
        process = self._process
        memory = _probe(_system_memory) or (None, None)
        # A share measured over a moment is noise (psutil gives 0): none is reported
        # until a tenth of a second has passed since the last reading.
        now = time.monotonic()
        cpu = _probe(_cpu_percent, process) if process else None
        if now - self._cpu_since < MIN_CPU_SECONDS:
            cpu = None
        self._cpu_since = now
        return {
            "t": time.time(),
            # How busy the lab keeps the processor (0 to 100: every hardware thread of
            # the machine), the threads its process has, and how many of them PyTorch
            # computes with.
            "cpu_percent": cpu,
            "threads": _probe(_threads, process) if process else None,
            "torch_threads": _probe(torch.get_num_threads),
            "logical_cores": _probe(_cores, True),
            "physical_cores": _probe(_cores, False),
            # The RAM the lab holds: the model, its gradients, the optimiser's two
            # running averages and, while a step runs, the activations kept for
            # backpropagation, when they are on the CPU.
            "rss_bytes": _probe(_rss, process) if process else None,
            "system_free_bytes": memory[0],
            "system_total_bytes": memory[1],
            "gpu": self._gpu(device),
            "disk_free_bytes": _probe(_disk_free, Path(disk_path)),
        }

    # [/excerpt]

    def _gpu(self, device: str) -> dict | None:
        kind = device.split(":")[0]
        if kind == "mps":
            return _mps_gpu()
        if kind != "cuda":
            return None
        index = _probe(_cuda_index, device)
        if index is None:
            # CUDA cannot even say which card: every figure is missing.
            return {
                "kind": "cuda",
                "allocated_bytes": None,
                "reserved_bytes": None,
                "utilisation": None,
                "temperature_c": None,
                "total_bytes": None,
            }
        card = _probe(_cuda_card, index)
        utilisation, temperature = self._nvidia_smi.read(card) if card is not None else (None, None)
        return {
            "kind": "cuda",
            # What the lab's tensors hold, and what PyTorch's allocator keeps from the
            # card for them (it holds on to freed memory to reuse it).
            "allocated_bytes": _probe(torch.cuda.memory_allocated, index),
            "reserved_bytes": _probe(torch.cuda.memory_reserved, index),
            "utilisation": utilisation,
            "temperature_c": temperature,
            "total_bytes": _probe(_cuda_total, index),
        }


_shared = Machine()
_shared_lock = threading.Lock()


def sample(device: str, disk_path: Path | str = ".") -> dict:
    """One reading for `device` and the disk holding `disk_path` (see `Machine.sample`),
    from a Machine shared by every caller of this function."""
    with _shared_lock:
        return _shared.sample(device, disk_path)


def folder_bytes(directory: Path) -> int:
    """The bytes of every file under `directory`, counting links as themselves.

    A run that is training renames and deletes files as it saves; a file or folder
    that goes between being listed and being measured is simply not counted, and a
    folder that is not there holds nothing.
    """
    total = 0
    pending = [Path(directory)]
    while pending:
        try:
            entries = list(os.scandir(pending.pop()))
        except (FileNotFoundError, NotADirectoryError):
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                else:
                    total += entry.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                continue
    return total


class HardwareSampler:
    """Takes a sample every `SAMPLE_SECONDS` on its own thread, from `start` until `stop`.

    Each row is `{"type": "run.hardware", "run_id", "step", "elapsed_s", ...sample}`, with
    `run_bytes` (what the run's folder holds) on the first and then every
    `SIZE_SECONDS`, and is handed to `record`. `current_step` is read for the step;
    nothing else of the run is touched. A `record` that raises is logged once and the
    sampling carries on (each kind of failure is logged once).
    """

    def __init__(
        self,
        run_id: str,
        device: str,
        run_dir: Path,
        current_step: Callable[[], int],
        record: Callable[[dict], None],
    ):
        self.run_id = run_id
        self.device = device
        self.run_dir = Path(run_dir)
        self._current_step = current_step
        self._record = record
        # Read when the sampler is made, so a test can make them short.
        self._interval = SAMPLE_SECONDS
        self._size_interval = SIZE_SECONDS
        self._machine = Machine()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._next_size = 0.0
        self._started: float | None = None
        self._final_taken = False
        # Names this session of the run, so a reader can tell one session's rows (and
        # their `elapsed_s`) from another's.
        self.session = uuid.uuid4().hex[:12]
        # The kinds of failure to record a row already logged, each logged once.
        self._failures_logged: set[str] = set()
        self.latest: dict | None = None
        # The sampler's own cost: how many samples, and the seconds they took together.
        self.samples = 0
        self.busy_seconds = 0.0

    @property
    def seconds_per_sample(self) -> float:
        """The average time one sample took, writing it included."""
        return self.busy_seconds / self.samples if self.samples else 0.0

    def start(self) -> None:
        """Start sampling on a daemon thread (it never keeps the process alive)."""
        from modellab.catalogue import owner as catalogue_owner

        with self._lock:
            if self._thread is not None or self._stopping.is_set():
                return
            self._thread = threading.Thread(target=self._run, name=f"hardware-{self.run_id}", daemon=True)
            try:
                catalogue_owner.start_thread(self._thread)
            except BaseException:
                self._thread = None
                raise

    def stop(self) -> None:
        """Stop sampling and wait for the thread to end; safe to call from any thread, more than once.

        The first stop after sampling began takes one last sample, the folder measured
        too, so a run shorter than the interval still has a reading at its last step
        (otherwise its charts held only the step-0 point).
        """
        self._stopping.set()
        with self._lock:
            thread = self._thread
            final = thread is not None and not self._final_taken
            self._final_taken = True
        if thread is not None and thread is not threading.current_thread():
            # A sample finishes within its probes' limits (nvidia-smi's above all).
            thread.join(NVIDIA_SMI_TIMEOUT + 5.0)
            if final and not thread.is_alive() and self._started is not None:
                self._next_size = 0.0
                try:
                    self.take_sample()
                except Exception:  # the run has ended; its last reading is not worth a failure
                    logger.exception("The last hardware sample for run %s failed", self.run_id)

    def take_sample(self) -> dict:
        """Take one sample now, hand it to `record`, and return it."""
        began = time.monotonic()
        if self._started is None:
            self._started = began
        row = {
            "type": "run.hardware",
            "run_id": self.run_id,
            "step": self._current_step(),
            # Seconds since this sampler (this session of the run) started, on a clock
            # that never steps back as the wall clock `t` can.
            "elapsed_s": began - self._started,
            "session": self.session,
            **self._machine.sample(self.device, self.run_dir),
        }
        if began >= self._next_size:
            row["run_bytes"] = _probe(folder_bytes, self.run_dir)
            self._next_size = began + self._size_interval
        self.latest = row
        try:
            self._record(row)
        except Exception as error:
            kind = type(error).__name__
            if kind not in self._failures_logged:
                self._failures_logged.add(kind)
                logger.exception("Could not record a hardware sample for run %s", self.run_id)
        self.samples += 1
        self.busy_seconds += time.monotonic() - began
        return row

    def _run(self) -> None:
        while not self._stopping.is_set():
            began = time.monotonic()
            try:
                self.take_sample()
            except Exception:  # nothing a sample does may end the sampling
                logger.exception("A hardware sample for run %s failed", self.run_id)
            self._stopping.wait(max(0.0, self._interval - (time.monotonic() - began)))


# How many checkpoints' worth of free disk the guard warns below, and stops the run
# below. Stopping saves one more checkpoint, so the run stops while that one still
# fits with one to spare.
WARN_CHECKPOINTS = 3
STOP_CHECKPOINTS = 2


class LowDiskGuard:
    """Watches the free disk in each sample against the size of one checkpoint.

    Below `WARN_CHECKPOINTS` checkpoints' worth, `warn(free, checkpoint)` is called
    once; below `STOP_CHECKPOINTS`, `stop(free, checkpoint)` is called once (after the
    warning, if that had not come).
    `checkpoint_bytes` gives the size, or None while it is not known (no estimate, no
    checkpoint yet), when nothing is checked.
    """

    def __init__(
        self,
        checkpoint_bytes: Callable[[], int | None],
        warn: Callable[[int, int], None],
        stop: Callable[[int, int], None],
    ):
        self._checkpoint_bytes = checkpoint_bytes
        self._warn = warn
        self._stop = stop
        self.warned = False
        self.stopped = False

    def check(self, row: dict) -> None:
        free = row.get("disk_free_bytes")
        if free is None or self.stopped:
            return
        size = self._checkpoint_bytes()
        if not size:
            return
        if free < WARN_CHECKPOINTS * size and not self.warned:
            self.warned = True
            self._warn(free, size)
        if free < STOP_CHECKPOINTS * size:
            self.stopped = True
            self._stop(free, size)


def _evenly[T](items: list[T], limit: int) -> list[T]:
    """At most `limit` of `items`, evenly spaced, the first and last always among them."""
    if len(items) <= limit:
        return items
    if limit <= 1:
        return items[-1:] if limit == 1 else []
    return [items[round(index * (len(items) - 1) / (limit - 1))] for index in range(limit)]


def _gpu_bytes(row: dict) -> int | None:
    gpu = row.get("gpu")
    return gpu.get("allocated_bytes") if isinstance(gpu, dict) else None


# The figures whose highs and lows thinning keeps: the memory charts and peaks.
_KEPT_EXTREMES: tuple[Callable[[dict], int | None], ...] = (lambda row: row.get("rss_bytes"), _gpu_bytes)


def _extremes(pairs: list[tuple[int, dict]], limit: int) -> list[tuple[int, dict]]:
    """At most `limit` of `pairs`, in order. First, in each of equal runs of
    neighbours, the rows with the lowest and highest memory figures, so no peak (or
    dip) is thinned away; then, filling the rest of the limit, rows evenly spaced over
    all of them, so the points stay spread out whatever the memory does (flat, or
    never read)."""
    if len(pairs) <= limit:
        return pairs
    buckets = max(1, (limit // 2) // (2 * len(_KEPT_EXTREMES)))
    size = math.ceil(len(pairs) / buckets)
    kept = {0, len(pairs) - 1}
    for start in range(0, len(pairs), size):
        bucket = range(start, min(start + size, len(pairs)))
        for read in _KEPT_EXTREMES:
            known = [index for index in bucket if isinstance(read(pairs[index][1]), int)]
            if known:
                kept.add(min(known, key=lambda index: read(pairs[index][1])))
                kept.add(max(known, key=lambda index: read(pairs[index][1])))
    rest = [index for index in range(len(pairs)) if index not in kept]
    kept.update(_evenly(rest, limit - len(kept)))
    return [pairs[index] for index in sorted(kept)]


def thin(rows: list[dict], limit: int = MAX_ROWS) -> list[dict]:
    """At most `limit` of `rows`, in order, for a chart.

    The rows that measured the run's folder (one in fifteen) are thinned on their own,
    evenly, up to a quarter of the limit, so thinning the rest never leaves the
    folder's chart empty by chance. The rest keep, run by run, their highest and
    lowest process and GPU memory, so the charts' peaks match the run's summary.
    """
    if len(rows) <= limit:
        return rows
    indexed = list(enumerate(rows))
    # The run's own peaks, wherever they fell (a folder-measuring row among them).
    peaks = []
    for read in _KEPT_EXTREMES:
        known = [pair for pair in indexed if isinstance(read(pair[1]), int)]
        if known:
            peaks.append(max(known, key=lambda pair: read(pair[1])))
    sized = _evenly([pair for pair in indexed if "run_bytes" in pair[1]], limit // 4)
    others = _extremes([pair for pair in indexed if "run_bytes" not in pair[1]], limit - len(sized) - len(peaks))
    chosen = {index: row for index, row in [*sized, *others, *peaks]}
    return [chosen[index] for index in sorted(chosen)]


def summarise(rows: list[dict], step_rows: list[dict], device: str, duration_s: float) -> dict:
    """What a finished (or stopped) run keeps as its summary.

    The peaks are the highest of the samples, every two seconds, so a briefer peak
    between two samples is missed. The mean speed is all the tokens trained on over
    all the time the steps took (evaluations and saves left out): every step has the
    same batch, so it is the step count over the sum of each step's seconds per token.
    """
    rss = [row["rss_bytes"] for row in rows if isinstance(row.get("rss_bytes"), int)]
    gpu = [
        row["gpu"]["allocated_bytes"]
        for row in rows
        if isinstance(row.get("gpu"), dict) and isinstance(row["gpu"].get("allocated_bytes"), int)
    ]
    speeds = [
        row["tokens_per_s"]
        for row in step_rows
        if isinstance(row.get("tokens_per_s"), int | float) and row["tokens_per_s"] > 0
    ]
    return {
        "peak_rss_bytes": max(rss) if rss else None,
        "peak_gpu_bytes": max(gpu) if gpu else None,
        "mean_tokens_per_s": len(speeds) / sum(1 / speed for speed in speeds) if speeds else None,
        "duration_s": duration_s,
        "device": device,
    }


def gigabytes(value: int) -> str:
    """Bytes as a person reads them in a message: "1.2 GB" (a thousand million bytes)."""
    if value < 10**9:
        return f"{value / 10**6:.0f} MB"
    return f"{value / 10**9:.1f} GB"
