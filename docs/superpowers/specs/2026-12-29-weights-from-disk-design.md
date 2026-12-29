# Memory and disk: saved GPT weights read from their file, and what disk cannot do for training

Ticket lab-xtv ("Investigate real model and optimiser disk offload with measured memory").
The owner asked for the lab to use disk when memory is insufficient; on 29 December 2026 he
decided it should be built for this Mac (CPU and MPS). This is the design; the plan is
`docs/superpowers/plans/2026-12-29-weights-from-disk.md`. Written on `main` at `3a0285b4`.

## The question and the answer in one paragraph

A learner asks: "when my model does not fit in memory, can the lab use the disk instead?"
Measured on this Mac, the honest answer has three parts. **For running a saved GPT on the
CPU, yes, for real:** the weights can be read straight from the saved step file through a
private memory mapping, so the process never makes its own copy of them. For the lab's
largest allowed GPT (160.6 million parameters, 613 MiB of weights) that cut the peak
physical footprint added by a load from 2,488 MiB to 7 MiB for a full checkpoint, the load
from 4.7 s to 0.13 s, and the footprint while answering from 646 MiB to about 0, with
bit-identical scores and replies. **For training, no:** every update reads and rewrites
every weight, gradient and AdamW moment, so putting the moments on disk would write 1.2 GiB
to the disk per update for that model, making each MPS update at least nine times as long
as measured, to save at most half of the named arrays. **Swap is not offload:** it is the operating system
moving memory it chose, which the lab does not control and does not claim. The design builds
the first, measures and explains the second, and explains the third.

## What exists today (read in the code at `3a0285b4`)

| What | Where | What this design does with it |
| --- | --- | --- |
| Verified checkpoint reader: opens the step with `open_nonblocking`, checks it is a regular file, compares `step_file_version` (device, inode, size, mtime, ctime) of the open descriptor before and after `torch.load(stream, map_location="cpu", weights_only=True)` | `server/modellab/training/loop.py` `read_checkpoint_with_version` | Kept unchanged for training, resume and every other caller. The mapped reader is a sibling that keeps every one of its checks and maps the same descriptor |
| GPT rebuild for Explore and Chat: builds `GPT(config)` with random starting weights, then `load_state_dict(saved["model"])` copies the saved weights into them | `server/modellab/kinds/gpt_kind.py` `_rebuild`, `GPTKind.load`, `load_verified_gpt` | Phase 1 replaces the build-then-copy with a shapes-only build and `assign=True`, so the saved tensors become the model's (no second copy) |
| Pinned steps: a local step is a path; an archived step (on the archive disk) is an open descriptor exposed through a private `/dev/fd/N` symlink | `server/modellab/storage.py` `open_step`, `SavedStep.for_kind` | Mapping is refused for archived steps and for any step not on the data folder's own disk |
| Two most recent adapters cached, keyed by run, path, device, file version and catalogue; a cache hit re-checks the path's current version | `server/modellab/kinds/registry.py` `read_step`, `_verify_managed_load`, `forget_adapters` | Reused: a mapped adapter is cached and forgotten exactly as now; its mapping goes when the adapter does |
| Mapped token files for training input (`numpy.memmap` above 16 MiB, or forced by **Training data loading**) | `server/modellab/datasets/shards.py`; glossary "Training data loading", "Memory mapping", "Page cache" | Unchanged. The lesson names it as the other real use of a mapping in the lab |
| Named training arrays and runtime payload for a proposed GPT (weights, gradients, two AdamW moments, batch ids, key-value cache) | `server/modellab/kinds/memory.py` `gpt_memory`, `gpt_training_peak`; `web/src/features/train/MemoryEstimate.tsx` | Reused for the training section's per-run numbers. Not changed (lab-7va is working on weight-update measurement beside it) |
| Measured memory of a person's own training run (sampled RSS, MPS counters) | `server/modellab/hardware.py`; `web/src/features/runs/Hardware.tsx` | Linked from the training section as that run's own measurement |
| Physical footprint and lifetime peak footprint from `proc_pid_rusage` (`rusage_info_v4`) | `server/tests/training_peak_memory.py` `_footprint` | The bench child reads memory the same way (moved into a shared helper) |
| Cold start in new processes, with memory and load average, for size variants | `server/modellab/edge/` (Speed, size and quality) | Not changed. Its child gets the bytes over a pipe and never opens a file, so it cannot show a mapping; the new bench is separate and links to it |
| Key-value cache, measured | `server/modellab/inference/cache_lab.py` (Inside a reply) | Linked: the cache is a real cache-against-recompute trade, not disk |
| Glossary: Memory mapping, Page cache, Physical footprint, Resident memory (RSS) (two entries), Unified memory, AdamW moments, Rollback copies, Cold start, Full checkpoint | `docs/glossary.md` | Memory mapping is widened to weights; new entries listed under "Words" |

What the lab lacks: any load of saved weights that avoids a copy in RAM; any measurement of
load memory against load method; any teaching that separates saved files, mapped inputs,
RAM, device memory, swap and offload with numbers.

## What was measured for this design (29 December 2026)

All on the owner's Mac: Mac14,5, Apple M2 Max, 32 GiB, macOS 15.6.1 (build 24G90), internal
APFS solid-state disk; PyTorch 2.15.0 and Python 3.15.2 from the worktree's `server/.venv`.
The machine was shared with other agents; the load average is given with each table.
Disposable prototype scripts in the scratch folder, deleted afterwards; the shared model
lock was taken for every run. Files were made by the lab's own `GPT`, `make_optimiser` and
`training_step` (one step on random token ids, so a full checkpoint holds real AdamW
moments), saved with `torch.save` as the lab saves. Two shapes: the Medium preset with a
2,048-token vocabulary (6,658,560 parameters, 25.4 MiB of weights) and the largest shape
the Train form allows (12 layers, 16 heads, width 1,024, context 1,024, vocabulary 8,192:
160,593,920 parameters, 612.6 MiB of weights; snapshot 642,426,097 bytes, full checkpoint
1,927,304,610 bytes).

Each load ran in a fresh process. Three load methods: **ordinary** (today's: `torch.load`
of the open file, `GPT(config)` with random weights, `load_state_dict`), **no second copy**
(`torch.load` as today, `GPT` built on the meta device, `load_state_dict(assign=True)`, the
tie restored) and **mapped** (`torch.load("/dev/fd/N", mmap=True, weights_only=True)` of the
open descriptor, the same meta build and assign). Each process first built one tiny model on
the meta device and one on the CPU, as the server has by the time anything is loaded.
Memory: resident memory (RSS, `psutil`) and the physical footprint and its lifetime peak
(`proc_pid_rusage`, `rusage_info_v4`), each as the amount added since just after the
imports. Then one forward pass of a 32-token prompt (ids 1 to 32) and three greedy replies
of 64 tokens with the lab's `sampling.generate` and the key-value cache.

### Loading the largest GPT (three repetitions each, load average 4.4 to 5.9)

Median, with the range in brackets.

| Saved file | Load | Load time (ms) | First forward pass (ms) | Warm tokens a second | Peak footprint added (MiB) | Footprint while answering (MiB) | RSS while answering (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full checkpoint | ordinary | 4,652 (4,572–4,721) | 38 (37–41) | 61 (60–61) | 2,488 (2,484–2,488) | 646 (642–648) | 1,091 (646–1,253) |
| Full checkpoint | no second copy | 479 (379–521) | 57 (46–64) | 59 (50–61) | 1,839 (1,839–1,840) | 655 (648–658) | 672 (591–1,691) |
| Full checkpoint | mapped | 132 (130–136) | 66 (64–67) | 58 (57–58) | 7 (5–8) | about 0 (−1–1) | 650 (638–651) |
| Snapshot | ordinary | 3,077 (2,964–3,934) | 37 (32–40) | 61 (59–61) | 1,259 (1,258–1,259) | 649 (647–652) | 1,040 (842–1,219) |
| Snapshot | no second copy | 187 (167–197) | 59 (46–61) | 60 (49–63) | 625 (625–637) | 617 (616–622) | 644 (627–663) |
| Snapshot | mapped | 96 (91–99) | 62 (62–72) | 50 (39–57) | 10 (9–11) | 4 (4–6) | 654 (605–656) |

Every one of the 18 processes computed the same scores to the bit (SHA-256 of the
float32 logits) and the same reply; the tied output layer was the embedding table itself in
every model (`head.weight is tok_emb.weight`).

### Loading the Medium GPT (three repetitions each, load average 9.7 to 12.9)

| Saved file | Load | Load time (ms) | Peak footprint added (MiB) | Footprint while answering (MiB) | RSS while answering (MiB) |
| --- | --- | --- | --- | --- | --- |
| Full checkpoint | ordinary | 247 (216–298) | 101 (98–106) | 26 (24–31) | 115 (114–119) |
| Full checkpoint | mapped | 104 (83–107) | 6 (5–7) | 1 (0–1) | 47 (27–47) |
| Snapshot | ordinary | 218 (204–225) | 51 (46–52) | 26 (22–29) | 67 (63–69) |
| Snapshot | mapped | 108 (79–113) | 4 (3–6) | 2 (−2–3) | 47 (46–47) |

Warm generation was 390 to 570 tokens a second both ways; the difference was within the
spread. An untied Medium model (separate output layer) was also identical to the bit both
ways and stayed untied. Without the warm-up build, a new process's mapped load of Medium
took 541 to 1,177 ms: the first build on the meta device in a process costs time (which
part of the warm-up accounts for it is not verified). The bench warms up the same way.

### What the numbers say

- The ordinary load holds the weights twice at its peak (the saved copy and the model's
  random ones), and four times for a full checkpoint, whose two AdamW moments are decoded
  although nothing uses them to generate. Most of its time is drawing random starting
  weights that are then overwritten.
- **No second copy** removes the random model: peak halves for a snapshot, falls by one
  weight-sized copy for a full checkpoint, and the load is about ten times faster. It needs
  no mapping, so it works on every platform and every disk.
- **Mapped** removes the process's own copy altogether. The pages of the file that a
  forward pass reads are counted in RSS (about the weights' size once a reply has touched
  every weight), but not in the footprint, which counts memory written by the process. The
  moments in a full checkpoint are never read, so never resident.
- The cost is the first forward pass: 62 to 72 ms against 32 to 41 ms for the largest
  model, as pages are brought in from the file (here from the page cache: the files had just
  been written, and an unprivileged user cannot empty that cache, so a read from the disk
  itself was not measured). Warm generation did not differ measurably.
- On a 32 GiB Mac every model the Train form allows fits in memory either way; the saving
  matters when several things are open at once (two cached adapters, a training run, Ollama)
  and for the moment of loading, when the ordinary path briefly needs four times the weights.

### Identity, changes and a disk that goes away (Medium snapshot, macOS)

| Case | What happened |
| --- | --- |
| The step's name replaced by another valid file after the descriptor was opened and checked, before the mapped load | The model computed the original file's scores: `/dev/fd/N` names the open file, not the path. The descriptor's ctime changed (its link count fell), so the version check reports a change |
| The file unlinked while the mapped model was in use | It kept answering with the same scores |
| `/dev/fd/N` on macOS | `stat` gives the open file's inode and size; opening it duplicates the descriptor, **sharing its offset**: a second `torch.load` of the same descriptor failed ("mmap can only be used with files saved with ...") until the offset was set back to 0 |
| The file written in place after mapping (the middle, or every tensor byte), before or after the first use | The model's scores did not change; the descriptor's version did. A minimal test with Python's `mmap` and with `torch.UntypedStorage.from_file` gave the same: a private mapping kept the content it had when mapped, even for pages not yet read. A shared mapping saw each write |
| The file truncated to 4,096 bytes after mapping | The process carried on with the same scores |
| The file on a disposable 64 MB APFS disk image, the image force-detached while the model was mapped (before or after its first use) | The process was killed by `SIGBUS` (return code −10) at its next forward pass |

The private-mapping behaviour is what makes a mapped file an immutable backing on this Mac:
once mapped, the weights cannot change under the model. It is measured, not a documented
promise, so the lab checks it on the data folder's disk each time the server starts (below).
On Linux, `mmap(2)` says it is unspecified whether later changes to the file show in a
private mapping, and documents `SIGBUS` for a read past the end of a shortened file
(to be read and quoted with a date in phase 5); it was not measured here, so Linux is refused.

### Where training memory goes (three updates each, `load_before` 5.7 to 7.2)

The lab's `GPT`, `make_optimiser` and `training_step`; random token ids; dropout 0.

| Model, device, batch × context | Weights | Gradients | AdamW moments | Named arrays | Measured |
| --- | --- | --- | --- | --- | --- |
| Largest, CPU, 1 × 1,024 | 612.6 MiB | 612.6 MiB | 1,225.2 MiB | 2,450.5 MiB | footprint after: +1,892 MiB; lifetime peak footprint: +2,230 MiB; RSS after: +3,776 MiB |
| Largest, MPS, 1 × 1,024 | 612.6 MiB | 612.6 MiB | 1,225.2 MiB | 2,450.5 MiB | `torch.mps.current_allocated_memory`: 2,450.5 MiB; driver: 4,126.7 MiB; footprint after: +4,888 MiB |
| Medium, CPU, 16 × 256 | 25.4 MiB | 25.4 MiB | 50.8 MiB | 101.6 MiB | lifetime peak footprint: +841 MiB (activations dominate) |
| Medium, MPS, 16 × 256 | 25.4 MiB | 25.4 MiB | 50.8 MiB | 101.6 MiB | current: 109.9 MiB; driver: 1,104.7 MiB; footprint after: +1,214 MiB |

On MPS the allocator's current figure after the updates was exactly the named arrays for
the largest model. A steady update of the largest model took 1,707 ms on the CPU and 240 ms
on MPS (load average 6.8 to 7.3). Writing 1,342,177,280 bytes to the data folder's disk with
`fsync` took 2.31 s (about 554 MiB a second); reading it back took 0.16 s from the page cache
(the disk itself was not measured, as above).

Worked out from those (not measured as a feature): keeping the two moments on disk would
save at most 1,225 MiB of the 2,450 MiB of named arrays (half; a quarter of the measured MPS
footprint), and AdamW reads and rewrites every moment every update, so each update would
write 1,225 MiB, at least 2.2 s at the measured write rate: about nine times the MPS update
and more than doubling the CPU one, before reading the moments back. A thousand updates would
write 1.28 TB to the disk. The scratch encoder's rollback copies (weights and optimiser state
kept before each update, `training/embedding.py` `_checked_adamw_step`) are at most 3 MiB
for its largest vocabulary (276,960 parameters at 8,192 tokens, from
`embedding_input.parameter_count`), so there is nothing there to offload. The GPT loop keeps
no rollback copies.

## Decisions taken, for the owner to overrule

1. **Build only the inference part: saved GPT weights read from their file on the CPU.**
   Options: (a) this; (b) also offload AdamW moments or gradients during training; (c) a
   general "use disk as memory" switch. Recommendation (a): the measurements above show (b)
   would multiply update time and write terabytes to the disk to save at most half of the
   named arrays, for models that already fit in this Mac's memory; (c) would be cosmetic,
   since the operating system's swap already does that and the lab cannot do it better.
   Training offload is explained and its arithmetic shown from the person's own run.
2. **Two mechanisms, shipped in order.** First "no second copy" on every platform and disk
   (it is safe everywhere and removes the larger half of the peak and most of the load time);
   then the mapping where it is safe. Each phase can be reviewed and reverted alone.
3. **Mapping is automatic where eligible, with no setting in the app.** A switch for the same
   numbers would be a choice without a trade the person needs to make; the bench lets the
   person compare all three loads on their own model instead. One environment variable,
   `MODELLAB_MAPPED_WEIGHTS=0`, turns the mapping off (documented in
   `docs/environment-variables.md`), as a way out if a future macOS changes the behaviour
   the probe checks.
4. **No copy of the weights is made anywhere.** The backing is the saved step file itself, in
   the run's folder, already counted by Storage and removed by delete and reset. A cloned
   private copy (APFS `fclonefileat` from the verified descriptor) was considered and
   rejected: the measured private-mapping behaviour already keeps the mapped weights from
   changing, and a clone would add a new stored file, its cleanup and Linux differences.
5. **Mapping is refused on Linux, on MPS and on CUDA**, each with a stated reason (below),
   and for steps on the archive disk or any disk other than the data folder's. Tests of the
   mechanism itself (parity, ties, identity) still run on Linux, where the mechanism works but
   is not used by the server.
6. **Only Explore and Chat's loads (`GPTKind.load` through `registry.read_step`) map.**
   `load_verified_gpt` (comparisons, Speed, size and quality, the model tree, the n-gram
   comparison, the training lesson) gets phase 1's "no second copy" and keeps an in-memory
   copy; extending the mapping to it is a later, separate change once the bench has measured
   it. Training and resume are not changed.
7. **The lesson's bench measures in fresh child processes that inherit the verified
   descriptor** (`pass_fds`), so the child neither opens a path nor sees the data folder, and
   each method starts from the same empty process.
8. **The training section uses the run's own estimate and recorded measurements; it does
   not run training.** The person's own training is already measured by the run's Hardware
   panel; a second live training bench would duplicate `tests/training_peak_memory.py`.

No question needs the owner. One optional measurement is listed under "What could not be
established".

## How the mapped load works

### Eligibility (`server/modellab/kinds/mapped_weights.py`, new)

`eligibility(node: os.stat_result, fd: int, device: str, data_dir: Path) -> Eligibility`, called with
the `fstat` of the descriptor the reader holds, returns `Eligibility(mapped: bool, reason: str
| None)`. In this order, the first that applies:

| Condition | Reason shown (exact words) |
| --- | --- |
| `MODELLAB_MAPPED_WEIGHTS` is `0` | "Reading weights from their file is turned off (MODELLAB_MAPPED_WEIGHTS=0)." |
| device is `cuda` | "Reading weights from their file is not used with CUDA: it has not been tested on a CUDA machine." |
| device is `mps` | "On MPS the weights are copied into the GPU's memory, so a mapping would not keep them out of memory; it was not measured, so it is not used." |
| `sys.platform` is not `darwin` | "Reading weights from their file is only used on macOS, where it was measured. On Linux a private mapping may show later changes to the file, and a shortened file stops the process." |
| the open descriptor's `st_dev` differs from the data folder's, or the data folder's differs from the home folder's (this covers an archived step on an archive disk and a step in a named location on another disk) | "This step is on a disk other than the lab's own, which could be unplugged. A mapped file whose disk goes away stops the lab, so its weights are copied into memory." |
| the volume probe has not passed on this server run for this `st_dev` | "This disk did not pass the lab's check that a mapped file keeps its content, so the weights are copied into memory." |
| the file does not start with the ZIP signature `PK\x03\x04` (`os.pread(fd, 4, 0)`, which leaves the offset alone) | "This saved step uses an older file format that cannot be mapped." |

Otherwise mapped. The reason is part of the adapter's description (below) and the bench.

### The volume probe

Once per server process per `st_dev`, on the first eligible load: in
`<data>/memory-and-disk/probe/`, write a 1 MiB file of byte `0x01`, then run a short child
(`python -B -P -c`, no PyTorch import, the probe file's descriptor inherited) that maps it
privately with Python's `mmap` (`MAP_PRIVATE`, `PROT_READ`), reads page 10, signals, waits
while the parent overwrites the whole file with `0x02` with `fsync` and then truncates it to
4,096 bytes, reads page 10 again and reports. It passes when the child exits 0 and both
reads are `0x01`. A child killed by a signal fails the probe without harm to the server. In
the server process, `torch.serialization.get_default_mmap_options()` must equal
`mmap.MAP_PRIVATE` (a test pins it), so PyTorch's mapping is the kind the probe checked.
The file is removed in a `finally`; a start-up sweep removes a probe folder left by a killed
server. Time limit: the child's 10 s (to be measured in phase 2; the prototype's took well
under a second).

### Reading (one reader, one open)

The existing reader gains two keywords: `read_checkpoint_with_version(path, *,
max_checkpoint_bytes=None, expected_version=None, map_if: Callable[[os.stat_result, int], bool] |
None = None, on_map_failed: Callable[[Exception], None] | None = None)` in `training/loop.py` (unlocked). Every check and error stays as it is and in the
same order: `require_regular_step` on the path's mode; open with `storage.open_nonblocking`;
`fstat` the descriptor; regular file; version against `expected_version`; size limit. Then,
only when `map_if` is given and returns true for that `fstat`: `os.lseek(fd, 0, SEEK_SET)` (the
shared offset, measured above) and `torch.load(f"/dev/fd/{fd}", map_location="cpu",
weights_only=True, mmap=True)` in place of `torch.load(stream, ...)`; then `fstat` again and
compare, as now. Without `map_if` (every other caller) nothing changes. `mapped_weights.py`
supplies the `map_if` that calls `eligibility` and keeps the `Eligibility` it decided, so the
decision is made on the descriptor that is read, in one open. The descriptor is closed when the
reader returns; the mapping keeps the open file alive for as long as the model's tensors exist.

Why there is no time-of-check gap: every step after the first `fstat` names the file
through `/dev/fd/N`, which the kernel resolves in this process's descriptor table, not
through the run's folder. PyTorch opens `/dev/fd/N` three times (`_open_file_like`,
`os.path.getsize`, `UntypedStorage.from_file`); on macOS each is a duplicate of descriptor
N. Nothing else closes N while the function holds it. A test replaces the step's name between
the check and the load and asserts the model's scores are the original file's (phase 2).

### Rebuilding without a second copy (phase 1, `_rebuild` in `gpt_kind.py`)

Under `GLOBAL_RNG_LOCK` and `fork_rng` as today, `GPT(model_config(...))` is built inside
`torch.device("meta")`, then `load_state_dict(saved["model"], strict=True, assign=True)`.
Then, before the model is used:

- every saved weight must be `torch.float32` (with `assign=True` the saved tensor's type
  becomes the model's, where the ordinary path converted into float32); otherwise the
  ordinary path is used, so an unusual file behaves exactly as today;
- with `tie_weights`, the saved `tok_emb.weight` and `head.weight` must share storage
  (`data_ptr` equal, as `torch.save` keeps them); then `model.head.weight =
  model.tok_emb.weight` restores the tie that `assign` breaks (measured: after `assign` the
  two were distinct parameters over the same storage). If they do not share storage (an
  edited file), the ordinary path is used: there, the later key's values win, and the
  fallback keeps that;
- no parameter or buffer may still be on the meta device (an architecture switch that adds a
  buffer would otherwise fail later, far from the cause): a `LabError
  "checkpoint_unreadable"` as now.

The mapped load uses the same rebuild. `model.to(device)` follows for the in-memory path as
today; a mapped model is CPU only.

### What the adapter says

`GPTAdapter.weights_backing: {"mapped": bool, "reason": str | None, "file_bytes": int}`,
set by `GPTKind.load` and included in `describe()` (`ArchInfo` gains optional
`weights_backing`). Explore's model details show one line: "Weights read from the saved
file (not copied into memory)" or "Weights copied into memory: <reason>", with a link to the
lesson. Chat shows nothing new.

### Lifetime, deletion, privacy, cancellation and restart

- **Disk held.** A mapped adapter keeps its step file's blocks in use until the adapter is
  dropped, even if the file is deleted: at most the two cached adapters plus any in a running
  request. Every path that deletes or replaces step files already calls
  `registry.forget_adapters` (run deletion, retention, archive moves, reset, retraining);
  phase 2 audits them and adds a test per path that the adapter's storage is released
  (a `weakref` to the model is dead after `forget_adapters` and `gc.collect()`).
- **Storage.** No new stored file except the probe (1 MiB, for under a second, inside
  `<data>/memory-and-disk/`) and bench records. Storage's row for the lesson counts that
  folder; reset removes it.
- **Privacy.** The mapping reads the run's own file; nothing is copied, written or sent. A
  bench of a private run is refused until confirmed, as Speed, size and quality does, and its
  record is marked private.
- **Cancellation and resume.** Loading is a single call with nothing to resume. If the mapped
  `torch.load` raises `RuntimeError` or `ValueError` (not a memory error), the reader seeks the
  same descriptor back to 0 and reads it in memory, and the reason becomes "The mapped read
  failed (<error type>); the weights were copied into memory." On restart nothing persists: the
  probe runs again; the probe folder is swept.
- **Something changes the file while it is mapped.** On this Mac the model keeps the verified
  content (measured, and checked by the probe). The next cache hit sees the new version by
  path and loads again, as now.

## The lesson: "Memory and disk" (`/memory-and-disk`)

For: someone who has trained a GPT here and wants to know what happens when memory runs
short, and what the disk can and cannot do about it. Placed in the same Map group as Speed,
size and quality (`web/src/app/nav.ts`). Afterwards the person can say where each kind of
memory goes in their own model (weights, gradients, moments, activations, cache), measure
three ways of loading it on this Mac and read the result, and explain why the lab maps
weights for answering but does not put training on the disk.

### Sections

1. **What this is for.** One paragraph before any term: "Your model's numbers live in a file
   on the disk. To answer, the processor needs them in memory. This page measures how much
   memory each way of getting them there takes, on this Mac, with your own model." Next
   action: pick a saved step.
2. **Five places a model's numbers can be.** A labelled diagram (`ProcessFlow`, mode
   `example`) of the saved file on the disk, the page cache, the process's own memory, the
   GPU's memory (the same chips on this Mac: unified memory), and swap; arrows for what each
   load does. Its text twin is the component's table. One sentence each; the token-file
   mapping on Train named as the other real use of a mapping in the lab. Swap gets its own
   sentence: "macOS moves memory to its swap files when RAM is short; the lab does not choose
   what goes there and does not count it as part of the model." The system's swap in use is
   shown as read by `psutil.swap_memory()` when the page opens (measured, system-wide).
3. **Measure your model three ways** (the bench). The person picks a run and saved step
   (newest first; snapshot or full checkpoint, both labelled). **Measure** runs ordinary, no
   second copy and mapped, three repetitions each, alternating, each in a fresh process. The
   page shows progress by step and **Stop**.
4. **What happened, step by step.** Three lanes (`ProcessFlow` `lanes`, mode `recorded`): read
   the file, build the model, put the weights in, first reply; each box with its measured
   milliseconds and the footprint added after it. The mapped lane's "put the weights in" box
   says "0 bytes copied".
5. **The numbers.** The table of section "Loading the largest GPT" for the person's model:
   load time, first forward pass, warm tokens a second, peak footprint added, footprint and
   RSS while answering, the load average before and after, with medians and ranges computed
   in the web app from raw rows. Then "Same answer?": the scores' SHA-256 for each method and
   "identical to the bit" or the first differing method in words.
6. **Why RSS and the footprint disagree.** A worked example from the person's numbers: "The
   mapped model's RSS rose by 650 MiB while its footprint rose by 0: RSS counts every page of
   memory the process can read without waiting, including the file's pages; the footprint
   counts what the process itself wrote. The ordinary model wrote its copy, so it counts in
   both." A two-bar chart per method (RSS and footprint) with its table twin.
7. **What you trade.** The first forward pass's extra milliseconds, the case where mapping is
   refused and why (the eligibility reasons above, the one that applies here in bold), and the
   measured `SIGBUS` on a detached disk image in one sentence, as the reason for the disk rule.
8. **Training is different.** From the person's run's own `gpt_memory` estimate: weights,
   gradients and moments as a stacked bar to scale, activations and working space marked
   "not counted here; measured on the run's Hardware panel" with the link. Then the arithmetic
   of moments on disk for this run: bytes written per update (`adamw_moment_bytes`), at the
   recorded write rate, against the run's own measured update time where the run recorded
   one (Runs, where the time goes), else the recorded largest-model times, labelled as such.
   One paragraph each, in plain words, on two things that are not offload: **activation
   checkpointing** (recomputing activations in the backward pass instead of keeping them;
   not in the lab's loop; to be quoted with a date) and **saved checkpoints** (files to load
   from later).
9. **What this means for you, and what to do next.** Three sentences from the result: whether
   this model is mapped in Explore and Chat (and if not, why), what the saving was, and the
   next action (open Explore; or, for a model that does not fit, a smaller shape on Train).

Recorded example: with no saved GPT, or before measuring, the page opens the owner's recorded
bench (phase 5), labelled with its date, machine and load average, and the training section
uses this design's recorded table.

### Every figure, and how it is measured

| Figure | How |
| --- | --- |
| Load time | Child: `perf_counter` from just before the descriptor is first read to the model in eval mode; the child warms up first (one meta-device and one CPU build of a 1-layer model) |
| First forward pass | One `GPT.forward` of the prompt under `no_grad`, wall clock |
| Warm tokens a second | Three replies of 64 tokens, greedy, key-value cache on, `sampling.generate`; tokens over seconds per reply; median |
| Footprint, peak footprint | `proc_pid_rusage(getpid(), 4)`, `ri_phys_footprint` and `ri_lifetime_max_phys_footprint`, less the reading after the warm-up |
| RSS | `psutil.Process().memory_info().rss`, less the reading after the warm-up |
| Same answer | SHA-256 of the float32 logits of the forward pass; equal across methods or not |
| Prompt | The first 32 ids of the run's own held-back split (`prepare_inputs` as Speed, size and quality reads it), else ids 1 to 32 when the dataset is gone, said in words |
| Load average | `os.getloadavg()` before and after each child |
| Swap in use | `psutil.swap_memory().used` when the page opens; system-wide |
| Training arrays | `kinds/memory.py` `gpt_memory` for the run's config (calculated, labelled so) |
| Moment bytes per update | `adamw_moment_bytes`; disk rate recorded on 29 December 2026 (1,342,177,280 bytes in 2.31 s), labelled recorded |

Too few values: a method whose child failed shows "not measured: <reason>"; medians and
ranges need all three repetitions, else the single values are listed without a median.

### States

Loading; empty (no saved GPT: "Train a GPT on Train, or read the recorded example below");
error with retry for each query; a bench already running (busy, with its progress); Stop
pressed (nothing kept); a child that never became ready (start-up limit, in words); a private
run awaiting confirmation; mapping refused here (the bench still measures the other two
methods and says why the third is missing); the dataset gone (fixed prompt, said); a saved
bench whose run was since deleted (opens; the run link says it is gone). Keyboard order
follows reading order, a live region for progress, tables in `TableScroll`, no page scroll at
390 px, both themes, reduced motion, colour and type tokens only.

### Words (new glossary entries)

**Offload** (weight offload, optimiser offload): keeping part of a model's numbers somewhere
other than the memory the computation uses, and moving them in when needed; the lab reads
saved weights from their file on the CPU and does not offload training. **Swap** (swap
file): disk space the operating system uses for memory it moves out of RAM. **Private
mapping** (copy-on-write mapping): a mapping whose writes stay in the process; on this Mac it
also kept the content it had when mapped (measured). **Meta device**: PyTorch's device for
tensors with a shape and no numbers, used to build a model without allocating its weights.
**Activation checkpointing**: keeping fewer activations in the forward pass and recomputing
them in the backward pass; not a saved checkpoint and not in the lab's loop. **Bus error
(`SIGBUS`)**: the signal that stops a process reading a mapped page that can no longer be
read. **Memory mapping** is widened to weights. Each says what the lab's code does with it.

## Server pieces

- `server/modellab/kinds/mapped_weights.py` (new): `Eligibility`, `eligibility`,
  `volume_probe(data_dir) -> bool` (cached per `st_dev` per process), `Decider` (the `map_if` and `on_map_failed`
  callables, keeping its `Eligibility`).
- `server/modellab/training/loop.py`: the `map_if` and `on_map_failed` keywords of `read_checkpoint_with_version`.
- `server/modellab/kinds/gpt_kind.py`: `_rebuild` as above; `GPTKind.load` chooses mapped
  or in-memory from `eligibility` and sets `weights_backing`. The kind interface is unchanged:
  `GPTKind.load` still receives a path (for an archived step, `SavedStep.for_kind`'s private
  link to `/dev/fd/N`, which the reader's `open` follows to the pinned file), and the disk rule
  is decided from the descriptor the reader opened, so `registry.py` needs no change beyond the
  release test.
- `server/modellab/kinds/base.py`: `ArchInfo.weights_backing` (optional).
- `server/modellab/memory_disk/` (new, phase 3): `worker.py` (the child), `host.py`
  (`child_exchange.exchange` per child, start-up 120 s, Stop kills the group), `service.py`
  (one bench at a time; a training run in progress does not stop it, it is recorded beside the
  load average, as the edge bench does), `store.py` (`<data>/memory-and-disk/<id>/bench.json`, written in
  `.making-<id>` and renamed), `routes.py` (`/api/memory-and-disk`: `GET /overview` (eligible
  runs, this machine's eligibility reason, swap in use; starts nothing), `POST /benches`
  (`run_id`, `step`, `confirm_private`), `GET /jobs/{id}`, `POST /jobs/{id}/cancel`,
  `GET /benches`, `GET /benches/{id}`).
- `bench.json` version 1: `id`, `made_at`, `run` (`run_id`, `step`, `file_kind`,
  `file_bytes`, `parameters`, `private`), `conditions` (`load_before`, `load_after`, `python`,
  `torch`, `machine`, `macos`), `eligibility` (`mapped`, `reason`), `methods` (each `id`,
  `available` or `reason`, raw `repetitions` with every figure above), `prompt_source`. At most
  64 KiB; at most 20 benches kept (oldest removed first, said on the page).
- Shared files: `app.py` (router, service, stop), `deletion_kinds.py` (kind
  `memory-disk-bench`), `reset_data.py` (named in the description), Storage's row,
  `source/excerpts.py` (excerpts `mapped_read`, `no_second_copy`), `docs/glossary.md`,
  `docs/environment-variables.md`.
- Memory helper: `_footprint` moves from `tests/training_peak_memory.py` into
  `server/modellab/memory_readings.py` (new, unlocked), used by the test helper and the bench.

## Rules that bind it

- **Source locks.** `server/modellab/training/worker.py`, `kinds/gpt2_kind.py`,
  `training/custody.py`, `training/auxiliary.py` and the tuning and fine-tuning files are
  locked; none is edited. Edited, all unlocked (checked against every
  `runtime/*/source-hashes.json` on 29 December 2026): `training/loop.py` (the `map_if` and `on_map_failed`
  keywords), `kinds/gpt_kind.py`, `kinds/base.py`; `kinds/registry.py` and `storage.py` are read,
  not changed. The locked `training/worker.py` calls `read_checkpoint` without the new keywords,
  so its behaviour and identity are unchanged.
  `python scripts/relock.py --check` unchanged after each phase.
- **Nothing connects out.** The bench and probe start local children only.
- **Fresh clone on Linux.** Mechanism tests (parity, ties, identity, fallback) run on Linux
  and macOS; the server's eligibility refuses Linux, tested on both; the probe, private-mapping
  and disk-image tests are macOS-only and skip elsewhere with "needs macOS's private-mapping
  behaviour" or `needs_hdiutil`; footprint figures skip off macOS.
- **No new dependency.** PyTorch's `torch.load(mmap=True)`, the standard library's `mmap`,
  `psutil` (already a dependency) and `ctypes` for `proc_pid_rusage` (already used in tests).
- **Teaching text** says only what was measured or what the code does; outside claims below
  stay off the page until quoted.

## Outside claims the lesson would like (all not checked)

To be read and quoted with a date in phase 5, in a session the owner allows to connect; any
that cannot be sourced is dropped: PyTorch's `torch.load` documentation on `mmap`; the
PyTorch recipe on loading with `assign=True` and the meta device; `mmap(2)` on Linux on
private mappings and `SIGBUS`; Apple's documentation on how macOS reclaims clean file-backed
pages and on swap (until then the page says only that the file's pages are counted in RSS and
not in the footprint); PyTorch's `torch.utils.checkpoint` on activation checkpointing;
DeepSpeed's and Accelerate's documentation on offload, named only as "other tools offload
on other hardware" with the quotation.

## Testing and acceptance

- **Parity.** For tied and untied models and each architecture switch (`use_position`,
  `use_layer_norm`, `use_mlp`, `use_residual` off), snapshot and full checkpoint: the scores
  for a fixed prompt are equal to the bit (`torch.equal`) between the ordinary path, no second
  copy and mapped, and `generate` gives the same ids for a fixed seed, with and without the
  cache. Same tokeniser: the adapter's tokeniser JSON equals the ordinary path's.
- **Ties.** `head.weight is tok_emb.weight` after either new path when tied; distinct storage
  when untied; a crafted tied-config file whose head differs falls back and matches the
  ordinary path's scores; a float16 tensor falls back.
- **Identity.** Replace the step's name between the reader's first `fstat` and `torch.load`
  (a hook in the test): scores are the original's and the version check reports the change.
  `/dev/fd/N` resolves to the descriptor's inode. Offset: two mapped reads of one descriptor
  both succeed.
- **Removable disk.** On a disposable disk image (`needs_hdiutil`): a step there is refused
  with the "other disk" reason; the probe child on a detached image fails and the server
  survives; the documented `SIGBUS` is reproduced in a child only.
- **Archive.** An archived step is loaded in memory with the archive reason.
- **Platforms.** Eligibility refuses Linux, MPS and CUDA with the exact reasons (platform and
  device patched, and on Linux for real); `MODELLAB_MAPPED_WEIGHTS=0` refuses.
- **Lifetime.** Unlinking the file while mapped: still answers. Each deletion path that
  replaces or removes steps: the adapter is gone after `forget_adapters`.
- **Memory (opt-in, macOS).** Behind the existing `MODELLAB_TEST_MEASURE_MEMORY=1`
  (`needs_memory_measurement`) and macOS: a fresh-process test, through the bench child, that
  the mapped load's peak footprint added is under 25 % of the weights' bytes for a Medium
  snapshot (measured: 3 to 6 MiB of 25.4 MiB), and that the ordinary load's peak exceeds the
  no-second-copy load's by at least half the weights' bytes (measured for the largest: 1,259
  against 625 MiB, a difference of 634 MiB for 613 MiB of weights; Medium's difference was not
  measured, so the phase 3 builder measures it before fixing this margin). The margins allow for a busy machine;
  the exact figures go on the page from the bench, not from this test.
- **Bench.** Fake-child tests for progress, Stop, a child that never becomes ready, a failed
  method, the private confirmation and the record's limits; one real bench on a Tiny fixture
  run on the CPU (seconds); fixture JSON made by the server code with a drift test.
- **Screen.** Vitest for every state and each figure's words from fixture rows; Playwright for
  the page at 390 px and keyboard order, against the fixture.

## Risks and what a reviewer should press on

- **The private-mapping behaviour is measured, not promised.** The probe is the guard; press on
  whether it checks what PyTorch's mapping does (the test pinning `MAP_PRIVATE` as PyTorch's
  default) and whether a failed probe can ever leave the server mapping.
- **`/dev/fd` semantics.** The shared offset is real (measured); any other code reading the
  same descriptor concurrently would race. The reader owns its descriptor.
- **A disk that goes away kills the server, not a request.** The rule is "the data folder's
  disk, which is the home folder's disk". If the data folder itself is on an external disk the
  mapping is refused; press on whether `st_dev` equality is enough. On this Mac `/`, the home
  folder, `/private/tmp` and the repository all reported the same `st_dev` (16777231), although
  `df` lists the system and data volumes separately; that a disposable disk image reports a
  different one is asserted by a phase 2 test, not yet checked.
- **Assign keeps the saved tensors' properties.** dtype and ties are checked; press on
  strides (`state_dict` tensors are contiguous; a test asserts it for every saved tensor) and on
  `requires_grad` (`load_state_dict` keeps the module's flag; nothing changes it, and generation
  runs under `no_grad`).
- **First-token latency.** About 25 ms more for the largest model, measured from the page
  cache; from the disk itself it was not measured.
- **Writes through a mapped adapter.** A caller that wrote into the weights would copy those
  pages into the process (correct, and the saving lost); none does today: the audit lists the
  adapter methods.

## Phases (each one builder and one reviewer)

1. **No second copy.** `_rebuild` with the meta build, `assign`, dtype, tie and meta checks
   and the ordinary fallback, for every caller of `_rebuild`. Server only; tests: parity, ties,
   fallback, RNG not advanced. Needs no quiet machine.
2. **Mapped weights for Explore and Chat on this Mac.** `mapped_weights.py`, the probe,
   eligibility, the reader's `map_if`, `GPTKind.load`, `weights_backing` in `describe()`, the
   environment variable. Tests: parity, identity, archive, other disk and detached image
   (macOS), Linux, MPS and CUDA refusals, lifetime per deletion path.
3. **The bench.** Child, host, service, store, routes, deletion kind, Storage, reset, the
   memory helper, fixture. Tests as above; the opt-in memory test.
4. **The screen.** `web/src/features/memoryDisk/`, the route and Map card, Explore's line,
   glossary entries, environment variables doc. Vitest and one Playwright spec.
5. **Recorded runs and guide.** On a quiet machine: the owner's recorded bench of a Medium
   and of the largest shape; the training table re-measured beside it; `docs/memory-and-disk.md`
   guide, `docs/CURRENT-STATE.md`, outside claims quoted or dropped, screenshots. Needs a quiet
   machine and, for the quotations, a session allowed to connect.

## What is deliberately left out

Training offload of gradients or moments, on any device (measured reason above). Mapping on
MPS (weights must be in the GPU's memory to compute; not measured) and on CUDA (untested
here). A "use disk as memory" switch. Any change to swap. Mapping archived or external-disk
steps. A cloned or converted weights file. Mapping for `load_verified_gpt` callers (decision 6).

## What could not be established

- A read from the disk itself (an empty page cache): an unprivileged user cannot empty it.
  The first forward pass's cost from the disk is therefore not known; the page says "from the
  page cache".
- How macOS reclaims mapped pages under memory pressure: making pressure on a shared machine
  would disturb other work. Optional for phase 5 on a quiet machine with the owner's consent:
  `memory_pressure -l warn` for a few seconds while a mapped and an ordinary child each hold a
  model, recording their footprints. Until then the page does not claim it.
- Whether the private-mapping behaviour holds on file systems other than APFS (the probe decides
  on the machine).
