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
bit-identical scores and replies. The file's pages are still in RAM as the page cache (the mapped
load's RSS while answering still rose by about the weights' size); what goes is the process's
own copy. The design
review found that a hole punched in the file reaches a private mapping, so a mapped model also
checks its file's version around every use. **For training, no:** every update reads and rewrites
every weight, gradient and AdamW moment, so putting the moments on disk would write 1.2 GiB
to the disk per update for that model (1.28 TB in a thousand updates), making each MPS update
about nine times as long at the write rate measured on a busy machine, to save at most half of
the named arrays. **Swap is not offload:** it is the operating system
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

**Measured again by the design review (29 December 2026, load average 3.2 to 4.8; standard
library `mmap` in a reader child, the file changed by the parent; 1 MiB and 64 MiB files;
both `PROT_READ` and `PROT_READ | PROT_WRITE` private mappings, the second being what
PyTorch's `UntypedStorage.from_file` makes; pages untouched and touched before the change):**

| Change made by another process after the private mapping | What the mapping read afterwards | Version (`step_file_version`) |
| --- | --- | --- |
| `write` over the whole file, with and without `fsync` | the old bytes | changed |
| 16-byte `pwrite` inside an untouched page | the old bytes | changed |
| writes through the writer's own `MAP_SHARED` mapping | the old bytes | not checked |
| `F_NOCACHE` writes (file made with and without `F_NOCACHE`) | the old bytes | not checked |
| truncated to 4,096 bytes; truncated and extended back; truncated to 0 and rewritten | the old bytes, no `SIGBUS` | changed |
| unlinked | the old bytes | ctime changed |
| **`fcntl(F_PUNCHHOLE)` over the whole file (APFS frees the blocks)** | **zeros, in untouched and touched pages, both protections** | **mtime and ctime changed** |
| The same punch on a mapped saved GPT (6 layers, width 512, vocabulary 8,192) | **different scores** (SHA-256 of the logits changed) | mtime and ctime changed |
| A disposable APFS disk image (`hdiutil`) | `st_dev` 16777243, against 16777231 for `/`, the home folder, the scratch folder and the PyTorch library in `server/.venv`; `diskutil info` says "Device Location: External", "Removable Media: Removable", "Protocol: Disk Image"; `/` says "Internal", "Fixed" | |
| That image force-detached while an 8 MiB file on it was mapped privately and one page had been read | the child was killed by `SIGBUS` (exit status 138) on reading **the page it had already read** | |

So a private mapping is **not** an immutable backing on this Mac: it keeps its content through
writes and truncation, but a hole punched in the file reaches pages the process has already
read, and the model then computes with numbers the lab never verified. Every change that
reached the mapping also changed the file's modification time. The lab therefore relies on two
things, both checked on each disk by the probe each time the server starts (below): the private
mapping keeping its content through writes and truncation, and a change that does reach the
mapping changing the file's version, which the mapped adapter checks around every use
("Checking the file while the weights are in use", below). Neither is a documented promise:
macOS's `mmap(2)` page says only "Modifications are private (copy-on-write)". What Linux does
was not measured, so Linux is refused (design review, 29 December 2026).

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
write 1.28 TB to the disk.

Checked by the design review (29 December 2026): 160,593,920 parameters × 4 bytes × 4 arrays
is 2,450.5 MiB; the moments are half, 1,225.2 MiB (1.2847 GB, so 1.28 TB for a thousand
updates); 1,225.2 MiB at 554 MiB a second is 2.21 s, 9.2 times the 240 ms MPS update. Two of
these numbers hold whatever the disk's speed: half the named arrays is the most that can be
saved, and a thousand updates write 1.28 TB. The time ratio does not: it rests on one
sequential write with `fsync` on a machine at load 5.7 to 7.3, and a disk that writes several
times faster would bring the moments' write close to the MPS update's own time. Overlapping
the writes with the computation hides none of it here: the update cannot be shorter than the
writing. So the lesson states the saving and the bytes written as the reasons, and the time
only "at the rate measured on this Mac on <date>", from phase 5's quiet re-measurement (which
writes the moments' size, not 1.25 GiB, so the rate is for the size that matters). That is
sound enough to close the training half of the ticket: training offload is not built, and
the page shows why with the person's own numbers. The scratch encoder's rollback copies (weights and optimiser state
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
   `docs/environment-variables.md`, which is written by `scripts/environment_variables.py`:
   the description goes in that script and the file is regenerated), as a way out if a future macOS changes the behaviour
   the probe checks.
4. **No copy of the weights is made anywhere.** The backing is the saved step file itself, in
   the run's folder, already counted by Storage and removed by delete and reset. A cloned
   private copy (APFS `fclonefileat` from the verified descriptor) was considered and
   rejected: a clone is another file in the data folder that a hole punch or any other writer
   could change just as well, so it would not remove the need for the in-use check below, and
   it would add a new stored file, its cleanup and Linux differences. (Design review, 29
   December 2026: the designer's reason, that the private mapping keeps the weights from
   changing, was disproved by a hole punch; the decision stands for the reason given here.)
5. **Mapping is refused on Linux, on MPS and on CUDA**, each with a stated reason (below),
   and for steps on the archive disk or any disk other than the data folder's. Tests of the
   mechanism itself (parity, ties, identity) still run on Linux, where the mechanism works but
   is not used by the server.
6. **Only loads through `GPTKind.load` (`registry.read_step`) map.** They are Explore and the
   inspection lessons (`inspect/service.py`, `trace.py`, `attribution.py`, `neurons.py`,
   `surprise.py`, `neuron_lesson.py`, `timeline.py`), Chat (`chat/routes.py`, `chat/inspector.py`), the
   snippets route and `lab.py`'s `Lab.load` (the classic lessons), all on the CPU
   (`DEVICE = "cpu"`). `load_verified_gpt` (the training lesson, Speed, size and quality, the
   model tree, the n-gram comparison, the inference jobs) gets phase 1's "no second copy" and
   keeps an in-memory copy; extending the mapping to it is a later, separate change once the
   bench has measured it. Training and resume are not changed. (Caller list checked by the
   design review, 29 December 2026.)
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
| `sys.platform` is not `darwin` | "Reading weights from their file is only used on macOS, where the lab has measured how a mapped file behaves when it changes. It has not been measured on this system." |
| `torch.serialization.get_default_mmap_options()` is not `mmap.MAP_PRIVATE` (read at each decision: it is a process-wide setting any code could change) | "PyTorch is set to share mappings with the file, so the weights are copied into memory." |
| the open descriptor's `st_dev` differs from that of the PyTorch library the server has loaded (`os.stat(torch._C.__file__)`), or the data folder's differs from it, or `diskutil info -plist` for that disk's mount point does not say `Internal` true, `RemovableMedia` false and `Ejectable` false with a `BusProtocol` other than "Disk Image" (asked once per `st_dev` per server process, 10 s limit; no answer refuses). This covers an archived step on an archive disk, a step in a named location on another disk, a data folder on an external disk, and a whole home folder on an external disk | "This step is not on this Mac's internal disk, the one the lab's own program is read from. A mapped file whose disk goes away stops the lab, so its weights are copied into memory." |
| the volume probe has not passed on this server run for this `st_dev` | "This disk did not pass the lab's check of how a mapped file behaves when it changes, so the weights are copied into memory." |
| the file does not start with the ZIP signature `PK\x03\x04` (`os.pread(fd, 4, 0)`, which leaves the offset alone) | "This saved step uses an older file format that cannot be mapped." |

Otherwise mapped. The reason is part of the adapter's description (below) and the bench.

Why the disk rule is the PyTorch library's disk (design review, 29 December 2026): the server
already pages its own code in from that disk (PyTorch's libraries are mapped files; the
review's detached image killed a child even on a page it had already read), so if that disk
went away the server would stop with or without a mapped model. Mapping only there adds no new
way for the server to stop when a disk goes away. The designer's rule (the data folder's disk
equal to the home folder's) let a home folder on an external disk through. The `diskutil`
condition keeps the page's sentence simple and true: weights are mapped only from this Mac's
internal disk. The remaining difference from the in-memory path: a read error in the step
file's own blocks on the internal disk stops the server (`SIGBUS`) where the in-memory read
reports "checkpoint_read_failed". That is accepted and said in the risks: the same error in
PyTorch's library file does the same today.

Why the mapped model is not run in a child process (design review, 29 December 2026): Explore
and Chat call the adapter's methods, hooks and captures in the server process (17 lines
in 8 files read `adapter.model` directly); moving them behind a process boundary is another
architecture, and each child would hold its own PyTorch runtime, spending memory the mapping
is there to save. With the disk rule above, a child would protect against nothing the server's
own libraries do not already expose it to. The bench's children stay, for their own reason:
each method starts from the same empty process.

### The volume probe

Once per server process per `st_dev`, on the first eligible load: in
`<data>/memory-and-disk/probe/`, write two 1 MiB files of byte `0x01` with `fsync`, then run a
short child (`python -B -P -c`, no PyTorch import, the probe files' descriptors inherited)
that maps both as PyTorch does (Python's `mmap` with `access=ACCESS_COPY`: `MAP_PRIVATE`,
read and write), reads page 10 of each (a touched page; pages 100 to 255 stay untouched),
signals, and waits. The parent then, on the first file, overwrites the whole file with `0x02`
with `fsync` and truncates it to 4,096 bytes; on the second, records its version, punches a
hole over the whole file (`fcntl(F_PUNCHHOLE)`) and records the version again. The child
reads page 10 and page 200 of each and reports. The probe passes only when the child exits 0,
the first file's two pages read `0x01` (the mapping kept its content through a write and a
truncation, touched and untouched) and the second file's version changed in size or
modification time (a change that reaches the mapping is seen by the in-use check). The second
file's pages are reported, not required: the review measured zeros. A punch the file system
refuses (`ENOTSUP`) fails the probe, so the disk is not mapped. A child killed by a signal
fails the probe without harm to the server. The files are removed in a `finally`; a start-up
sweep removes a probe folder left by a killed server. Time limit: the child's 10 s (to be
measured in phase 2; the prototype's took well under a second). (Design review, 29 December
2026: the designer's probe read page 10 before the change, so it tested a touched page only,
used `PROT_READ` where PyTorch maps read and write, and did not test the hole punch.)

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
decision is made on the descriptor that is read, in one open. When it maps, the `Decider` also
keeps `os.dup(fd)` of that descriptor (taken inside `map_if`, before the reader's own `fstat`
after the load, so it is the verified file) for the in-use check below; the reader's own
descriptor is closed when it returns as now. The mapping keeps the open file alive for as long
as the model's tensors exist; the kept descriptor is closed by a `weakref.finalize` on the
adapter.

The offset (point pressed by the review): opening `/dev/fd/N` shares N's offset, but every
load opens the step itself (`open(path)` in the reader, or for a step held by `SavedStep`, its
own `open_step` per request), so no two loads, in one thread or two, ever share a descriptor.
Inside one load, PyTorch's reads seek to absolute positions, and `os.pread` leaves the offset
alone. The bench host passes one descriptor to one child at a time. A test loads the same
step in two threads at once (phase 2).

### Checking the file while the weights are in use (design review, 29 December 2026)

Because a hole punch reaches a private mapping (measured above), a mapped adapter is held to
the same standard as the reader: a result is returned only if the file's version did not change
while it was computed. `GPTAdapter` gains `check_backing()`, a no-op for an in-memory adapter.
For a mapped one it `fstat`s the kept descriptor and raises `LabError("checkpoint_changed",
"The saved step changed while the lab was using it.", "Open it again.", status=409)`, and calls
`registry.forget_adapters(run_id)`, when the size or modification time differs from those
recorded at load, or the change time differs while the link count did not fall. (A fall in the
link count with size and modification time unchanged is the file being deleted or replaced by
name: the mapping keeps its content, measured, so a request in flight finishes.) It is called:

- by a forward pre-hook and a forward hook registered on every module of a mapped model (one
  `fstat`, about a microsecond, per module call), so every computation through the model is
  checked before it starts and after it ends, and a token of a streamed reply is sent only
  after the forward pass that chose it was checked;
- at the end of each `GPTAdapter` method that reads weights without calling a module
  (`embedding_table`, `neuron_readout`, `unembed` and any other the builder finds);
- by each call site that uses `adapter.model` directly (17 lines in 8 files outside the
  `load_verified_gpt` callers; the builder lists them in the as-built notes and marks which read
  weights without a module call), after the read and before the result leaves.

What is then guaranteed, measured and assumed: **guaranteed by the code**, a result computed
from a mapped model is returned only if the file's version was the verified one before and
after; **measured on this Mac** (and re-measured by the probe each start), writes and
truncation do not reach the mapping, and a hole punch does but changes the version;
**assumed**, that every other change which reaches a private mapping also changes the size, the
modification time or the change time (true of every change the review tried). The one gap the
deletion allowance leaves, a file punched, its times set back by hand and then deleted, is
outside what the lab's checks defend against: they guard against accidents (the lab's own
retraining, retention and archive moves, a sync or restore tool, a second copy of the lab), not
a program of the same user set on deceiving it, which could as well edit the lab's own code.
The existing checks compare the same times.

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
file: the lab holds no copy of its own" or "Weights copied into the lab's memory: <reason>",
with a link to the lesson. Chat shows nothing new. (Design review, 29 December 2026: the
designer's "not copied into memory" was untrue, since the file's pages are in memory as the
page cache; see "Words on the page" below.)

### Words on the page about memory (design review, 29 December 2026)

The page never says that a mapped model "uses no memory" or "takes no RAM". What was measured:
the process's footprint did not grow by the weights, and its RSS did, because the file's pages
read by the forward pass are in RAM as the page cache and are counted in RSS. The page says
that, with the person's numbers. That the operating system can drop clean file pages under
memory pressure and read them again, where the process's own copy would have to be compressed
or swapped, is the reason the mapping helps when memory is short; it is not measured here and
not quoted, so until phase 5's optional pressure measurement it is said only as "the lab has
not measured what macOS does with these pages when memory runs short".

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
- **Something changes the file while it is mapped.** A write or truncation does not reach the
  model (measured, and checked by the probe); a hole punch does, and the in-use check refuses
  the result and forgets the adapter. Either way the next request sees the new version by path
  and loads again, as now. (Design review, 29 December 2026.)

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
   memory the process can read without waiting, including the file's pages, which are in RAM
   as the page cache; the footprint counts the process's own memory, the pages it wrote. The
   ordinary model wrote its copy, so it counts in both." The page then says plainly that the
   mapped model's pages still occupy RAM while they are cached, and that what macOS does with
   them when memory runs short was not measured (see "Words on the page about memory"). A
   two-bar chart per method (RSS and footprint) with its table twin.
7. **What you trade.** The first forward pass's extra milliseconds, the case where mapping is
   refused and why (the eligibility reasons above, the one that applies here in bold), and the
   measured `SIGBUS` on a detached disk image in one sentence, as the reason for the disk rule.
8. **Training is different.** From the person's run's own `gpt_memory` estimate: weights,
   gradients and moments as a stacked bar to scale, activations and working space marked
   "not counted here; measured on the run's Hardware panel" with the link. Then the arithmetic
   of moments on disk for this run: bytes written per update (`adamw_moment_bytes`), at the
   recorded write rate, against the run's own measured update time where the run recorded
   one (Runs, where the time goes), else the recorded largest-model times, labelled as such;
   then the two numbers that do not depend on the disk's speed: the most that could be saved
   (the moments, half the named arrays) and the bytes a thousand updates would write.
   One paragraph each, in plain words, on two things that are not offload: **activation
   checkpointing** (keeping fewer activations and recomputing them in the backward pass; not
   in the lab's loop, which `training_step` shows; said from the lab's own code, with no
   outside quotation) and **saved checkpoints** (files to load from later).
9. **What this means for you, and what to do next.** Three sentences from the result: whether
   this model is mapped in Explore and Chat (and if not, why), what the saving was, and the
   next action (open Explore; or, for a model that does not fit, a smaller shape on Train).

Recorded example: with no saved GPT, or before measuring, the page opens the owner's recorded
bench (phase 5), labelled with its date, machine and load average, and the training section
uses phase 5's re-measured training table and write rate. **No number from this design's
tables reaches a page**: they were taken at load averages of 4.4 to 12.9 on a shared machine.
Every figure the page shows as recorded (the example bench, the training table, the update
times, the disk write rate) is re-recorded in phase 5 on a quiet machine, with its date and
load average; a test fails if `recordedEvidence.json` lacks any of them (design review, 29
December 2026).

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
| Moment bytes per update | `adamw_moment_bytes`; disk write rate from phase 5's quiet re-measurement (one write of the largest model's moment bytes with `fsync`, three repetitions, median), labelled recorded with its date. The designer's 29 December figure (1,342,177,280 bytes in 2.31 s, load 6.8 to 7.3) is not shown |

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
kept the content it had when mapped through later writes to the file, but not through a hole
punched in it (measured), which is why the lab checks the file while it uses a mapped model.
**Hole punching** (`F_PUNCHHOLE`): freeing part of a file's disk space so that part reads as
zeros, without changing the file's length. **Meta device**: PyTorch's device for
tensors with a shape and no numbers, used to build a model without allocating its weights.
**Activation checkpointing**: keeping fewer activations in the forward pass and recomputing
them in the backward pass; not a saved checkpoint and not in the lab's loop. **Bus error
(`SIGBUS`)**: the signal that stops a process reading a mapped page that can no longer be
read. **Memory mapping** is widened to weights. Each says what the lab's code does with it.

## Server pieces

- `server/modellab/kinds/mapped_weights.py` (new): `Eligibility`, `eligibility`,
  `volume_probe(data_dir) -> bool` (cached per `st_dev` per process), `internal_disk(st_dev)
  -> bool` (the PyTorch library's disk and `diskutil`, cached per `st_dev` per process),
  `Decider` (the `map_if` and `on_map_failed` callables, keeping its `Eligibility` and, when it
  maps, the kept descriptor), `Backing` (the kept descriptor, the recorded size, times and link
  count, `check()`, and the hooks that call it).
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
  `scripts/environment_variables.py` (the description of `MODELLAB_MAPPED_WEIGHTS`; then
  `python scripts/environment_variables.py` rewrites `docs/environment-variables.md`, and
  `tests/test_environment_variables.py` checks it).
- Memory helper: `_footprint` moves from `tests/training_peak_memory.py` into
  `server/modellab/memory_readings.py` (new, unlocked), used by the test helper and the bench.

## Rules that bind it

- **Source locks.** `server/modellab/training/worker.py`, `kinds/gpt2_kind.py`,
  `training/custody.py`, `training/auxiliary.py` and the tuning and fine-tuning files are
  locked; none is edited. Edited, all unlocked (checked against every
  `runtime/*/source-hashes.json` on 29 December 2026): `training/loop.py` (the `map_if` and `on_map_failed`
  keywords), `kinds/gpt_kind.py`, `kinds/base.py`; `kinds/registry.py` and `storage.py` are read,
  not changed. The locked `training/worker.py` calls `read_checkpoint` without the new keywords,
  so its behaviour and identity are unchanged. Checked again by the design review (29 December
  2026) against all nine `runtime/*/source-hashes.json`: no file the plan edits or creates is
  named in one. Phase 1 changes `_rebuild` for every caller, and the review traced them: the
  `GPTKind.load` callers of decision 6 and the `load_verified_gpt` callers; no locked file calls
  either (the locked worker imports `GPTKind` for estimates and training, and reads full
  checkpoints with `read_checkpoint` and `prepare_gpt_state`, neither of which `_rebuild`
  touches). With `map_if` left out, the reader runs exactly today's statements, so every
  caller other than `GPTKind.load` gets byte-for-byte today's behaviour after phase 2.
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

The owner has not allowed a session to connect out for this work (design review, 29 December
2026), so the lesson is built and shipped without any of these: nothing below reaches a page,
and every sentence the page needs is said from the lab's code or its own measurements (the
eligibility reasons, the probe's results, the bench). Reading and quoting them, with a date, is
an optional later step **for the owner** to allow; the guide lists them as "not sourced". The
list: PyTorch's `torch.load` documentation on `mmap`; the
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
  both succeed; two threads loading the same step at once both succeed with equal scores.
- **In-use check (macOS, review).** A mapped adapter whose file has a hole punched in it
  (`fcntl(F_PUNCHHOLE)`): the next `forward` raises `checkpoint_changed` and the adapter is
  forgotten; a streamed reply ends with that error and sends no token chosen after the punch;
  `embedding_table` after a punch raises. A write over the file: scores unchanged (and the next
  request reloads by version). Unlinking: still answers. `touch` (times only, link count
  unchanged): refuses. An in-memory adapter's `check_backing` makes no system call.
- **Writes into a mapped model (review).** An in-place `add_` on a mapped weight under
  `no_grad`: no crash, the file's SHA-256 unchanged (measured by the review: PyTorch maps
  read and write, privately, so the write copies the page into the process).
- **Removable disk.** On a disposable disk image (`needs_hdiutil`): its `st_dev` differs from
  the PyTorch library's (measured by the review: 16777243 against 16777231) and a step there is
  refused with the "other disk" reason; `internal_disk` is false for it (`diskutil`: "Disk
  Image", removable); the probe child on a detached image fails and the server survives; the
  measured `SIGBUS` is reproduced in a child only.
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

- **The private-mapping behaviour is measured, not promised, and is not complete.** Writes
  and truncation do not reach the mapping; a hole punch does (review). The probe checks both
  halves of what is relied on, with PyTorch's protection, on an untouched page; the in-use check
  is what keeps an unverified number out of a result. Press on whether every path that reads
  a mapped model's weights calls `check_backing` (the hooks cover module calls; direct reads are
  listed) and whether a failed probe can ever leave the server mapping.
- **`/dev/fd` semantics.** The shared offset is real (measured); every load opens its own
  description, so no two loads share one (review). The reader owns its descriptor.
- **A disk that goes away kills the server, not a request.** The rule (review) is the disk the
  server's PyTorch library is read from, and internal and fixed by `diskutil`. On this Mac `/`,
  the home folder, `/private/tmp`, the repository and `server/.venv`'s PyTorch library all
  report `st_dev` 16777231 although `df` lists the system and data volumes separately; a
  disposable disk image reports its own (16777243, measured by the review). Left: a read error
  in the step file's own blocks on the internal disk stops the server where an in-memory read
  would report an error, as the same error in PyTorch's own library file does today.
- **Assign keeps the saved tensors' properties.** dtype and ties are checked; press on
  strides (`state_dict` tensors are contiguous; a test asserts it for every saved tensor) and on
  `requires_grad` (`load_state_dict` keeps the module's flag; nothing changes it, and generation
  runs under `no_grad`).
- **First-token latency.** About 25 ms more for the largest model, measured from the page
  cache; from the disk itself it was not measured.
- **Writes through a mapped adapter.** A caller that wrote into the weights would copy those
  pages into the process (measured by the review: no crash, the file unchanged, the footprint
  grew by the 16 MiB table written); the saving is lost, nothing else. None does today
  (review): the in-place parameter writes in the server (`edge/variants.py` `build_model`,
  `model_tree/build.py`) act on a fresh model or a `deepcopy`, both of `load_verified_gpt`
  models, which are never mapped; `lora.add_adapters` acts on a `deepcopy`; Explore's
  interventions (`model/edits.py`) replace activations, not weights. A new caller that writes
  weights of a cached adapter would change every later answer of that cached adapter, mapped
  or not, which is already wrong today.
- **PyTorch's mapping setting is process-wide.** `torch.serialization.set_default_mmap_options`
  would make every later mapping shared with the file (seeing every write, and writing back).
  The lab never calls it (review: no use in `server/modellab`); the `Decider` reads the setting
  at each decision and refuses when it is not private.

## Phases (each one builder and one reviewer)

1. **No second copy.** `_rebuild` with the meta build, `assign`, dtype, tie and meta checks
   and the ordinary fallback, for every caller of `_rebuild`. Server only; tests: parity, ties,
   fallback, RNG not advanced. Needs no quiet machine.
2. **Mapped weights for Explore and Chat on this Mac.** `mapped_weights.py`, the probe,
   eligibility, the reader's `map_if`, `GPTKind.load`, `weights_backing` in `describe()`, the
   environment variable, the in-use check (`Backing`, `check_backing`, the hooks and the list
   of direct reads). Tests: parity, identity, the in-use check, archive, other disk and
   detached image (macOS), Linux, MPS and CUDA refusals, lifetime per deletion path. Phase 2
   may be split in two for review: 2a the reader's keywords, eligibility and probe with no
   caller; 2b `GPTKind.load`, the in-use check and the adapter's line.
3. **The bench.** Child, host, service, store, routes, deletion kind, Storage, reset, the
   memory helper, fixture. Tests as above; the opt-in memory test.
4. **The screen.** `web/src/features/memoryDisk/`, the route and Map card, Explore's line,
   glossary entries, environment variables doc. Vitest and one Playwright spec.
5. **Recorded runs and guide.** On a quiet machine: the owner's recorded bench of a Medium
   and of the largest shape; the training table re-measured beside it; `docs/memory-and-disk.md`
   guide, `docs/CURRENT-STATE.md`, screenshots; the disk write rate and update times
   re-measured; outside claims listed in the guide as not sourced. Needs a quiet machine; needs
   no connection (quoting the outside claims is the owner's optional later step).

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

## Design review (29 December 2026)

Second agent, on `main` merged at `b465e1a8`, read against the code. Verdict: ready to build
after the changes below, all made in this file and the plan; nothing waits on the owner except
the optional outside quotations and memory-pressure measurement already marked as his.

Measured by the review (scratch scripts, removed afterwards; the shared model lock held for
every PyTorch run; load average 3.2 to 4.8):

- **Private mappings on this Mac** (table under "Identity, changes and a disk that goes away"):
  writes, partial writes, writes through another process's shared mapping, `F_NOCACHE` writes
  and truncation did not reach a private mapping, untouched or touched, with either
  protection, at 1 MiB and 64 MiB; truncation gave no `SIGBUS`. **A hole punch did**, and
  changed a mapped GPT's scores; it also changed the file's modification and change times. An
  unlinked file stayed readable. A disk image has its own `st_dev`, and force-detaching it killed
  the reader with `SIGBUS` even on a page already read.
- **Three loads of a 6-layer GPT** (width 512, vocabulary 8,192, 23.2 million parameters, 88.6
  MiB of weights; snapshot; three fresh processes each, warmed up as the design says): load
  459 to 479 ms ordinary, 25 to 31 ms no second copy, 14 ms mapped; peak footprint added 189 to
  193, 92 to 98 and 5 to 9 MiB; RSS added after one forward pass 193 to 198, 94 to 104 and 99
  to 104 MiB; the same logits' SHA-256 all nine times; tied after the fix every time, and not
  tied after `assign` before it (the fix is needed); every parameter float32 with
  `requires_grad` true, in eval mode. The design's orders of magnitude hold. An in-place
  `add_` on a mapped table did not crash, left the file unchanged and added 16 MiB of footprint.
- **PyTorch 2.15.0 in `server/.venv`**: `Module.load_state_dict(state_dict, strict=True,
  assign=False)` exists; `torch.serialization.get_default_mmap_options()` is `MAP_PRIVATE` by
  default and is a process-wide setting; `torch.load(mmap=True)` needs a path and calls
  `UntypedStorage.from_file(path, shared, size)`; `UntypedStorage.filename` is a property, and
  it is `None` for the tensors `torch.load` returns (they are slices of one mapped storage), so
  it cannot show that a tensor is file-backed (plan task 2.1 corrected).

Changed, each marked "design review" where it stands:

1. The claim that a private mapping is an immutable backing is withdrawn (hole punch). Added
   "Checking the file while the weights are in use": a kept descriptor, `check_backing` on every
   module call and every direct weight read, the guaranteed, measured and assumed parts stated.
2. The probe now tests an untouched page, with PyTorch's read-and-write protection, and that a
   hole punch changes the version; a file system that refuses the punch is not mapped.
3. Disk rule: the PyTorch library's disk, internal and fixed by `diskutil`, in place of "the data
   folder's disk equals the home folder's" (which let an external home folder through). No child
   process for Explore and Chat, with the reason; the remaining read-error risk stated.
4. The offset question answered: each load opens its own description; a two-thread test added.
5. PyTorch's mapping setting read at each decision, with its own refusal.
6. The Linux refusal's words no longer state an unquoted outside claim.
7. Page wording: no "not copied into memory" and never "uses no memory"; the page cache said.
8. Training: the arithmetic checked; the time ratio's dependence on the write rate stated; the
   saving and the bytes written made the reasons; phase 5 re-measures the rate.
9. No number from this design reaches a page; phase 5 re-records every recorded figure quietly.
10. Outside quotations: the owner has not allowed connecting; dropped from the page, the guide
    lists them as not sourced, quoting is the owner's optional step. Activation checkpointing is
    explained from the lab's own code.
11. The environment variable is described in `scripts/environment_variables.py`, which writes
    `docs/environment-variables.md`.
12. Decision 6 lists the real `GPTKind.load` callers (more than Explore and Chat); the locks and
    the phase 1 callers traced; the in-place weight writers audited.

## As built, phase 2 (29 December 2026, unreviewed)

Built in two groups of commits: 2a, the reader's `map_if` and `on_map_failed` keywords
(`training/loop.py`) and `kinds/mapped_weights.py` (eligibility, `internal_disk`, the probe,
`Decider`) with no caller; 2b, `GPTKind.load`, `Backing` and `GPTAdapter.check_backing`, the
direct-read checks, `weights_backing` in `describe()` (`ArchInfo.weights_backing`,
`kinds/base.py` `WeightsBacking`), the environment variable and the widened glossary entry
Memory mapping. No page shows `weights_backing` yet (phase 4); Chat and Explore show the
`checkpoint_changed` error as they show any other.

**Eligibility table, as built.** The design's rows, in its order, plus two reasons for a
mapping given up after the read:

| Condition | Reason shown (exact words) |
| --- | --- |
| the mapped `torch.load` raised `RuntimeError` or `ValueError` that is not a memory error | "The mapped read failed (<error type>); the weights were copied into memory." |
| `_adopt` could not use the mapped tensors as they are | "The saved weights could not be used in place; they were copied into memory." |
| PyTorch's mapping option was no longer private when checked again after the read | the `mmap_option` row's words |

In each of these three the weights are copied from the mapping into a model of its own and
the file's version is checked once more before the kept descriptor is closed.

**Where the in-use check is made.** `Backing.check` (an `fstat` of the kept descriptor) runs:

- before and after every module call of a mapped model (`Backing.watch`: a forward pre-hook
  and a forward hook on each of `model.modules()`), so `forward`, `forward_logits_batch`,
  `mlp_activations` and `mlp_activations_batch`, `generate` (each step's forward pass) and
  Explore's switched-off runs are covered by the module calls;
- at the end of `GPTKind.load` (everything read during the load);
- in the `GPTAdapter` methods that read weights without a module call, after the read:
  `components` (`attn.proj.weight` and `.bias`, `ln_f.weight` and `.bias`, `head.weight`),
  `neuron_readout`, `embedding_table` and `unembed` (`GPT.unembed` is a method; its module
  calls are hooked as well). For a mapped model these methods return copies of the weights
  (`GPTAdapter._own`), so the numbers checked are the numbers returned; a model in memory
  returns the weights themselves, as before;
- at each direct use of `adapter.model` by a caller of `GPTKind.load` (found with
  `grep -rn "adapter\.model\b" server/modellab`; the other lines that grep finds,
  `inspect/training_lesson.py`, `classic/service.py`, `classic/scoring.py`,
  `ngram/evaluation.py`, `edge/bench.py`, `inference/jobs.py`, `inference/routes.py` and
  `model_tree/build.py`, read models from `load_verified_gpt`, which are never mapped):

| Line | What it reads | Check |
| --- | --- | --- |
| `lab.py` `Lab.load` | hands the model to the person's code as `Loaded.model` | never mapped (review, below) |
| `inspect/trace.py` `trace` | modules, and weights directly (the Walkthrough) | after the whole trace, before returning |
| `inspect/neuron_lesson.py` `calculate` | `fc.weight[neuron]`, `fc.bias[neuron]`, every parameter (`isfinite`) | after the result is built from them, before returning |
| `chat/routes.py` `work` | `adapter.model.config` only (no weights) | before returning the estimate |
| `snippets/routes.py` `fill` | `adapter.model.config` only (no weights) | after reading it |

A check that sees a change closes the kept descriptor at once, refuses every later check of
that model, raises `LabError("checkpoint_changed", "The saved step changed while the lab was
using it.", "Try again: the lab reads the saved step afresh.", status=409)` and calls
`registry.forget_adapters(run_id)`.

**Deviations, and why.**

- The kept descriptor is closed by a `weakref.finalize` on the *model*, not the adapter: a
  streamed reply holds the model through its generator, and the mapping lives as long as the
  model's tensors.
- A deep copy of a mapped model is made without the check hooks (`_CheckHooks.__reduce_ex__`):
  it holds weights of its own, and the lessons' own hooks (`interventions/hooks.py`
  `_require_disposable`) refuse a model that already carries hooks. (Review: the file is
  checked once the copy is made, and a pickle is refused; see below.)
- The probe's files are 256 pages of `mmap.PAGESIZE` (4 MiB on Apple silicon, whose pages are
  16 KiB), not 1 MiB, so that page 10 and page 200 are distinct memory pages. Each probe uses
  a folder of its own under `<data>/memory-and-disk/probe/` and removes it, and the two
  folders above it when empty; the sweep removes only folders older than 10 minutes (a lab in
  another process may be probing the same data folder) and runs at the start of each probe,
  not at server start. The child runs as `python -I -B -c` (`-I` includes `-P`).
- The probe's time limit stays 10 s: ten probes in a row took 0.05 to 0.41 s on the owner's
  Mac (load average 8.4).
- An archived step on the data folder's own disk passes the disk rule (it is decided by
  `st_dev`); the test of the archive puts it on a disposable disk image (`needs_hdiutil`).
- An archive move removed a run's local steps without forgetting its adapters; it now does
  (`storage.py` `_forget_loaded`), so a mapped adapter does not keep the removed file's disk
  space in use.
- `MODELLAB_MAPPED_WEIGHTS=0` for a test run also skips every mapping test
  (`prerequisites.needs_mapped_weights`), to show the rest of the suite does not depend on
  them.

**What is guaranteed, measured and assumed.** Guaranteed by the code: a result computed from
a mapped model's weights through the adapter, its module calls or the four lines above leaves
only after a check of the file's version that followed the read. Measured on this Mac (the
probe, each server start): writes and a truncation do not reach a private mapping, and a hole
punch does and changes the version (in the tests: a punch makes the next forward pass, the
next streamed token and each direct read refuse). Assumed: every other change that reaches a
private mapping also changes the size, the modification time or the change time. Not
covered: a read error in the step file's own blocks stops the server (`SIGBUS`), as the same
error in PyTorch's own library does today.

**Review of phase 2 (29 December 2026, second agent).** Changed, each with a test first:

- `Lab.load` (the person's own code, the snippets' programs and the classic lessons) is never
  mapped: its model is handed to code that may read tensors without a module call
  (`mapped_weights.copied_into_memory`, reason "A model opened with Lab.load is copied into
  memory..."), and is cached apart from Explore's mapped adapter.
- The in-use check is the reader's standard: any change of size, modification time or change
  time refuses. The builder's allowance for a fall in the link count let this through, measured:
  a hole punched, the modification time set back with `futimes`, then the file deleted (or the
  file deleted first and punched through another open descriptor): the mapping read zeros, and
  only the change time said so. A step deleted or replaced by name while in use is now refused
  (an in-flight request ends with `checkpoint_changed`; a neuron index build in flight says the
  step is gone).
- A new request checks a cached mapped adapter before using it and reads the step again if
  its file changed (the cache key has no file version when there is no catalogue), so a false
  alarm (`touch`, an extended attribute, `chmod`, a rename, a hard link: each changes the
  change time) costs only the request in flight.
- A deep copy of a mapped model, or of one of its modules, checks the file once the copy is made
  (`_CopyCheck`, the last attribute of each module); a pickle or `torch.save` of the model is
  refused, since it writes the weights after any check it could make.
- The probe's folder names its process; the next probe removes the folder of an ended process
  at once (a lab killed during its probe and restarted within ten minutes left its files).
- Tests: every route that can use a mapped model (17) returns nothing changed after its last
  check; order-sensitive checks of each direct read; 200 loads with failed checks and cancelled
  streams leave no descriptor; two readers while forgetting; removing each check site in turn
  fails some test. The test helper that found which file backs an address used
  `proc_regionfilename`, which names the next mapped file above ordinary memory; it now uses
  `PROC_PIDREGIONPATHINFO`.

What other file events do to a private mapping and to the check, measured by the review
(4 MiB file, `UntypedStorage.from_file` as PyTorch maps, page 10 touched first; macOS 15.6.1, APFS):

| Event | Mapping read afterwards | The check |
| --- | --- | --- |
| hole punch; or punch then modification time set back | zeros | refuses |
| punch, time set back, file deleted (either order) | zeros | refuses (the builder's rule did not) |
| write over the file, time set back; write through a shared mapping; truncate and extend, time set back; `fcopyfile` onto it | unchanged | refuses |
| `F_PREALLOCATE` | unchanged | refuses |
| `clonefile` of another file renamed over the step; `renamex_np` swap, then the other name deleted | unchanged (the mapping follows the file) | refuses (the old file's change time changed) |
| `exchangedata` | refused by APFS (`ENOTSUP`) | |
| `touch`, `xattr -w`, `chmod`, rename, hard link added | unchanged | refuses (a false alarm: the next request reads afresh) |
| `cp -c` clone made of it; reading it | unchanged | answers |

