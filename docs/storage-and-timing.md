# Storage and training time

Open [Storage](http://127.0.0.1:8321/storage) to see what the lab has stored
and where. The files live on the computer that runs the lab. If you use a
browser on another computer, use paths on the **lab machine**. For Docker,
use paths visible inside the container. [Run on another machine](running-on-another-machine.md) · [Run in Docker](docker.md)

## Where each file goes

```mermaid
flowchart TD
  accTitle: Files used by a run
  A[Original source documents] --> B[Dataset records or linked text]
  B --> C[Encoded training token files]
  C --> D[The training run]
  D --> E[Run settings, progress and metrics in the lab data folder]
  D --> F[Checkpoints and snapshots in their selected location]
  F --> G[Optional archive for finished local runs]
```

| File or record | Where to choose it | What that choice controls |
| --- | --- | --- |
| Original text | Datasets | A **Folder** source can keep the text in place or copy it into the lab. The original files stay in their source folder. |
| Downloads | Dataset source or download plan | Selected remote files arrive in the lab's download area or a chosen named location, according to the offered plan. |
| Encoded training tokens | Train → **Training token files** | Where the numbered tokens are prepared and read in batches. |
| Saved weights | Train → **Checkpoints and snapshots** | Where the run writes the weights it later reads. A checkpoint also holds the optimiser and state needed to carry on. A snapshot serves inspection and generation. |
| Catalogue | Start-up data folder | Names, settings, run metrics and links to other locations stay under the lab's main data folder, normally `data/`. |

Under **Storage locations**, add a name and a folder the lab can use. The local
data folder is already listed. A drive attached to the lab machine or a mounted
network share can be a separate location. Output files go in a lab-managed
folder there. If the drive disconnects, the lab keeps its recorded identity.
Reconnect the original drive to open those weights or read those tokens.
Run settings and metrics can still be available in the local catalogue while
a weights folder is offline.

The **Local disk** figures cover the filesystem that holds the catalogue,
including space used by files outside the lab. Check **Storage locations**
for the filesystem behind the chosen token, download or saved-weights folder.
A listed item's file bytes describe stored data. **Hardware** in Runs shows
sampled working memory while the run is in use.

## Preview a run's saved files

Choose **Preview saved files** beside a run on Storage. The preview measures
checkpoint and snapshot file lengths at their current location. A disconnected
location can provide last recorded lengths, and a missing or unreadable file can
have an unknown length. A partial measurement gives no current total. Files
past the preview limit require checking on disk. The preview handles at most
2,048 saved files and 8,192 scanned entries.

For an ordinary GPT run in a managed lab with settled storage, enter a proposed
byte limit and choose which starting and final saves to keep. The preview
lists protected files, any proposed removal and the amount by which protected
files exceed the limit. It keeps every full checkpoint while continuation
remains unverified. Where the saved configuration matches the available
tokeniser bytes, estimated save lengths appear separately from measured lengths.
A preview leaves all files and the recorded policy in place. To record a limit and
remove the files it names, after a confirmation that lists each one, see
[Saved-file limits](saved-file-limits.md).

In the Model microscope, an active managed lab can **Protect these saved steps**
after verifying the selected steps. The protection is temporary, includes the
selected comparison and any verified embedding frames in that view, and pauses
renewal when the browser tab is inactive. Return to the view to check the lease
again or choose **Release protection**. If the lease expires or the selection
changes, choose the new protection explicitly.

## Read storage figures from a terminal

Start a fresh local practice lab in **Terminal 1** with step 1 of the
[Terminal training lesson](run-a-training-lesson.md#1-terminal-1-prepare-and-start-the-practice-lab).
Use the start block that creates a new practice folder. Complete the training
lesson's step 2 as well if you want actual dataset, tokeniser and saved run
sizes to read. In **Terminal 2**, from the checkout root, paste the practice
folder when prompted. This shell block runs a Python 3 client with no extra
packages. It checks the practice server's identity and reads storage
figures. It performs no speed test or storage changes.

If you chose a different practice port, replace `18321` in the command and
the browser address with that port.

```sh
printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
python3 - "$practice" <<'PY'
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import sys

if not sys.argv[1]:
    raise SystemExit("Paste the practice folder from Terminal 1.")
practice = Path(sys.argv[1]).resolve(strict=True)

def read(path):
    with closing(HTTPConnection("127.0.0.1", 18321, timeout=10)) as lab:
        lab.request("GET", path)
        with lab.getresponse() as response:
            if response.status != 200:
                raise SystemExit(f"GET {path}: HTTP {response.status}")
            return json.load(response)

system = read("/api/system")
if system["network"] is not False or system["data_dir"] != str(practice):
    raise SystemExit("Use the separate local practice lab from Terminal 1.")

for path in ("/api/storage", "/api/storage/locations"):
    print(path)
    print(json.dumps(read(path), indent=2))
PY
```

In `/api/storage`, match `data_dir`, `free_bytes` and `total_bytes` to
**Local disk**. Each entry in `items` has an `id`, a `type` and recorded
`bytes` when available. For an archived run, `bytes` includes the recorded
archive payload and `archived_bytes` gives that part of the total. An empty
`items` list means the practice lab has no listed items.

In `/api/storage/locations`, use each location's `id`, `path` and
`connected` flag to identify which folder its free and total bytes refer to.
The built-in location has ID `local`. Two folders on the same disk can
share capacity figures. A disconnected location can report `null` for both
byte fields. Compare with the practice **Storage** page at
`http://127.0.0.1:18321/storage`. Press **Ctrl-C** in Terminal 1 when finished.

## Archive, restore and reset

**Archive location** sets a destination for moving an eligible stopped or
finished local run’s saved weights out of the lab data folder. The destination
must be an existing writable folder outside the lab data directory. The lab
writes a marker so it can recognise the archive. Archive a run through **Stored
items** and watch the copy progress. A run with weights already in a named
external location uses that placement. Archive applies to eligible local weights.

A connected archive can supply saved steps for Explore and Chat. To continue
training or open **One step**, restore the run first. **Restore** copies the
weights back to the local run area. Keep the original archive connected to
restore or delete an archived run. Deleting an archived run through Storage
can remove its archived files.

[Settings reset](data-reset.md) has a different scope. It previews and deletes
recognised local lab data, including the catalogue that points to other folders.
It preserves the original sources, external archive files and named-location
files. Preserve the catalogue and those folders together if you want to open
the runs later. An empty Storage list means there are no listed items in the
current catalogue.

## What the measurements count

**Test speed** in Storage writes, flushes and reads a temporary file, then
removes it. The sequential measurements show bytes per second while writing
and reading that file in order. The small-read test measures the mean wait for
reads at different offsets. These tests can use bytes held in the operating
system’s cache, especially after the write. They are measurements of that
filesystem test, including cache effects.

**Session time** in a run’s Hardware section counts elapsed time while the
worker held the run, including pauses, across its sessions. If the lab
stops unexpectedly, it can recover time measured through the last saved
reading for that session. The figure then gives a lower bound, or says
the time is unavailable. Time spent waiting for the lab to restart is excluded.

To measure a run, enable **Measure training phases** under **Where it runs**
on [Train](http://127.0.0.1:8321/train). The run’s **Where the time goes** chart
groups completed steps into intervals. It records active time spent preparing
batches, transferring arrays, the forward pass, backpropagation, the optimiser,
measuring weight movement (when that setting is on), evaluation, checkpoint and
snapshot writes, and the remaining active time.
Start-up and pauses are outside the steps. Waiting for the GPU at phase
boundaries helps assign the time to its phase and can slow the timed run.
Compare timed runs with the same timing setting and read the actual recorded
device.

**Logical bytes** count the token arrays the update requested. For `B` windows
of length `T` and `w` bytes per stored ID, the count per batch is
`2 × B × T × w` because the inputs and shifted targets both count. The shown
rate divides this count by batch preparation time, including choosing and
assembling the windows. Evaluation reads are timed separately. An in-memory
split reads an existing copy after start-up. A memory-mapped split can get
bytes from memory pages the operating system kept. Logical bytes and the
phase chart cannot tell you how many bytes physically crossed a disk or
network link.

A physical count was looked for and not built. On the owner's Mac, psutil 7.2.2 has no
per-process I/O counters (`Process.io_counters` is missing on macOS; checked on 6 December
2026). Its machine-wide disk counters add up every program's reads, so they cannot
separate one training run's reads from the rest of the machine.

**Try it.** Measure the local folder and a second available location, then
train with the same dataset, model, batch, seed, evaluation and save settings.
Change only the training token location. In Runs or Compare, start with
milliseconds per step in **Preparing batches**, then look at how much of
each run has timing data. A percentage can grow simply because another
phase got shorter. To compare saves instead, hold the token location
fixed and change where checkpoints go. Use [GPU infrastructure](concepts/gpu-infrastructure.md)
to connect these results to memory and processor work.

**The guided pair.** **Train → Guided experiments → Local disk against the NAS** runs
that comparison for you: two runs of one recipe, the baseline reading its token file
from the lab data folder and the variant from the location you choose. On a network
drive, preparing batches from a memory-mapped split (one larger than 16 MiB, or
**Read token windows from disk**) can take longer than computing the step: training then waits
on storage (it is *I/O-bound*) rather than on the processor. The screen shows your own
two runs; nothing is filled in in advance. In this repository the pair was run only
between two folders on one local disk (6 December 2026), never on a NAS, so no NAS
result is recorded here.

**What is written on the other drive, and removing it.** The lab keeps what it saves on
a location inside one folder of its own, `.modellab-` followed by the location's id,
marked with a file the lab checks. Two other names appear beside it for a short time:
the speed test's temporary file (`.modellab-speed-…`), deleted when the test ends, and
`.modellab-setup-…`, the folder being prepared before it is renamed to its final name.
On **Storage**, **Preview removal of the lab folder** lists that folder's files and
bytes by kind and which saved runs or datasets still use the location, reading nothing
else on the drive. **Remove the lab folder** then deletes that folder alone. It is
refused while a run or dataset still uses the location (delete those first), if the
folder changed since the preview, or if it lacks the lab's mark
(`locations.remove_owned`). The location stays registered.

## Read it

- [`server/modellab/locations.py`](../server/modellab/locations.py), excerpt `storage_speed`, reads the temporary benchmark file.
- [`server/modellab/storage.py`](../server/modellab/storage.py), excerpt `archive_run`, moves saved steps with progress and verification.
- [`PhaseTiming`](../server/modellab/training/timing.py) records phase clocks and the logical byte count.

## Temporary uploads and restarting the lab

Uploading sends a copy from your browser's device to the lab computer. It does
not yet make a dataset or train a model.

```mermaid
flowchart LR
  accTitle: Temporary files and saved dataset records
  A[Original file on your device] --> B[Temporary upload on lab computer]
  B -->|Make dataset: read, clean and split| C[Saved dataset records and copies]
  B -->|More than 24 hours since last use, then restart| D[Temporary copy removed]
  C --> E[Tokeniser and training can still read the saved dataset]
```

| State | What is kept | What to do next |
| --- | --- | --- |
| Uploaded, not added to a finished dataset | A temporary copy, including selected files extracted from a ZIP | Add the source and make the dataset. Keep your original export. |
| Finished dataset | Its own saved text and copies | Open **View data** to check what was prepared. Upload expiry does not delete this dataset. |
| Unfinished draft after a restart | Its temporary source may have expired | Remove the missing source row, upload and add the original file again. Other draft choices remain until you leave the page. |
| Failed background build with a missing upload | The failed build record | Use **Re-import source files** to start a fresh dataset. Retrying cannot recover the deleted upload. |

At startup, completed uploads are eligible for removal when **more than 24
hours** have passed since their recorded `last_used_at`. Using an upload as a
source or opening its ZIP preview refreshes that timestamp. Looking at saved
dataset records, checking storage or reading status does not. Interrupted upload folders are removed at startup too. This is
a temporary staging policy, separate from deleting datasets in Settings.

### Before deploying or restarting with existing data

1. Wait for training, downloads, dataset builds, recorder sessions and coding
   execution to finish, or agree how to stop them before replacing the server.
2. Back up the lab's whole data folder, including `uploads/` and unfinished
   staging, to a private location. Also account for registered external storage;
   a copy of the catalogue does not copy externally stored weights.
3. Record relative paths, sizes and hashes separately for saved records and
   temporary uploads. Do not print document text or credentials in deployment
   logs. Do not follow unowned symlinks while backing up or checking files.
4. Restart, then compare both inventories. Report any expired temporary sources
   separately from saved datasets and models. A matching catalogue count alone
   does not prove that all files survived.
5. If an unfinished import needs an expired source, re-import the original or its
   backed-up file through the uploader. Do not silently recreate an old upload ID
   or change its timestamp to make a stale draft appear current.
