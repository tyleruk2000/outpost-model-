# Downloads and tasks

Open [Downloads and tasks](http://127.0.0.1:8321/downloads) to see this lab's
transfers and background work.

Two kinds of work carry on in the background, whether or not a page is open:

- **Downloads**: large files brought onto this machine for a dataset. Each is
  resumable, retried by itself when the connection drops, checked against its size and
  any checksum its publisher gives before it is used, and listed with its speed, time
  left and history.
- **Tasks**: work the lab does here: making a dataset, converting one to records,
  training a byte-pair tokeniser, encoding a split into token ids, building a neuron
  index, and training runs (running and queued). The list only shows them; each is
  started and controlled where it always was.

The design follows the Downloads and tasks screen of Outpost, the same owner's offline
knowledge server (MIT licence): the same states, resumable transfers, retries,
checksums, speed limit, plan and history, ported to Python and to the lab's files on
disk (`server/modellab/downloads/`; see [THIRD-PARTY.md](../THIRD-PARTY.md)).

## When the lab goes online

The lab connects out only as the direct result of something you do: a web address or
public text you add to a dataset, a Hugging Face Hub search you type, a Hub dataset you
open or take, a size you ask it to check. A download you start keeps going by itself
(waiting and trying again after a dropped connection; stopping, needing your attention,
if the disk runs low): that is still your action. **Nothing starts at start-up**, with one exception: downloads you
started and have not paused or cancelled carry on when the lab starts again. A paused
download stays paused. No font, script or analytics is ever fetched from anywhere.

## Download a Hugging Face dataset from this page

**Download a Hugging Face dataset** takes a Hub dataset ID (`owner/name`), a
configuration and a split. **Plan the download** asks the Hub
(`POST /api/downloads/hub/plan`) for that split's Parquet files: each file's size, the
SHA-256 the Hub publishes for it at the conversion's commit, the dataset's licence and
the total, and whether the total fits in the download location. It downloads nothing.
A gated dataset is refused before its files are listed. **Start downloads**
(`POST /api/downloads/hub/start`) sends the total you saw; the lab plans again and, only
if the total is unchanged, queues one download per file, each checked against its size
and SHA-256 when it arrives. The files are kept in Downloads. Making a dataset of their
text is done in Datasets. It still asks the Hub for the split's file list, but reads a
file downloaded here where it is, instead of fetching it again, when the file is
completed at the same address (which names the conversion's commit), has the same size,
and matched the SHA-256 its plan named when it arrived, and it is unchanged since: the
same file with the same size and modification and change times as when it was hashed,
or else hashed again and still matching (`DownloadService.find_hub_file`,
`builds._borrower`). A file whose plan named no SHA-256, whose bytes have changed or
which has gone since, or whose folder is on a location that cannot be reached, is
fetched as before. The file stays in Downloads, claimed while it is read so it cannot be
removed meanwhile, and the dataset's origin note says how many files came from
Downloads and how many had changed or gone there.

## When a download is used

A source up to 50 MB is fetched in one go, as before. A larger one comes through a
download, once you have confirmed its size:

- **A web address**: `POST /api/downloads/check` asks the server for the file's size
  (one request for its first byte, given up on after 10 seconds) and says whether it
  needs a download, whether it fits on the disk and whether it is within the
  per-dataset cap. The dataset is then made with
  `{"type": "url", "url": ..., "confirmed_bytes": <that size>}`. A server that states no
  size can still be used: `"confirmed_bytes": "unknown"` takes the file up to what the
  per-dataset cap leaves, counted as the bytes arrive; the disk can then be checked only
  as it is written, not beforehand.
- **A public text** over 50 MB (TinyStories' 1.9 GB training text) needs
  `"confirmed_bytes"` equal to its listed `bytes`; the public-texts list marks it
  `needs_download` and gives the SHA-256 it is checked against.
- **A Hugging Face Hub split** that could take more than 50 MB by any route (its Parquet
  files come to more, or the source asks for more than 50 MB of text): the source
  carries `"confirmed_bytes"`, **the most it may fetch**. The rule: its files are fetched
  in order, a file at a time, and just before each one starts its size is charged to
  what was confirmed, to the dataset's cap and to the free disk; the taking stops at the
  text limit (`max_bytes`), or before a file that would pass the confirmed bytes or the
  cap, and says so in the source's note. It fails only if not even the first file can be
  taken. So a split far larger than the cap can still give a small text. The split's
  `download_bytes_at_most` (all its files) is the most it could ever fetch; the page
  says "up to X, taken a file at a time until the text limit is reached". Files over
  50 MB come through the download manager (`needs_download`); each is checked against
  the SHA-256 the Hub publishes for it, read from the Hub's file tree at the
  conversion's commit (the viewer's listing gives sizes but no checksum).

Without the confirmation the dataset fails with `download_not_confirmed`, naming the
size. While a dataset waits for its downloads it shows as building; the download's own
progress is on the Downloads page. A downloaded file is read where it is. With the local destination, a web file moves into the dataset's `sources/` folder and a Hub Parquet file is removed after the dataset is ready. With a registered destination, the checked file stays on that drive. The dataset keeps its prepared passages locally and the Downloads page shows the original’s location. Cancelling the dataset
pauses its downloads; retrying it carries them on; deleting it cancels them. If the lab
stops while a dataset waits, the dataset is marked interrupted when it starts again but
its download carries on; retrying the dataset then uses the finished file.

**Size.** A dataset may take at most 20 GB (`MODELLAB_MAX_DATASET_BYTES`, in bytes, to
change it). Its sources are counted together against that: the sizes confirmed when it
is asked for (a Hub source's confirmed bytes are a ceiling, charged a file at a time
instead), then each source before it is fetched or downloaded (a download of no
stated size may take only what is left, counted as it arrives), and again as the text is
read. Large files are read a piece at a time at every stage, so memory stays about the
same whatever the dataset's size ([the data pipeline](data-pipeline.md#large-datasets)).

**Disk.** The lab checks the drive that will hold the file. Queued downloads in different folders on the same filesystem share that drive’s available space. Prepared passages use space in the lab data folder. Downloads and dataset builds always leave free the larger of 1 GB and three
checkpoints of the run training now (or first in the queue), so a download does not
push a run into its low-disk stop. A transfer works the reserve out again every few
seconds, so a run queued after it began is counted within about five seconds. Before a dataset is made, the disk must hold what it
will write: its downloads, the text copied into it (uploads, pasted text, a Hub split's
text, files fetched in one go, counted at 50 MB each; a Hub split's Parquet files are
instead checked one at a time as each is about to start), its records (counted at three
quarters of its text: they take about half, 0.51 measured on TinyStories, 0.69 on text
of random words) and, with cleaning steps, a cleaned copy of its largest file while it
is read; plus what downloads already under way still have to write. Without room it is
refused, naming the numbers. A dataset made again after a failure counts only what its
own downloads still have to write (nothing, for one already finished). The check is made again once its sources are in, and the
free disk is watched while it is read: below the reserve the build stops, the dataset
fails with the reason, and what it had written is removed.

## Downloads

**The plan** (`GET /api/downloads/plan`) says how much is left, how fast it is coming
(measured, or the speed limit when nothing is moving yet) and when each download should
start and finish: an estimate that assumes the present speed holds and is shared
equally between the transfers running at once. It also says how much disk is free and
what the queue will leave.

**Controls**: a **speed limit** shared by every transfer (none by default; at least
16 kB/s, and a lower one stored by hand is raised to that; a change takes effect at once), how many run
**at once** (one to eight, two by default), **pause** and **resume** for one or all,
**cancel** (the page asks first; it removes the partial file) and **retry** for one that
needs attention. The settings are kept in `downloads/settings.json`.

**Lists**: **in progress** (in queue order, each with its bar, speed and time left),
**needs attention** (stopped and not continuing by itself, with the reason and Retry)
and **history** (completed and cancelled, newest first, a page at a time; the most
recent 200 are kept, and older ones go once nothing of theirs is left on the disk).

**A download's page** (`GET /api/downloads/<id>`): where it comes from (the address, the
host that sent the bytes after redirects, its ETag and date), its speed over time (one
reading about a second, thinned to 600 points for the chart), every change of state with
the reason, its size and checksum (expected and found), and where it was put.

### States

```mermaid
flowchart TD
  accTitle: A file download and a dataset build have separate stages
  accDescr: A queued download waits for a slot, receives bytes, passes the available file checks and completes. A dataset that needed that file can then continue preparing its text.
  Q["Queue: wait for a transfer slot"] --> B["Receive bytes"]
  B --> V["Check the file"]
  V --> F["Download complete"]
  F --> D["If needed: continue building the dataset"]
```

| State | Meaning | Moves to |
| --- | --- | --- |
| `queued` | waiting for a free slot, or for its time to try again (`next_attempt_at`) | `running`, `paused`, `cancelled` |
| `running` | transferring | `verifying`; `queued` to try again after a wait; `needs_attention`; `paused`; `cancelled` |
| `verifying` | the file is whole and being checked | `completed`; `running` (fetched once more from the start after a failed check); `needs_attention`; `paused`; `cancelled` |
| `paused` | stopped by you; the partial file is kept | `queued` (resume), `cancelled` |
| `needs_attention` | stopped for a reason only you can resolve | `queued` (retry), `cancelled` |
| `completed` | whole, checked and in place | removed from history |
| `cancelled` | stopped for good; its files are removed | removed from history |

A download left `running` or `verifying` when the lab stopped is `queued` again at the
next start, with a line in its history saying so; a paused or cancelled one never is.
Your pause or cancel always stands: a transfer that was mid-way through a step (checking
a file, starting again after a failed check) stops there, makes no further request, and
leaves the state you chose.

**Why the downloads folder is handled so carefully.** The downloads folder is the
person's own, in their own data folder, and these checks are not against them. They have
two goals for a damaged, hand-edited or deliberately prepared data folder (one copied
from elsewhere, say): it must never make the lab read, write or delete anything outside
it, and it must never stop the lab starting or listing its downloads. On the first: a record, a partial
file or a reason file could be a link to a file the person cares about, or a hard link
to one, and following it would let the folder have the lab overwrite, truncate, append
to, hash and report, or delete that file. So every read, write, rename and deletion under
the downloads folder goes through one small module (`server/modellab/downloads/safefs.py`)
that never follows a link: each folder is opened with `O_NOFOLLOW` relative to the one it
is in, each file opened with `O_NOFOLLOW` relative to its folder and checked to be a plain
file with a single link, a whole file written to a fresh temporary name made with
`O_EXCL` and renamed into place, and every rename looked at again afterwards. A test holds
the rest of the download manager to that module. The lab supports macOS and Linux, which
have all of this. On Windows, which has neither `O_NOFOLLOW` nor folder descriptors, each
entry is looked at first (a link or a hard-linked file refused), then opened, then checked
again on the open file: a link swapped in between those two steps, or a junction put in
place of a download's folder, would be followed there.

On the second: files are opened without waiting (`O_NONBLOCK`), so a FIFO named like a
record, the settings or a reason is refused at once rather than holding start-up or a
request; a record that cannot be read, or holds a value of the wrong kind or form (an
address that is not an http or https address with a host, a time that does not read
back), is set aside, and one that still cannot be shown is listed as damaged
(`damaged: true`) while the others are listed as usual; a folder left under a temporary
name is left alone; and if the downloads folder cannot be read at all, the lab starts
anyway, every downloads route answers `downloads_unavailable` (503) with the reason, and
everything else works. The downloads folder itself, and `files` in it, may be links (to
keep downloads on another disk, say): they are resolved once, when the lab starts, and
the checks apply to everything inside them. When `downloads/files` is a link, `downloads/.local-payload` keeps its configured target and the device and directory numbers measured on opening it. The lab derives the target from the configured link and compares that identity on reopening. If the drive is missing at start-up, local downloads keep their history and progress. The space reading is unknown until the original folder returns. Downloads on other registered drives can still run. Reset removes the local receipt and link and leaves the linked drive’s files in place.

The lab derives a download’s folder from its ID. In the lab data folder this is `downloads/files/<id>/`. On a registered drive the lab opens the recorded location, checks its identity and private marker, then opens `downloads/<id>/` inside its own marked folder and checks the download directory’s identity. It uses the checked directory to open the file. The saved path is for display. An unplugged drive leaves the local download record and its byte count available. A record edited by hand whose path differs from the expected form, whose folder leads elsewhere, whose partial or final file is a
link, a hard-linked file or anything but a plain file, or whose fields (every one the lab
reads) are not of the kinds the lab writes,
is set aside at start-up (renamed `<id>.quarantined`, with its reason beside it in
`<id>.quarantined.reason` and in the log) and never acted on. The downloads list shows
the records set aside with their reasons (`set_aside`), and each can be removed
(`DELETE /api/downloads/set-aside/<id>`): first its own `files/<id>/` folder, then its
record, nothing either may link to; refused while a download in use has that id. One
record that cannot be started never stops the queue: it needs attention, and the others
carry on. A download's files are also opened without following a link,
every time, so one put in their place while the lab runs is refused, not followed. A
cancelled download whose files were left (the lab stopped first) has them removed at the
next start.

### How a download keeps going

- The file is written as `<name>.part` in its chosen download folder and renamed to its final name
  only once it is whole and checked.
- After a break it asks for the rest with `Range`, naming the version it has with
  `If-Range` (a strong ETag, or the date). A server that sends the whole file instead,
  or a file that has changed at its source, starts again from the beginning, and the
  history says which. A tail from a server that ignores `If-Range` is refused when the
  same host answers with another ETag. Every attempt, and every resumed range, goes
  through the lab's defensive fetcher: the address and each redirect are looked up and
  checked again.
- The partial file is trusted by its size: one that holds more or less than was last
  recorded (a crash between a write and a save) is continued from what it holds; the
  checksum at the end checks every byte.
- A dropped connection, a stall (under 1 kB a second for a minute), or a busy server
  (HTTP 408, 425, 429 or 5xx) is tried again by itself after 2, 4, 8 … seconds (at most
  five minutes). Eight failures in a row and it stops, needing attention; an attempt
  counts as progress, starting the count again, only if the partial file it kept is
  larger than it has ever been (so a server that ignores ranges and drops at random
  cannot keep it trying for ever), and 50 failed attempts in all is the most (pausing,
  resuming and restarts do not count). Waiting for the
  speed limit never counts as a stall.
- A file that fails its size or checksum check is deleted and fetched once more from the
  start; failing again, it needs attention, with nothing kept. **A file with no published
  checksum is protected by its size only**: a file of the right size whose bytes were
  damaged on the way, or changed at a mirror, is not caught. The Hub publishes a SHA-256
  for every file it serves, and the public texts list one; an address you give has none.
- **http is allowed** for a download, as for any fetch (never from https down to http on
  a redirect), because some public texts are still served that way. Over http nothing
  protects the bytes in transit: anyone on the way could change them. A checksum
  published over https (the Hub's) still catches that; a size alone does not.
- Before it starts (and before each attempt, and on retry) there must be room for what
  is left, with the reserve (above) to spare and what other downloads under way still
  have to write; otherwise it is refused, naming the numbers. While it writes, the free
  disk is looked at every 8 MB: below the reserve, or on "no space left", it stops,
  needing attention, with its partial file kept. A download never fills the disk.
- The partial file is written through to the disk (fsync) before it takes its final
  name, the folder after the rename, and the record that says it is complete with its
  folder after it. On a file system and disk that honour fsync (the usual ones on Linux
  and macOS), a power cut then leaves either a completed record whose file is whole and
  in place, or an earlier record, which carries on or checks the file in place (size and
  checksum) before it is used. What is not guaranteed: a disk that acknowledges writes
  it has not made (some USB enclosures, network shares), and Windows, where a folder
  cannot be written through; there the file is checked by size, and by checksum where
  one is published, when it is next used.
- Hashing a multi-gigabyte file to check it lets go of Python's lock a block at a time,
  so a training run keeps its speed meanwhile (measured: a PyTorch loop on another
  thread ran at 97 to 101% of its speed while a 1 GB file was hashed over and over).

### What its messages mean

| Message | What to do |
| --- | --- |
| "… is more than the 50 MB the lab fetches in one go, so it is downloaded in the background, once you confirm its size." | Check the size and make the dataset again with it confirmed. |
| "There is not room for this: it needs … more (and … for the downloads already under way), and the disk has … free, of which the lab always leaves …" | Free space on the drive selected for this download, or choose a smaller source. |
| "There is not room to make this dataset: it needs about … (… downloaded, … for its text and records, …), and the disk has … free …" | Free space, or make the dataset from less. |
| "The disk ran low while the dataset was being made …, so it was stopped and what it had written was removed." | Free space, then retry the dataset. |
| "This download's partial file is a link, so the lab will not read or write it." | Cancel it; the lab writes only plain files in its own folder. |
| "The server says the file is … bytes, more than the … this download may take. None of it was taken." | Make the dataset from a smaller file, or from fewer sources. |
| "… would bring the dataset to …, more than the 20.0 GB a dataset may take." | Make the dataset from fewer or smaller sources, or raise `MODELLAB_MAX_DATASET_BYTES`. |
| "The disk is nearly full …, so the download was stopped. The part already downloaded is kept." | Free space, then Retry; it carries on from where it stopped. |
| "Waiting to try again in … s (attempt 3 of 8): The connection closed before the file was complete." | Nothing: it is trying again by itself. |
| "… After 8 attempts in a row (… in all) the lab has stopped trying for now." | Check the connection, then Retry; the part downloaded is kept. |
| "The file is no longer at this address (HTTP 404)." | Check the address; make the dataset from another source. |
| "The server says the file is … bytes, not the … bytes this download was started for: it has changed at its source." | Check the source's size again and make the dataset afresh. |
| "The downloaded file did not match its published checksum, twice …" | Try again later; the source may have changed. Nothing was kept. |
| "Could not fetch …: … is at …, which is not a public internet address." | The lab fetches only from the public internet. Download the file yourself and use it from a folder. |

## Tasks

An active [Outpost recorder](outpost-recorder.md) operation appears here while the lab prepares images, starts or checks the instance, imports a document, records a turn or stops the setup. Follow its link for the operation or capture. Recorder rows have no measured percentage or time remaining. After settlement the row leaves Tasks and you can inspect the saved evidence in the recorder.

`GET /api/tasks` lists the work under way and waiting, running first. Each task has its
kind, a title, what it is about (dataset, tokeniser, run), its stage, how far it has
got in what it counts (bytes, files, rows, documents, merges, characters, windows,
steps), a rate a second and, when it knows how much there is, about how long it has
left: estimates from the progress seen over the last minute. A dataset waiting for a
paused download, or one that needs attention, is `waiting`, naming the download. Queued
runs are listed with their place in the queue. A character tokeniser of a training
split over 50 million characters is trained in the background (like a byte-pair one)
and listed too. The list is read from what each kind of
work already keeps in memory and publishes as it goes; it adds no kind of work.

## Read the download queue from a terminal

Start a fresh local practice lab in **Terminal 1** using step 1 of the
[Terminal training lesson](run-a-training-lesson.md#1-terminal-1-prepare-and-start-the-practice-lab).
Use the start block that creates a new practice folder. Once the app is
installed, it needs no new packages for this exercise. In **Terminal 2**, from
the checkout root, paste the practice folder printed by Terminal 1. This shell
block runs a Python 3 client that checks the practice server's identity and
reads three JSON responses. It only asks for status.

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

for path in ("/api/downloads", "/api/downloads/plan", "/api/tasks"):
    print(path)
    print(json.dumps(read(path), indent=2))
PY
```

| Response | What to look at |
| --- | --- |
| `/api/downloads` | Look at `in_progress`, `needs_attention` and `history`. On an active row, `received_bytes` counts bytes received and `total_bytes` can be unknown (`null`). |
| `/api/downloads/plan` | `concurrency` counts transfer slots and `rate_limit_bytes_per_second` is the shared speed cap, if set. Read `counts` for each group, `remaining_bytes` for the known bytes left in active and waiting transfers and `unknown_sizes` for any sizes left out. A `null` `finishes_in_seconds` means there is no finish estimate. |
| `/api/tasks` | Each entry in `tasks` can show `state`, `stage` and progress in its own `unit`. A dataset build waiting for a download can name it under `waiting_for`. |

Open `http://127.0.0.1:18321/downloads` to match the responses with the practice
screen. Empty lists and zero queue counts mean there is no such work in the
current practice lab. They give no transfer speed or file-check result. Press
**Ctrl-C** in Terminal 1 to stop the practice server.

### Run the download resume test

For a transfer that really resumes, use the repository's test in an installed
checkout. It starts a temporary download with a controlled response, cuts
the connection and verifies the completed bytes after a range request. Its
local response fixture is wired into the test. The lab's normal downloader
accepts public source addresses.

From the checkout root, this shell command uses the installed test runtime
and prints the test result. It needs no practice server.

```sh
(cd server && uv run --offline --no-sync pytest -q tests/test_downloads.py::test_a_download_resumes_after_the_connection_is_cut_and_the_file_is_whole)
```

## Training from another storage location

On **Storage**, give an existing server-side folder a name. A share on another computer must already be mounted on the server. Registration records the folder’s identity locally. The first time you choose it for output, the lab creates its own private folder there.

```mermaid
flowchart LR
  Source[Original documents] --> Split[Prepared training and validation splits]
  Split --> IDs[File of token IDs on the chosen disk]
  IDs --> Batch[Batch of examples in memory]
  Batch --> Update[Update the model weights]
  Update --> Saved[Checkpoint or snapshot on its chosen disk]
```

- **Datasets** can read source documents in place. The lab keeps split information and any prepared files in its data folder; it leaves the source documents alone. A copy can be used after the source folder disconnects.
- **Downloads and tasks** lets you choose a destination for new downloads. Existing downloads keep their recorded destinations.
- **Train** has separate choices for the token files and saved weights. Reading a batch uses the token IDs. A checkpoint contains the weights and the information needed to continue training. A snapshot contains the weights for inspecting a saved step.
- **Storage** can measure a folder on request. A long sequential read or write measures moving a whole temporary file. A random read measures fetching a short piece from a scattered position. The second chart shows how long one such request took on average. The OS may already have the bytes in memory, especially just after the test wrote them.
- **Runs** can record phases when **Measure training phases** is on. The data phase includes fetching, copying and assembling the training batch. Logical byte counts add up the input and target tokens requested, even when the two windows overlap. Only some of those bytes might have needed new disk or network traffic; the lab does not measure that traffic. Waiting for an accelerator at phase boundaries makes the timings easier to assign and can slow training.
- In the guided experiment **Local disk against the NAS**, pick a registered second folder. Both runs use the same training settings except for their token-file location. Compare the measured milliseconds per step. A small split is read into memory at start-up, so later batch preparation may hardly differ. For a large memory-mapped split, a batch may have to wait for the operating system to bring pages in. The largest phase points to something to investigate; it cannot identify the cause on its own.

A disconnected location keeps its catalogue entry. Reconnect the original folder at its registered path to regain access. The local history and charts remain available when a run’s saved weights are offline.

## At scale

Large training corpora are downloaded once into object storage (Amazon S3, Google Cloud
Storage) by tools that do what this page does at many times the size: resumable,
checksummed, parallel transfers (`aws s3 cp`, `gsutil -m`, the Hugging Face
`huggingface-cli download` with its own resume and checksums). Training then reads
from storage in shards, without any machine holding a dataset whole.
