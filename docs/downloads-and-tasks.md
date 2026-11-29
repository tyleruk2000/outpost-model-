# Downloads and tasks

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
(pausing for a full disk, waiting and trying again after a dropped connection): that is
still your action. **Nothing starts at start-up**, with one exception: downloads you
started and have not paused or cancelled carry on when the lab starts again. A paused
download stays paused. No font, script or analytics is ever fetched from anywhere.

## When a download is used

A source up to 50 MB is fetched in one go, as before. A larger one comes through a
download, once you have confirmed its size:

- **A web address**: `POST /api/downloads/check` asks the server for the file's size
  (one request for its first byte) and says whether it needs a download, whether it
  fits on the disk and whether it is within the per-dataset cap. The dataset is then
  made with `{"type": "url", "url": ..., "confirmed_bytes": <that size>}`.
- **A public text** over 50 MB (TinyStories' 1.9 GB training text) needs
  `"confirmed_bytes"` equal to its listed `bytes`; the public-texts list marks it
  `needs_download` and gives the SHA-256 it is checked against.
- **A Hugging Face Hub split** whose Parquet files include some over 50 MB: the dataset's
  detail gives `needs_download` and `download_bytes` for each split, and the source
  carries `"confirmed_bytes"` of at least that. Each large file is checked against the
  SHA-256 the Hub publishes for it, read from the Hub's file tree at the conversion's
  commit (the viewer's listing gives sizes but no checksum).

Without the confirmation the dataset fails with `download_not_confirmed`, naming the
size. While a dataset waits for its downloads it shows as building; the download's own
progress is on the Downloads page. A downloaded file is read where it is, and only once
the dataset is ready is it moved into the dataset's `sources/` folder (a web file) or
removed (a Hub Parquet file, whose text the dataset keeps). Cancelling the dataset
pauses its downloads; retrying it carries them on; deleting it cancels them. If the lab
stops while a dataset waits, the dataset is marked interrupted when it starts again but
its download carries on; retrying the dataset then uses the finished file.

**Size.** A dataset may take at most 20 GB, downloads and text together
(`MODELLAB_MAX_DATASET_BYTES`, in bytes, to change it), counted as the bytes arrive and
as the text is read, not only from what a server says. Large files are read a piece at
a time at every stage, so memory stays about the same whatever the dataset's size
([the data pipeline](data-pipeline.md#large-datasets)).

## Downloads

**The plan** (`GET /api/downloads/plan`) says how much is left, how fast it is coming
(measured, or the speed limit when nothing is moving yet) and when each download should
start and finish: an estimate that assumes the present speed holds and is shared
equally between the transfers running at once. It also says how much disk is free and
what the queue will leave.

**Controls**: a **speed limit** shared by every transfer (none by default), how many run
**at once** (one to eight, two by default), **pause** and **resume** for one or all,
**cancel** (the page asks first; it removes the partial file) and **retry** for one that
needs attention. The settings are kept in `downloads/settings.json`.

**Lists**: **in progress** (in queue order, each with its bar, speed and time left),
**needs attention** (stopped and not continuing by itself, with the reason and Retry)
and **history** (completed and cancelled, newest first, a page at a time).

**A download's page** (`GET /api/downloads/<id>`): where it comes from (the address, the
host that sent the bytes after redirects, its ETag and date), its speed over time (one
reading about a second, thinned to 600 points for the chart), every change of state with
the reason, its size and checksum (expected and found), and where it was put.

### States

| State | Meaning | Moves to |
| --- | --- | --- |
| `queued` | waiting for a free slot, or for its time to try again (`next_attempt_at`) | `running`, `paused`, `cancelled` |
| `running` | transferring | `verifying`; `queued` to try again after a wait; `needs_attention`; `paused`; `cancelled` |
| `verifying` | the file is whole and being checked | `completed`; `running` (fetched once more from the start after a failed check); `needs_attention`; `paused`; `cancelled` |
| `paused` | stopped by you; the partial file is kept | `queued` (resume), `cancelled` |
| `needs_attention` | stopped for a reason only you can resolve | `queued` (retry), `cancelled` |
| `completed` | whole, checked and in place | removed from history |
| `cancelled` | stopped for good; the partial file is removed | removed from history |

A download left `running` or `verifying` when the lab stopped is `queued` again at the
next start, with a line in its history saying so.

### How a download keeps going

- The file is written to `downloads/files/<id>/<name>.part` and renamed to its final name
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
  five minutes). Eight failures in a row, with no progress between them, and it stops,
  needing attention. Waiting for the speed limit never counts as a stall.
- A file that fails its size or checksum check is deleted and fetched once more from the
  start; failing again, it needs attention, with nothing kept.
- Before it starts (and before each attempt, and on retry) there must be room for what
  is left with 1 GB to spare; otherwise it is refused, naming the numbers. While it
  writes, the free disk is looked at every 8 MB: below 1 GB free, or on "no space left",
  it stops, needing attention, with its partial file kept. A download never fills the
  disk.
- Hashing a multi-gigabyte file to check it lets go of Python's lock a block at a time,
  so a training run keeps its speed meanwhile (measured: a PyTorch loop on another
  thread ran at 97 to 101% of its speed while a 1 GB file was hashed over and over).

### What its messages mean

| Message | What to do |
| --- | --- |
| "… is more than the 50 MB the lab fetches in one go, so it is downloaded in the background, once you confirm its size." | Check the size and make the dataset again with it confirmed. |
| "There is not room for this download: it needs … more, and the disk has … free, of which the lab always leaves 1.0 GB." | Free space on the disk holding the data folder, or choose a smaller source. |
| "The disk is nearly full …, so the download was stopped. The part already downloaded is kept." | Free space, then Retry; it carries on from where it stopped. |
| "Waiting to try again in … s (attempt 3 of 8): The connection closed before the file was complete." | Nothing: it is trying again by itself. |
| "… After 8 attempts in a row the lab has stopped trying for now." | Check the connection, then Retry; the part downloaded is kept. |
| "The file is no longer at this address (HTTP 404)." | Check the address; make the dataset from another source. |
| "The server says the file is … bytes, not the … bytes this download was started for: it has changed at its source." | Check the source's size again and make the dataset afresh. |
| "The downloaded file did not match its published checksum, twice …" | Try again later; the source may have changed. Nothing was kept. |
| "Could not fetch …: … is at …, which is not a public internet address." | The lab fetches only from the public internet. Download the file yourself and use it from a folder. |

## Tasks

`GET /api/tasks` lists the work under way and waiting, running first. Each task has its
kind, a title, what it is about (dataset, tokeniser, run), its stage, how far it has
got in what it counts (bytes, files, rows, documents, merges, characters, windows,
steps), a rate a second and, when it knows how much there is, about how long it has
left: estimates from the progress seen over the last minute. A dataset waiting for a
paused download, or one that needs attention, is `waiting`, naming the download. Queued
runs are listed with their place in the queue. The list is read from what each kind of
work already keeps in memory and publishes as it goes; it adds no kind of work.

## At scale

Large training corpora are downloaded once into object storage (Amazon S3, Google Cloud
Storage) by tools that do what this page does at many times the size: resumable,
checksummed, parallel transfers (`aws s3 cp`, `gsutil -m`, the Hugging Face
`huggingface-cli download` with its own resume and checksums). Training then reads
from storage in shards, without any machine holding a dataset whole.
