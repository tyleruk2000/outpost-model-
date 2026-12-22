# The data pipeline

**Run it yourself:** the [two-Terminal lesson](run-a-training-lesson.md)
creates a separate sample dataset through the real application, reads its
saved training and validation text, and carries it through to a trained model.
It shows which programme does each step and where the files are saved.

There is no single standard format for training data, but real training pipelines share
one shape, and the lab now has it:

```
raw sources → cleaned text records → a dataset on disk (columnar files, fixed splits, a manifest)
            → token ids in flat binary shards → batches drawn by a loader
```

Each stage is a real thing on disk that you can open and check, and none of them changes
what a run computes: a dataset made the default way holds exactly the text the lab has
always made, and the loader draws exactly the windows the lab has always drawn, for the
same seed. Everything below is in your data folder, under `datasets/<id>/`; the
dataset's **Pipeline** endpoint (`GET /api/datasets/<id>/pipeline`) shows each stage of
your own dataset with its counts, sizes and an example of each file format.

Open a dataset and choose **View data** to read its saved training or validation
text in order, 512 characters at a time. For datasets with up to 100,000 characters
across both splits, **Show all saved text** opens the complete prepared splits
together with their character counts. **Back to pages** returns to your selected
page. The view shows the text saved for the dataset. The original sources,
including the Outpost library, may contain more text. For larger datasets, use
the pages or **Export**.

On a ready tokeniser’s page, **View dataset as tokens** opens the same text
in pages. Choose **Tokenise this page** to see the tokens and their IDs.
For a byte-pair tokeniser, encoding a page on its own
can change the tokens at its edges. The count covers the displayed text.

## 1. Sources

**You can combine Hugging Face text and your own files in one dataset.** In
**New dataset**, add a source under **From Hugging Face**, then switch to
**Files, text and websites** and add your files or pasted notes. Both tabs add
to the same **Sources in reading order** list. Check that list, name the dataset
and choose **Make dataset**. The lab reads the remote selection; it does not
upload your local notes to Hugging Face.

This combines the selected text; it does not automatically balance how much
comes from each source. A much larger public source can supply far more training
positions than your notes. Inspect the saved text and counts before training.

What a dataset is made from: folders, uploads, pasted text, the built-in sample, web
pages, public texts and Hugging Face Hub datasets (`server/modellab/datasets/sources.py`);
a file over 50 MB comes through a download ([large datasets](#large-datasets)).
Each is read into text (`extract.py`: HTML without its markup, PDF from its text layer).
A file, a page or a download is one *document*. Each row taken from a Hugging Face Hub
split is a document of its own, and its rows are held back for validation whole
([the row rule](#the-row-rule-for-hub-splits)). A dataset made before 20 December 2026
kept the whole Hub split as one document, and keeps it so.
Every source is recorded in the manifest with where it came from: the address and when it
was fetched, the licence of a public text, the Hub dataset's commit and the rows taken.

**At scale:** web crawls (Common Crawl), licensed corpora and code, kept in object storage
(Amazon S3, Google Cloud Storage) rather than on one machine's disk.

### Import a Notion ZIP or another local text archive

In **Datasets → Import ZIP**, choose your ZIP. For Notion, export
as **Markdown & CSV** with the subpages you want. The lab lists file paths and
sizes before reading the text. Untick pages you do not want, then choose **Add
selected files**. Name the dataset, choose its private mark and cleaning rules,
and choose **Make dataset**.

```mermaid
flowchart LR
    Z["Uploaded ZIP"] --> P["Preview and select files"]
    P --> U["Separate uploaded copies"]
    U --> D["Make dataset: read, clean, split"]
    D --> T["Later: tokenise and train"]
```

The ZIP packages your files; it is not a model. Adding files does not train
anything. Each selected file becomes a source in archive order. The saved source
records show the uploaded ZIP name and the file's original path inside it, even
when two folders contain files with the same name. The originals are not changed.
A Notion export captures the notes at export time: later edits in Notion do not
update this dataset. Page relationships and Notion database properties are not
reconstructed as a live knowledge base.

Images, hidden system files and nested ZIPs are listed with skip reasons. The lab
reads supported text and document formats through its normal readers. Table files
(CSV, JSON lines, JSON and Parquet) start unselected: choose the actual **Text column for selected ZIP files** containing text before adding them. One choice applies to that selection;
add files with different column names in separate uploads. A file listed as
available may still fail text extraction; the dataset's result explains skipped
or failed files. Preview sizes are declared file bytes, not training token counts.

Limits bound work on untrusted archives: 50 MB uploaded, 2,048 directory entries,
1 MiB directory metadata, 16 MiB per expanded file, 64 MiB expanded total and a
maximum expansion ratio of 200:1. These apply to the whole ZIP, including skipped
attachments. Unsafe paths, duplicate entry names, links, encryption and unsupported
compression are refused. A damaged selected member cancels the whole selection;
no partially imported selection is returned. For a larger export, unzip it locally
and choose a **Folder** source. Temporary uploads are cleaned up on startup after
24 hours without use; a finished dataset keeps its own copies.

<details>
<summary>Run the same import from a terminal</summary>

Run this on the Mac running the lab, with Python 3 and curl available. Replace the
ZIP filename and the member paths with your own. This uses the lab's local API;
a protected network deployment also needs its configured authentication.

```sh
curl --fail -sS -F 'file=@notes.zip' http://127.0.0.1:8321/api/uploads > /tmp/lab-zip-receipt.json
ZIP_ID=$(python3 -c 'import json; print(json.load(open("/tmp/lab-zip-receipt.json"))["id"])')
curl --fail -sS "http://127.0.0.1:8321/api/uploads/$ZIP_ID/archive"
curl --fail -sS -H 'Content-Type: application/json' \
  -d '{"members":["Notes/Radio.md"]}' \
  "http://127.0.0.1:8321/api/uploads/$ZIP_ID/archive" > /tmp/lab-zip-files.json
python3 - <<'PYTHON'
import json
files = json.load(open('/tmp/lab-zip-files.json'))['uploads']
body = {'name': 'Imported notes', 'private': True,
        'sources': [{'type': 'upload', 'id': item['id']} for item in files]}
with open('/tmp/lab-zip-dataset.json', 'w') as output:
    json.dump(body, output)
PYTHON
curl --fail -sS -H 'Content-Type: application/json' \
  --data-binary @/tmp/lab-zip-dataset.json http://127.0.0.1:8321/api/datasets
```

The final response identifies the new dataset. If it is still building, open its
page in the app to follow the result. This command prepares data only.
In the project folder, read `server/modellab/datasets/archive_uploads.py` for ZIP
import, `formats.py` beside it for the bounded archive reader, and `routes.py`
for the HTTP handlers.

</details>

### Notes snapshots

Under the ZIP's file list, **Keep this export as a numbered snapshot** records the
whole export in a collection you name (**Notes collection**, then **Save snapshot**).
The first import is snapshot 1. Each later import into the same collection that
differs from the latest becomes the next number; an identical one makes none. A
snapshot is written once, under `notes/<collection id>/snapshots/<n>/`, and never
rewritten. **Add selected pages from this snapshot** then copies the ticked pages,
as that snapshot holds them, into uploads named "<collection>, snapshot <n>", and the
dataset records that name and each page's path in the export.

```mermaid
flowchart LR
    N["Your notes"] --> E["Export ZIP: a copy at one moment"]
    E --> S["Snapshot n: numbered, never rewritten"]
    S --> D["Dataset made from snapshot n"]
    E2["A newer export"] --> S2["Snapshot n + 1"]
    S -. compare .-> S2
```

For each file the snapshot keeps its path, title, parent folders, size, SHA-256 hash
and, for a page or a database, its text. Notion's help page on exporting
(notion.com/help/export-your-content, read 6 December 2026) says the **Markdown & CSV**
export is a ZIP with a Markdown file for each page and a CSV file for each full-page
database, and sub-pages only with **Include subpages**. It does not say how files are
named. When a name ends in a space and 32 hexadecimal characters, the lab reads them as
the page's id (`notes_snapshots.describe_member`); a name without them has no known id.
A database CSV is counted by its rows (one row per database entry, after the header);
its text is the table as written. Any other file is an attachment: listed, not read. A
page that is not UTF-8 is listed as unreadable with the reason.

Two snapshots are compared file by file (`notes_snapshots.compare`): matched by page id
when both have one, so a renamed page shows as renamed rather than removed and added,
otherwise by path. A page whose text differs lists the lines removed and added. The
export is a snapshot, not a link: nothing is synchronised, and no Notion account is
used.

A snapshot is deleted one at a time from **Storage → Other saved records → Notes
snapshots**, after a preview listing every file that goes. The snapshot's folder goes
with only the page text that no other snapshot of the collection holds; text another
snapshot shares stays (and when another snapshot's manifest cannot be read, no text is
removed). While a dataset names the snapshot as its source ("<collection>, snapshot
<n>"), the deletion is refused and the preview names that dataset. The collection keeps
the highest number it has given (`highest-number`), so a later import never reuses a
deleted snapshot's number.

### Tables: CSV, JSON lines, JSON and Parquet

A table file gives one chosen column (the **CSV column or JSON-lines field** field, or
**Text column for selected ZIP files**; `text` when left empty) and ignores the rest.
Each non-empty cell becomes its own passage, separated by a blank line. CSV and JSON
lines are read a record at a time; a JSON file must be one array of records, such as
`[{"text": "..."}]`. A list of texts is read one per line and a conversation (a list of
`{role, content}` turns) a turn per line, as for Hub rows. A Parquet file's footer is
read first (`formats._parquet`): a file that is not Parquet, lacks the column, holds no
text in it, or says one part unpacks to more than 64 MiB is refused before any row is
decoded. A refused file is skipped with its reason; the rest of the dataset is made.

### Choose passages from a running Outpost

In **Datasets → New dataset → Outpost library**, choose **Connect by address**.
Enter the local address and port of Outpost as seen from the computer running
Model lab. Here, `localhost` means the lab computer. Model Context Protocol
(MCP) lets the lab ask Outpost to search and read. These actions collect text
for a dataset. Training is a separate step. **Connect** checks the library tools
at the displayed endpoint.
**Search** sends your words to Outpost. It returns excerpts from up to 30
matching passages in indexed documents and notes, six per page.

Select a search result to preview its complete tool reply beneath that result.
Outpost may shorten long passages. The lab keeps the returned heading, text and
any shortening notice. Choose **Add passage** above the preview to add the saved
copy to your sources. The result shows **Added** until you remove that source.
You can repeat the search and add individual passages in reading order.
This interface provides search and passage reading. For a collection on disk,
choose **Read a local folder**.

Enter a dataset name and choose **Make dataset**. The lab uses the saved
passage even after Outpost goes offline. The
source records the endpoint, passage number, returned heading, capture time,
raw UTF-8 byte count and SHA-256. Cleaning and splitting act on the copy.
Outpost supplies no original file identity or licence in its tool reply.
Adding a household passage selects the dataset's private mark by default. You
can change it before making the dataset. Storage lists each preview as a
passage upload. Unused uploads expire on startup after 24 hours. Deleting a
preview after making a dataset leaves the dataset's copy available.

## 2. Cleaning

Cleaning happens between reading text and storing it, as named steps
(`datasets/pipeline.py`), each a small pure function with a test. They work on
*passages*: pieces of a document that end after a blank line.

| Step | What it does |
| --- | --- |
| `nfc` | Unicode normalisation (NFC): an accented letter is one code point however it was typed |
| `control_characters` | removes control characters (Unicode Cc, which includes "next line", U+0085), keeping tabs and line breaks; format characters such as the byte-order mark stay |
| `invisible_characters` | removes byte-order marks (U+FEFF), zero-width spaces (U+200B) and word joiners (U+2060); the zero-width joiner and non-joiner stay, since emoji and some scripts need them |
| `whitespace` | collapses runs of spaces and tabs, trims line ends, makes Windows line ends plain, keeps at most one blank line. It flattens indentation and tabs too: wrong for code, poetry and tables |
| `exact_duplicates` | drops a passage seen before, in any document (white space alone is left to `min_length`) |
| `min_length` | drops passages shorter than `min_chars` (default 20) |
| `near_duplicates` | drops a passage most of whose five-word runs are shared with one already kept (MinHash, `threshold` 0.8) |
| `language` | a crude filter: drops passages less than `min_share` of whose letters are in the chosen alphabet (`latin`, `cyrillic`, `greek`). It tests the writing system, not the language |

**No step is on by default.** Every step can change text, so switching one on unasked
would change what earlier datasets mean and what the calibrated experiments measured.
A dataset asks for steps when it is made; an option a step does not use is refused:

```json
{"name": "Guides, cleaned", "sources": [{"type": "folder", "path": "~/notes"}],
 "cleaning": [{"name": "nfc"}, {"name": "exact_duplicates"}, {"name": "min_length", "min_chars": 40}]}
```

The manifest records the **funnel**: for each step, passages and characters in and out,
how many it changed or dropped, and up to three examples of what it did. A document that
cleaning empties is listed as skipped, with the reason.

**At scale:** cleaning is most of the work of making a pretraining corpus. Libraries such
as [DataTrove](https://github.com/huggingface/datatrove) run filtering and
deduplication (exact, sentence-level and MinHash) over billions of documents, in many
processes; the same ideas as here, distributed.

## 3. Records: the dataset on disk

The cleaned text is stored as **records** in [Apache Parquet](https://parquet.apache.org/docs/),
a columnar file format, in the Hugging Face Hub's own layout (`datasets/records.py`):

```
datasets/<id>/
├── info.json                                  the manifest
└── data/
    ├── train-00000-of-00001.parquet
    └── validation-00000-of-00001.parquet
```

A split larger than about 64 MB of text is written as several files
(`train-00000-of-00003.parquet`, ...). Each row is one passage:

| Column | Holds |
| --- | --- |
| `text` | the passage, with the blank line that ended it |
| `source` | which of the dataset's sources it came from (an index into `sources`) |
| `doc` | the file, page or Hub split it came from (as listed in `files`) |
| `doc_index` | that document's place among the split's documents, from 0: its place in `files`, except where one entry of `files` holds several documents (a Hub split's rows, or an import's kept rows) |
| `position` | where the passage starts in its document, in characters |
| `chars` | its length |

The split is fixed when the dataset is made, and recorded: the last 10% of each document,
by characters, goes to validation, so validation text comes from the same documents as
training text but from passages the model never trains on. The rule takes nothing at
random, so its seed is recorded as none. A Hugging Face Hub split is the exception: its
rows are documents, held back whole ([the row rule](#the-row-rule-for-hub-splits)).

Put back together (each document's rows end to end, documents joined by a blank line),
the records give exactly the text a run trains on. A very short document whose
validation part is empty is still one empty row, so the joins come back too.

### The row rule for Hub splits

From 20 December 2026 a dataset that reads a Hugging Face Hub split keeps each row taken
as a document of its own (`hub.gather` saves them as JSON lines, one row a line, in the
dataset's `sources/`), and holds back whole rows (`records.RowSplit`):

- The rows stay in the split's order (the order of its Parquet files, and of the rows in
  each), and the rule takes nothing at random: the same rows always split the same way.
- The cut is worked as for any document, from the rows' own characters (not the blank
  lines between them): it starts the last tenth, `chars - int(chars * 0.1)`. It then
  moves to the row boundary nearest it; on a tie, to the earlier one. The rows after it
  go to validation.
- With two rows or more, the first row always trains and the last is always held back,
  however long they are. A split of one row trains on it and holds nothing of it back;
  its validation part is then one empty row, as a very short document's is.
- A row whose chosen columns are empty was never taken (`empty_rows` in the source's
  record). With columns chosen, each row's columns are one passage, a line break between
  them, as before. With cleaning steps, each row is cleaned on its own (the duplicate
  steps still remember passages across rows), and a row that cleaning empties is
  dropped before the cut is worked out.
- Rows are joined by a blank line, the boundary between any two documents, so the
  **Between rows** choice of earlier versions is gone: a request that asks for another
  separator (`join`) is refused, and a failed dataset that asked for one says why it
  cannot be retried. The text limit counts that blank line between rows, as it did.
- The dataset's `split_rule` adds the rule in words and `hub_unit: "row"`; its `files`
  entry for the Hub split records `stored_documents`, the rows in each split, and
  `source_chars`. A dataset without a Hub split records exactly the rule it always did,
  so its fingerprint is what it always was.
- Because whole rows move, the share held back is a tenth only roughly: with many rows it
  is close (300,000 rows of about 250 characters held back 10.0%), but with a few long
  rows it can be far from it (two rows of 1 and 1,000 characters hold back 1,000 of
  1,001). The dataset's page shows the characters and the share in each split.
- An export keeps the rows as they are. Reading it back keeps each row in its split and
  records the rule for kept imported rows (`stored_split_rows`), as for any export whose
  rows are kept, so the imported dataset has the same split text but a new fingerprint.
- Some features read a row-rule dataset differently. A knowledge source reads at most
  128 records, so it reads a Hub split's rows in groups of consecutive rows, and names
  each record by its rows ([row groups](knowledge-base-lab.md#a-hub-splits-rows-in-a-knowledge-source)).
  GPT-2 fine-tuning prepares each Hub split as one complete document: its rows in order,
  joined by a blank line. Preparation checks that the rows each split holds are the ones
  the row rule gives, so no row is cut in two, and then makes its own split of whole
  documents. It needs two distinct documents, so a dataset of one Hub split and nothing
  else is refused there, as a dataset of one file is. The page's dataset choice marks a
  dataset of one document "one document: needs two", says why when it is chosen, and
  does not offer to prepare it (two documents with the same text are refused only by
  preparation, with a general message). A split of one row has an empty validation part, so training and the
  N-gram lab refuse it, as they refuse any dataset with no validation text.

For example, the 20 rows `V0\nValid 0.` to `V19\nValid 19.` hold 240 characters; the
last tenth starts at 216, inside row 18 (characters 214 to 227), whose start is nearer,
so rows 18 and 19 are held back and rows 0 to 17 train
(`test_rows_are_documents_and_the_last_rows_are_held_back_whole` in
`server/tests/test_hub.py`).

**Measured.** On a synthetic Hub split on the development machine (an Apple arm64 Mac,
20 December 2026; `pyarrow` decoding in one process and the reader in another, outside
the build's child limits), 2,000,000 rows of about 250 characters (505 MB of text)
decoded from Parquet to JSON lines in 8.1 seconds and were read into records in 90.9
seconds with a peak of 259 MB resident; 5,000,000 rows of about 50 characters (263 MB)
took 10.2 and 62.8 seconds, peak 268 MB. The same texts read as one document, as a Hub
split was read before, took 108.6 and 67.4 seconds, peaks 341 and 420 MB. The reader's
peak hardly grew with the number of rows (210 MB for 200,000 rows of about 250
characters): it holds one row, and the records of about a million characters before they
are written. Both times are well within the build's limit (two minutes for the first
100 MB, a second a megabyte after: 525 and 283 seconds here).

**What changed, and what did not (no migration).** Nothing is migrated or rebuilt. A
dataset made before kept each Hub split as one document, and held back the last tenth of
its text, which can start partway through a row. Its manifest has no `hub_unit`, so it
reads as that rule; its records, split, fingerprint, and every run, result and comparison
measured on it stay exactly as they are, and the dataset's page labels it (**Hub split
as one document**). Its validation scores are not comparable with those of a dataset
made from the same Hub split with the row rule: the two hold back different text. To get
the row rule for a Hub split, make the dataset again; the new dataset has a new
fingerprint, and the old results stay with the old dataset.
`server/tests/test_hub_split_identity.py` keeps a dataset made before the change
(`server/tests/fixtures/hub_one_document_dataset/`) and checks that its identity and
split read back unchanged.

### The manifest

`info.json` is the dataset's manifest. Beside its name, sources, files read and skipped,
preview and statistics, it holds:

| Field | Holds |
| --- | --- |
| `format_version` | 2 for records; 1 for a dataset kept as text files (below) |
| `data_files` | each file's `path`, `split`, `rows`, `bytes` and `sha256` |
| `splits` | for `train` and `validation`: `rows`, `chars` and `text_sha256`, the hash of the split's text |
| `split_rule` | the rule in words, `validation_fraction`, `unit` ("document") and `seed` (none); `hub_unit` ("row") when a Hub split's rows were held back whole ([the row rule](#the-row-rule-for-hub-splits)) |
| `cleaning` | the funnel: `steps` (as above), `passages_in`, `passages_out` |
| `build_report` | observations saved for the latest preparation attempt, when available |
| `fingerprint` | a SHA-256 over the dataset's content: each split's `text_sha256`, the cleaning steps and the split rule. It changes when one character of the text does, and not when the same text is written again (every Parquet file names the `pyarrow` version that wrote it) or kept as text files instead of records; the files' own hashes, in `data_files`, check the files |
| `converted` | for a dataset converted from text files: when, and whether the old files are kept |

**At scale:** the Hugging Face `datasets` library keeps data as
[Apache Arrow](https://huggingface.co/docs/datasets/about_arrow) files, memory-mapped
from disk; the Hub stores datasets as Parquet. Image and audio sets are often kept as
[WebDataset](https://github.com/webdataset/webdataset) tar shards, numbered like
`something-000000.tar`, which can be read straight from object storage.

### Build report

Open a dataset and choose **Build report** to see where the preparation took
time and what it saved. For example, someone importing a station notebook
can check whether cleaning kept the instructions, how long the work took, and
how much data the tokeniser will read next. Preparing a dataset leaves the
model's learned weights alone.

| Read this value | What it tells you |
| --- | --- |
| **Elapsed time** | Time from the start of the measured attempt to its recorded outcome. It includes waiting and excludes request preflight. A successful build samples after writing the prepared files and before final publication and cleanup. |
| **Observed processor time** | CPU time on the thread coordinating this build plus measured self CPU for its identified workers and observed helpers. Concurrent work can accumulate more CPU time than the elapsed time. Separate download workers stay outside this counter. |
| **CPU observations** | Change in cumulative observed CPU divided by the elapsed interval. 100% means one fully occupied logical CPU. A missing endpoint leaves that interval unavailable. |
| **Peak sampled worker memory** | Largest recorded sum of resident memory for observed workers at one sample. The shared server is outside this measurement. Shared pages can be counted more than once, and peaks between samples can be missed. |
| **Saved record files and bytes** | Count and on-disk size of the prepared files. Check the kept, skipped and cleaning counts beside the report, then open **Pipeline** to read the actual cleaning examples. |

The chart dots come from saved readings. Use the arrow keys on either chart,
or open **Exact recorded samples** for the numerical table. Ordinary
observations are at least 250 ms apart. Extra observations at stage and worker
boundaries can be closer. The graph retains the latest 240 rows, while the
running peak and processor totals use all observed readings. A short worker
can report its total CPU before exiting even if the sampler missed its memory.
Native Python preparation uses CPU. Spark and other helpers can start and
exit between observations, and this report leaves Spark GPU use unknown.

A cancelled attempt records the stop and retains the readings already
observed. If the lab restarts before the stop was recorded, the last saved
observations can survive with an unknown end time. A retry starts a new
attempt report. For older datasets, the report says no build measurements
were recorded. The existing files cannot reveal what those builds used.

To read your saved measurements from Terminal on the lab machine, substitute
the ID shown on the dataset page. This uses the local read-only API. A protected
network deployment also needs its configured authentication.

```sh
DATASET_ID='replace with the ID shown on the dataset page'
curl --fail -sS "http://127.0.0.1:8321/api/datasets/$DATASET_ID" |
  python3 -c 'import json, sys; report = json.load(sys.stdin).get("build_report"); print(json.dumps(report, indent=2) if report else "Not recorded")'
```

The saved report holds the chart values at their recorded precision, without
source text, physical source paths or process IDs. [Build-report collector](../server/modellab/datasets/build_report.py) · [Dataset publication](../server/modellab/datasets/builds.py)

## 4. Token shards

Real training does not tokenise as it trains: the dataset is encoded once and kept as
token ids. The lab keeps each split, for each tokeniser, as flat binary files
(`datasets/shards.py`, written by `datasets/encoded.py`):

```
datasets/<id>/encoded/<tokeniser id>/
├── manifest.json
├── train-00000.bin
└── validation-00000.bin
```

A shard is nothing but token ids, one after another, as little-endian unsigned
integers: 16 bits each when the vocabulary has at most 65,536 tokens (every tokeniser the
lab trains by default), 32 bits otherwise. A shard holds about 64 MB; a split's shards
follow on from each other as one long sequence. `manifest.json` records the dtype, the
tokeniser (its id, vocabulary size and the SHA-256 of its `tokeniser.json`) and, for each
split, its token count, its shards (with hashes) and what it was made from (the SHA-256 of
the split's text, and each file's size and time), so shards made from other text or by
another tokeniser are never used. Shards made from other files holding the same text (a
dataset converted to records) are kept, once the text read now is checked against that
hash; a split encoded again into fewer shards leaves no old ones behind.

A byte-pair encode runs in a child process of its own, shard by shard; if it is stopped
(you stopped waiting, or the lab closed) it carries on from its last finished shard the
next time, after checking each finished shard against its recorded SHA-256.

**At scale:** [nanoGPT's OpenWebText preparation](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py)
writes exactly this: the token ids of the whole corpus as one `uint16` file (about 17 GB),
read back with `numpy.memmap`. Large runs split it into many shards so that many
machines can read different parts at once, often streamed from object storage
(for example [MosaicML Streaming](https://github.com/mosaicml/streaming)).

## 5. The loader

The training loop's `get_batch` (`server/modellab/training/loop.py`) draws windows of
`block_size` tokens. Its ids come from a `TokenSource`, which reads the shards: a small
split is read into memory whole, a larger one is mapped (`numpy.memmap`), so only the
windows asked for are read from disk. Slicing a `TokenSource` gives the same int64
tensor as slicing the ids in memory, so for the same seed a run draws exactly the same
batches it always did; a test compares the first 50 batches, and the losses of a
20-step run, bit for bit, and the calibrated experiments train from mapped shards.

Two ways of choosing windows, the run setting **Sampling**:

- **Random windows** (`random`, the lab's default): every window starts at an
  independent random place, and windows overlap freely. In any short run some of the
  text is seen many times and some never; over a long run every part is seen about
  equally often. Simple, and what small teaching code (nanoGPT among it) does. Every
  result the lab has measured uses it.
- **Epochs** (`epochs`): the text is cut into sequences that do not overlap, each
  `block_size` tokens of input and one more for the last target, starting `block_size`
  apart, and every sequence is used once per pass (an *epoch*), in an order shuffled
  afresh for each pass. Each pass first moves the cut by a random offset under
  `block_size` (from the run's seed), so the boundaries fall elsewhere each time. The
  sequences left over after a pass's last whole batch are dropped from that pass (other
  ones each pass, since the order is shuffled), so every step is a full batch. Each
  step's row says which pass it is in (`epoch`) and how many passes it comes to
  (`epochs_done`, 1.5 for one and a half). A run stopped and carried on continues the
  same pass at the same place: the order follows from the seed, the pass and the step.

This is how pretraining reads its data: each token is an input at most once per epoch,
and nothing is seen twice before everything has been seen once. (A few tokens are not
used in a given pass: those before its offset, at most one more sequence at the end
that would fit for a small offset (every pass is kept the same length so a step's place
follows from its number), and the dropped part batch.) Large language models are
pretrained for about one epoch over far more text than they could pass over many
times, because new text teaches more than a repeat. Fine-tuning, on a small dataset,
usually runs a few epochs. The estimate before a run (`/api/kinds/gpt/estimate`, its
`data`) says what the chosen steps come to: in epochs, the tokens and steps of one pass
and how many passes; for random windows, about how many times the training text, with
repeats.

A `TokenSource` never changes once made, so several threads can read it at once (a run,
the neuron index and One step all do). A mapped split holds one file handle per shard:
a 5 GB split in 64 MB shards is about 80, far under any system's limit, and a run's maps
are let go as soon as it ends. Shards are never rewritten in place. If a dataset
is deleted while something still reads its shards, the files leave the folder at once,
but on Linux and macOS the reader keeps the data it mapped until it is done; on Windows a
mapped file cannot be removed, and the delete fails and says so.

## Large datasets

A dataset may be far larger than memory: a source over 50 MB comes through a download
([downloads and tasks](downloads-and-tasks.md)), up to 20 GB a dataset
(`MODELLAB_MAX_DATASET_BYTES`). No stage holds it whole:

| Stage | How a large file is handled |
| --- | --- |
| Reading | A plain-text file over 64 MiB is decoded 8 MiB at a time (`extract.decode_stream`), once through first to check it is text throughout, so nothing is counted from a file that turns out not to be. A page or PDF over 50 MB cannot be read in pieces and is not read |
| Cleaning | A run of whole passages at a time (`records.stream_passages`, `Cleaner.clean_passages`): cleaning works passage by passage, so the result is the whole file's. The duplicate steps remember every passage they keep: the code allows 110 bytes each for `exact_duplicates` and 8,000 for `near_duplicates`, rounded up from 91 and 7,508 bytes measured on 6 Dec 2026 on an Apple arm64 Mac with Python 3.15.2 (an earlier figure of 640 was more than ten times too low; `test_large_datasets.py` measures them again on each test run). They may use 1 GB of the reading process's 2 GB, about 9 million passages for the exact step (some 4 to 5 GB of prose at 500 characters a passage) and 125,000 for the near one (about 62 MB of prose); past that the dataset stops, naming the step and the limit |
| Splitting | Counted as it is read; the last tenth, by characters, then goes to the validation records. With cleaning steps the cleaned text is written to a temporary file between the two (removed after); with none, the records are split from the file itself and no copy is written |
| Statistics | Counted piece by piece (`TextStats.add_stream`), each piece's end held back so no word is cut. Past a million distinct words the rarest half are let go, and the statistics say so (`words_approximate`) |
| Records | Written a passage at a time (`SplitWriter.add_stream`), in Parquet files of about 64 MB |
| Encoding | The split is read back from its records a piece at a time (`store.iter_source`), and encoded into shards: a character tokeniser in the same slices as ever, a byte-pair one chunk by chunk (`encode_process.bpe_stream`) |
| Tokenisers | A character tokeniser collects its characters piece by piece (in the background for a training split over 50 million characters); a byte-pair tokeniser learns its merges from at most the first 50 million characters of the training split |
| Training | Reads windows from the mapped shards (above) |

Every stage gives exactly what reading the file whole gives: the same passages and
rows, the same hashes, statistics, funnel and fingerprint, and the same token ids; tests
check each against the whole-text version, and a dataset downloaded and read in pieces
against the same text read at once.

**Memory, measured.** At the lab's own sizes, a 1 GB plain-text file built (read,
checked, split, counted and written as records) in 160 seconds on the development
machine with the process's peak memory 104 MB above where it started, and encoding its
training split with a character tokeniser (into shards of 32 million ids, the stage
that holds most) brought that to 235 MB: amounts set by the piece and shard sizes, not
by the dataset's. Read whole, the same file would need several gigabytes. The test
suite measures the most the build allocates at once (Python's allocations and
pyarrow's), in a child process at a smaller scale, every piece size scaled down alike
(256 KiB pieces for 8 MiB): a 16 MB text peaks at about 3.5 MB built and encoded,
against a ceiling of 8 MB, where reading it whole peaks at 70 MB.

A large build is given time by its size: two minutes for the first 100 MB, and a second
more for each megabyte after (it reads at about 6 MB a second).

## 6. Data versioning: what a run trained on

A run records in its config (`trained_on`), when it is made, the dataset's fingerprint,
the hash of each split's text, the cleaning steps, the tokeniser's hash and the sampling
mode with what its steps come to (tokens and steps per epoch), so a result can be traced
to the exact data. `GET /api/runs/<id>/trained-on` checks that record against the
dataset and tokeniser as they are now: **same** (a dataset converted from text files to
records is still the same: the fingerprint is of its content); **same text** (every
split's text is the same but the record of how it was made differs); **changed**;
**gone**; or **not recorded**, for a run made before runs recorded it. It also says how
many epochs the run's steps so far come to.

**At scale:** teams version data with tools such as [DVC](https://dvc.org/doc) or with
dataset revisions on the Hugging Face Hub (the lab records a Hub dataset's commit), and
write the hashes of the data into each run's record, as here.

## Datasets made before records

A dataset made before this pipeline existed keeps its splits as `train.txt` and
`val.txt` (`format_version` 1). It keeps working exactly as before: it is read from those
files, tokenised and trained on, and nothing converts it silently. Converting it
(`POST /api/datasets/<id>/convert`) writes its records beside the text files, finding
each document again from the lengths in its `files` list, and checks that the records
give back the same text before anything changes. One of more than 5 MB converts in the
background, with progress (`dataset.progress`, stage `convert`) and then
`dataset.converted` or `dataset.conversion_failed`; the dataset stays usable as it was
meanwhile, and cannot be deleted until it finishes. A conversion cut short (the lab
stopped) leaves nothing that stops it being converted again: its half-moved records
are cleared when the lab next starts, or by the next conversion. The text files are kept until you
remove them (`DELETE /api/datasets/<id>/old-files`, which first checks the records against
the manifest). Its token ids were kept before as one tensor per split
(`encoded/<tokeniser>.<split>.pt`); that is a cache, so it is simply made again as shards
the next time it is used, and the old file is then deleted. Its shards are not made again
by converting it: the text is the same. Runs, checkpoints and
tokenisers are never touched.

## Chat-style data, for fine-tuning

Pretraining data is plain text, as here. Data for fine-tuning a model to chat is usually
JSON lines, one conversation a line as a list of `messages` (`{"role": "user", "content":
...}`), turned into one text by the model's
[chat template](https://huggingface.co/docs/transformers/main/en/chat_templating). The
lab reads conversations from Hub datasets as plain text today (a turn a line, as `role:
content`); real chat data and templates are built in the tuning lab.

## Export from Terminal

The [hands-on dataset export lesson](export-a-dataset-by-hand.md) packages the
practice dataset into a real ZIP, lists its record files and reads its saved text.
It explains where the script runs, how it checks the practice server, and why
examples, tokeniser rules, learned weights and result receipts are separate.
