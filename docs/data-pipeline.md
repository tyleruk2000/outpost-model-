# The data pipeline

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

## 1. Sources

What a dataset is made from: folders, uploads, pasted text, the built-in sample, web
pages, public texts and Hugging Face Hub datasets (`server/modellab/datasets/sources.py`).
Each is read into text (`extract.py`: HTML without its markup, PDF from its text layer).
Every source is recorded in the manifest with where it came from: the address and when it
was fetched, the licence of a public text, the Hub dataset's commit and the rows taken.

**At scale:** web crawls (Common Crawl), licensed corpora and code, kept in object storage
(Amazon S3, Google Cloud Storage) rather than on one machine's disk.

## 2. Cleaning

Cleaning happens between reading text and storing it, as named steps
(`datasets/pipeline.py`), each a small pure function with a test. They work on
*passages*: pieces of a document that end after a blank line.

| Step | What it does |
| --- | --- |
| `nfc` | Unicode normalisation (NFC): an accented letter is one code point however it was typed |
| `control_characters` | removes control characters, keeping tabs and line breaks |
| `whitespace` | collapses runs of spaces, trims line ends, makes Windows line ends plain, keeps at most one blank line |
| `exact_duplicates` | drops a passage seen before, in any document |
| `min_length` | drops passages shorter than `min_chars` (default 20) |
| `near_duplicates` | drops a passage most of whose five-word runs are shared with one already kept (MinHash, `threshold` 0.8) |
| `language` | a crude filter: drops passages less than `min_share` of whose letters are in the chosen alphabet (`latin`, `cyrillic`, `greek`). It tests the writing system, not the language |

**No step is on by default.** Every step can change text, so switching one on unasked
would change what earlier datasets mean and what the calibrated experiments measured.
A dataset asks for steps when it is made:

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
| `doc_index` | that document's place in `files` |
| `position` | where the passage starts in its document, in characters |
| `chars` | its length |

The split is fixed when the dataset is made, and recorded: the last 10% of each document,
by characters, goes to validation, so validation text comes from the same documents as
training text but from passages the model never trains on. The rule takes nothing at
random, so its seed is recorded as none.

Put back together (each document's rows end to end, documents joined by a blank line),
the records give exactly the text a run trains on. A very short document whose
validation part is empty is still one empty row, so the joins come back too.

### The manifest

`info.json` is the dataset's manifest. Beside its name, sources, files read and skipped,
preview and statistics, it holds:

| Field | Holds |
| --- | --- |
| `format_version` | 2 for records; 1 for a dataset kept as text files (below) |
| `data_files` | each file's `path`, `split`, `rows`, `bytes` and `sha256` |
| `splits` | for `train` and `validation`: `rows`, `chars` and `text_sha256`, the hash of the split's text |
| `split_rule` | the rule in words, `validation_fraction`, `unit` ("document") and `seed` (none) |
| `cleaning` | the funnel: `steps` (as above), `passages_in`, `passages_out` |
| `fingerprint` | a SHA-256 over the files' names and hashes: it changes when any byte of the data does |
| `converted` | for a dataset converted from text files: when, and whether the old files are kept |

**At scale:** the Hugging Face `datasets` library keeps data as
[Apache Arrow](https://huggingface.co/docs/datasets/about_arrow) files, memory-mapped
from disk; the Hub stores datasets as Parquet. Image and audio sets are often kept as
[WebDataset](https://github.com/webdataset/webdataset) tar shards, numbered like
`something-000000.tar`, which can be read straight from object storage.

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
split, its token count, its shards (with hashes) and what it was made from (the dataset's
fingerprint, and each file's size and time), so shards made from other text or by
another tokeniser are never used.

A byte-pair encode runs in a child process of its own, shard by shard; if it is stopped
(you stopped waiting, or the lab closed) it carries on from its last finished shard the
next time.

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

Two ways of choosing windows:

- **Random windows** (the lab's default): every window starts at an independent random
  place. A window can come twice before another comes once; over many steps they come
  about equally often. Simple, and what small teaching code (nanoGPT among it) does.
- **Epochs** (`"sampling": "epochs"` in a run's settings): every window start once per
  pass over the data, in an order shuffled afresh for each pass. Each step's row says
  which pass it is in (`epoch`). This is how most real training reads its data:
  without replacement, so nothing is seen twice before everything has been seen once.
  Large language models are often trained for about one epoch over a very large corpus.

A `TokenSource` never changes once made, so several threads can read it at once (a run,
the neuron index and One step all do). Shards are never rewritten in place. If a dataset
is deleted while something still reads its shards, the files leave the folder at once,
but on Linux and macOS the reader keeps the data it mapped until it is done; on Windows a
mapped file cannot be removed, and the delete fails and says so.

## 6. Data versioning: what a run trained on

A run records in its config (`trained_on`) the dataset's fingerprint, the hash of each
split's text, the cleaning steps, the tokeniser's hash and the sampling mode, so a result
can be traced to the exact data. `GET /api/runs/<id>/trained-on` checks that record
against the dataset and tokeniser as they are now: **same**; **same text** (the dataset
is kept in another form, converted to records, but its text has not changed);
**changed**; **gone**; or **not recorded**, for a run made before runs recorded it.

**At scale:** teams version data with tools such as [DVC](https://dvc.org/doc) or with
dataset revisions on the Hugging Face Hub (the lab records a Hub dataset's commit), and
write the hashes of the data into each run's record, as here.

## Datasets made before records

A dataset made before this pipeline existed keeps its splits as `train.txt` and
`val.txt` (`format_version` 1). It keeps working exactly as before: it is read from those
files, tokenised and trained on, and nothing converts it silently. Converting it
(`POST /api/datasets/<id>/convert`) writes its records beside the text files, finding
each document again from the lengths in its `files` list, and checks that the records
give back the same text before anything changes. The text files are kept until you
remove them (`DELETE /api/datasets/<id>/old-files`, which first checks the records against
the manifest). Its token ids were kept before as one tensor per split
(`encoded/<tokeniser>.<split>.pt`); that is a cache, so it is simply made again as shards
the next time it is used, and the old file is then deleted. Runs, checkpoints and
tokenisers are never touched.

## Chat-style data, for fine-tuning

Pretraining data is plain text, as here. Data for fine-tuning a model to chat is usually
JSON lines, one conversation a line as a list of `messages` (`{"role": "user", "content":
...}`), turned into one text by the model's
[chat template](https://huggingface.co/docs/transformers/main/en/chat_templating). The
lab reads conversations from Hub datasets as plain text today (a turn a line, as `role:
content`); real chat data and templates are built in the tuning lab.
