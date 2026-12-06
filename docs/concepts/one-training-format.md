# One training format

## The idea

Text arrives in many shapes: a web page with menus and scripts, a book packed as a ZIP
of XHTML files, a table with one useful column, a Notion export, a Hugging Face
dataset stored as Parquet. A model cannot learn from any of those shapes directly. The
lab first turns every source into the same thing: rows of one table with six columns.

| Column | What it holds |
| --- | --- |
| `text` | the passage itself |
| `source` | which of the dataset's sources it came from, counting from 0 |
| `doc` | the file, page or Hub split it came from |
| `doc_index` | that document's place in the dataset's list of documents |
| `position` | where the passage starts in that document, in characters |
| `chars` | how many characters the passage has |

A fixed list of columns and their types is a **schema**. Once a reader has turned a
source into plain text, one piece of code does the rest for all of them: cleaning,
splitting into training and validation, saving the rows, tokenising, and loading batches. The row also carries its own
origin, so a passage can always be traced back to the file it came from.

```mermaid
flowchart LR
  accTitle: From a source to a training batch
  S[Source: page, book, table, notes, Hub rows] --> R[Reader: plain text]
  R --> C[Cleaning: your chosen steps]
  C --> W[Row: six fixed columns]
  W --> P[Parquet files: training and validation]
  P --> T[Token file: numbered pieces]
  T --> B[Training batch]
```

The diagram reads left to right: each box's output is the next box's input. Only the
first two boxes depend on what kind of source it was.

## The arithmetic

The training file holds the first nine tenths of each document; the last tenth is the
validation file. For a document of `n` characters the lab holds back
`int(n × 0.1)` characters (`store.split_texts`). Measured with a Parquet upload whose
one cell was "Falcon has 3 servers." (21 characters): `int(2.1) = 2`, so the training
row is "Falcon has 3 server", 19 characters, and the validation row is "s.", 2 characters
(`server/tests/test_one_format.py`).

A passage ends after a blank line and is at most 100,000 characters
(`records.passages`). Put end to end, a document's rows give back its text exactly.

## See it

- **Datasets → One format for every source** reads one saved row from each source of
  your own datasets and lines them up under the same columns.
- **Datasets → New dataset**, with a CSV, JSON lines, JSON or Parquet file: one column
  is read, every other column is ignored.
- **Datasets → Import ZIP → Keep this export as a numbered snapshot**: notes enter the
  same rows, and each snapshot keeps the text it had.
- A dataset's **Export** writes the same rows as Parquet, JSON lines and plain text.

## Read it

- [`server/modellab/datasets/extract.py`](../../server/modellab/datasets/extract.py), excerpt `dataset_reader`
- [`server/modellab/datasets/formats.py`](../../server/modellab/datasets/formats.py), excerpt `parquet_table_reader`
- [`server/modellab/datasets/one_format.py`](../../server/modellab/datasets/one_format.py), excerpt `one_format_rows`
- [`server/modellab/datasets/notes_snapshots.py`](../../server/modellab/datasets/notes_snapshots.py), excerpt `notes_snapshot_diff`

## How it is done in real work, and how the lab differs

- The Hugging Face `datasets` library can stream a dataset larger than the free disk
  space, from Parquet or JSON lines files, and from Parquet read only the columns asked for
  ([Stream](https://huggingface.co/docs/datasets/stream), read 6 December 2026).
- Apache describes Parquet as "an open source, column-oriented data file format
  designed for efficient data storage and retrieval"
  ([overview](https://parquet.apache.org/docs/overview/), read 6 December 2026).
- The RefinedWeb paper (Penedo and others, 2023, [arXiv 2306.01116](https://arxiv.org/abs/2306.01116))
  reports that "properly filtered and deduplicated web data alone can lead to powerful
  models", and released 600 billion tokens of it.
- PyTorch's `DataLoader` can load in several worker processes (`num_workers`), each
  loading batches ahead ("Number of batches loaded in advance by each worker",
  `prefetch_factor`; [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html), read 6 December 2026).

The lab works on one computer, on gigabytes at most, with one process reading, and no
worker processes or prefetching. A training split of 16 MiB or less is read into memory
before the first step (`shards.MAP_ABOVE_BYTES`); a larger one is memory-mapped, so its
batches are read from the drive inside the training loop. That is when a slow drive
shows up as time spent preparing batches in
[storage and training time](../storage-and-timing.md).

## Common misunderstandings

- **"Converting loses the source."** Every row keeps `source`, `doc` and `position`;
  the manifest keeps each source's address, licence and hashes.
- **"A Hub dataset keeps one row per Hub row."** Not in this lab: a Hub split is one
  document, its rows joined by a blank line, so its validation part is the last tenth
  of the whole split ([the data pipeline](../data-pipeline.md#1-sources)).
- **"Parquet is the training format."** Training reads token files made from the
  Parquet rows, not the Parquet files themselves.
