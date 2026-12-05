# Data sources and one training format

Short design for the Data item (with `lab-djc.3`). Not approved. Nothing here is built.

## What already works

Read from code only; nothing below was verified in the browser. Tasks 21, 26, 34, 35
and 36 are marked done and reviewed in
`docs/superpowers/handoff/2026-11-29-deeper-look/progress.md`. Their reports say the
Hub, crawl and public downloads were not tested against the live services.

| Source | What exists (file) | Works end to end? | Explained on screen? | Missing |
| --- | --- | --- | --- | --- |
| Hub datasets | `server/modellab/datasets/hub.py`, `hub_rows.py`; `web/src/features/datasets/HubSource.tsx` | Not verified in the browser | Yes, `hub_datasets` panel | Gated datasets refused (no token); a split becomes one document, losing row boundaries; Downloads cannot start a download itself |
| Web page, site crawl | `datasets/fetch.py`, `datasets/site.py`; `RemoteSource.tsx` | Not verified in the browser | Field help only | Crawl section in `docs/data-pipeline.md` |
| Books | `PUBLIC_TEXTS` in `datasets/sources.py` (six fixed texts); EPUB, DOCX, ODT in `formats.py`; PDF in `extract.py`; ZIM via `zimdump` in `outpost.py` | Not verified in the browser | Partly | No Project Gutenberg; no OCR; ZIM needs an outside program |
| Outpost's data | `datasets/outpost.py` (read-only folder), `outpost_mcp*.py` | Not verified in the browser | MCP yes; local folder barely | Local-folder explanation |
| Personal notes, Notion | `uploads.py`, `archive_uploads.py`; `ArchiveUpload.tsx` | Not verified in the browser | Yes | Versioned snapshots, page hierarchy, reimport (`lab-djc.3`) |
| Untrusted file readers | `extract.py`, `formats.py` with size and ZIP limits | Tests only | `data_formats` topic not rendered anywhere | Parquet and JSONL tables in folders or uploads; JSON read as plain text |
| Common format | `records.py`, `store.py`: Parquet splits, rows `text, source, doc, doc_index, position, chars`, `info.json` | Tests only | `parquet` topic | Lesson on why one format |
| Export | `export.py`, `DatasetExport.tsx`: zstd Parquet shards, JSONL, text, dataset card | Not verified in the browser | Yes | Token-shard export |
| Storage, NAS, time | `locations.py` (speed test), `training/timing.py`, `web/src/features/runs/WhereTimeGoes.tsx` | Tested on two local folders, never a NAS | Yes, `bottlenecks` | Physical read rate; real NAS run |

## What the person will see and do

1. **Datasets → One format.** A new lesson takes one passage from each source the
   person has and shows it entering the same row: source → reader → cleaning →
   `text, source, doc, position` → Parquet file → token shard → training batch.
2. **Hub download.** For a large Hub dataset the person presses **Download to this
   lab**; the files appear in Downloads and tasks with size, licence and pause.
   Row boundaries are kept as separate documents.
3. **Bring tables.** A Parquet or JSONL file the person adds is read as a table: they
   choose the text column, as for CSV.
4. **Notes as versions.** A Notion ZIP import becomes a numbered snapshot; reimporting
   makes a new one and shows what changed.
5. **Train from the NAS.** The person picks a location on the NAS, runs a speed test,
   trains the same short recipe from local disk and from the NAS, and Where the time
   goes shows both side by side.

## What they will learn

Data ingestion and normalisation; schemas; Parquet and columnar storage; data
lineage and dataset cards; licences of data; I/O-bound against compute-bound
training; data loaders and prefetching.

## What is real and measured

Row counts, skipped files and reasons, file sizes and hashes, speed-test rates, and
per-phase training times are measured. The new disk-read rate during training will
come from `psutil` process I/O counters (to verify on macOS before building); if
unavailable, the screen says so. Logical MB/s stays labelled as logical.

## How it is done in real work, and where the lab's small version differs

Pipelines convert many sources into one columnar schema so one loader, one
deduplication and one tokeniser serve them all. Sources to verify before building:
the Hugging Face datasets documentation on Parquet and streaming; Apache Parquet's
format documentation; "The RefinedWeb Dataset for Falcon LLM" (Penedo et al., 2023);
PyTorch's `DataLoader` documentation. The lab works on gigabytes, one machine, one
reader process; production works on terabytes with streaming and many workers.

## What will be built

1. Server: keep Hub row boundaries; Downloads create route for Hub files; tests.
2. Server: Parquet and JSONL table reading through `downloads/safefs.py`, with column
   choice and limits; tests with malformed files.
3. Server: versioned notes snapshots and diff; tests with authored Notion fixtures.
4. Server: physical read counters in phase timing; tests.
5. Web: One format lesson, table column picker, snapshot diff, NAS comparison; states,
   keyboard, 390 px tests.
6. Docs: crawl, ZIM, Outpost folder and export sections in `docs/data-pipeline.md`;
   render the `data_formats` topic.
7. One real end-to-end pass per source in the browser, recorded.

## Out of scope

Hub tokens; Gutenberg; OCR; pushing to the Hub; live Notion.

## Risks and decisions for the owner

- **Large Hub downloads** fill disk. Recommend a size and free-space check before start.
- **Gated datasets need a token.** Recommend leaving them refused for now.
- **NAS test touches the NAS.** Recommend a lab-owned folder on it, nothing else read.
- **Gutenberg.** Its terms on automated access are to verify. Recommend not yet.

## Needs the Mac's model files?

No. Downloads of datasets happen only when the person asks.
