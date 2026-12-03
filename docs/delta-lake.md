# Keep two versions of the same training source

**Try this:** write a real Delta Lake table, correct one instruction and open
both versions. Then copy either version into a new Model lab dataset.

**Why:** “the data” can change. A training result needs the exact examples
that produced it, so a later correction does not rewrite your experiment's
history. This exercise uses three authored records and real local Spark and
Delta Lake. It needs no Databricks account.

## 1. Give the records a shape

A table contains rows and named columns. Here, `id` identifies a document and
`text` contains its words. These are the actual starting records:

| id | text |
| --- | --- |
| battery | Disconnect the battery before cleaning. |
| filter | Replace the filter after 30 days. |
| station | Record the station identifier with each reading. |

**Why an ID?** It lets the update select the filter instruction without
replacing every row. The ID is not a token ID and is not a learned parameter.

```mermaid
flowchart TD
  accTitle: Correct one record while retaining the old version
  accDescr: The first write creates version zero with three records. A conditional update selects the filter record and changes its instruction from 30 to 60 days. Version one contains the correction; version zero still reads the old instruction while its files remain available.
  A["Write 3 records → version 0"] --> B["Select id = filter"]
  B --> C["Change 30 days → 60 days"]
  C --> D["Commit correction → version 1"]
  A -.-> E["Read version 0: 30 days"]
  D --> F["Read version 1: 60 days"]
```

The lesson checks that the battery and station records are unchanged. Both
versions still have three records. A row count alone would miss the correction;
compare the actual text as well.

## 2. Understand what Delta saves

Delta Lake records table changes in a **transaction log**. A committed table
version identifies which data files belong to that state. Versioned reads
use that record to select the relevant files; they do not guess from the
current contents of a folder.

```mermaid
flowchart LR
  accTitle: A version identifies the files to read
  accDescr: A reader selects a numbered version. The Delta transaction log identifies its data files, and reading those files reconstructs its records. A separate JSONL export freezes the selected rows in one ordinary file.
  V["Choose version 0 or 1"] --> L["Transaction log: which files belong?"]
  L --> P["Read those Parquet data files"]
  P --> R["Rows for that version"]
  R --> J["Copy rows into a JSONL snapshot"]
```

**Why keep both the log and the data?** The log describes a state, but it does
not contain every record's full text. Removing old data files can make an
older version unreadable. Retention and `VACUUM` can remove files needed for
old versions. “Time travel” means a versioned read while that evidence is
available; it is not unlimited backup.
[Delta versioned reads](https://docs.delta.io/delta-batch/)

## 3. Run the real exercise

Use **Terminal on the lab computer**. Start in the Model lab checkout.
These first commands install a separate optional environment and select an
already installed Java 21 JDK on macOS:

```sh
cd examples/data_tools/delta
uv sync --locked --python 3.13
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

If Java 21 is missing, install it before continuing. On Linux, set
`MODELLAB_SPARK_JAVA_HOME` to its installed Java 21 directory instead of using
the macOS selector. The [standalone instructions](../examples/data_tools/delta/README.md)
include a Linux example and the tested versions. Package setup can download
Python and dependencies. It does not change the lab's core Python environment.

Still in that folder, make a fresh temporary parent and fetch the exact local
Java dependencies. A **JAR** is an archive containing Java-compatible code.
This explicit setup command verifies the pinned downloads before publishing
the directory:

```sh
delta_tmp="$(mktemp -d "${TMPDIR:-/tmp}/modellab-delta-XXXXXX")" &&
  .venv/bin/python -E -s setup_jars.py --output "$delta_tmp/Delta Lake JARs"
```

Continue only after setup succeeds. Now run the already installed tools:

```sh
cat fixtures/documents.jsonl
.venv/bin/python -E -s lesson.py \
  --jars "$delta_tmp/Delta Lake JARs" \
  --output "$delta_tmp/Delta Lake exercise"
```

The Python script starts local Spark, writes the table, updates the filter
record and reads both versions. Spark and Python use loopback communication
on this computer. The lesson performs no dependency download. Its local
execution was tested on Apple Silicon macOS; the supplied Linux setup has
not yet had the same runtime verification.

Read the results:

```sh
cat "$delta_tmp/Delta Lake exercise/version-0.jsonl"
cat "$delta_tmp/Delta Lake exercise/version-1.jsonl"
.venv/bin/python -I -m json.tool "$delta_tmp/Delta Lake exercise/receipt.json"
ls "$delta_tmp/Delta Lake exercise/table/_delta_log"
```

The receipt reports actual table operations and versions, timestamps, runtime
versions, row counts, exact snapshot hashes, changed IDs and elapsed seconds.
Find `filter` in both JSONL files. The first must still say 30 days after the
second says 60 days. The lesson verifies this by reading version zero again
from the table after the update.

## 4. Use a fixed snapshot in the lab

```mermaid
flowchart TD
  accTitle: Copy a chosen table version into a separate dataset
  accDescr: Version-zero rows are copied to one JSONL file and version-one rows to another. Upload a file, choose Add source, then Make dataset to create a new Model lab dataset. Tokenisation and training happen later; no existing dataset or model follows later table updates.
  V0["Table version 0"] --> F0["version-0.jsonl"]
  V1["Table version 1"] --> F1["version-1.jsonl"]
  F0 --> D0["New dataset: old instruction"]
  F1 --> D1["New dataset: corrected instruction"]
  D0 --> T["Next: tokenise and train explicitly"]
  D1 --> T
```

Open **Datasets → New dataset → Upload files or ZIP** in the browser. Upload one
JSONL file and wait for **Uploaded**. Leave **CSV column or JSON-lines field
(optional)** at its default, `text`, then choose **Add source**. Give the
dataset a new name and choose **Make dataset**. Inspect **View data**. Import
the other file as a second dataset to compare the source text.

**What happens to the rows?** For this JSONL upload, the lab reads each
`text` field and joins the non-empty values with blank lines into one source
document. It then splits that combined text into training and validation.
The table's `id` column selects a row in Delta; it is not added to the model's
training text. The imported dataset therefore need not have one source record
per original table row.

**Why a copy?** An existing dataset and its training runs must keep their
own input evidence. This importer copies text; it does not establish a live
Delta connection or automatically store the Delta version in a special field.
Keep the JSONL snapshot beside its receipt to preserve that version evidence.
The [data pipeline guide](data-pipeline.md) shows the next preparation stages.

Changing a source record does not change an already trained model's weights.
To test the correction's effect, prepare suitable training and evaluation
examples, make a new run, and compare measured results. Three short records
are useful for learning the mechanics; they do not establish a useful model.

## Stop and keep what you need

Press **Ctrl-C** to stop an active lesson. A completed run publishes the
named exercise directory. If a folder name changes during the final move,
the lesson reports a failure and preserves the files for inspection.
An existing output is refused; choose a new name to repeat the exercise.

The command retains private work directories and prints a separate temporary
classpath-copy path. After it exits, use your file manager to remove only the
lesson folders you created. First copy any snapshots, receipt and table you
want to retain. Deleting the table removes its versioned-read capability;
independent JSONL copies you kept remain readable.

Read [the lesson source](../examples/data_tools/delta/lesson.py) for the actual
DataFrame writes, conditional update and versioned reads. The
[data platforms chapter](real-world/data-platforms.md) explains how these
same concepts fit into a managed system.
