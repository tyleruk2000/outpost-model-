# Prepare a dataset with local Spark

**What you will do:** choose a different program to calculate where each
prepared document becomes training text and validation text. The saved dataset
still opens in the lab's ordinary data viewer, tokeniser and training screens.

**Why try it:** learn where a data-processing engine fits before a model sees
any tokens. This exercise runs real Apache Spark on the lab computer. It does
not send work to other computers or train a model.

## Follow one document

```mermaid
flowchart LR
  accTitle: The Spark option replaces one processing stage
  accDescr: The lab reads a document and applies its ordered cleaning rules. Spark divides that cleaned text into training and validation sections. The lab saves ordinary records. A tokeniser can encode them afterwards.
  A["Read source: lab"] --> B["Apply cleaning: lab"]
  B --> C["Calculate two text sections: Spark"]
  C --> D["Save records: lab"]
  D --> E["Next: fit or use a tokeniser"]
```

The first part supplies examples for changing a model's weights. The held-back
part supplies examples for checking its predictions without updating those
weights. The preparation stage only saves text. It does not create tokens or
change model weights.

For a new document, both processors use this rule: hold back the last tenth
of its Unicode code points, rounded down. The example below contains exactly
ten code points. Spark's answer must match the ordinary Python answer.

```mermaid
flowchart TD
  accTitle: Ten input characters become nine practice characters and one check character
  accDescr: The exact illustrative document 0123456789 has ten Unicode code points. One is held back, so the training section is 012345678 and the validation section is 9. No characters are invented or discarded.
  A["Cleaned document: 0123456789"] --> B["10 × 0.1 = 1 held back"]
  B --> T["Training text: 012345678"]
  B --> V["Validation text: 9"]
```

A nine-code-point document has zero held-back code points after rounding down.
An emoji can be one code point; a letter and a separate combining accent are
two. This matters when you inspect a cut through text. Neither processor uses
token boundaries here. The [text guide](concepts/tokens.md) explains why a
code point, a visible symbol and a token are different things.

Splitting inside each document is this lab's existing preparation rule.
Related passages can remain on both sides. For an evaluation that needs new
sources, split whole document families or by the task's real time boundary.
The [embedding corpus lesson](embedding-lab.md) shows family separation.

## What runs on your computer?

```mermaid
flowchart TD
  accTitle: The browser requests a job on the lab computer
  accDescr: The browser sends the chosen processor to Model lab. A normal Python reader prepares the text. A separate PySpark process describes table operations, a local Java process executes them, and the lab checks and saves the resulting records. All processing remains on the lab computer.
  B["Browser: choose Spark and make dataset"] --> L["Lab server: start background task"]
  L --> R["Python reader: extract and clean"]
  R --> P["PySpark: describe a table calculation"]
  P --> J["Java process: execute locally"]
  J --> W["Lab: check result and save records"]
  W --> V["Browser: inspect saved data"]
```

PySpark is Spark's Python interface. Its DataFrame is a table with named
columns: here, each row contains a document's order number and cleaned text.
The program calculates the length, the cut and two substrings, then restores
the document order. The Java virtual machine (JVM) executes Spark's work with
two local worker threads. The browser displays progress and results.

For a few small files, starting Spark can take longer than the calculation.
Choose it to inspect this workflow, and measure before assuming it is faster.
A Spark cluster, managed notebooks and scheduled jobs are separate deployment
choices explained in [the data platforms chapter](real-world/data-platforms.md).

## How does Spark organise the work?

Start with three different questions:

| Question | Spark term | Meaning |
| --- | --- | --- |
| What calculation should happen? | Execution plan | The operations Spark will perform to produce the requested result. |
| Which rows can be processed together? | Partition | One portion of a table's rows, processed as a unit of work. |
| Which rows must move between portions? | Shuffle | Redistributing records so a later operation can combine or order them correctly. |

**Why a plan?** Writing a DataFrame expression describes a calculation.
Spark can organise that calculation before running it. In this exercise,
`select` describes the two substrings, `orderBy` requests original document
order, and consuming `toLocalIterator` brings the resulting rows back to
Python. The Python writer checks them against the original text before saving.
The [complete script](../examples/data_tools/spark/process.py) contains these
calls in `spark_rows`; they run inside the supervised Spark job.

```mermaid
flowchart LR
  accTitle: Describe the result, execute it, then verify the returned rows
  accDescr: This is a reading map of the lesson's code, not a captured Spark execution plan. Create a table of numbered documents, select two text sections, order by the original number, consume the rows in Python and check them before writing.
  A["Table: ordinal + text"] --> B["select: calculate the two sections"]
  B --> C["orderBy: original document order"]
  C --> D["Consume rows in Python"]
  D --> E["Verify + save"]
```

**Why partitions?** Separate portions allow tasks to work concurrently. A
partition is not a training/validation split: it organises computation, not
which examples the model may learn from. `local[2]` allows two task threads on
this computer. It does not mean two computers or exactly two partitions in
every operation. This lesson sets SQL shuffle partitions to two and disables
adaptive query execution, which can otherwise adjust a plan during execution.
These are settings in the script, not measurements of how busy its CPU was.
[Spark execution](https://spark.apache.org/docs/4.1.4/rdd-programming-guide.html)
and [SQL partition settings](https://spark.apache.org/docs/4.1.4/sql-performance-tuning.html)

**Why a shuffle?** Some operations need records that began in different
partitions to meet. Sorting or grouping can require that redistribution.
Moving and writing intermediate data can cost time even when the final table
is small. This conceptual example groups records by their document label:

```mermaid
flowchart LR
  accTitle: A shuffle brings records with the same grouping key together
  accDescr: Illustrative grouping example, not measured rows from the lab's split job. One input partition contains A and B, another contains B and A. Redistribution groups both A records in one output partition and both B records in another.
  P1["Input portion 1: A, B"] --> A["Grouped portion: A, A"]
  P1 --> B["Grouped portion: B, B"]
  P2["Input portion 2: B, A"] --> A
  P2 --> B
```

The lab saves a result receipt with counts and elapsed time. It does not
currently save Spark's detailed physical plan, per-task timings or shuffle
byte counts. Outside this app, a DataFrame's `explain` method prints its plan
for inspection. That method belongs in a running Spark program or notebook;
it is not a standalone Terminal command.
[Spark's explain reference](https://spark.apache.org/docs/4.1.4/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.explain.html)

## Set up the optional tools

Use Terminal on the **computer running Model lab**, in the Model lab repository
folder. A browser on another computer does not install software on the host.
Keep the ordinary Python processor if you do not want this setup.

First install the isolated, locked Spark environment:

```sh
(cd examples/data_tools/spark && uv sync --locked --python 3.13)
```

This explicit setup can download Python and packages. The core Model lab
Python environment stays separate. Spark also needs a Java 21 installation.
On a Mac with Java 21 already installed, select it for this Terminal:

```sh
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

If Java 21 is missing, install a Java 21 JDK using its provider's instructions,
then repeat the check. On Linux, set the variable to the installed Java 21
folder containing `bin/java` and `release`. The
[standalone exercise](../examples/data_tools/spark/README.md) includes an example.
[Spark requirements](https://spark.apache.org/docs/4.1.4/)

The lab server must inherit that variable when it starts. Stop your lab in
its original Terminal with **Ctrl-C**, then start it from this Terminal:

```sh
scripts/start.sh
```

This uses your normal lab data folder. If you normally set a separate data
folder, port or network mode, keep those settings on your start command.
The [separate practice lesson](run-a-training-lesson.md) shows how to run a
second lab with its own temporary data instead.

The app checks local installation files when it displays the processor
choice. That check does not launch Spark or prove that Java can start. The
actual build checks execution. Opening a page does not install packages.

## Make a dataset and inspect the result

1. Open **Datasets → New dataset** and give it a name.
2. Choose the built-in sample, pasted text or supported uploaded files.
3. Choose **Apache Spark (local)** as the processor, then make the dataset.
4. Follow the background task until the dataset is **Ready**.
5. Open **Pipeline** to inspect the saved processor and receipt. Open
   **View data** to read both saved text sections.

The first Spark integration accepts up to 1,000 documents, up to 4 MiB of
cleaned UTF-8 text per document and 16 MiB total cleaned text. These are the
integration's admission limits, not Spark's overall capacity. Other source
routes use Python for now. Selecting Spark never silently switches the job
back to Python.

The temporary exchange uses JSON lines: up to 25 MiB per encoded line,
including its line ending, and 100 MiB per complete input or output file.
These are byte limits on that file format. JSON may escape quotation marks,
backslashes or control characters, so an encoded file can be larger than
the cleaned UTF-8 text it carries. The lab checks both sets of limits.

The saved receipt identifies the engine/version and reports document counts,
training and validation code-point counts, file hashes and elapsed seconds.
Its elapsed time covers the Spark stage; it is not the total dataset-build
time or a CPU, GPU or memory measurement. The per-document counts exclude
the separators the ordinary record writer places between documents.

The lab checks the returned text against the prepared input before publishing
it. Both choices retain ordinary source records, privacy and the content
fingerprint. Choosing Spark does not make the examples more suitable for
training; you still need to inspect the source and choose useful evaluation
examples.

## Repeat the calculation by hand

Open the [complete Spark Terminal exercise](../examples/data_tools/spark/README.md).
It supplies three exact documents, a runnable command and the expected saved
pieces. Read [process.py](../examples/data_tools/spark/process.py) alongside it.
The script runs in the optional Python environment on the lab computer.
It writes files in a new directory; it does not add a lab dataset itself.

## Recover from an unfinished build

If the runtime is unavailable, check the optional environment, Java 21 and
the variable in the Terminal that starts the server. Restart the server after
changing its environment. Reduce the selected text if a size limit is exceeded.

A failed build remains failed; it does not become a ready dataset with partial
records. Retry uses the saved processor choice. Cancellation stops that
attempt's supervised processes before normal staging cleanup. If ownership
of unfinished work cannot be proved after a process failure, the lab preserves
that work and reports a recovery error rather than deleting an uncertain path.
Do not remove another person's files to clear an error.
