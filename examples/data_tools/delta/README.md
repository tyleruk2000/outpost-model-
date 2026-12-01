# Freeze a Delta Lake table version

Use a local terminal to write three authored documents to a Delta Lake table,
correct one row, then read and export both versions. Open Model lab in your
browser when you are ready to use one export as a dataset.

```text
Authored JSONL → write version 0 → correct the filter row → read versions 0 and 1
                        │                                      │
                        └── save version-0.jsonl                └── save version-1.jsonl
```

The first write records the original text. The conditional update changes the
filter instruction from 30 to 60 days while keeping the battery and station
rows. Delta records the changes to the table in its transaction log. A
versioned read uses that log and the corresponding data files to recover the
rows visible at a specific commit. The export copies those rows into a file
you can keep for a training experiment.

## Set up in a terminal

Use macOS or Linux with [uv](https://docs.astral.sh/uv/) and an installed Java 21
JDK. Start at the Model lab repository root and enter the lesson directory.

```sh
cd examples/data_tools/delta
uv sync --locked --python 3.13
```

This can download Python and the locked packages. The tested combination on
Apple Silicon macOS was Python 3.13.5, PySpark 4.1.4, Py4J 0.10.9.9, Delta Lake
4.4.1 and Temurin Java 21.0.4.
[Spark requirements](https://spark.apache.org/docs/4.1.4/)
[Delta Lake 4.4.1 release](https://github.com/delta-io/delta/releases/tag/v4.4.1)

On macOS, run the following in the same terminal to select the Java installation.

```sh
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

On Linux, set the variable to the installed Java 21 directory that contains
`bin/java` and the `release` file. For example, Debian or Ubuntu on x86-64 may
use this path.

```sh
export MODELLAB_SPARK_JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

Make a fresh private temporary directory and explicitly download the pinned
JARs from Maven Central. Keep the outputs inside a parent folder you own
that other users cannot write to. The command checks each JAR's byte size
and SHA-256 value against
`jars.lock.json` before publishing the directory.

```sh
delta_tmp="$(mktemp -d "${TMPDIR:-/tmp}/modellab-delta-XXXXXX")" &&
  .venv/bin/python -E -s setup_jars.py --output "$delta_tmp/Delta Lake JARs"
```

If setup stops, rerun it with a fresh directory. After Python and the JARs are
set up, the exercise uses local files. Spark and Python communicate over the
loopback interface. The run uses two local Spark threads.

## Write, correct and compare

Stay in `examples/data_tools/delta`. Read the three authored records in
`fixtures/documents.jsonl`, then run `lesson.py` with a new output name.

```sh
cat fixtures/documents.jsonl
.venv/bin/python -E -s lesson.py \
  --jars "$delta_tmp/Delta Lake JARs" \
  --output "$delta_tmp/Delta Lake exercise"
```

The lesson checks the local JARs before starting Spark. It writes a Delta table
using `format("delta")`, reads the actual history, exports version 0, and runs
a Delta update with `WHERE id = 'filter'`. It then reads both versions using
`versionAsOf` and checks that the first export still matches version 0.

Inspect the two files and the receipt in the terminal.

```sh
cat "$delta_tmp/Delta Lake exercise/version-0.jsonl"
cat "$delta_tmp/Delta Lake exercise/version-1.jsonl"
.venv/bin/python -I -m json.tool "$delta_tmp/Delta Lake exercise/receipt.json"
ls "$delta_tmp/Delta Lake exercise/table/_delta_log"
```

Both files contain three UTF-8 JSON lines, sorted by `id`. Compare the
`filter` lines and check that the battery and station lines match. The receipt
records the actual `WRITE` and `UPDATE` versions and UTC timestamps, the engine
versions, each export's table version, exact SHA-256 hash and row count, and
the IDs whose text changed. Elapsed seconds measure the local Spark work from
launch through the versioned reads and Spark shutdown. Startup and processing
time vary by machine.

The table directory contains its transaction log and the data files the log
refers to. Keep both if you want to read old table versions. Retention settings
and the `VACUUM` operation can remove files needed for an old version. The
exported JSONL files stand on their own after copying.
[Delta Lake batch reads](https://docs.delta.io/delta-batch/)
[Delta Lake table utility commands](https://docs.delta.io/delta-utility/)

## Use one snapshot as a dataset

In your browser, open Model lab and choose **Datasets → New dataset → Upload
files**. Choose either `version-0.jsonl` or `version-1.jsonl`. Wait for
**Uploaded** to appear. Leave **CSV column or JSON-lines field (optional)**
blank to use the default field, `text`, and choose **Add source**. Give the
dataset a new name, such as `Delta filter version 0`, then choose
**Make dataset**. Open **View data** and look for the filter instruction.
To use the other version, make a second dataset with a different name.

Each upload copies the selected text into a lab dataset. A later table update
leaves the uploaded dataset and any runs using it unchanged. Keep the source
JSONL next to its `receipt.json` if you want to retain the table version and
file hash as evidence for your experiment.

## Stop, retry and clean up

Press **Ctrl-C** to stop an active run. The lesson stops the local processes.
A completed run publishes the named exercise directory. If a folder name
changes during the final move, the lesson reports a failure and preserves
the files for inspection. Pick a new output name for another run. If the
run stops, its error points to the Spark log when one is available.

The lesson leaves private staging files under the temporary lesson directory.
If publication fails because a name changes during the final move, it
preserves the files it finds so you can inspect them.
It also prints the separate `/tmp/modellab-delta-jars-…` directory used for
the verified classpath copies. After the run exits, remove that copy using
the exact path printed, and remove the temporary lesson directory when you
are finished with its outputs. Copy any snapshots and receipt you want to
keep first.

```sh
if [ -n "${delta_tmp:-}" ] && [ -d "$delta_tmp" ]; then
  rm -r -- "$delta_tmp"
fi
```
