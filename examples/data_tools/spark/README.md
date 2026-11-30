# Split documents with local Apache Spark

This terminal exercise takes prepared documents, holds back the last tenth
of each document for validation, and writes the two pieces in source order.
Python checks the input and starts the local Spark process. PySpark describes
the table and its calculation. The Java virtual machine (JVM) executes that
calculation with two local worker threads.

The calculation in [process.py](process.py) uses a Spark DataFrame, a table
with named, typed columns. Spark measures each text's length, calculates the
cut, takes the two substrings and sorts by ordinal. The pieces and counts
use Unicode code points. A letter followed by a separate combining accent
counts as two, and an emoji like 🍋 counts as one. A nine-code-point document
keeps all nine for training because the held-back count rounds down. An
individual document can be empty.

## Set up the optional environment

Use a terminal with [uv](https://docs.astral.sh/uv/) and an installed Java 21
JDK. From the Model lab repository root, run:

```sh
cd examples/data_tools/spark
uv sync --locked --python 3.13
```

This setup can download Python and the locked PySpark packages, including
the Spark distribution. The exercise was tested with Python 3.13.5,
PySpark 4.1.4, Py4J 0.10.9.9 and Temurin Java 21.0.4 on Apple Silicon.
[Spark 4.1.4 requirements](https://spark.apache.org/docs/4.1.4/)

Explicitly select the home directory of your Java 21 installation. On macOS:

```sh
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

On Linux, set the same variable to the installed Java 21 directory that
contains `bin/java` and the `release` file. For example, on Debian or Ubuntu
on x86-64, the system OpenJDK installation may be in this directory:

```sh
export MODELLAB_SPARK_JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
```

## Make and split a sample

Stay in `examples/data_tools/spark`. Create a fresh temporary directory and
write three authored documents as JSON lines:

```sh
lesson="$(mktemp -d "${TMPDIR:-/tmp}/modellab-spark-XXXXXX")"
cat > "$lesson/documents.jsonl" <<'JSONL'
{"ordinal":0,"text":"012345678🍋"}
{"ordinal":1,"text":"12345678e\u0301"}
{"ordinal":2,"text":"Short"}
JSONL

.venv/bin/python -I process.py \
  --input "$lesson/documents.jsonl" \
  --output "$lesson/split result"
```

The interpreter comes from the installed exercise environment. `-I` keeps
the run isolated from the shell's Python import settings. Spark uses
loopback connections between Python and Java. The run uses the installed
packages and makes the split without an account or a download.

Read the saved pieces and the run's receipt:

```sh
cat "$lesson/split result/splits.jsonl"
.venv/bin/python -I -m json.tool "$lesson/split result/receipt.json"
```

The first validation piece is 🍋. The second is the combining accent, which
can be hard to see by itself. The third validation piece is empty. The
receipt reports three documents, 23 training code points and two
validation code points. The SHA-256 values describe the complete input
and output files, including their line endings. The elapsed seconds measure
Spark startup through the checked split file write on your machine.

## Input limits and recovery

Each physical input line has exactly `ordinal` and `text`. Start ordinals at
zero and increase by one in file order. Use UTF-8 with no file byte-order
mark. Escape embedded line breaks in each document as JSON. A final line
without LF and an individual empty text are both accepted. Duplicate keys,
a NUL character and an unpaired Unicode surrogate are rejected.

The limit is 1,000 documents, up to 4 MiB of UTF-8 text per document and
16 MiB of text in total. The input and output JSONL files each have a
100 MiB cap and a 25 MiB cap per line, including the line endings. Supply
a regular input file with one link and leave it in place while it is read.

Choose a new output directory in an existing writable directory on each run.
The finished `splits.jsonl` and `receipt.json` appear together in the new
directory. The worker prepares them in a private `.modellab-spark-*`
directory beside it. An ordinary run leaves an empty staging directory
that you can remove. If the process is forcibly killed or the staging
files change during a run, the private directory may still contain work
from that attempt. Once the process has stopped, remove only your own
files or choose a fresh temporary directory. If Java or PySpark is
unavailable, check the versions in the setup steps before trying again.

After a successful run, remove the files you created for this exercise:

```sh
rm -- "$lesson/documents.jsonl" \
  "$lesson/split result/splits.jsonl" \
  "$lesson/split result/receipt.json"
rmdir -- "$lesson/split result" "$lesson"/.modellab-spark-*
rmdir -- "$lesson"
```

Run the tests with the same Java 21 selection and installed Python:

```sh
.venv/bin/python -I -m unittest discover -s tests -v
```
