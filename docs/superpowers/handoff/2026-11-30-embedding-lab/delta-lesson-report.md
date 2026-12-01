# Optional Delta Lake lesson implementation and verification

The lesson performs a real version 0 `WRITE`, reads and freezes that version,
then performs one conditional `UPDATE` to version 1. It repeats the version 0
read after the update, compares its bytes with the already saved export, reads
version 1 by number, and emits both three-row JSONL exports and a receipt.
The published table keeps both Delta transactions and their Parquet data.
The exercise is separate from the lab's default dataset processing.

## Frozen scope

Nine files under `examples/data_tools/delta/`. The plan's shared staging helper
was approved by the controller. Scoped diff (`/private/tmp/modellab-delta-lesson.diff`)
and source SHA-256 manifest (`/private/tmp/modellab-delta-lesson-sha256.json`).
Each new file passed a scoped Git whitespace check. No commit was made.
The controller owns product guides, catalogue, core gates and release.
Real compatibility was checked on Apple Silicon macOS.

## Locked dependencies and provenance

Python 3.13.5, PySpark 4.1.4, Py4J 0.10.9.9, Temurin Java 21.0.4
and Delta Lake 4.4.1 were exercised. The Delta version reported by the
runtime came from the loaded Delta extension class's JAR manifest.
The lesson has its own `uv.lock`. No core, Spark example or global Java
installation was changed.

The Delta Spark POM for Scala 2.13 and Spark 4.1 declares the five Delta
artifacts below including the main Spark connector. Spark 4.1.4 supplies
Scala 2.13.17, Spark Hive/SQL/core/Catalyst and the local Hadoop API/runtime.
Test-scoped dependencies were excluded. The provided AWS SDK and Hadoop cloud connectors are outside this local
exercise.
The storage POM adds the Unity Catalog client and Hadoop artifacts. Their
manifests add the Jackson nullable module. The kernel API and defaults need
Jackson JDK 8 support, which is absent from Spark's distribution. It is
pinned at 2.21.2 to match Spark's Jackson core and databind. The older
Jackson, SLF4J, log4j, RoaringBitmap and JSR 305 versions named by transitive
POMs share Spark's packaged versions. Parquet Hadoop 1.16.0 and Hadoop
client runtime 3.4.2 are already supplied by Spark. The pinned graph
performed the local update/read successfully with an empty Ivy cache.
[Delta Spark Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-spark_4.1_2.13/4.4.1/delta-spark_4.1_2.13-4.4.1.pom)
[Delta storage Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-storage/4.4.1/delta-storage-4.4.1.pom)
[Kernel API Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-api/4.4.1/delta-kernel-api-4.4.1.pom)
[Kernel defaults Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-defaults/4.4.1/delta-kernel-defaults-4.4.1.pom)
[Kernel Unity Catalog Maven manifest](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-unitycatalog/4.4.1/delta-kernel-unitycatalog-4.4.1.pom)
[Unity Catalog client Maven manifest](https://repo.maven.apache.org/maven2/io/unitycatalog/unitycatalog-client/0.6.0/unitycatalog-client-0.6.0.pom)
[Unity Catalog Hadoop Maven manifest](https://repo.maven.apache.org/maven2/io/unitycatalog/unitycatalog-hadoop/0.6.0/unitycatalog-hadoop-0.6.0.pom)
[Spark's local JAR distribution rules](https://spark.apache.org/docs/4.1.4/submitting-applications.html#advanced-dependency-management)

The byte sizes and hashes were measured from the linked official downloads
and rechecked through the shipped setup command.

| JAR | Bytes | SHA-256 |
| --- | ---: | --- |
| [delta-spark_4.1_2.13 4.4.1](https://repo.maven.apache.org/maven2/io/delta/delta-spark_4.1_2.13/4.4.1/delta-spark_4.1_2.13-4.4.1.jar) | 9,475,359 | `ef0e152d6f43a22a4fed7b65a1b7508cee1e20a70f7d301fb53c6a9225e1b979` |
| [delta-storage 4.4.1](https://repo.maven.apache.org/maven2/io/delta/delta-storage/4.4.1/delta-storage-4.4.1.jar) | 113,863 | `f585818d646cb3625b305270ec24f3e6f0b6ea63ed9bac1ae8f340f8faaeae8f` |
| [delta-kernel-api 4.4.1](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-api/4.4.1/delta-kernel-api-4.4.1.jar) | 2,838,620 | `19c93b5e6740bb3001d3deca0b8c3fa5470197c520ffa36ffa58df98e91ae459` |
| [delta-kernel-defaults 4.4.1](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-defaults/4.4.1/delta-kernel-defaults-4.4.1.jar) | 227,186 | `329995bbc9b2e5d74a9a7c9e968574c1e438bbb183aaf1b2c629a87ce8558fe2` |
| [delta-kernel-unitycatalog 4.4.1](https://repo.maven.apache.org/maven2/io/delta/delta-kernel-unitycatalog/4.4.1/delta-kernel-unitycatalog-4.4.1.jar) | 43,048 | `4d92b9248f8a5f9b3043fea2bb7666f0db26f5491e279c30868280be35450368` |
| [unitycatalog-client 0.6.0](https://repo.maven.apache.org/maven2/io/unitycatalog/unitycatalog-client/0.6.0/unitycatalog-client-0.6.0.jar) | 564,136 | `48257499a86b801a3e2372cec55ac226ca1c1c7eabe5c118e7302f29a1fdbc19` |
| [unitycatalog-hadoop 0.6.0](https://repo.maven.apache.org/maven2/io/unitycatalog/unitycatalog-hadoop/0.6.0/unitycatalog-hadoop-0.6.0.jar) | 78,389 | `c47b63c961c87102b9e1d63809a0915ba4c86b7652f57c8d39ca3a05b441a150` |
| [jackson-databind-nullable 0.2.6](https://repo.maven.apache.org/maven2/org/openapitools/jackson-databind-nullable/0.2.6/jackson-databind-nullable-0.2.6.jar) | 19,662 | `bea692716d5b13a187874492045d4aa4d0c8f604ac661ea2366194e8be8785df` |
| [jackson-datatype-jdk8 2.21.2](https://repo.maven.apache.org/maven2/com/fasterxml/jackson/datatype/jackson-datatype-jdk8/2.21.2/jackson-datatype-jdk8-2.21.2.jar) | 36,037 | `e581bbf3fc5622d16b57366dd41e10fc56921fb202879de2ef487f87dd9b30e7` |

## Commands and results

From the project root:

```sh
cd examples/data_tools/delta
UV_OFFLINE=1 UV_CACHE_DIR=/private/tmp/modellab-spark-uv-cache uv sync --locked --python 3.13
.venv/bin/python -E -s -m unittest discover -s tests
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
"$MODELLAB_SPARK_JAVA_HOME/bin/java" -version
delta_tmp="$(cat /private/tmp/modellab-delta-reviewed-path)"
.venv/bin/python -E -s setup_jars.py --output "$delta_tmp/Delta Lake JARs"
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/time -l \
  .venv/bin/python -E -s lesson.py --jars "$delta_tmp/Delta Lake JARs" \
  --output "$delta_tmp/Delta Lake exercise"
cat fixtures/documents.jsonl
cat "$delta_tmp/Delta Lake exercise/version-0.jsonl"
cat "$delta_tmp/Delta Lake exercise/version-1.jsonl"
.venv/bin/python -I -m json.tool "$delta_tmp/Delta Lake exercise/receipt.json"
ls "$delta_tmp/Delta Lake exercise/table/_delta_log"
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  .venv/bin/python -E -s /private/tmp/modellab-delta-lifecycle.py "$delta_tmp" --probe-network
.venv/bin/python -E -s /private/tmp/modellab-delta-lifecycle.py "$delta_tmp"
cd ../../../server
PYTHONPATH="$PWD" .venv/bin/python /private/tmp/modellab-delta-readback.py "$delta_tmp"
```

The temporary parent and both output names contained spaces. The setup and
run commands above were executed once per fresh output. The exercise ran
inside the OS allow-loopback-only profile. The network probe allowed
loopback and returned a permissions error for a non-loopback connect.
The run and lifecycle commands supplied dummy remote Spark, JVM,
Hadoop and proxy environment settings. The process started locally with
fresh Ivy directories that remained empty. All three private warehouses
remained under the observed staging directories.

| Check | Observed result |
| --- | --- |
| Focused suite | 14 passed |
| Public setup command | Nine JARs verified, then published |
| Public lesson command | 14.81 s wall, 14.722 s receipt elapsed, 928,497,664 B maximum RSS from macOS `time -l` |
| Exact bytes | 3 rows each, version 0 `c9d4883d314294bb7762ecd37e5ab26553a9a2688a882eda4bb92374820d434b`, version 1 `1931bf3abc89b3937f01df8da81ada444d3fd64d94343847aad4efed2a237b72` |
| Published Delta table | Logs and Parquet agreed with Spark history and the exports. Only `filter` changed from 30 to 60 days |
| Lab importer | Existing `table_text(data, "jsonl", "utf-8", "text")` returned the expected three text cells for each snapshot |
| CLI tampered JAR | Rejected prior to starting Spark, no log, published output or success receipt |
| Repeat output name | Exit 1, byte hashes unchanged for all 15 published files |
| Ctrl-C | Exit 130, observed JVM 93269 and Python 93293 reaped, process group 93269 empty, no success receipt |
| Timeout | Exit 1 using a six-second limit in the verification harness, JVM 93299 and Python 93327 reaped, process group 93299 empty, no success receipt |

Real receipt (`/private/tmp/modellab-delta-reviewed.mSDb26/lesson with spaces/Delta Lake exercise/receipt.json`)
Version zero (`/private/tmp/modellab-delta-reviewed.mSDb26/lesson with spaces/Delta Lake exercise/version-0.jsonl`)
Version one (`/private/tmp/modellab-delta-reviewed.mSDb26/lesson with spaces/Delta Lake exercise/version-1.jsonl`)
Setup transcript (`/private/tmp/modellab-delta-reviewed-setup.log`)
Real run transcript (`/private/tmp/modellab-delta-reviewed-run.log`)
Lifecycle transcript (`/private/tmp/modellab-delta-reviewed-lifecycle.log`)
Importer and Parquet transcript (`/private/tmp/modellab-delta-reviewed-readback.log`)
Tampered JAR transcript (`/private/tmp/modellab-delta-reviewed-tamper.log`)
Focused tests (`/private/tmp/modellab-delta-reviewed-tests.log`)

## Implementation decisions and remaining review

- The launcher uses Spark `local:` JAR URIs with a private verified copy at
  an ASCII `/tmp/modellab-delta-jars-…` path. Spark uses network file
  distribution for `file:` JARs, which failed on macOS under the strict
  outbound test because its kernel file-to-socket transfer was denied.
  Spark also decodes `local:` URIs before rebuilding file paths, so spaces
  in the classpath parent caused startup failure until this change.
- Hadoop's Path constructor encodes paths itself. A pre-encoded table path
  created an unintended parallel folder during a probe. The lesson now
  uses an absolute filesystem path for the table, fixture and warehouse.
  Publication requires both transaction log files. The final real run
  confirmed the actual table and warehouse locations.
- The destination helper uses exclusive rename under an opened parent.
  Complete outputs are published only once. Safe receipt rollback uses the
  opened staging directory and verifies file identity. Scratch directories
  and the printed separate classpath copy are retained for manual cleanup.
- The server JSONL reader was exercised directly on both outputs. No core
  API, writer, reader or browser control was added. Linux execution,
  whole-repository gates and independent code review were outside this run.

## Review correction round 1

This section and its final source manifest supersede the initial freeze
above. Four files changed, all under the approved example directory.
Independent review (`/private/tmp/modellab-delta-lesson-review.md`)
Correction diff (`/private/tmp/modellab-delta-round1-correction.diff`)
Final scoped diff (`/private/tmp/modellab-delta-round1-final.diff`)
Final file SHA-256 hashes (`/private/tmp/modellab-delta-round1-final-sha256.json`)
Both round-one diffs passed `git apply --reverse --check`. The scoped
files passed Git's whitespace check. No commit was made.

- The supervisor observes the launcher's exit with `waitid(..., WNOWAIT)`,
  sends TERM to the owned process group, reaps the direct children, and
  checks that the group has disappeared. Surviving members receive KILL
  after the grace period, followed by another bounded absence check. A
  focused same-group helper ignored TERM, survived its leader's exit in
  the red run, and received KILL before the corrected cleanup returned.
  A Darwin probe observed transient EPERM during process exit followed
  by ESRCH. Cleanup now treats the transient result as uncertain and
  waits for confirmed absence.
- Both publishers require a user-owned output parent protected against
  group or other writes. They confirm the identity of the visible output
  and parent after the exclusive rename. The focused tests swap both
  the setup source and the lesson result after the final pre-rename check.
  Both attempts now fail without claiming success. They preserve both
  trees, including a replacement the rename already moved.
- Finalisation finishes writing the receipt inside private staging after
  the last cancellation check, then attempts publication. Receipt rollback
  no longer unlinks paths. If concurrent names change during publication,
  a staged receipt and replacement can both remain for inspection. A
  cancelled or timed-out Spark run reaches neither finalisation nor a
  completed receipt.
- The internal worker requires a valid port and non-empty secret before
  importing PySpark. It clears remote-session selectors and uses classic
  mode. The incomplete-connection regression points Spark at a harmless
  local fallback launcher that records any use. No such launcher ran in
  the corrected tests.
- The terminal guide now matches the application form. It says to wait
  for **Uploaded**, leave the optional field blank for `text`, then
  choose **Add source**, name the dataset and choose **Make dataset**.
  I checked the component labels and default, and re-ran the direct
  importer against both snapshots.

From the repository root, the correction retained the previously verified
JAR bytes and exercised the affected offline paths:

```sh
base="$(mktemp -d '/private/tmp/modellab-delta-round1.XXXXXX')"
delta_tmp="$base/lesson with spaces"
mkdir "$delta_tmp"
cp -R "$(cat /private/tmp/modellab-delta-reviewed-path)/Delta Lake JARs" "$delta_tmp/Delta Lake JARs"
cd examples/data_tools/delta
.venv/bin/python -E -s -m unittest discover -s tests
export MODELLAB_SPARK_JAVA_HOME="$(/usr/libexec/java_home -v 21)"
export SPARK_REMOTE=sc://192.0.2.1:15002 SPARK_CONNECT_MODE_ENABLED=1 SPARK_API_MODE=connect
export MASTER=spark://192.0.2.1:7077 PYSPARK_SUBMIT_ARGS='--packages example.invalid:ignored:1 pyspark-shell'
export JAVA_TOOL_OPTIONS=-DignoredEnvironmentSetting=true
export HADOOP_CONF_DIR=/private/tmp/ignored-delta-hadoop SPARK_CONF_DIR=/private/tmp/ignored-delta-spark
export HTTP_PROXY=http://192.0.2.1:9999 HTTPS_PROXY=http://192.0.2.1:9999
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb /usr/bin/time -l \
  .venv/bin/python -E -s lesson.py --jars "$delta_tmp/Delta Lake JARs" \
  --output "$delta_tmp/Delta Lake exercise"
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  .venv/bin/python -E -s /private/tmp/modellab-delta-lifecycle.py "$delta_tmp" --probe-network
.venv/bin/python -E -s /private/tmp/modellab-delta-lifecycle.py "$delta_tmp"
cd ../../../server
PYTHONPATH="$PWD" .venv/bin/python /private/tmp/modellab-delta-readback.py "$delta_tmp"
```

| Check | Result |
| --- | --- |
| Focused suite | 20 passed |
| Real publication | 15.89 s wall, 15.8 s receipt elapsed, 912,621,568 B maximum RSS |
| Repeat output | All 15 published files retained their bytes |
| Actual Ctrl-C | Exit 130, Java 96988 and Python 97017 reaped, group 96988 empty, no receipt |
| Actual timeout with temporary six-second test setting | Exit 1, Java 97024 and Python 97048 reaped, group 97024 empty, no receipt |
| Actual history and row export | `WRITE`/0 and `UPDATE`/1, both hashes match the first freeze, only `filter` changed |
| Existing importer and independent Parquet readback | All three expected rows in each snapshot |
| Setup dependency fetching | Earlier verified bytes reused. The source swap test covers setup publication |

Round-one real receipt (`/private/tmp/modellab-delta-round1.X7wU5s/lesson with spaces/Delta Lake exercise/receipt.json`)
Red regression transcript (`/private/tmp/modellab-delta-round1-red.log`)
Focused green transcript (`/private/tmp/modellab-delta-round1-green.log`)
Real run transcript (`/private/tmp/modellab-delta-round1-run.log`)
Real cancellation, timeout and repeat-output transcript (`/private/tmp/modellab-delta-round1-lifecycle.log`)
Importer and Parquet transcript (`/private/tmp/modellab-delta-round1-readback.log`)

The real correction checks ran on Apple Silicon macOS. Linux and a browser
upload remain unexercised in this correction. Independent rereview and
release remain with the controller.
