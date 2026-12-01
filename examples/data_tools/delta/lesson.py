"""Write, correct and export two versions of the authored Delta Lake table."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from setup_jars import copy_pinned, jar_pins
from staging import LessonError, StagedOutput

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "documents.jsonl"
CORRECTION = "Replace the filter after 60 days."
SPARK_VERSION = "4.1.4"
DELTA_VERSION = "4.4.1"
JAVA_HOME_VARIABLE = "MODELLAB_SPARK_JAVA_HOME"
TIMEOUT_SECONDS = 120
RECORD_LIMIT = 8192


class StopRequest:
    def __init__(self):
        self.signum = None

    def request(self, signum, _frame):
        self.signum = signum

    def check(self, deadline=None):
        if self.signum is not None:
            raise LessonError("The lesson was cancelled.")
        if deadline is not None and time.monotonic() >= deadline:
            raise LessonError(f"The lesson exceeded its {TIMEOUT_SECONDS}-second limit.")


def read_small(path):
    with path.open("rb") as file:
        data = file.read(RECORD_LIMIT + 1)
    if len(data) > RECORD_LIMIT:
        raise LessonError(f"{path.name} exceeds the lesson size limit.")
    return data


def read_fixture():
    return [json.loads(line) for line in read_small(FIXTURE).splitlines()]


def snapshot_bytes(rows):
    """Use ID order, UTF-8 and exactly one LF after every row."""
    return "".join(
        json.dumps({"id": row["id"], "text": row["text"]}, ensure_ascii=False, separators=(",", ":"))
        + "\n"
        for row in sorted(rows, key=lambda row: row["id"])
    ).encode("utf-8")


def corrected(rows):
    return [{**row, "text": CORRECTION} if row["id"] == "filter" else row for row in rows]


def history_is(history, expected):
    if [(entry["version"], entry["operation"]) for entry in history] != expected:
        raise LessonError("Delta table history did not match the two lesson operations.")


def make_receipt(output, history, engines, elapsed):
    history_is(history, [(0, "WRITE"), (1, "UPDATE")])
    log = output / "table" / "_delta_log"
    if not all((log / f"{version:020d}.json").is_file() for version in (0, 1)):
        raise LessonError("The staged table is missing its Delta transaction log.")
    initial = read_fixture()
    snapshots = []
    rows_by_id = []
    for version, expected in enumerate((initial, corrected(initial))):
        filename = f"version-{version}.jsonl"
        data = read_small(output / filename)
        if data != snapshot_bytes(expected):
            raise LessonError(f"The version {version} snapshot did not match the expected rows.")
        rows = [json.loads(line) for line in data.splitlines()]
        rows_by_id.append({row["id"]: row["text"] for row in rows})
        snapshots.append({"file": filename, "table_version": version, "rows": len(rows),
                          "sha256": hashlib.sha256(data).hexdigest()})
    before, after = rows_by_id
    return {
        "table": "table",
        "fixture_sha256": hashlib.sha256(read_small(FIXTURE)).hexdigest(),
        "engines": engines,
        "history": history,
        "snapshots": snapshots,
        "changed_ids": sorted(key for key in before if before[key] != after[key]),
        "elapsed_seconds": round(elapsed, 3),
    }


def stage_jars(source, target):
    """Copy only verified bytes into the process's private classpath."""
    files = []
    for pin in jar_pins():
        try:
            fd = os.open(source / pin.filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            raise LessonError(f"Missing or unreadable local JAR {pin.filename}. Run JAR setup.") from None
        name = target / pin.filename
        with os.fdopen(fd, "rb") as jar:
            if not stat.S_ISREG(os.fstat(jar.fileno()).st_mode):
                raise LessonError(f"The local JAR {pin.filename} must be a regular file.")
            with name.open("xb") as staged:
                copy_pinned(jar, staged, pin)
        files.append(name)
    return files


def java_home():
    try:
        home = Path(os.environ[JAVA_HOME_VARIABLE]).resolve(strict=True)
        with (home / "release").open("rb") as file:
            release = file.read(RECORD_LIMIT)
        if (re.search(rb'^JAVA_VERSION="21(?:[.+-][^"]*)?"$', release, re.MULTILINE)
                and (home / "bin/java").is_file() and os.access(home / "bin/java", os.X_OK)):
            return home
    except (KeyError, OSError):
        pass
    raise LessonError(f"Set {JAVA_HOME_VARIABLE} to the home of a local Java 21 JDK.")


def spark_launcher():
    try:
        package = importlib.metadata.distribution("pyspark")
        entry = package.locate_file("pyspark/bin/spark-submit").resolve(strict=True)
        if sys.version_info[:2] == (3, 13) and package.version == SPARK_VERSION and entry.is_file():
            return entry
    except (importlib.metadata.PackageNotFoundError, OSError):
        pass
    raise LessonError("Use the locked Python 3.13 environment from this lesson directory.")


def child_environment(launcher, home, work):
    return {
        "HOME": str(work),
        "PATH": "/usr/bin:/bin",
        "LANG": "C",
        "TZ": "UTC",
        "TMPDIR": str(work / "tmp"),
        "JAVA_HOME": str(home),
        "SPARK_HOME": str(launcher.parent.parent),
        "SPARK_CONF_DIR": str(work / "conf"),
        "SPARK_LOCAL_DIRS": "spill",
        "SPARK_LOCAL_HOSTNAME": "localhost",
        "SPARK_LOCAL_IP": "127.0.0.1",
        "PYSPARK_PYTHON": sys.executable,
    }


def spark_command(launcher, work, jars):
    settings = {
        "spark.api.mode": "classic",
        "spark.driver.host": "127.0.0.1",
        "spark.driver.bindAddress": "127.0.0.1",
        "spark.driver.memory": "512m",
        "spark.driver.maxResultSize": "64m",
        "spark.driver.extraJavaOptions": (
            "-Djava.net.preferIPv4Stack=true -Duser.home=. -Djava.io.tmpdir=tmp "
            "-XX:-UsePerfData -XX:-CreateCoredumpOnCrash -XX:ErrorFile=/dev/null"
        ),
        "spark.eventLog.enabled": "false",
        "spark.hadoop.fs.defaultFS": "file:///",
        # A local: URI already exists on the only worker. A file: URI
        # would make Spark serve and fetch the JAR even in this local job.
        "spark.jars": ",".join(jar.as_uri().replace("file:", "local:", 1) for jar in jars),
        "spark.jars.ivy": str(work / "ivy"),
        "spark.python.use.daemon": "false",
        "spark.sql.catalog.spark_catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        "spark.sql.extensions": "io.delta.sql.DeltaSparkSessionExtension",
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.shuffle.partitions": "2",
        "spark.sql.variable.substitute": "false",
        "spark.sql.warehouse.dir": str(work / "warehouse"),
        "spark.ui.enabled": "false",
        "spark.ui.showConsoleProgress": "false",
    }
    command = [str(launcher), "--master", "local[2]", "--name", "Model lab Delta Lake lesson"]
    for key, value in settings.items():
        command.extend(("--conf", f"{key}={value}"))
    return [*command, "pyspark-shell"]


def signal_group(group, signum):
    try:
        os.killpg(group, signum)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Darwin can report EPERM while members are exiting. Keep waiting
        # for confirmed absence and report failure if the group persists.
        return True
    return True


def wait_for_group(group, children):
    deadline = time.monotonic() + 3
    while True:
        for process in children:
            process.poll()
        if not signal_group(group, 0):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def stop_group(java, driver):
    """Reap the direct children and shut down any same-group launcher helper."""
    group = java.pid
    children = [process for process in (driver, java) if process is not None]
    if signal_group(group, signal.SIGTERM) and not wait_for_group(group, children):
        signal_group(group, signal.SIGKILL)
        if not wait_for_group(group, children):
            raise LessonError("The local Spark process group did not exit after shutdown.")
    for process in children:
        process.wait(timeout=3)


def launcher_exited(java):
    """Observe a launcher exit while retaining its PID through shutdown."""
    return os.waitid(os.P_PID, java.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def gateway_environment(env, connection):
    data = read_small(connection)
    if len(data) < 8:
        raise LessonError("The local Spark gateway response was incomplete.")
    port, length = struct.unpack("!ii", data[:8])
    if not (0 < port <= 65535 and 0 < length <= 256 and len(data) == 8 + length):
        raise LessonError("The local Spark gateway response was invalid.")
    connection.unlink()
    return {**env, "PYSPARK_GATEWAY_PORT": str(port), "PYSPARK_GATEWAY_SECRET": data[8:].decode("ascii")}


def run_spark(launcher, home, work, jars, stop):
    """Own the JVM before waiting for its gateway and the Python driver."""
    env = child_environment(launcher, home, work)
    connection = work / "gateway"
    deadline = time.monotonic() + TIMEOUT_SECONDS
    log_path = work / "spark.log"
    driver = None
    try:
        with log_path.open("xb") as log:
            java = subprocess.Popen(
                spark_command(launcher, work, jars), cwd=work, stdin=subprocess.PIPE,
                stdout=log, stderr=log, process_group=0,
                env={**env, "_PYSPARK_DRIVER_CONN_INFO_PATH": str(connection)},
            )
            try:
                while not connection.is_file():
                    stop.check(deadline)
                    if launcher_exited(java):
                        raise LessonError("The local Spark JVM exited before opening its gateway.")
                    time.sleep(0.05)
                driver_env = gateway_environment(env, connection)
                stop.check(deadline)
                driver = subprocess.Popen(
                    [sys.executable, "-E", "-s", str(Path(__file__).resolve()), "--_worker"],
                    cwd=work, env=driver_env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    process_group=java.pid,
                )
                while driver.poll() is None:
                    stop.check(deadline)
                    if launcher_exited(java):
                        raise LessonError("The local Spark JVM exited during the lesson.")
                    time.sleep(0.05)
                stop.check(deadline)
                if driver.returncode:
                    raise LessonError("The Spark driver did not complete the lesson.")
                java.stdin.close()
                drain_deadline = time.monotonic() + 2
                while time.monotonic() < drain_deadline and not launcher_exited(java):
                    time.sleep(0.05)
            finally:
                try:
                    stop_group(java, driver)
                finally:
                    java.stdin.close()
    except (LessonError, OSError, subprocess.TimeoutExpired) as error:
        raise LessonError(f"{error} See {log_path} for the local Spark log.") from None


def table_history(spark, table):
    from pyspark.sql import functions as F

    return [row.asDict() for row in (
        spark.sql(f"DESCRIBE HISTORY {table_identifier(table)}")
        .orderBy("version").select(
            "version", "operation",
            F.date_format("timestamp", "yyyy-MM-dd'T'HH:mm:ss.SSSXXX").alias("timestamp_utc"),
        ).take(3)
    )]


def version_rows(spark, table, version):
    rows = spark.read.format("delta").option("versionAsOf", version).load(table).orderBy("id").take(4)
    return [row.asDict() for row in rows]


def table_identifier(table):
    """Quote an absolute local path as a single Spark SQL identifier."""
    return "delta.`" + table.replace("`", "``") + "`"


def engine_versions(spark):
    java = spark.sparkContext._jvm.java
    loader = java.lang.Thread.currentThread().getContextClassLoader()
    delta = loader.loadClass("io.delta.sql.DeltaSparkSessionExtension")
    versions = {
        "python": platform.python_version(),
        "spark": spark.version,
        "delta_lake": delta.getPackage().getImplementationVersion(),
        "java": java.lang.System.getProperty("java.version"),
    }
    if (versions["spark"] != SPARK_VERSION or versions["delta_lake"] != DELTA_VERSION
            or not re.match(r"^21(?:[.+-]|$)", versions["java"])
            or spark.sparkContext.master != "local[2]"):
        raise LessonError("Spark did not start with the pinned local engine versions.")
    return versions


def worker():
    port = os.environ.get("PYSPARK_GATEWAY_PORT", "")
    secret = os.environ.get("PYSPARK_GATEWAY_SECRET", "")
    if (not re.fullmatch(r"[0-9]{1,5}", port) or not 0 < int(port) <= 65535
            or not secret.isascii() or not 0 < len(secret) <= 256):
        raise LessonError("The lesson worker requires a complete local Spark gateway.")
    for variable in ("SPARK_REMOTE", "SPARK_CONNECT_MODE_ENABLED", "SPARK_LOCAL_REMOTE"):
        os.environ.pop(variable, None)
    os.environ["SPARK_CONNECT_MODE"] = "0"

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.config("spark.api.mode", "classic").getOrCreate()
    try:
        spark.sparkContext.setLogLevel("WARN")
        engines = engine_versions(spark)
        output = Path("../result").resolve()
        # Hadoop's Path constructor encodes spaces itself. Pass the absolute
        # filesystem name so a pre-encoded percent escape is not a new name.
        table = str(output / "table")
        initial = spark.read.schema("id STRING, text STRING").json(str(FIXTURE))
        initial.write.format("delta").mode("errorifexists").save(table)
        history_is(table_history(spark, table), [(0, "WRITE")])

        # Freeze the first read before the correction, then repeat the versioned
        # read after the correction to verify its bytes still agree.
        before = snapshot_bytes(version_rows(spark, table, 0))
        zero = output / "version-0.jsonl"
        with zero.open("xb") as file:
            file.write(before)
        spark.sql(f"UPDATE {table_identifier(table)} SET text = '{CORRECTION}' WHERE id = 'filter'")
        history = table_history(spark, table)
        if snapshot_bytes(version_rows(spark, table, 0)) != read_small(zero):
            raise LessonError("The version 0 snapshot changed after the correction.")
        with (output / "version-1.jsonl").open("xb") as file:
            file.write(snapshot_bytes(version_rows(spark, table, 1)))
        with Path("measurements.json").open("x", encoding="utf-8") as file:
            json.dump({"history": history, "engines": engines}, file)
    finally:
        spark.stop()


def run(jars, output, stop):
    with StagedOutput(output) as staging:
        work = staging.directory("work")
        result = staging.directory("result")
        for name in ("conf", "tmp", "spill", "ivy", "warehouse"):
            (work / name).mkdir(mode=0o700)
        # Spark 4.1.4 decodes local: JAR paths before rebuilding their file:
        # URIs. Use an ASCII path with no spaces even if the output lives
        # under a differently named parent.
        classpath = Path(tempfile.mkdtemp(prefix="modellab-delta-jars-", dir="/tmp"))
        print(f"Private classpath copy is in {classpath}", flush=True)
        files = stage_jars(jars, classpath)
        home = java_home()
        launcher = spark_launcher()
        stop.check()
        started = time.monotonic()
        run_spark(launcher, home, work, files, stop)
        measurements = json.loads(read_small(work / "measurements.json"))
        receipt = make_receipt(result, measurements["history"], measurements["engines"],
                               time.monotonic() - started)
        encoded = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
        if len(encoded) > RECORD_LIMIT:
            raise LessonError("The receipt exceeds the lesson size limit.")
        stop.check()
        staging.write_file("result", "receipt.json", encoded)
        staging.publish("result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jars", required=True, type=Path, metavar="DIRECTORY")
    parser.add_argument("--output", required=True, type=Path, metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    stop = StopRequest()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop.request)
    try:
        run(args.jars, args.output, stop)
    except (LessonError, OSError) as error:
        code = 128 + stop.signum if stop.signum is not None else 1
        parser.exit(code, f"Delta Lake lesson stopped. {error}\n")
    print(f"Two Delta Lake versions and their snapshots are in {args.output.absolute()}.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--_worker"]:
        try:
            worker()
        except LessonError as error:
            sys.exit(str(error))
    else:
        main()
