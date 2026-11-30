"""Split a bounded table of cleaned documents with a classic local Spark JVM."""

import argparse
from contextlib import contextmanager, redirect_stderr, suppress
import ctypes
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
from threading import Thread
import time
import warnings

MIB = 1024 * 1024
MAX_DOCUMENTS = 1_000
MAX_DOCUMENT_BYTES = 4 * MIB
MAX_TEXT_BYTES = 16 * MIB
MAX_LINE_BYTES = 25 * MIB
MAX_FILE_BYTES = 100 * MIB
MAX_RECEIPT_BYTES = 4 * 1024
PYSPARK_VERSION = "4.1.4"
JAVA_HOME_VARIABLE = "MODELLAB_SPARK_JAVA_HOME"
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
WORK_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class ProcessingError(Exception):
    """A bounded error message safe to show in the terminal."""


class Interrupted(BaseException):
    """The operator or supervisor requested a stop."""


class StopRequest:
    """Record cancellation while the main thread owns process cleanup."""

    def __init__(self):
        self.requested = False
        self.keep_staging = False

    def handle(self, _number, _frame):
        self.requested = True

    def check(self):
        if self.requested:
            raise Interrupted


def unique_object(pairs):
    """Reject duplicate object keys before JSON collapses them."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        result[key] = value
    return result


def parse_input_line(line, ordinal):
    """Validate one physical JSONL line without disclosing any of its contents."""
    try:
        row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object)
        if (not isinstance(row, dict) or row.keys() != {"ordinal", "text"}
                or type(row["ordinal"]) is not int or row["ordinal"] != ordinal
                or not isinstance(row["text"], str) or "\0" in row["text"]):
            raise ValueError
        return row["text"], len(row["text"].encode("utf-8"))
    except (ValueError, RecursionError):
        raise ProcessingError(
            f"Input line {ordinal + 1} must have its consecutive integer ordinal and valid UTF-8 text."
        ) from None


def input_identity(node):
    """Capture the file metadata that must stay stable across a read."""
    return (node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns, node.st_nlink)


def read_input(path):
    """Return the checked text in file order and the digest of the actual bytes read."""
    texts = []
    digest = hashlib.sha256()
    file_bytes = text_bytes = 0
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as file:
            before = os.fstat(file.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ProcessingError("Input must be a regular file with one link.")
            if before.st_size > MAX_FILE_BYTES:
                raise ProcessingError("Input must be at most 100 MiB.")
            while line := file.readline(min(MAX_LINE_BYTES, MAX_FILE_BYTES - file_bytes) + 1):
                file_bytes += len(line)
                if len(line) > MAX_LINE_BYTES or file_bytes > MAX_FILE_BYTES:
                    raise ProcessingError("Input must be at most 100 MiB with lines up to 25 MiB.")
                if len(texts) == MAX_DOCUMENTS:
                    raise ProcessingError("Input must contain at most 1,000 documents.")
                text, size = parse_input_line(line, len(texts))
                text_bytes += size
                if size > MAX_DOCUMENT_BYTES or text_bytes > MAX_TEXT_BYTES:
                    raise ProcessingError("Input text is limited to 4 MiB per document and 16 MiB total.")
                digest.update(line)
                texts.append(text)
            after = os.fstat(file.fileno())
            try:
                named = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                raise ProcessingError("Input changed during reading.") from None
            if (before.st_size != file_bytes
                    or input_identity(before) != input_identity(after)
                    or input_identity(before) != input_identity(named)):
                raise ProcessingError("Input changed during reading.")
    except OSError:
        raise ProcessingError("Input could not be opened and read as a local regular file.") from None
    if not texts:
        raise ProcessingError("Input must contain at least one document.")
    return texts, digest.hexdigest()


def json_line(value):
    """Encode one compact UTF-8 JSON record with an LF terminator."""
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def write_splits(file, texts, rows):
    """Verify each Spark row against the original text and hash the bytes written."""
    digest = hashlib.sha256()
    written = documents = train_chars = validation_chars = 0
    for ordinal, train, validation in rows:
        if type(ordinal) is not int or ordinal != documents or ordinal >= len(texts):
            raise ProcessingError("Spark result has an unexpected document ordinal.")
        text = texts[ordinal]
        cut = len(text) - int(len(text) * 0.1)
        if train != text[:cut] or validation != text[cut:]:
            raise ProcessingError("Spark result differs from the expected document split.")
        line = json_line({"ordinal": ordinal, "train": train, "validation": validation})
        written += len(line)
        if len(line) > MAX_LINE_BYTES or written > MAX_FILE_BYTES:
            raise ProcessingError("Spark result exceeds the serialised limit.")
        file.write(line)
        digest.update(line)
        documents += 1
        train_chars += len(train)
        validation_chars += len(validation)
    if documents != len(texts):
        raise ProcessingError("Spark result does not contain every document.")
    return {
        "documents": documents,
        "train_chars": train_chars,
        "validation_chars": validation_chars,
        "output_sha256": digest.hexdigest(),
    }


def rename_exclusive(source_fd, source, target_fd, target):
    """Atomically move a complete directory across opened parents."""
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        rename, flag = getattr(libc, "renameat2", None), 1  # RENAME_NOREPLACE
    else:
        rename, flag = None, 0
    if rename is None:
        raise ProcessingError("This filesystem must support exclusive directory publication.")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(source_fd, os.fsencode(source), target_fd, os.fsencode(target), flag) != 0:
        number = ctypes.get_errno()
        if number == errno.EEXIST:
            raise ProcessingError("The output directory already exists. Choose a new name.")
        if number in (errno.ENOTSUP, errno.ENOSYS, errno.EINVAL):
            raise ProcessingError("This filesystem must support exclusive directory publication.")
        raise OSError(number, os.strerror(number))


class Destination:
    """Write and attest a complete pair under an opened private workspace."""

    def __init__(self, path):
        self.path = path.absolute()
        self.owned = {}
        self.completed = {}
        self.published = False

    @contextmanager
    def open_parent(self):
        """Keep a stable parent descriptor, checking for an existing target first."""
        self.parent_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                os.stat(self.path.name, dir_fd=self.parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise ProcessingError("The output directory already exists. Choose a new name.")
            yield
        finally:
            os.close(self.parent_fd)

    def check_visible(self):
        """Confirm the visible parent and private workspace still name our descriptors."""
        try:
            parent = os.stat(self.path.parent)
            stage = os.stat(self.workspace, follow_symlinks=False)
        except FileNotFoundError:
            raise ProcessingError("The Spark staging location changed.") from None
        if (not os.path.samestat(parent, os.fstat(self.parent_fd))
                or not os.path.samestat(stage, os.fstat(self.workspace_fd))):
            raise ProcessingError("The Spark staging location changed.")

    @contextmanager
    def staging(self, stop):
        """Create an unpredictable private parent and stage the result inside it."""
        name = f".modellab-spark-{secrets.token_hex(16)}"
        self.workspace = self.path.parent / name
        os.mkdir(name, 0o700, dir_fd=self.parent_fd)
        self.workspace_fd = os.open(name, DIRECTORY_FLAGS, dir_fd=self.parent_fd)
        try:
            self.check_visible()
            owner = os.fstat(self.workspace_fd)
            if owner.st_uid != os.geteuid() or stat.S_IMODE(owner.st_mode) != 0o700 or os.listdir(self.workspace_fd):
                raise ProcessingError("The Spark staging location changed.")
            os.mkdir("result", 0o700, dir_fd=self.workspace_fd)
            self.result_fd = os.open("result", DIRECTORY_FLAGS, dir_fd=self.workspace_fd)
            try:
                yield
            finally:
                if not self.published and not stop.keep_staging:
                    self.clear_result()
                os.close(self.result_fd)
        finally:
            # POSIX cannot conditionally remove the outer name by its inode.
            # Keep the empty wrapper so a replacement at that name cannot be deleted.
            os.close(self.workspace_fd)

    @contextmanager
    def scratch(self, stop):
        """Create JVM scratch inside the pinned workspace and clean only that child."""
        self.check_visible()
        os.mkdir("scratch", 0o700, dir_fd=self.workspace_fd)
        fd = os.open("scratch", DIRECTORY_FLAGS, dir_fd=self.workspace_fd)
        try:
            self.check_visible()
            yield self.workspace / "scratch"
        finally:
            try:
                found = os.stat("scratch", dir_fd=self.workspace_fd, follow_symlinks=False)
                if not stop.keep_staging and os.path.samestat(found, os.fstat(fd)):
                    shutil.rmtree("scratch", dir_fd=self.workspace_fd)
            except FileNotFoundError:
                pass
            finally:
                os.close(fd)

    @contextmanager
    def stage(self, name):
        """Write a single private file, retaining its final size and identity."""
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=self.result_fd)
        with os.fdopen(fd, "wb") as file:
            self.owned[name] = os.fstat(file.fileno())
            yield file
            file.flush()
            os.fsync(file.fileno())
            self.completed[name] = input_identity(os.fstat(file.fileno()))

    def clear_result(self):
        """Clear only original files and the result child within our private parent."""
        for name, identity in self.owned.items():
            with suppress(OSError):
                found = os.stat(name, dir_fd=self.result_fd, follow_symlinks=False)
                completed = self.completed.get(name)
                if (os.path.samestat(found, identity)
                        and (completed is None or input_identity(found) == completed)):
                    os.unlink(name, dir_fd=self.result_fd)
        with suppress(OSError):
            found = os.stat("result", dir_fd=self.workspace_fd, follow_symlinks=False)
            if os.path.samestat(found, os.fstat(self.result_fd)):
                os.rmdir("result", dir_fd=self.workspace_fd)

    def publish(self, stop):
        """Check both closed files and publish them in one no-replace operation."""
        self.check_visible()
        expected_names = {"splits.jsonl", "receipt.json"}
        try:
            staged_directory = os.stat("result", dir_fd=self.workspace_fd, follow_symlinks=False)
            if (not os.path.samestat(staged_directory, os.fstat(self.result_fd))
                    or set(os.listdir(self.result_fd)) != expected_names
                    or self.completed.keys() != expected_names):
                raise ProcessingError("A staged Spark output changed.")
            for name in expected_names:
                found = os.stat(name, dir_fd=self.result_fd, follow_symlinks=False)
                if input_identity(found) != self.completed[name]:
                    raise ProcessingError("A staged Spark output changed.")
        except FileNotFoundError:
            raise ProcessingError("A staged Spark output changed.") from None
        stop.check()
        rename_exclusive(self.workspace_fd, "result", self.parent_fd, self.path.name)
        self.published = True
        try:
            visible = os.stat(self.path, follow_symlinks=False)
        except FileNotFoundError:
            raise ProcessingError("The published Spark output location changed.") from None
        if not os.path.samestat(visible, os.fstat(self.result_fd)):
            raise ProcessingError("The published Spark output location changed.")


def java_home():
    """Check the explicitly selected JDK home before launching anything."""
    try:
        home = Path(os.environ[JAVA_HOME_VARIABLE]).resolve(strict=True)
        with (home / "release").open("rb") as release:
            details = release.read(8192)
        if re.search(rb'^JAVA_VERSION="21(?:[.+-][^"]*)?"$', details, re.MULTILINE):
            if (home / "bin/java").is_file() and os.access(home / "bin/java", os.X_OK):
                return home
    except (OSError, KeyError):
        pass
    raise ProcessingError(f"Set {JAVA_HOME_VARIABLE} to the home of a local Java 21 JDK.")


def configure_environment(home, scratch):
    """Give PySpark and its JVM a fresh local environment before importing Spark."""
    for name in ("conf", "tmp", "warehouse", "spill", "ivy"):
        (scratch / name).mkdir(mode=0o700)
    os.environ.clear()
    os.environ.update({
        "HOME": str(scratch),
        "PATH": "/usr/bin:/bin",
        "LANG": "C",
        "TMPDIR": str(scratch / "tmp"),
        "JAVA_HOME": str(home),
        "SPARK_CONF_DIR": str(scratch / "conf"),
        "SPARK_LOCAL_DIRS": "spill",
        "SPARK_LOCAL_IP": "127.0.0.1",
        "SPARK_LOCAL_HOSTNAME": "localhost",
        "PYSPARK_PYTHON": sys.executable,
    })
    tempfile.tempdir = os.environ["TMPDIR"]


def reap_java(process, stop):
    """Let the owned JVM exit on pipe closure, then escalate within fixed bounds."""
    if process.stdin is not None:
        process.stdin.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                stop.keep_staging = True
                raise ProcessingError("The local Spark JVM could not be reaped.") from None


@contextmanager
def local_gateway(spark_package, conf, scratch, stop):
    """Start the packaged Spark launcher and hold its process before attaching."""
    connection = scratch / "gateway"
    command = [str(spark_package / "bin" / "spark-submit")]
    for key, value in conf.getAll():
        command.extend(("--conf", f"{key}={value}"))
    command.append("pyspark-shell")
    # The packaged launcher writes this private file atomically when the new
    # JVM's authenticated Py4J socket is ready. Retain the child even if that
    # hand-off or the subsequent Py4J connection fails.
    java = subprocess.Popen(
        command, cwd=scratch, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, env={
            **os.environ, "SPARK_CONNECT_MODE": "0",
            "_PYSPARK_DRIVER_CONN_INFO_PATH": str(connection),
        },
    )
    try:
        deadline = time.monotonic() + 30
        while not connection.is_file():
            stop.check()
            if java.poll() is not None or time.monotonic() >= deadline:
                raise ProcessingError("The local Spark JVM did not open its gateway.")
            time.sleep(0.05)
        with connection.open("rb") as file:
            header = file.read(8)
            if len(header) != 8:
                raise ProcessingError("The local Spark gateway response was incomplete.")
            port, length = struct.unpack("!ii", header)
            if not 0 < port <= 65_535 or not 0 < length <= 256:
                raise ProcessingError("The local Spark gateway response was invalid.")
            secret = file.read(length + 1)
            if len(secret) != length:
                raise ProcessingError("The local Spark gateway response was invalid.")
        connection.unlink()
        stop.check()
        yield port, secret.decode("ascii")
    finally:
        reap_java(java, stop)


def run_spark(home, scratch, stop, read_splits):
    """Keep gateway and DataFrame calls off the JVM owner's main thread."""
    configure_environment(home, scratch)
    try:
        import pyspark
        from pyspark import SparkConf, SparkContext
        from pyspark.sql import SparkSession
    except ImportError:
        raise ProcessingError("Install the locked Spark example environment before running it.") from None
    if pyspark.__version__ != PYSPARK_VERSION:
        raise ProcessingError("Run this script with the locked Spark example interpreter.")

    conf = SparkConf(loadDefaults=False).setMaster("local[2]").setAppName("Model lab document split")
    conf.setAll({
        "spark.driver.host": "127.0.0.1",
        "spark.driver.bindAddress": "127.0.0.1",
        "spark.driver.memory": "512m",
        "spark.driver.maxResultSize": "128m",
        "spark.driver.extraJavaOptions": (
            "-Djava.net.preferIPv4Stack=true -Duser.home=. -Djava.io.tmpdir=tmp "
            "-XX:-UsePerfData -XX:-CreateCoredumpOnCrash -XX:ErrorFile=/dev/null"
        ),
        "spark.eventLog.enabled": "false",
        "spark.hadoop.fs.defaultFS": "file:///",
        "spark.jars.ivy": str(scratch / "ivy"),
        # Direct Python workers inherit the launch group. The daemon creates its own.
        "spark.python.use.daemon": "false",
        "spark.sql.adaptive.enabled": "false",
        "spark.sql.shuffle.partitions": "2",
        "spark.sql.warehouse.dir": (scratch / "warehouse").as_uri(),
        "spark.ui.enabled": "false",
        "spark.ui.showConsoleProgress": "false",
    }.items())
    stop.check()
    spark_package = Path(pyspark.__file__).resolve().parent
    result = Queue(maxsize=1)
    driver = None

    def drive(port, secret):
        context = None
        try:
            from pyspark.java_gateway import launch_gateway

            # Only the socket of the JVM we just started can be selected.
            os.environ.update(PYSPARK_GATEWAY_PORT=str(port), PYSPARK_GATEWAY_SECRET=secret)
            try:
                gateway = launch_gateway()
            finally:
                del os.environ["PYSPARK_GATEWAY_PORT"]
                del os.environ["PYSPARK_GATEWAY_SECRET"]
            context = SparkContext(conf=conf, gateway=gateway)
            context.setLogLevel("OFF")
            result.put((True, read_splits(SparkSession(context))))
        except BaseException as error:
            result.put((False, error))
        finally:
            if context is not None:
                with suppress(Exception):
                    context.stop()

    try:
        # Java remains in the caller's process group. The main thread owns a
        # bounded shutdown path independent of Py4J's graceful stop call.
        with local_gateway(spark_package, conf, scratch, stop) as connection:
            driver = Thread(target=drive, args=connection, daemon=True)
            driver.start()
            while True:
                stop.check()
                try:
                    success, value = result.get(timeout=0.05)
                except Empty:
                    continue
                if not success:
                    raise value
                deadline = time.monotonic() + 2
                while driver.is_alive() and time.monotonic() < deadline:
                    stop.check()
                    driver.join(timeout=0.05)
                return value
    finally:
        if driver is not None:
            driver.join(timeout=1)
            if driver.is_alive():
                stop.keep_staging = True


def spark_rows(spark, texts):
    """Use Spark SQL to calculate the two code-point slices in original order."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import IntegerType, StringType, StructField, StructType

    schema = StructType([StructField("ordinal", IntegerType(), False),
                         StructField("text", StringType(), False)])
    documents = spark.createDataFrame(list(enumerate(texts)), schema)
    length = F.length("text")
    cut = (length - F.floor(length * F.lit(0.1))).cast("int")
    splits = documents.select(
        "ordinal",
        F.substring("text", F.lit(1), cut).alias("train"),
        F.substring("text", cut + 1, length - cut).alias("validation"),
    )
    return splits.orderBy("ordinal").toLocalIterator()


def process(source, output, stop):
    """Run the verified transform and publish its complete directory."""
    texts, source_digest = read_input(source)
    stop.check()
    destination = Destination(output)
    with destination.open_parent():
        home = java_home()
        with destination.staging(stop):
            with destination.scratch(stop) as scratch, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                logging.disable(logging.CRITICAL)
                started = time.monotonic()

                def write_result(spark):
                    version = spark.version
                    if version != PYSPARK_VERSION:
                        raise ProcessingError("The JVM did not start the locked Apache Spark version.")
                    with destination.stage("splits.jsonl") as file:
                        stats = write_splits(file, texts, spark_rows(spark, texts))
                    return version, stats, time.monotonic() - started

                try:
                    # PySpark's accumulator server may print a socket traceback
                    # directly to stderr if the JVM exits before it shuts down.
                    with open(os.devnull, "w") as quiet, redirect_stderr(quiet):
                        version, stats, elapsed = run_spark(home, scratch, stop, write_result)
                except ProcessingError:
                    stop.check()
                    raise
                except Exception:
                    stop.check()
                    raise ProcessingError(
                        "Local Spark processing failed. Check the locked environment and Java 21."
                    ) from None
            stop.check()
            receipt = json_line({
                "schema_version": 1, "engine": "spark", "engine_version": version,
                **stats, "source_sha256": source_digest, "elapsed_seconds": elapsed,
            })
            if len(receipt) > MAX_RECEIPT_BYTES:
                raise ProcessingError("Spark receipt exceeds 4 KiB.")
            with destination.stage("receipt.json") as file:
                file.write(receipt)
            destination.publish(stop)


def main():
    """Run the one-shot command with private files and a bounded terminal error."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", required=True, type=Path, help="cleaned document JSONL")
    parser.add_argument("--output", required=True, type=Path, help="a new directory for the result")
    args = parser.parse_args()
    if not sys.flags.isolated:
        parser.exit(1, "Run this script with the locked interpreter and -I.\n")
    os.umask(0o077)
    stop = StopRequest()
    for number in WORK_SIGNALS:
        signal.signal(number, stop.handle)
    try:
        process(args.input, args.output, stop)
    except (Interrupted, KeyboardInterrupt):
        print("Spark processing was interrupted.", file=sys.stderr)
        return 130
    except ProcessingError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError:
        print("Could not safely write the Spark result. Choose a writable output parent and a new name.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
