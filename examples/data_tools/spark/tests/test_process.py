"""Exercise the optional processor with disposable inputs and a real local JVM."""

from contextlib import contextmanager
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "process.py"
SPEC = importlib.util.spec_from_file_location("modellab_spark_process", SCRIPT)
JAVA_HOME = os.environ.get("MODELLAB_SPARK_JAVA_HOME")


def encode_source(texts):
    return b"\n".join(
        json.dumps({"ordinal": i, "text": entry}, ensure_ascii=False).encode("utf-8")
        for i, entry in enumerate(texts)
    )


def invoke(source, output, *, command=(), env=None):
    return subprocess.run(
        [*command, sys.executable, "-I", SCRIPT, "--input", source, "--output", output],
        env=env, capture_output=True, timeout=90, check=False,
    )


@contextmanager
def start(source, output):
    with subprocess.Popen(
        [sys.executable, "-I", SCRIPT, "--input", source, "--output", output],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    ) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate(timeout=10)


def child_commands(parent):
    if sys.platform == "darwin":
        # macOS ps is setuid, so use libproc directly under a network-deny profile.
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_listchildpids.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        lib.proc_pidpath.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
        pids = (ctypes.c_int * 64)()
        count = lib.proc_listchildpids(parent, pids, ctypes.sizeof(pids))
        for pid in pids[:count]:
            path = ctypes.create_string_buffer(4096)
            if lib.proc_pidpath(pid, path, len(path)) > 0:
                yield pid, os.fsdecode(path.value)
        return
    rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,comm="], text=True)
    for line in rows.splitlines():
        pid, ppid, command = line.split(maxsplit=2)
        if int(ppid) == parent:
            yield int(pid), command


def find_child(parent):
    deadline = time.monotonic() + 25
    while parent.poll() is None and time.monotonic() < deadline:
        for pid, command in child_commands(parent.pid):
            if Path(command).name == "java":
                return pid
        time.sleep(0.05)
    raise AssertionError("The classic local JVM did not start")



def active_spark_processes(process):
    """Observe the classic JVM and its real Python worker children during a run."""
    deadline = time.monotonic() + 25
    while process.poll() is None and time.monotonic() < deadline:
        found = {}
        unseen = [(process.pid, "cli")]
        while unseen:
            pid, command = unseen.pop()
            try:
                group = os.getpgid(pid)
            except ProcessLookupError:
                continue
            found[pid] = (Path(command).name, group)
            unseen.extend(child_commands(pid))
        has_jvm = any(name == "java" for name, _ in found.values())
        # The daemon first inherits our group and then changes it before
        # spawning a worker. Observe two Python processes to catch that change.
        worker_count = sum("python" in name.lower() for name, _ in found.values())
        if has_jvm and worker_count >= 2:
            return found
        time.sleep(0.025)
    raise AssertionError("The Spark JVM and its Python workers were not active together")


def wait_for_process_exit(pids):
    """Wait briefly for observed descendants to be reaped."""
    deadline = time.monotonic() + 5
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        for pid in remaining.copy():
            try:
                os.getpgid(pid)
            except ProcessLookupError:
                remaining.remove(pid)
        if remaining:
            time.sleep(0.025)
    return remaining


class ValidationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="Spark contract ")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.source = self.folder / "source.jsonl"
        self.output = self.folder / "new output"

    def test_invalid_interchange_fails_before_java_start_or_output_creation(self):
        cases = {
            "empty corpus": b"",
            "blank line": b'\n{"ordinal":0,"text":"x"}',
            "repeated ordinal": b'{"ordinal":0,"text":"x"}\n{"ordinal":0,"text":"y"}',
            "shuffled ordinals": b'{"ordinal":1,"text":"x"}\n{"ordinal":0,"text":"y"}',
            "boolean ordinal": b'{"ordinal":false,"text":"x"}',
            "fractional ordinal": b'{"ordinal":0.0,"text":"x"}',
            "extra field": b'{"ordinal":0,"text":"x","label":"y"}',
            "missing field": b'{"text":"x"}',
            "duplicate key": b'{"ordinal":0,"text":"x","text":"y"}',
            "non-string text": b'{"ordinal":0,"text":0}',
            "UTF-8 BOM": b'\xef\xbb\xbf{"ordinal":0,"text":"x"}',
            "malformed UTF-8": b'{"ordinal":0,"text":"\xff"}',
            "NUL": b'{"ordinal":0,"text":"\\u0000"}',
            "unpaired surrogate": b'{"ordinal":0,"text":"\\uD800"}',
        }
        env = dict(os.environ, MODELLAB_SPARK_JAVA_HOME="/missing-java")
        for case, raw in cases.items():
            with self.subTest(case=case):
                self.source.write_bytes(raw)
                result = invoke(self.source, self.output, env=env)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(b"Input", result.stderr)
                self.assertFalse(self.output.exists())

    def test_serialised_and_decoded_limits_are_checked_before_spark(self):
        mib = 1024 * 1024
        cases = {
            "more than 1000 documents": encode_source([""] * 1001),
            "more than 4 MiB per document": encode_source(["é" * (2 * mib + 1)]),
            "more than 16 MiB of text": encode_source(["u" * (4 * mib)] * 4 + ["v"]),
            "more than 25 MiB per line": b" " * (25 * mib) + encode_source([""]),
        }
        env = dict(os.environ, MODELLAB_SPARK_JAVA_HOME="/missing-java")
        for case, raw in cases.items():
            with self.subTest(case=case):
                self.source.write_bytes(raw)
                result = invoke(self.source, self.output, env=env)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(b"Input", result.stderr)
                self.assertFalse(self.output.exists())

    def test_oversized_file_is_rejected_even_when_first_line_is_valid(self):
        with self.source.open("wb") as file:
            file.write(encode_source(["x"]) + b"\n")
            file.truncate(100 * 1024 * 1024 + 1)
        result = invoke(self.source, self.output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"100 MiB", result.stderr)
        self.assertFalse(self.output.exists())

    def test_symlink_hardlink_and_fifo_inputs_are_rejected(self):
        original = self.folder / "original"
        original.write_bytes(encode_source(["x"]))
        for make_link in (
            lambda: self.source.symlink_to(original),
            lambda: os.link(original, self.source),
            lambda: os.mkfifo(self.source),
        ):
            make_link()
            result = invoke(self.source, self.output)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(b"Input", result.stderr)
            self.assertFalse(self.output.exists())
            self.source.unlink()

    def test_existing_destination_or_symlink_is_left_alone(self):
        self.source.write_bytes(encode_source(["x"]))
        self.output.mkdir()
        identity = self.output.stat().st_ino
        result = invoke(self.source, self.output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"exists", result.stderr)
        self.assertEqual(self.output.stat().st_ino, identity)
        self.assertEqual(list(self.output.iterdir()), [])
        self.output.rmdir()
        self.output.symlink_to(self.folder / "absent")
        result = invoke(self.source, self.output)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"exists", result.stderr)
        self.assertTrue(self.output.is_symlink())
        self.assertFalse((self.folder / "absent").exists())

    def test_nonisolated_interpreter_is_refused_before_spark(self):
        self.source.write_bytes(encode_source(["disposable"]))
        result = subprocess.run(
            [sys.executable, SCRIPT, "--input", self.source, "--output", self.output],
            capture_output=True, timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"interpreter and -I", result.stderr)
        self.assertFalse(self.output.exists())

    def test_unavailable_java_leaves_no_claimed_directory(self):
        self.source.write_bytes(encode_source(["only disposable text"]))
        result = invoke(self.source, self.output, env=dict(
            os.environ, MODELLAB_SPARK_JAVA_HOME="/missing-java",
        ))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"Java 21", result.stderr)
        self.assertNotIn(b"only disposable text", result.stderr)
        self.assertFalse(self.output.exists())

    def test_a_replaced_input_is_rejected_without_rereading_the_replacement(self):
        from unittest.mock import patch

        self.source.write_bytes(encode_source(["original text"]))
        module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(module)
        parse = module.parse_input_line

        def replace_after_open(line, ordinal):
            self.source.rename(self.folder / "opened")
            self.source.write_bytes(encode_source(["replacement text"]))
            return parse(line, ordinal)

        with patch.object(module, "parse_input_line", side_effect=replace_after_open):
            with self.assertRaisesRegex(module.ProcessingError, "changed"):
                module.read_input(self.source)

    def test_a_parent_moved_at_commit_does_not_report_success_at_the_replaced_path(self):
        from unittest.mock import patch

        module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(module)
        parent = self.folder / "parent"
        parent.mkdir()
        displaced = self.folder / "moved parent"
        destination = module.Destination(parent / "output")
        stop = module.StopRequest()
        rename = module.rename_exclusive

        def replace_parent_at_commit(*args):
            parent.rename(displaced)
            parent.mkdir()
            destination.path.mkdir()
            (destination.path / "other").write_text("keep")
            return rename(*args)

        with destination.open_parent(), destination.staging(stop):
            with destination.stage("splits.jsonl") as file:
                file.write(b"complete splits")
            with destination.stage("receipt.json") as file:
                file.write(b"complete receipt")
            with patch.object(module, "rename_exclusive", side_effect=replace_parent_at_commit):
                with self.assertRaisesRegex(module.ProcessingError, "changed"):
                    destination.publish(stop)
        self.assertEqual(list(destination.path.iterdir()), [destination.path / "other"])
        self.assertEqual((destination.path / "other").read_text(), "keep")
        self.assertEqual((displaced / "output" / "splits.jsonl").read_bytes(), b"complete splits")

    def test_incomplete_reordered_or_changed_spark_rows_are_rejected(self):
        from io import BytesIO

        module = importlib.util.module_from_spec(SPEC)
        SPEC.loader.exec_module(module)
        cases = (
            [(0, "012345678", "9")],
            [(1, "", ""), (0, "012345678", "9")],
            [(0, "0123456789", ""), (1, "", "")],
            [(0, "012345678", "x"), (1, "", "")],
            [(0, "012345678", "9"), (1, "", ""), (2, "", "")],
        )
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(module.ProcessingError, "Spark result"):
                    module.write_splits(BytesIO(), ["0123456789", ""], rows)


@unittest.skipUnless(JAVA_HOME, "explicit Java 21 home required for the Spark runtime tests")
class RuntimeTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="Spark lesson ")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.source = self.folder / "source documents.jsonl"
        self.output = self.folder / "new result"

    def test_active_spark_workers_share_the_launcher_group_and_are_reaped(self):
        self.source.write_bytes(encode_source(["xy" * (2 * 1024 * 1024)] * 4))
        for cancel in (False, True):
            output = self.folder / ("cancelled result" if cancel else "finished result")
            with self.subTest(cancel=cancel), start(self.source, output) as process:
                observed = active_spark_processes(process)
                launcher_group = process.pid
                groups = {group for _, group in observed.values()}
                if cancel:
                    if groups == {launcher_group}:
                        os.killpg(launcher_group, signal.SIGTERM)
                    else:
                        # Let the regression case clean up its escaped workers
                        # through the JVM before failing the group assertion.
                        process.terminate()
                stdout, stderr = process.communicate(timeout=25)
                self.assertEqual(process.returncode, 130 if cancel else 0, stderr)
                self.assertEqual(stdout, b"")
                self.assertEqual(groups, {launcher_group}, observed)
                self.assertEqual(wait_for_process_exit(observed), set(), observed)
                with self.assertRaises(ProcessLookupError):
                    os.killpg(launcher_group, 0)
                self.assertEqual((output / "receipt.json").exists(), not cancel)
                self.assertFalse(any(list(path.iterdir())
                                     for path in self.folder.glob(".modellab-spark-*")))

    def test_real_cli_matches_python_and_ignores_inherited_runtime_options(self):
        texts = ["", "123456789", "1234567890", "1234567890🍋", "12345678e\u0301",
                 "12345678🍋é", "Hi\r\nthere  ", "\ufeff123456789", "repeated row",
                 "repeated row", "1234567e\u0301🍋"]
        expected = [
            ("", ""), ("123456789", ""), ("123456789", "0"),
            ("1234567890", "🍋"), ("12345678e", "\u0301"), ("12345678🍋", "é"),
            ("Hi\r\nthere ", " "), ("\ufeff12345678", "9"), ("repeated ro", "w"),
            ("repeated ro", "w"), ("1234567e\u0301", "🍋"),
        ]
        raw = encode_source(texts).replace(b"\n", b"\r\n")
        self.source.write_bytes(raw)
        env = dict(os.environ, PYSPARK_GATEWAY_PORT="1",
                   PYSPARK_GATEWAY_SECRET="wrong-local-secret",
                   PYSPARK_SUBMIT_ARGS="--packages invalid:no:artifact pyspark-shell",
                   PYSPARK_DRIVER_PYTHON="/missing-python", SPARK_REMOTE="sc://127.0.0.1:1",
                   SPARK_CONNECT_MODE_ENABLED="1", SPARK_API_MODE="connect",
                   SPARK_HOME="/missing-spark", SPARK_CONF_DIR="/missing-spark-conf",
                   MASTER="spark://127.0.0.1:1", HADOOP_CONF_DIR="/missing-hadoop",
                   HADOOP_CLASSPATH="/missing-hadoop-jars", CLASSPATH="/missing-jars",
                   JAVA_HOME="/missing-java", JAVA_TOOL_OPTIONS="-invalid-option",
                   _JAVA_OPTIONS="-invalid-option", JDK_JAVA_OPTIONS="-invalid-option",
                   http_proxy="http://127.0.0.1:1", https_proxy="http://127.0.0.1:1")
        result = invoke(self.source, self.output, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout + result.stderr, b"")
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o700)
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         ["receipt.json", "splits.jsonl"])
        output = (self.output / "splits.jsonl").read_bytes()
        records = [json.loads(line) for line in output.split(b"\n")[:-1]]
        self.assertEqual(records, [
            {"ordinal": i, "train": train, "validation": validation}
            for i, (train, validation) in enumerate(expected)
        ])
        canonical = b"".join(
            json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
            for record in records
        )
        self.assertEqual(output, canonical)
        receipt_bytes = (self.output / "receipt.json").read_bytes()
        self.assertLessEqual(len(receipt_bytes), 4096)
        receipt = json.loads(receipt_bytes)
        elapsed = receipt.pop("elapsed_seconds")
        self.assertTrue(math.isfinite(elapsed) and elapsed >= 0)
        self.assertEqual(receipt, {
            "schema_version": 1, "engine": "spark", "engine_version": "4.1.4",
            "documents": len(texts), "train_chars": sum(len(row[0]) for row in expected),
            "validation_chars": sum(len(row[1]) for row in expected),
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "output_sha256": hashlib.sha256(output).hexdigest(),
        })

    def test_a_failed_gateway_connection_stops_the_new_jvm_before_cleaning_scratch(self):
        # Py4J can fail after Spark's launcher has already started Java. Inject
        # that error at the connection boundary while keeping the JVM real.
        probe = '''
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("spark_contract_tests", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
worker = importlib.util.module_from_spec(tests.SPEC)
tests.SPEC.loader.exec_module(worker)
from pyspark import java_gateway

observed = []
def fail_attach(*args):
    observed.extend(pid for pid, command in tests.child_commands(os.getpid())
                    if Path(command).name == "java")
    raise OSError("test gateway connection error")

parent = Path(sys.argv[2])
source = parent / "input.jsonl"
source.write_bytes(tests.encode_source(["disposable"]))
output = parent / "failed result"
with patch.object(java_gateway, "java_import", side_effect=fail_attach):
    try:
        worker.process(source, output, worker.StopRequest())
    except worker.ProcessingError:
        pass
    else:
        raise AssertionError("unexpected Spark session")

assert observed, "the real JVM was not observed"
assert not output.exists()
assert not any(list(folder.iterdir()) for folder in parent.glob(".modellab-spark-*"))
for pid in observed:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    raise AssertionError("Java survived the failed connection")
'''
        result = subprocess.run(
            [sys.executable, "-I", "-c", probe, Path(__file__).resolve(), self.folder],
            capture_output=True, timeout=35, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_accepts_the_full_document_count_and_escaped_byte_budget(self):
        size = 4 * 1024 * 1024
        with self.source.open("wb") as stream:
            for ordinal in range(1000):
                text = chr(ordinal + 1) * size if ordinal < 4 else ""
                stream.write(encode_source([text]).replace(b'"ordinal": 0', f'"ordinal": {ordinal}'.encode(), 1))
                stream.write(b"\n")
        result = invoke(self.source, self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads((self.output / "receipt.json").read_bytes())
        self.assertEqual(receipt["documents"], 1_000)
        self.assertEqual(receipt["validation_chars"], 4 * 419430)
        self.assertEqual(receipt["train_chars"], 4 * 3774874)
        self.assertGreater((self.output / "splits.jsonl").stat().st_size, 96 * 1024 * 1024)

    def test_interruption_reaps_the_jvm_and_cleans_incomplete_output(self):
        self.source.write_bytes(encode_source(["ab" * (1024 * 1024)]))
        with start(self.source, self.output) as process:
            try:
                java_pid = find_child(process)
                self.assertEqual(len(list(self.folder.glob(".modellab-spark-*"))), 1)
            finally:
                process.terminate()
                stdout, stderr = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 130, stderr)
            self.assertEqual(stdout, b"")
            self.assertFalse(self.output.exists())
            self.assertFalse(any(list(path.iterdir()) for path in self.folder.glob(".modellab-spark-*")))
            with self.assertRaises(ProcessLookupError):
                os.kill(java_pid, 0)

    def test_a_competing_destination_at_publication_is_preserved(self):
        self.source.write_bytes(encode_source(["ab" * (1024 * 1024)]))
        with start(self.source, self.output) as process:
            java_pid = find_child(process)
            self.assertFalse(self.output.exists(), "a half-written public claim is visible")
            self.output.mkdir()
            empty_peer = self.output.stat().st_ino
            stdout, stderr = process.communicate(timeout=40)
            self.assertEqual(process.returncode, 1, stderr)
            self.assertIn(b"exists", stderr)
            self.assertEqual(stdout, b"")
            self.assertEqual(self.output.stat().st_ino, empty_peer)
            self.assertEqual(list(self.output.iterdir()), [])
            with self.assertRaises(ProcessLookupError):
                os.kill(java_pid, 0)

    def test_cleanup_uses_the_original_workspace_when_its_name_is_replaced(self):
        self.source.write_bytes(encode_source(["0123456789"]))
        probe = """
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

script, source, output = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("spark_worker", script)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
remove = worker.shutil.rmtree

def replace_outer_at_cleanup(name, **options):
    if name == "scratch" or str(name).rsplit("/", 1)[-1].startswith(".modellab-spark-"):
        original = next(iter(output.parent.glob(".modellab-spark-*")))
        original.rename(output.parent / "moved workspace")
        original.mkdir()
        (original / "competing file").write_text("preserve")
    return remove(name, **options)

sys.argv = [str(script), "--input", str(source), "--output", str(output)]
with patch.object(worker.shutil, "rmtree", side_effect=replace_outer_at_cleanup):
    code = worker.main()
assert code == 1 and not output.exists(), "publication used a moved workspace"
current = next(iter(output.parent.glob(".modellab-spark-*")))
assert (current / "competing file").read_text() == "preserve"
assert list((output.parent / "moved workspace").iterdir()) == []
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", probe, SCRIPT, self.source, self.output],
            capture_output=True, timeout=35, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_changed_split_before_receipt_cannot_be_published(self):
        self.source.write_bytes(encode_source(["0123456789"]))
        probe = """
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

script, source, output = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("spark_worker", script)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
render = worker.json_line

def change_split(record):
    if "schema_version" in record:
        candidates = [output / ".splits.tmp", *output.parent.glob(".modellab-spark-*/result/splits.jsonl")]
        split = next(path for path in candidates if path.is_file())
        peer = split.parent / "replacement"
        peer.write_bytes(b"changed split from a different file")
        peer.replace(split)
    return render(record)

sys.argv = [str(script), "--input", str(source), "--output", str(output)]
with patch.object(worker, "json_line", side_effect=change_split):
    raise SystemExit(worker.main())
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", probe, SCRIPT, self.source, self.output],
            capture_output=True, timeout=35, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"changed", result.stderr)
        self.assertFalse(self.output.exists())
        abandoned = next(iter(self.folder.glob(".modellab-spark-*/result/splits.jsonl")))
        self.assertEqual(abandoned.read_bytes(), b"changed split from a different file")
        self.assertEqual(list(abandoned.parent.iterdir()), [abandoned])

    def test_a_stalled_jvm_is_killed_before_attach_or_shutdown_cleanup(self):
        self.source.write_bytes(encode_source(["0123456789"]))
        probe = """
import importlib.util
from pathlib import Path
import os
import signal
import sys

phase = sys.argv[1]
tests_file, source, output = map(Path, sys.argv[2:])
spec = importlib.util.spec_from_file_location("spark_tests", tests_file)
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
worker = importlib.util.module_from_spec(tests.SPEC)
tests.SPEC.loader.exec_module(worker)
def freeze_jvm():
    java_pid = next(pid for pid, command in tests.child_commands(os.getpid())
                    if Path(command).name == "java")
    os.kill(java_pid, signal.SIGSTOP)
    print(java_pid, flush=True)

if phase == "attach":
    from pyspark import java_gateway
    java_import = java_gateway.java_import

    def pause_at_import(*args):
        freeze_jvm()
        return java_import(*args)

    java_gateway.java_import = pause_at_import
else:
    measured = worker.write_splits

    def pause_after_split(file, texts, rows):
        result = measured(file, texts, rows)
        freeze_jvm()
        return result

    worker.write_splits = pause_after_split

sys.argv = [str(tests.SCRIPT), "--input", str(source), "--output", str(output)]
raise SystemExit(worker.main())
"""
        for phase, interrupt in (("attach", signal.SIGINT), ("shutdown", signal.SIGTERM)):
            with self.subTest(phase=phase), subprocess.Popen(
                [sys.executable, "-I", "-c", probe, phase, Path(__file__).resolve(),
                 self.source, self.output],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
            ) as process:
                try:
                    self.assertTrue(select.select([process.stdout], [], [], 35)[0])
                    java_pid = int(process.stdout.readline())
                    self.assertFalse(self.output.exists())
                    self.assertTrue(list(self.folder.glob(".modellab-spark-*")))
                    process.send_signal(interrupt)
                    _, stderr = process.communicate(timeout=8)
                    self.assertEqual(process.returncode, 130, stderr)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(java_pid, 0)
                    self.assertFalse(self.output.exists())
                    self.assertFalse(any(list(folder.iterdir())
                                         for folder in self.folder.glob(".modellab-spark-*")))
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.communicate(timeout=10)


if __name__ == "__main__":
    unittest.main()
