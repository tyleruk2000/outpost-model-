import hashlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import lesson
import setup_jars
import staging
from staging import LessonError, StagedOutput


def write_commit_placeholders(output):
    log = output / "table" / "_delta_log"
    log.mkdir(parents=True)
    for version in (0, 1):
        (log / f"{version:020d}.json").touch()


@contextmanager
def local_classpath(output):
    path = output / "private-classpath"
    path.mkdir()
    with patch("lesson.tempfile.mkdtemp", return_value=str(path)), redirect_stdout(io.StringIO()):
        yield


class SnapshotTests(unittest.TestCase):
    def test_canonical_snapshot_embeds_exact_rows_and_id_order(self):
        rows = [
            {"id": "station", "text": "Read the café log."},
            {"id": "filter", "text": "Replace the filter after 30 days."},
        ]
        self.assertEqual(
            lesson.snapshot_bytes(rows),
            b'{"id":"filter","text":"Replace the filter after 30 days."}\n'
            b'{"id":"station","text":"Read the caf\xc3\xa9 log."}\n',
        )

    def test_receipt_binds_history_versions_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            seed = lesson.read_fixture()
            before = lesson.snapshot_bytes(seed)
            after = lesson.snapshot_bytes([
                {**row, "text": lesson.CORRECTION} if row["id"] == "filter" else row
                for row in seed
            ])
            (output / "version-0.jsonl").write_bytes(before)
            (output / "version-1.jsonl").write_bytes(after)
            history = [
                {"version": 0, "operation": "WRITE", "timestamp_utc": "2026-11-30T12:00:00.000Z"},
                {"version": 1, "operation": "UPDATE", "timestamp_utc": "2026-11-30T12:00:01.000Z"},
            ]
            engines = {"python": "3.13.10", "spark": "4.1.4", "delta_lake": "4.4.1", "java": "21.0.9"}
            with self.assertRaisesRegex(LessonError, "transaction log"):
                lesson.make_receipt(output, history, engines, 10.0)
            write_commit_placeholders(output)
            receipt = lesson.make_receipt(output, history, engines, 10.0)
            self.assertEqual(receipt["history"], history)
            self.assertEqual(receipt["changed_ids"], ["filter"])
            self.assertEqual(receipt["snapshots"], [
                {"file": f"version-{version}.jsonl", "table_version": version, "rows": 3,
                 "sha256": hashlib.sha256(data).hexdigest()}
                for version, data in enumerate((before, after))
            ])
            (output / "version-0.jsonl").write_bytes(after)
            with self.assertRaisesRegex(LessonError, "version 0"):
                lesson.make_receipt(output, history, engines, 10.0)
            self.assertFalse((output / "receipt.json").exists())


class JarTests(unittest.TestCase):
    def setUp(self):
        self.data = b"some bytes"
        self.pin = setup_jars.JarPin("io.delta", "sample", "1", len(self.data),
                                     hashlib.sha256(self.data).hexdigest())

    def test_short_long_and_changed_downloads_never_pass_pin(self):
        for data in (self.data[:-1], self.data + b"z", b"some bytez"):
            with self.subTest(data=data), self.assertRaisesRegex(LessonError, "pin"):
                setup_jars.copy_pinned(io.BytesIO(data), io.BytesIO(), self.pin)
        output = io.BytesIO()
        setup_jars.copy_pinned(io.BytesIO(self.data), output, self.pin)
        self.assertEqual(output.getvalue(), self.data)

    def test_copy_rejects_linked_jar_even_when_it_has_pinned_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real = base / "real.jar"
            real.write_bytes(self.data)
            (base / self.pin.filename).symlink_to(real)
            (base / "private").mkdir()
            with patch("lesson.jar_pins", return_value=[self.pin]):
                with self.assertRaisesRegex(LessonError, "JAR"):
                    lesson.stage_jars(base, base / "private")

    def test_failed_jar_check_happens_before_spark_or_success_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / self.pin.filename).write_bytes(b"some bytez")
            target = base / "exercise"
            with (local_classpath(base), patch("lesson.jar_pins", return_value=[self.pin]),
                  patch("lesson.run_spark") as spark):
                with self.assertRaisesRegex(LessonError, "pin"):
                    lesson.run(base, target, lesson.StopRequest())
            spark.assert_not_called()
            self.assertFalse(target.exists())
            self.assertEqual(list(base.rglob("receipt.json")), [])

    def test_hard_coded_maven_origin_with_no_other_url_input(self):
        self.assertEqual(
            self.pin.url,
            "https://repo.maven.apache.org/maven2/io/delta/sample/1/sample-1.jar",
        )

    def test_failed_setup_leaves_the_new_output_absent(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "new jars"
            with (patch("setup_jars.jar_pins", return_value=[self.pin]),
                  patch("setup_jars.build_opener") as opener, redirect_stdout(io.StringIO())):
                opener.return_value.open.return_value = io.BytesIO(b"some bytez")
                with self.assertRaisesRegex(LessonError, "pin"):
                    setup_jars.download(target)
            self.assertFalse(target.exists())


class PublicationTests(unittest.TestCase):
    def test_existing_and_dangling_output_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            existing = base / "existing"
            existing.mkdir()
            (existing / "sentinel").write_text("keep")
            link = base / "link"
            link.symlink_to(base / "missing")
            for target in (existing, link):
                with self.subTest(target=target), self.assertRaisesRegex(LessonError, "already exists"):
                    with StagedOutput(target):
                        self.fail("existing output admitted")
            self.assertEqual((existing / "sentinel").read_text(), "keep")
            self.assertTrue(link.is_symlink())

    def test_late_target_and_replaced_result_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "exercise"
            with StagedOutput(target) as staging:
                result = staging.directory("result")
                (result / "record").write_text("ours")
                target.mkdir()
                with self.assertRaisesRegex(LessonError, "already exists"):
                    staging.publish("result")
                self.assertFalse(list(target.iterdir()))
                target.rmdir()
                result.rename(result.with_name("moved"))
                result.mkdir()
                (result / "record").write_text("replacement")
                with self.assertRaisesRegex(LessonError, "changed"):
                    staging.publish("result")
                self.assertEqual((result / "record").read_text(), "replacement")
                self.assertFalse(target.exists())

    def test_success_publishes_child_directory_once(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "exercise"
            with StagedOutput(target) as staging:
                result = staging.directory("result")
                (result / "record").write_text("done")
                staging.publish("result")
            self.assertEqual((target / "record").read_text(), "done")

    def test_writable_by_others_parent_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            outside = base / "shared"
            outside.mkdir()
            outside.chmod(0o777)
            with self.assertRaisesRegex(LessonError, "output parent"):
                with StagedOutput(outside / "exercise"):
                    self.fail("shared parent admitted")
            self.assertEqual(list(outside.iterdir()), [])

    def test_source_swapped_after_final_stat_is_never_reported_as_success(self):
        for directory in (None, "result"):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "published"
                with StagedOutput(target) as stage:
                    source = stage.path if directory is None else stage.directory(directory)
                    (source / "record").write_text("own")
                    moved = source.with_name("original")
                    rename = staging.rename_exclusive

                    def swap_and_rename(*args):
                        source.rename(moved)
                        source.mkdir()
                        (source / "record").write_text("replacement")
                        rename(*args)

                    with (patch("staging.rename_exclusive", swap_and_rename),
                          self.assertRaisesRegex(LessonError, "published.*changed")):
                        stage.publish(directory)
                    self.assertEqual((moved / "record").read_text(), "own")
                    self.assertEqual((target / "record").read_text(), "replacement")

    def test_failed_publication_preserves_replacement_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)

            def run_spark(launcher, home, work, jars, stop):
                output = work.parent / "result"
                write_commit_placeholders(output)
                initial = lesson.read_fixture()
                for version, rows in enumerate((initial, lesson.corrected(initial))):
                    (output / f"version-{version}.jsonl").write_bytes(lesson.snapshot_bytes(rows))
                (work / "measurements.json").write_text(
                    '{"history":[{"version":0,"operation":"WRITE"},'
                    '{"version":1,"operation":"UPDATE"}],"engines":{}}'
                )

            def replace(staging, directory):
                result = staging.path / directory
                result.rename(result.with_name("moved"))
                result.mkdir()
                (result / "receipt.json").write_text("keep the replacement")
                raise LessonError("The staged output changed.")

            with (local_classpath(base), patch("lesson.stage_jars"), patch("lesson.java_home"),
                  patch("lesson.spark_launcher"), patch("lesson.run_spark", run_spark),
                  patch.object(StagedOutput, "publish", replace)):
                with self.assertRaisesRegex(LessonError, "changed"):
                    lesson.run(base, base / "exercise", lesson.StopRequest())
            remaining = {path.parent.name: path.read_text() for path in base.rglob("receipt.json")}
            self.assertEqual(remaining["result"], "keep the replacement")
            self.assertIn("changed_ids", remaining["moved"])
            self.assertFalse((base / "exercise").exists())

    def test_publication_failure_does_not_attempt_receipt_unlink(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with StagedOutput(base / "exercise") as stage:
                result = stage.directory("result")
                receipt = result / "receipt.json"
                original = result / "moved-receipt.json"

                def swap_and_fail(*args):
                    receipt.rename(original)
                    receipt.write_bytes(b"replacement")
                    raise LessonError("publication failed")

                stage.write_file("result", "receipt.json", b"ours")
                with (patch("staging.rename_exclusive", swap_and_fail),
                      patch("staging.os.unlink", wraps=os.unlink) as unlink):
                    with self.assertRaisesRegex(LessonError, "publication failed"):
                        stage.publish("result")
                    unlink.assert_not_called()
                self.assertEqual(receipt.read_bytes(), b"replacement")
                self.assertEqual(original.read_bytes(), b"ours")

    def test_worker_failure_leaves_no_success_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            with (local_classpath(base), patch("lesson.stage_jars"), patch("lesson.java_home"),
                  patch("lesson.spark_launcher"),
                  patch("lesson.run_spark", side_effect=LessonError("worker failed"))):
                with self.assertRaisesRegex(LessonError, "worker failed"):
                    lesson.run(base, base / "exercise", lesson.StopRequest())
            self.assertFalse((base / "exercise").exists())
            self.assertEqual(list(base.rglob("receipt.json")), [])


class RunningTests(unittest.TestCase):
    def test_group_probe_waits_through_transient_permission_error(self):
        with patch("lesson.os.killpg", side_effect=[PermissionError(), ProcessLookupError()]) as signal_group:
            self.assertTrue(lesson.wait_for_group(321, []))
            self.assertEqual(signal_group.call_count, 2)

    def test_launcher_uses_local_jar_scheme_without_resolution_or_distribution(self):
        work = Path("/private/tmp/work with spaces, punctuation")
        jar = work / "jars" / "pinned.jar"
        command = lesson.spark_command(Path("/lesson/spark-submit"), work, [jar])
        self.assertIn("spark.jars=local:///private/tmp/work%20with%20spaces%2C%20punctuation/jars/pinned.jar",
                      command)
        self.assertIn(f"spark.sql.warehouse.dir={work}/warehouse", command)
        self.assertIn("local[2]", command)
        self.assertFalse(any("spark.jars.packages" in argument for argument in command))

    def test_process_group_cleanup_reaps_both_children(self):
        command = [sys.executable, "-c", "import time; time.sleep(120)"]
        with subprocess.Popen(command, process_group=0) as java:
            with subprocess.Popen(command, process_group=java.pid) as worker:
                lesson.stop_group(java, worker)
            self.assertEqual(worker.returncode, -signal.SIGTERM)
        self.assertEqual(java.returncode, -signal.SIGTERM)
        for pid in (java.pid, worker.pid):
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_cleanup_kills_term_ignoring_startup_helper_after_leader_exits(self):
        command = [sys.executable, "-c", "import time; time.sleep(120)"]
        with subprocess.Popen(command, process_group=0) as launcher:
            # This helper is outside the supervisor's direct child list.
            # The test owns it so it can reap it on systems without an init reaper.
            helper_script = (
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "print('ready', flush=True); time.sleep(120)"
            )
            with subprocess.Popen([sys.executable, "-c", helper_script],
                                  process_group=launcher.pid, stdout=subprocess.PIPE) as helper:
                self.assertEqual(helper.stdout.readline(), b"ready\n")
                reap_helper = threading.Thread(target=helper.wait)
                reap_helper.start()
                try:
                    lesson.stop_group(launcher, driver=None)
                    self.assertEqual(launcher.returncode, -signal.SIGTERM)
                    self.assertEqual(helper.returncode, -signal.SIGKILL)
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(launcher.pid, 0)
                finally:
                    if helper.returncode is None:
                        helper.kill()
                    reap_helper.join(timeout=5)

    def test_incomplete_worker_gateway_fails_before_launcher_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            launcher = base / "bin" / "spark-submit"
            launcher.parent.mkdir()
            launcher.write_text("#!/bin/sh\ntouch fallback-ran\n")
            launcher.chmod(0o700)
            script = Path(lesson.__file__).resolve()
            for params in (
                {"PYSPARK_GATEWAY_SECRET": "secret"},
                {"PYSPARK_GATEWAY_PORT": "12345"},
                {"PYSPARK_GATEWAY_PORT": "70000", "PYSPARK_GATEWAY_SECRET": "secret"},
            ):
                with self.subTest(params=params):
                    process = subprocess.run([sys.executable, "-E", "-s", str(script), "--_worker"],
                                             cwd=base, env={"SPARK_HOME": str(base), **params},
                                             capture_output=True, text=True, timeout=10)
                    self.assertFalse((base / "fallback-ran").exists())
                    self.assertEqual(process.returncode, 1)
                    self.assertIn("requires a complete local Spark gateway", process.stderr)
