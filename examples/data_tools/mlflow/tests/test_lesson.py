"""Check the commands through loopback HTTP and a real local MLflow store."""

import http.client
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


LESSON = Path(__file__).resolve().parents[1]
FIRST = "3dbbd774245c"
SECOND = "5049aae064e4"
SOURCE_TAG = "modellab.source_run_id"
CATALOGUE = "/api/runs?read_only=true"


def summary(run_id, *, use_mlp=True):
    """A completed public GPT response with its recorded input fields."""
    dataset_id = "ae3f8947779e"
    tokeniser_id = "17fcd0f8a8ec"
    train_hash, val_hash = "a" * 64, "b" * 64
    identity = {
        "dataset_id": dataset_id, "tokeniser_id": tokeniser_id,
        "dataset_fingerprint": "c" * 64, "tokeniser_sha256": "d" * 64,
    }
    return {
        "id": run_id, "kind": "gpt", "status": "finished", "step": 24, "total_steps": 24,
        "last_train_loss": 2.97643119096756, "last_val_loss": 2.995197355747223,
        "hardware_summary": {"device": "cpu", "duration_s": 0.4},
        "checkpoint_operation_pending": False,
        "config": {
            "dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "device": "auto",
            "n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64,
            "dropout": 0, "batch_size": 4, "steps": 24, "learning_rate": 0.003,
            "warmup_steps": 4, "weight_decay": 0.1, "grad_clip": 1.0, "seed": 0,
            "use_position": True, "use_causal_mask": True, "use_residual": True,
            "use_layer_norm": True, "use_mlp": use_mlp, "tie_weights": True,
            "sample_prompt": "PROMPT_SENTINEL", "checkpoint_location_name": "/SECRET_MODEL_PATH",
            "trained_on": {
                **identity, "dataset_private": False, "dataset_name": "SOURCE_NAME_SENTINEL",
                "text_sha256": {"train": train_hash, "validation": val_hash},
            },
            "input_evidence": {
                **identity, "version": 1,
                "splits": {
                    "train": {"text_sha256": train_hash, "ids_sha256": "e" * 64, "tokens": 100},
                    "val": {"text_sha256": val_hash, "ids_sha256": "f" * 64, "tokens": 80},
                },
            },
        },
    }


@contextmanager
def api(respond):
    """Serve controlled responses over real loopback HTTP for the command."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = respond(self.path)
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            if status == 302:
                self.send_header("Location", "/followed-redirect")
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


class LessonTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="Model lab tracking test ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.practice = self.root / "practice lab"
        self.practice.mkdir()
        self.store = self.root / "local tracking"
        self.system = {"network": False, "data_dir": str(self.practice)}
        self.runs = [summary(FIRST), summary(SECOND, use_mlp=False)]
        self.calls = []

    def responds(self, path):
        self.calls.append(path)
        return {
            "/api/system": (200, self.system), CATALOGUE: (200, self.runs),
        }.get(path, (404, {}))

    def record(self, run_ids=(FIRST, SECOND), *, respond=None, env=None, store=None):
        with api(respond or self.responds) as port:
            return subprocess.run(
                [sys.executable, "-E", "-s", str(LESSON / "record.py"),
                 "--port", str(port), "--data-dir", str(self.practice),
                 "--store", str(self.store if store is None else store),
                 *[part for run_id in run_ids for part in ("--run", run_id)]],
                cwd=self.root, env=env, capture_output=True, text=True, timeout=45,
            )

    def inspect(self, sql, parameters=()):
        with sqlite3.connect(self.store / "tracking.sqlite3") as database:
            return database.execute(sql, parameters).fetchall()

    def edit_experiment(self, experiment_id, operation):
        """Change the disposable experiment through the installed MLflow client."""
        code = """
from pathlib import Path
import sys
from mlflow import MlflowClient
from sqlalchemy.engine import URL

store, experiment_id = Path(sys.argv[1]), sys.argv[2]
uri = URL.create("sqlite", database=str(store / "tracking.sqlite3")).render_as_string()
client = MlflowClient(tracking_uri=uri, registry_uri=uri)
""" + operation
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(self.store), experiment_id],
            cwd=self.root, env={"MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1"},
            capture_output=True, text=True, timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def receipt(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_private_missing_invalid_or_unfinished_second_run_leaves_store_absent(self):
        cases = [
            ("private", lambda run: run["config"]["trained_on"].update(dataset_private=True)),
            ("unknown privacy", lambda run: run["config"]["trained_on"].pop("dataset_private")),
            ("missing evidence", lambda run: run["config"].pop("input_evidence")),
            ("mismatched tokeniser", lambda run: run["config"]["trained_on"].update(tokeniser_sha256="9" * 64)),
            ("no losses", lambda run: run.update(last_train_loss=None, last_val_loss=None)),
            ("missing field", lambda run: run.pop("last_val_loss")),
            ("nonfinite loss", lambda run: run.update(last_val_loss=float("nan"))),
            ("Boolean loss", lambda run: run.update(last_train_loss=True)),
            ("unfinished", lambda run: run.update(status="running")),
            ("wrong step", lambda run: run.update(step=12)),
            ("unsupported kind", lambda run: run.update(kind="embedding")),
        ]
        for name, alter in cases:
            with self.subTest(name=name):
                self.runs[1] = summary(SECOND)
                alter(self.runs[1])
                result = self.record()
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.store.exists())
        self.runs.pop()
        result = self.record()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(SECOND, result.stderr)
        self.assertFalse(self.store.exists())

    def test_changed_evidence_and_final_identity_are_checked_before_writing(self):
        def changed_summary(path):
            status, body = self.responds(path)
            if path == CATALOGUE and self.calls.count(path) == 2:
                body = deepcopy(body)
                body[1]["last_val_loss"] = 3.1
            return status, body

        result = self.record(respond=changed_summary)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("changed", result.stderr)
        self.assertFalse(self.store.exists())

        self.calls.clear()

        def changed_lab(path):
            status, body = self.responds(path)
            if path == "/api/system" and self.calls.count(path) == 2:
                body = {**body, "network": True}
            return status, body

        result = self.record(respond=changed_lab)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(self.store.exists())

    def test_duplicate_input_and_redirect_are_refused(self):
        self.assertEqual(self.record((FIRST, FIRST)).returncode, 2)
        self.assertEqual(self.calls, [])

        def redirected(path):
            self.calls.append(path)
            return 302, {}

        self.assertEqual(self.record(respond=redirected).returncode, 2)
        self.assertEqual(self.calls, ["/api/system"])
        self.assertFalse(self.store.exists())

    def test_existing_unowned_store_and_nested_store_are_untouched(self):
        self.store.mkdir()
        unrelated = self.store / "tracking.sqlite3"
        unrelated.write_bytes(b"other work")
        refused = self.record()
        self.assertEqual(refused.returncode, 2)
        self.assertIn("empty folder", refused.stderr)
        self.assertEqual([path.name for path in self.store.iterdir()], [unrelated.name])
        self.assertEqual(unrelated.read_bytes(), b"other work")
        nested = self.practice / "tracking"
        refused = self.record(store=nested)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("separate", refused.stderr)
        self.assertFalse(nested.exists())

    def test_allowed_local_values_and_idempotence_ignore_inherited_remote_settings(self):
        connections = []
        with api(lambda path: (connections.append(path) or 500, {})) as remote:
            inherited = f"http://127.0.0.1:{remote}"
            env = {
                **os.environ,
                "MLFLOW_TRACKING_URI": inherited,
                "MLFLOW_REGISTRY_URI": inherited,
                "MLFLOW_TRACKING_TOKEN": "TRACKING_TOKEN_SENTINEL",
                "MLFLOW_ENABLE_ASYNC_LOGGING": "true",
                "MLFLOW_DISABLE_TELEMETRY": "false",
                "_MLFLOW_TESTING_TELEMETRY": "true",
                "_MLFLOW_SERVER_ARTIFACT_ROOT": inherited,
                "OTEL_EXPORTER_OTLP_ENDPOINT": inherited,
                "DATABRICKS_HOST": inherited,
                "HTTP_PROXY": inherited,
                "ALL_PROXY": inherited,
                "NO_PROXY": "",
            }
            self.runs[1]["last_train_loss"] = None
            first = self.receipt(self.record(env=env))
            repeat = self.receipt(self.record(env=env))
        self.assertEqual(connections, [])
        self.assertEqual(first, repeat)
        self.assertEqual(first["store"], str(self.store))
        self.assertEqual([(r["source_run_id"], r["parameters"], r["metrics"]) for r in first["runs"]],
                         [(FIRST, 19, 2), (SECOND, 19, 1)])
        self.assertEqual(self.inspect("select status, user_id from runs"), [("FINISHED", "unknown")] * 2)
        for row, use_mlp in zip(first["runs"], ("True", "False"), strict=True):
            params = dict(self.inspect("select key,value from params where run_uuid=?", (row["mlflow_run_id"],)))
            self.assertEqual(params, {
                "n_layer": "2", "n_head": "2", "n_embd": "64", "block_size": "64",
                "dropout": "0.0", "batch_size": "4", "steps": "24", "learning_rate": "0.003",
                "warmup_steps": "4", "weight_decay": "0.1", "grad_clip": "1.0", "seed": "0",
                "use_position": "True", "use_causal_mask": "True", "use_residual": "True",
                "use_layer_norm": "True", "use_mlp": use_mlp, "tie_weights": "True", "device": "cpu",
            })
            tags = dict(self.inspect("select key,value from tags where run_uuid=?", (row["mlflow_run_id"],)))
            self.assertEqual(tags, {
                "mlflow.runName": f"Model lab {row['source_run_id']}", SOURCE_TAG: row["source_run_id"],
                "modellab.evidence_sha256": row["evidence_sha256"], "modellab.dataset_fingerprint": "c" * 64,
                "modellab.tokeniser_sha256": "d" * 64,
            })
        self.assertEqual(self.inspect("select key,value,step from metrics order by key"),
                         [("last_train_loss", 2.97643119096756, 24),
                          ("last_val_loss", 2.995197355747223, 24),
                          ("last_val_loss", 2.995197355747223, 24)])
        self.assertEqual(list((self.store / "artifacts").iterdir()), [])
        self.assertFalse((self.root / "mlruns").exists())
        for secret in (b"PROMPT_SENTINEL", b"SOURCE_NAME_SENTINEL", b"/SECRET_MODEL_PATH", b"TRACKING_TOKEN_SENTINEL"):
            self.assertNotIn(secret, (self.store / "tracking.sqlite3").read_bytes())

        self.runs[1]["last_val_loss"] = 3.1
        refused = self.record()
        self.assertEqual(refused.returncode, 2, refused.stderr)
        self.assertIn("changed", refused.stderr)
        self.assertEqual(self.inspect("select count(*) from runs"), [(2,)])

    def test_abandoned_failed_or_deleted_record_cannot_be_silently_replaced(self):
        self.receipt(self.record((FIRST,)))
        for status, lifecycle in [("RUNNING", "active"), ("FAILED", "active"), ("FINISHED", "deleted")]:
            with self.subTest(status=status, lifecycle=lifecycle):
                self.inspect("update runs set status=?,lifecycle_stage=?", (status, lifecycle))
                refused = self.record((SECOND, FIRST))
                self.assertEqual(refused.returncode, 2, refused.stderr)
                self.assertIn("tracking folder", refused.stderr)
                self.assertEqual(self.inspect("select count(*) from runs"), [(1,)])

    def test_renamed_experiment_keeps_its_identity_even_when_deleted(self):
        receipt = self.receipt(self.record((FIRST,)))
        experiment = receipt["experiment_id"]
        self.edit_experiment(experiment, 'client.rename_experiment(experiment_id, "Renamed by the learner")')
        renamed = self.record((FIRST,))
        self.assertEqual(renamed.returncode, 2, renamed.stdout)
        self.assertIn("renamed", renamed.stderr)
        self.assertEqual(self.inspect("select count(*) from experiments"), [(2,)])
        self.assertEqual(self.inspect("select count(*) from runs"), [(1,)])

        self.edit_experiment(experiment, "client.delete_experiment(experiment_id)")
        deleted = self.record((FIRST,))
        self.assertEqual(deleted.returncode, 2, deleted.stdout)
        self.assertIn("deleted", deleted.stderr)
        self.assertEqual(self.inspect("select count(*) from experiments"), [(2,)])
        self.assertEqual(self.inspect("select count(*) from runs"), [(1,)])

        self.edit_experiment(experiment, """
client.restore_experiment(experiment_id)
client.rename_experiment(experiment_id, "Model lab practice runs")
""")
        self.assertEqual(self.receipt(self.record((FIRST,))), receipt)

    def test_shared_experiment_artifact_root_cannot_accept_another_record(self):
        receipt = self.receipt(self.record((FIRST,)))
        self.edit_experiment(receipt["experiment_id"], """
artifact_root = client.get_experiment(experiment_id).artifact_location
client.create_experiment("Another experiment at the same root", artifact_location=artifact_root)
""")
        refused = self.record((SECOND,))
        self.assertEqual(refused.returncode, 2, refused.stdout)
        self.assertIn("conflicting", refused.stderr.lower())
        self.assertEqual(self.inspect("select count(*) from experiments"), [(3,)])
        self.assertEqual(self.inspect("select count(*) from runs"), [(1,)])

    def test_failed_database_write_marks_the_new_record_failed(self):
        self.receipt(self.record((FIRST,)))
        self.inspect("""CREATE TRIGGER reject_parameter BEFORE INSERT ON params
                        BEGIN SELECT raise(ABORT, 'controlled write failure'); END""")
        self.assertEqual(self.record().returncode, 2)
        self.assertEqual(self.inspect("select status from runs order by status"), [("FAILED",), ("FINISHED",)])
        self.inspect("drop trigger reject_parameter")
        self.assertEqual(self.record().returncode, 2)
        self.assertEqual(self.inspect("select count(*) from runs"), [(2,)])

    def test_server_refuses_an_unowned_store(self):
        result = subprocess.run(
            [sys.executable, "-E", "-s", str(LESSON / "serve.py"),
             "--store", str(self.store), "--port", "18500"],
            cwd=self.root, capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("tracking folder", result.stderr)
        self.assertFalse(self.store.exists())

    def test_server_holds_the_store_lease_and_releases_the_port_on_interrupt(self):
        receipt = self.receipt(self.record((FIRST,)))
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
        with subprocess.Popen(
            [sys.executable, "-E", "-s", str(LESSON / "serve.py"),
             "--store", str(self.store), "--port", str(port)],
            cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as viewer:
            try:
                response = None
                until = time.monotonic() + 30
                while viewer.poll() is None and time.monotonic() < until:
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.25)
                    try:
                        key = receipt["runs"][0]["mlflow_run_id"]
                        connection.request("GET", f"/api/2.0/mlflow/runs/get?run_id={key}")
                        with connection.getresponse() as result:
                            response = result.status, result.read()
                        break
                    except OSError:
                        time.sleep(0.15)
                    finally:
                        connection.close()
                self.assertIsNotNone(response)
                status, payload = response
                self.assertEqual(status, 200, payload)
                self.assertEqual(json.loads(payload)["run"]["info"]["status"], "FINISHED")
                checks = {
                    "/ajax-api/3.0/mlflow/assistant/config": {"providers": {}, "projects": {},
                                                               "can_edit_server_settings": False},
                    "/ajax-api/3.0/mlflow/assistant/providers": {"providers": [], "resolved": None},
                    "/ajax-api/3.0/mlflow/ui-telemetry": {"disable_ui_telemetry": True},
                }
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    for path, fields in checks.items():
                        connection.request("GET", path)
                        with connection.getresponse() as result:
                            self.assertEqual(result.status, 200)
                            payload = json.loads(result.read())
                            self.assertEqual({key: payload[key] for key in fields}, fields)
                    connection.request("GET", "/ajax-api/3.0/mlflow/assistant/disabled-check")
                    with connection.getresponse() as result:
                        self.assertEqual(result.status, 403)
                        result.read()
                    connection.request("GET", f"/api/2.0/mlflow/runs/get?run_id={key}",
                                       headers={"Host": "other.example"})
                    with connection.getresponse() as result:
                        self.assertEqual(result.status, 403)
                finally:
                    connection.close()
                refused = self.record((SECOND,))
                self.assertEqual(refused.returncode, 2)
                self.assertIn("in use", refused.stderr)
            finally:
                if viewer.poll() is None:
                    viewer.send_signal(signal.SIGINT)
                _, stderr = viewer.communicate(timeout=15)
        self.assertEqual(viewer.returncode, 130, stderr)
        with socket.socket() as closed:
            closed.settimeout(1)
            self.assertNotEqual(closed.connect_ex(("127.0.0.1", port)), 0)
        self.assertEqual(self.receipt(self.record((FIRST,))), receipt)


if __name__ == "__main__":
    unittest.main()
