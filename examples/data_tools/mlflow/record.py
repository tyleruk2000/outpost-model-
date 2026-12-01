"""Record completed Model lab GPT runs in the separate local MLflow lesson."""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import signal
import sys
import time
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path

from local_store import HOST, LessonError, LocalStore, absolute_folder, port_number


EXPERIMENT = "Model lab practice runs"
SOURCE_TAG = "modellab.source_run_id"
EVIDENCE_TAG = "modellab.evidence_sha256"
RUN_ID = re.compile(r"[0-9a-f]{12}")
DIGEST = re.compile(r"[0-9a-f]{64}")
RECORDED_DEVICE = re.compile(r"cpu|mps|cuda(?::[0-9]{1,4})?")
INTEGER_SETTINGS = {
    "n_layer": (1, 12), "n_head": (1, 16), "n_embd": (8, 1024),
    "block_size": (8, 1024), "batch_size": (1, 512), "steps": (1, 100_000),
    "warmup_steps": (0, 10_000), "seed": (0, 2**31 - 1),
}
REAL_SETTINGS = {
    "dropout": (0, 0.5), "learning_rate": (1e-5, 1e-1),
    "weight_decay": (0, 1), "grad_clip": (0, 100),
}
SWITCHES = ("use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp", "tie_weights")
LOSSES = ("last_train_loss", "last_val_loss")
HTTP_SECONDS = 5
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def _on_timeout(_signum, _frame):
    raise TimeoutError


def fetch_json(port, endpoint):
    """Read one bounded response directly from numeric IPv4 loopback."""
    previous_handler = signal.signal(signal.SIGALRM, _on_timeout)
    # A socket timeout alone resets between reads, even if a peer trickles bytes.
    signal.setitimer(signal.ITIMER_REAL, HTTP_SECONDS)
    try:
        with closing(http.client.HTTPConnection(HOST, port, timeout=HTTP_SECONDS)) as connection:
            connection.request("GET", endpoint, headers={"Accept": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise LessonError(f"The practice lab returned HTTP {response.status}. Check its terminal and port.")
                body = response.read(MAX_RESPONSE_BYTES + 1)
                if len(body) > MAX_RESPONSE_BYTES:
                    raise LessonError("The practice response is too large. Use a separate small practice lab.")
                return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        raise LessonError("The practice lab did not return readable JSON in time. Check its terminal and port.") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def check_lab(port, folder):
    """Confirm the server reports the selected folder and local-only mode."""
    system = fetch_json(port, "/api/system")
    path = system.get("data_dir") if isinstance(system, dict) else None
    if not isinstance(path, str) or system.get("network") is not False:
        raise LessonError("Choose a practice lab with network mode off.")
    if absolute_folder(path, existing=True) != folder:
        raise LessonError("The practice lab reports a different data folder. Check Terminal 1.")


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def number(value, lower, upper):
    # Check the range first so converting an enormous integer cannot overflow.
    return type(value) in (int, float) and lower <= value <= upper and math.isfinite(value)


def input_identity(config):
    """Require agreement between the saved public provenance and the measured inputs."""
    provenance, evidence = config.get("trained_on"), config.get("input_evidence")
    if not isinstance(provenance, dict) or provenance.get("dataset_private") is not False:
        raise LessonError("the saved run lacks explicit public input evidence")
    if not isinstance(evidence, dict) or not integer(evidence.get("version"), 1, 1):
        raise LessonError("the saved run lacks measured input evidence version 1")
    identity = {}
    for name, pattern in (("dataset_id", RUN_ID), ("tokeniser_id", RUN_ID),
                          ("dataset_fingerprint", DIGEST), ("tokeniser_sha256", DIGEST)):
        value = evidence.get(name)
        if not matches(pattern, value) or provenance.get(name) != value:
            raise LessonError("the saved run disagrees about its dataset or tokeniser")
        identity[name] = value
    if any(config.get(name) != identity[name] for name in ("dataset_id", "tokeniser_id")):
        raise LessonError("the run settings disagree with the saved input identities")

    splits, text_hashes = evidence.get("splits"), provenance.get("text_sha256")
    if not isinstance(splits, dict) or set(splits) != {"train", "val"} or not isinstance(text_hashes, dict):
        raise LessonError("the saved run lacks both measured input splits")
    identity["splits"] = {}
    for split, name in (("train", "train"), ("val", "validation")):
        row = splits[split]
        if (not isinstance(row, dict) or not matches(DIGEST, row.get("ids_sha256"))
                or not matches(DIGEST, row.get("text_sha256")) or row["text_sha256"] != text_hashes.get(name)
                or not integer(row.get("tokens"), 1, 2**63 - 1)):
            raise LessonError("the saved run disagrees about the measured input splits")
        identity["splits"][split] = {key: row[key] for key in ("ids_sha256", "text_sha256", "tokens")}
    return identity


@dataclass(frozen=True)
class Evidence:
    """Only the fields allowed to reach the local tracking client."""

    source_id: str
    step: int
    parameters: dict
    metrics: dict
    identity: dict

    @property
    def digest(self):
        evidence = {
            "version": 1, "source_run_id": self.source_id, "step": self.step,
            "parameters": self.parameters, "metrics": self.metrics, "inputs": self.identity,
        }
        canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        return hashlib.sha256(canonical).hexdigest()

    @property
    def tags(self):
        return {
            SOURCE_TAG: self.source_id,
            EVIDENCE_TAG: self.digest,
            "modellab.dataset_fingerprint": self.identity["dataset_fingerprint"],
            "modellab.tokeniser_sha256": self.identity["tokeniser_sha256"],
        }


def select_evidence(row, run_id):
    """Convert one finished public GPT summary to the fixed MLflow fields."""
    if row.get("kind") != "gpt" or row.get("status") != "finished":
        raise LessonError("choose a finished GPT run")
    config = row.get("config")
    if not isinstance(config, dict):
        raise LessonError("the run has no saved GPT settings")
    parameters = {}
    for name, (lower, upper) in INTEGER_SETTINGS.items():
        value = config.get(name)
        if not integer(value, lower, upper):
            raise LessonError(f"the run has an invalid or missing setting ({name})")
        parameters[name] = value
    for name, (lower, upper) in REAL_SETTINGS.items():
        value = config.get(name)
        if not number(value, lower, upper):
            raise LessonError(f"the run has an invalid or missing setting ({name})")
        parameters[name] = float(value)
    for name in SWITCHES:
        value = config.get(name)
        if type(value) is not bool:
            raise LessonError(f"the run has an invalid or missing switch ({name})")
        parameters[name] = value

    step = parameters["steps"]
    if not all(integer(row.get(key), step, step) for key in ("step", "total_steps")):
        raise LessonError("the run has not reached its configured final update")
    identity = input_identity(config)
    if (hardware := row.get("hardware_summary")) is not None:
        if not isinstance(hardware, dict) or not matches(RECORDED_DEVICE, hardware.get("device")):
            raise LessonError("the run has an invalid recorded device")
        parameters["device"] = hardware["device"]

    metrics = {}
    for name in LOSSES:
        if name not in row:
            raise LessonError(f"the run is missing its loss field ({name})")
        value = row[name]
        if value is None:
            continue
        if not number(value, 0, sys.float_info.max):
            raise LessonError(f"the run has an invalid loss ({name})")
        # SQLite normalises negative zero on a round trip.
        metrics[name] = float(value) or 0.0
    if not metrics:
        raise LessonError("the run has no measured losses to record")
    return Evidence(run_id, step, parameters, metrics, identity)


def read_selection(port, run_ids):
    """Find only the named runs in the catalogue without recovering placed weights."""
    catalogue = fetch_json(port, "/api/runs?read_only=true")
    if not isinstance(catalogue, list):
        raise LessonError("The practice lab did not return a run catalogue.")
    found = {}
    for row in catalogue:
        if not isinstance(row, dict) or not matches(RUN_ID, row.get("id")):
            raise LessonError("The practice lab returned an invalid run catalogue.")
        run_id = row["id"]
        if run_id in run_ids:
            if run_id in found:
                raise LessonError(f"Run {run_id} appeared twice. Check the practice lab.")
            try:
                found[run_id] = select_evidence(row, run_id)
            except LessonError as error:
                raise LessonError(f"Run {run_id} could not be recorded because {error}.") from None
    for run_id in run_ids:
        if run_id not in found:
            raise LessonError(f"Run {run_id} was not found in the practice lab.")
    return [found[run_id] for run_id in run_ids]


def title(source_id):
    return f"Model lab {source_id}"


def lesson_experiment(client, artifact_root):
    """Find the practice experiment by its fixed root, even when renamed or deleted."""
    from mlflow.entities import ViewType

    found = None
    token = None
    while True:
        page = client.search_experiments(view_type=ViewType.ALL, max_results=1000, page_token=token)
        for experiment in page:
            if experiment.artifact_location == artifact_root:
                if found is not None:
                    raise LessonError("Conflicting experiments use the practice artifact folder. "
                                      "Choose a new tracking folder.")
                found = experiment
            elif experiment.name == EXPERIMENT:
                raise LessonError("A conflicting experiment uses the practice name at another artifact location. "
                                  "Choose a new tracking folder.")
        if not (token := page.token):
            break

    if found is None:
        return client.create_experiment(EXPERIMENT, artifact_location=artifact_root)
    if found.lifecycle_stage != "active" or found.name != EXPERIMENT:
        raise LessonError("The practice experiment was renamed or deleted. Restore its original name and active "
                          "state in MLflow or choose a new tracking folder.")
    return found.experiment_id


def previous_records(client, experiment_id):
    """Index active, deleted and unfinished records so a damaged identity cannot silently duplicate."""
    from mlflow.entities import ViewType

    found = {}
    token = None
    while True:
        page = client.search_runs([experiment_id], run_view_type=ViewType.ALL, max_results=1000, page_token=token)
        for run in page:
            source_id = run.data.tags.get(SOURCE_TAG)
            if (not matches(RUN_ID, source_id) or not matches(DIGEST, run.data.tags.get(EVIDENCE_TAG))
                    or run.info.run_name != title(source_id) or source_id in found):
                raise LessonError("This experiment has an unrecognised run identity. Choose a new tracking folder.")
            found[source_id] = run
        if not (token := page.token):
            return found


def verify_run(client, run, evidence, artifact_root):
    """Check the actual stored values and recorded update through MLflow's client."""
    expected_tags = {**evidence.tags, "mlflow.runName": title(evidence.source_id)}
    expected_params = {name: str(value) for name, value in evidence.parameters.items()}
    if (run.info.status != "FINISHED" or run.info.lifecycle_stage != "active"
            or run.info.artifact_uri != f"{artifact_root}/{run.info.run_id}/artifacts"
            or run.data.tags != expected_tags or run.data.params != expected_params
            or run.data.metrics != evidence.metrics):
        raise LessonError(f"The MLflow record for {evidence.source_id} is incomplete or altered. "
                          "Inspect it or choose a new tracking folder.")
    for name, value in evidence.metrics.items():
        history = client.get_metric_history(run.info.run_id, name)
        if [(metric.step, metric.value) for metric in history] != [(evidence.step, value)]:
            raise LessonError(f"The saved measurement for {evidence.source_id} changed. Choose a new tracking folder.")
    return run


def write_run(client, experiment_id, evidence, artifact_root):
    """Create one run with its identity tags and mark it finished only after logging."""
    from mlflow.entities import Metric, Param

    # The identity tags are written with the RUNNING record, before either values or status can fail.
    run = client.create_run(experiment_id, run_name=title(evidence.source_id), tags=evidence.tags)
    run_id = run.info.run_id
    try:
        now = time.time_ns() // 1_000_000
        client.log_batch(
            run_id,
            params=[Param(name, str(value)) for name, value in evidence.parameters.items()],
            metrics=[Metric(name, value, now, evidence.step) for name, value in evidence.metrics.items()],
            synchronous=True,
        )
        client.set_terminated(run_id, "FINISHED")
        return verify_run(client, client.get_run(run_id), evidence, artifact_root)
    except (Exception, KeyboardInterrupt):
        # A killed process can leave RUNNING instead. Either status blocks a silent retry.
        with suppress(Exception):
            client.set_terminated(run_id, "FAILED")
        raise


def record(store, evidence):
    """Use the local MLflow client only after selecting and validating every source run."""
    environment = store.clean_environment()
    os.environ.clear()
    os.environ.update(environment)
    try:
        from mlflow import MlflowClient
    except ModuleNotFoundError:
        raise LessonError("Install the lesson's locked environment before recording. See its README.") from None

    uri = store.sqlite_uri
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    artifact_root = (store.artifacts / "practice").as_uri()
    experiment_id = lesson_experiment(client, artifact_root)

    previous = previous_records(client, experiment_id)
    completed = {}
    for item in evidence:
        if (run := previous.get(item.source_id)) is not None:
            if run.data.tags[EVIDENCE_TAG] != item.digest:
                raise LessonError(f"The evidence for {item.source_id} changed. Choose a new tracking folder.")
            completed[item.source_id] = verify_run(client, run, item, artifact_root)

    receipts = []
    for item in evidence:
        run = completed.get(item.source_id) or write_run(client, experiment_id, item, artifact_root)
        receipts.append({
            "source_run_id": item.source_id, "mlflow_run_id": run.info.run_id,
            "evidence_sha256": item.digest, "update": item.step, "parameters": len(run.data.params),
            "metrics": len(run.data.metrics),
        })
    return {"experiment_id": experiment_id, "store": str(store.folder), "runs": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=port_number, help="Port of the running practice lab.")
    parser.add_argument("--data-dir", required=True, help="Absolute path printed by the practice lab.")
    parser.add_argument("--store", required=True, help="Absolute path for this lesson's separate tracking folder.")
    parser.add_argument("--run", action="append", required=True, help="A finished practice run ID. Repeat for each run.")
    args = parser.parse_args()
    try:
        run_ids = args.run
        if (len(run_ids) > 8 or len(set(run_ids)) != len(run_ids)
                or not all(matches(RUN_ID, run_id) for run_id in run_ids)):
            raise LessonError("Choose up to eight different Model lab run IDs, each with 12 lower-case hex digits.")
        folder = absolute_folder(args.data_dir, existing=True)
        store = LocalStore(absolute_folder(args.store))
        if store.folder.is_relative_to(folder) or folder.is_relative_to(store.folder):
            raise LessonError("Choose a tracking folder separate from the practice lab's data folder.")
        check_lab(args.port, folder)
        evidence = read_selection(args.port, run_ids)
        if evidence != read_selection(args.port, run_ids):
            raise LessonError("The selected run evidence changed during export. Wait for the runs to settle.")
        check_lab(args.port, folder)
        with store.lease(initialise=True):
            result = record(store, evidence)
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except LessonError as error:
        print(error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Recording stopped. Inspect the tracking folder for any incomplete record before retrying.", file=sys.stderr)
        return 130
    except Exception:
        print("Local recording failed. Inspect the tracking folder for an incomplete record "
              "or choose a new tracking folder.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
