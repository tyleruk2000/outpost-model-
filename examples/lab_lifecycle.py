#!/usr/bin/env python3
"""Follow the built-in text sample through a real, private practice lab."""

import argparse
import http.client
import json
import math
import os
import re
import secrets
import signal
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path


DEADLINE_SECONDS = 120
STEPS = [0, 12, 24]
PROMPT = "Water"
EDITABLE_TEXT = {"corpus": "hello\nhello\nhello\nhelp help", "text": "hello heloo"}
DATASET = {"name": "Terminal practice", "sources": [{"type": "sample"}]}
ID = re.compile(r"[a-f0-9]{12}")
SHA256 = re.compile(r"[a-f0-9]{64}")


class LessonError(Exception):
    """A refusal or failure that belongs to one stage of the lesson."""


def require(condition, message):
    if not condition:
        raise LessonError(message)


def object_response(value):
    require(isinstance(value, dict), "Expected a JSON object from the lab.")
    return value


def matches(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def whole_number(value):
    return type(value) is int and value >= 0


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def lab_error(value):
    error = value.get("error") if isinstance(value, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else ""


def deadline_expired(_signum, _frame):
    raise TimeoutError("The lesson deadline elapsed.")


class LocalLab:
    def __init__(self, port):
        self.port = port
        self.deadline = time.monotonic() + DEADLINE_SECONDS

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        require(seconds > 0, "The lesson deadline elapsed.")
        return seconds

    def request(self, path, body=None, *, admission=False):
        # A direct connection uses neither proxy settings nor redirect handling.
        remaining = self.remaining()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=remaining)
        headers = {"Accept": "application/json", "Connection": "close"}
        uncertain = " Admission is uncertain. Check this practice lab for the result." if admission else ""
        method = "GET" if body is None else "POST"
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body)
        previous_handler = signal.signal(signal.SIGALRM, deadline_expired)
        try:
            # The socket timeout bounds a wait for bytes. The timer also bounds
            # a response that keeps arriving in small pieces before that timeout.
            signal.setitimer(signal.ITIMER_REAL, remaining)
            connection.request(method, path, body, headers)
            with connection.getresponse() as response:
                status = response.status
                require(not 300 <= status < 400, f"The lab returned HTTP {status}. Redirect refused.")
                raw = response.read(1024 * 1024 + 1)
        except TimeoutError as error:
            raise LessonError(f"The lesson deadline elapsed.{uncertain}") from error
        except (OSError, http.client.HTTPException) as error:
            raise LessonError(f"Could not read the lab's response ({error}).{uncertain}") from error
        except KeyboardInterrupt as error:
            raise LessonError(f"Interrupted while waiting for the lab.{uncertain}") from error
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            connection.close()

        require(len(raw) <= 1024 * 1024, f"The lab response exceeded 1 MiB.{uncertain}")
        try:
            result = json.loads(raw)
        except (ValueError, RecursionError) as error:
            raise LessonError(f"HTTP {status} returned an invalid JSON response.{uncertain}") from error
        if status != 200:
            detail = lab_error(result)
            raise LessonError(f"The lab returned HTTP {status}. {detail}{uncertain if status >= 500 else ''}".rstrip())
        return result


def file_identity(record):
    return record.st_dev, record.st_ino


class EvidenceDestination:
    """Keep writes under the same practice directory and publish a new file atomically."""

    def __init__(self, supplied_root, path):
        self.supplied_root = supplied_root.absolute()
        self.root = self.supplied_root.resolve(strict=True)
        absolute_path = path.absolute()
        # macOS can spell its temporary directory with the /var alias. Only
        # canonicalise that leading practice path, never links within the root.
        for prefix in (self.supplied_root, self.root):
            if absolute_path.is_relative_to(prefix):
                relative = absolute_path.relative_to(prefix)
                break
        else:
            raise LessonError("The evidence destination must be inside the practice data directory.")
        require(relative.parts and ".." not in relative.parts, "Choose a file inside the practice data directory.")
        self.path = self.root / relative
        self.name = relative.name
        self.parents = relative.parts[:-1]
        with self.open_parent() as (parent, identities):
            self.identities = identities
            self.require_absent(parent)

    @contextmanager
    def open_parent(self):
        require(not self.supplied_root.is_symlink() and self.supplied_root.resolve(strict=True) == self.root,
                "The practice data directory is linked or has changed.")
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        with ExitStack() as opened:
            parent = os.open(self.root, flags)
            opened.callback(os.close, parent)
            identities = [file_identity(os.fstat(parent))]
            for name in self.parents:
                parent = os.open(name, flags, dir_fd=parent)
                opened.callback(os.close, parent)
                identities.append(file_identity(os.fstat(parent)))
            yield parent, identities

    def require_absent(self, parent):
        try:
            os.stat(self.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise LessonError("The evidence destination already exists. Choose a fresh file.")

    def check(self):
        with self.open_parent() as (parent, identities):
            require(identities == self.identities, "The evidence destination directory changed during the lesson.")
            self.require_absent(parent)

    def verify_publication(self, written):
        try:
            with self.open_parent() as (_, identities):
                if identities == self.identities and file_identity(self.path.lstat()) == written:
                    return
        except (LessonError, OSError, RuntimeError):
            pass  # the intended path now fails the same checks it passed before the link
        # The destination might have been replaced by another process. POSIX
        # cannot unlink a name only if it still refers to our inode.
        raise LessonError("The evidence destination changed during publication. A file from this attempt may remain. "
                          "Inspect the practice data and destination before repeating the exercise.")

    def save(self, value, remaining):
        payload = json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
        with self.open_parent() as (parent, identities):
            require(identities == self.identities, "The evidence destination directory changed during the lesson.")
            self.require_absent(parent)
            temporary = f".lesson-{secrets.token_hex(12)}.tmp"
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as file:
                    file.write(payload)
                    file.flush()
                    written = file_identity(os.fstat(file.fileno()))
                    self.check()
                    remaining()
                    # Linking a finished file is atomic and refuses an existing name.
                    os.link(temporary, self.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
                    self.verify_publication(written)
            finally:
                os.unlink(temporary, dir_fd=parent)


def validate_dataset(dataset):
    sources = dataset.get("sources")
    require(isinstance(sources, list) and len(sources) == 1 and object_response(sources[0]).get("type") == "sample",
            "The ready dataset does not record the built-in sample as its source.")
    require(all(whole_number(dataset.get(key)) and dataset[key] > 0 for key in ("train_chars", "val_chars")),
            "The ready dataset did not report two nonempty splits.")


def validate_page(page):
    require(page.get("start") == 0 and isinstance(page.get("text"), str) and page["text"]
            and isinstance(page.get("segments"), list) and page["segments"],
            "The lab did not return a first page of text with its source locations.")


def token_ids(tokens):
    require(isinstance(tokens, list) and tokens and all(
        isinstance(token, dict) and whole_number(token.get("id")) and isinstance(token.get("text"), str)
        for token in tokens), "The lab did not return token IDs with their text.")
    return [token["id"] for token in tokens]


def validate_tokeniser_lesson(result):
    require(all(isinstance(result.get(key), list) for key in ("rounds", "merges", "source_occurrences", "final_chunks"))
            and isinstance(result.get("vocabulary"), dict), "The editable lesson did not return its fitting evidence.")
    encodings = object_response(result.get("encoding"))
    for kind in ("char", "bpe"):
        token_ids(object_response(encodings.get(kind)).get("tokens"))


def validate_comparison(comparison, run, dataset_id, tokeniser_id):
    inputs = object_response(comparison.get("inputs"))
    require(comparison.get("run_id") == run["id"] and inputs.get("dataset_id") == dataset_id
            and inputs.get("tokeniser_id") == tokeniser_id, "The comparison did not identify the fixed run inputs.")
    split_digests = object_response(inputs.get("split_ids_sha256"))
    saved_inputs = object_response(run["config"].get("input_evidence"))
    saved_splits = object_response(saved_inputs.get("splits"))
    require(matches(inputs.get("tokeniser_sha256"), SHA256)
            and inputs["tokeniser_sha256"] == saved_inputs.get("tokeniser_sha256")
            and all(matches(split_digests.get(split), SHA256)
                    and split_digests[split] == object_response(saved_splits.get(split)).get("ids_sha256")
                    for split in ("train", "val")), "The comparison's input digests do not match the saved run.")
    for step, side in ((STEPS[0], "earlier"), (STEPS[-1], "later")):
        record = object_response(comparison.get(side))
        require(type(record.get("step")) is int and record["step"] == step
                and isinstance(record.get("revision"), str) and record["revision"]
                and isinstance(record.get("evaluation"), dict), f"The comparison did not record saved step {step}.")
    prompt = object_response(comparison.get("prompt"))
    retained_ids = token_ids(prompt.get("tokens"))
    require("".join(token["text"] for token in prompt["tokens"]) == PROMPT
            and prompt.get("retained_length") == len(retained_ids) and prompt.get("dropped_prefix") == 0,
            f"The lab did not retain the complete {PROMPT!r} prompt.")
    weight = object_response(comparison.get("weight"))
    require(weight.get("row") == retained_ids[-1] and all(finite_number(weight.get(key)) for key in ("earlier", "later", "delta")),
            "The comparison did not report the selected weight.")
    return retained_ids


def loss_windows_line(comparison):
    windows = object_response(comparison.get("loss_windows"))
    matched = windows.get("matched")
    require(type(matched) is bool and "recipe" in windows and "reason" in windows,
            "The comparison did not report whether loss windows matched.")
    reason, recipe = windows["reason"], windows["recipe"]
    if matched:
        require(reason is None and isinstance(recipe, dict)
                and recipe.get("split_ids_sha256") == comparison["inputs"]["split_ids_sha256"],
                "Matched loss windows require a recipe for the recorded input splits and no mismatch reason.")
        return matched, "Matched loss windows: yes."
    require(isinstance(reason, str) and reason.strip() and recipe is None,
            "The comparison did not explain its unmatched loss windows.")
    return matched, f"Matched loss windows: no. {reason}"


def saved_measurement_lines(step, evaluation, matched):
    losses = []
    for key, split in (("train_loss", "training"), ("val_loss", "validation")):
        value = evaluation.get(key)
        require(key in evaluation and (value is None or (finite_number(value) and value >= 0)),
                f"The {split} loss at step {step} is invalid.")
        require(not matched or value is not None, f"Matched loss windows require the {split} loss at step {step}.")
        losses.append(f"{split} unavailable" if value is None else f"{split} {value:.4f}")
    sample, settings = evaluation.get("sample"), evaluation.get("sample_settings")
    require("sample" in evaluation and "sample_settings" in evaluation
            and ((sample is None and settings is None) or (isinstance(sample, str) and isinstance(settings, dict))),
            f"The saved sample at step {step} is invalid.")
    sample_text = "unavailable." if sample is None else repr(sample)
    return [f"Step {step} saved loss: {', '.join(losses)}.", f"Step {step} saved sample: {sample_text}"]


def reading_lines(comparison):
    """Use the recorded measurements verbatim, with rounded values for Terminal."""
    candidates = comparison.get("candidates")
    require(isinstance(candidates, list) and candidates and all(isinstance(piece, dict) for piece in candidates),
            "The comparison did not report next-piece chances.")
    matched, windows_line = loss_windows_line(comparison)
    lines = [windows_line]
    for side in ("earlier", "later"):
        record = comparison[side]
        step = record["step"]
        leading = [piece for piece in candidates if type(piece.get(f"{side}_rank")) is int and piece[f"{side}_rank"] == 1]
        require(len(leading) == 1, f"Expected one leading piece at step {step}.")
        piece = leading[0]
        probability = piece.get(f"{side}_prob")
        require(isinstance(piece.get("text"), str) and finite_number(probability) and 0 <= probability <= 1,
                f"The leading piece at step {step} has no valid probability.")
        lines.append(f"Step {step} leading piece: {piece['text']!r} ({probability:.2%}).")
        lines.extend(saved_measurement_lines(step, record["evaluation"], matched))
    lines.append(f"Weight change: {comparison['weight']['delta']:+.6g}.")
    return lines


class Lifecycle:
    def __init__(self, port):
        self.lab = LocalLab(port)
        self.stage = "check evidence destination"
        self.run_id = None

    def check_practice_lab(self):
        system = object_response(self.lab.request("/api/system"))
        require(system.get("network") is False, "Use a practice lab with network mode off.")
        data = system.get("data_dir")
        require(isinstance(data, str) and Path(data).is_absolute()
                and Path(data).resolve() == self.evidence.root,
                "The listener's data directory does not match --data-dir.")

    def post(self, path, body, *, admission=False):
        self.check_practice_lab()
        self.evidence.check()
        return self.lab.request(path, body, admission=admission)

    def admit(self, path, body, label, statuses):
        record = self.post(path, body, admission=True)
        require(isinstance(record, dict) and matches(record.get("id"), ID),
                "The lab did not return a valid new ID. Admission is uncertain. Check this practice lab for the result.")
        print(f"{label} ID: {record['id']}", flush=True)
        status = record.get("status")
        require(status in statuses, f"Unexpected receipt status {status!r} for ID {record['id']}. "
                "Admission is uncertain. Check this practice lab for the result.")
        return record["id"]

    def wait(self, path, saved_id, *, ready, pending, failed):
        while True:
            record = object_response(self.lab.request(path))
            require(record.get("id") == saved_id, "The lab returned a different saved ID.")
            status = record.get("status")
            if status == ready:
                return record
            if status in failed:
                detail = lab_error(record)
                raise LessonError(f"The lab reports {status}. {detail}".rstrip())
            require(status in pending, f"Unexpected status from the lab: {status!r}.")
            time.sleep(min(0.2, self.lab.remaining()))

    def run(self, data_dir, evidence_path):
        self.evidence = EvidenceDestination(data_dir, evidence_path)
        self.stage = "check practice lab"
        self.check_practice_lab()
        for catalogue, suffix in (("datasets", ""), ("tokenisers", ""), ("runs", "?read_only=true")):
            self.stage = f"check {catalogue} catalogue"
            contents = self.lab.request(f"/api/{catalogue}{suffix}")
            require(isinstance(contents, list), "Expected a catalogue list from the lab.")
            require(not contents, f"The {catalogue} catalogue is not empty. Start a newly prepared practice lab.")
        print(f"Practice data directory: {self.evidence.root}", flush=True)

        self.stage = "create sample dataset"
        dataset_id = self.admit("/api/datasets", DATASET, "Dataset", ("building", "ready", "failed"))
        dataset_path = f"/api/datasets/{dataset_id}"
        self.stage = "wait for dataset"
        dataset = self.wait(dataset_path, dataset_id, ready="ready", pending=("building",), failed=("failed",))
        validate_dataset(dataset)
        print(f"Dataset ready: {dataset['train_chars']} training characters, {dataset['val_chars']} validation characters.", flush=True)
        split_pages = {}
        for split in ("train", "val"):
            self.stage = f"read {split} split with source locations"
            page = object_response(self.lab.request(f"{dataset_path}/data?split={split}&with_origin=true"))
            validate_page(page)
            split_pages[split] = page
        self.stage = "read dataset preparation"
        pipeline = object_response(self.lab.request(f"{dataset_path}/pipeline"))
        stages = pipeline.get("stages")
        require(pipeline.get("dataset_id") == dataset_id and matches(dataset.get("fingerprint"), SHA256)
                and pipeline.get("fingerprint") == dataset["fingerprint"] and isinstance(stages, list)
                and all(isinstance(stage, dict) and isinstance(stage.get("stage"), str) for stage in stages)
                and {stage["stage"] for stage in stages} >= {"sources", "cleaning", "records"},
                "The lab did not return preparation evidence for this dataset.")

        self.stage = "run editable tokeniser lesson"
        editable = object_response(self.post("/api/tokenisers/lesson", EDITABLE_TEXT))
        validate_tokeniser_lesson(editable)
        require(self.lab.request("/api/tokenisers") == [], "The saved tokeniser catalogue changed during the editable lesson.")
        print(f"Editable tokeniser lesson: {len(editable['merges'])} recorded merges, no saved tokeniser.", flush=True)

        self.stage = "fit saved Character tokeniser"
        tokeniser_id = self.admit("/api/tokenisers", {"dataset_id": dataset_id, "type": "char"},
                                  "Tokeniser", ("training", "ready", "failed"))
        self.stage = "wait for saved Character tokeniser"
        tokeniser = self.wait(f"/api/tokenisers/{tokeniser_id}", tokeniser_id, ready="ready",
                              pending=("training",), failed=("failed",))
        require(tokeniser.get("dataset_id") == dataset_id and tokeniser.get("type") == "char"
                and whole_number(tokeniser.get("vocab_size")) and tokeniser["vocab_size"] > 0,
                "The lab did not return a ready Character tokeniser for this dataset.")
        print(f"Saved Character tokeniser ready: {tokeniser['vocab_size']} vocabulary entries.", flush=True)

        self.stage = "admit training run"
        self.run_id = self.admit("/api/training-lesson/runs", {"dataset_id": dataset_id, "tokeniser_id": tokeniser_id},
                                 "Run", ("queued", "running", "finished", "failed", "paused", "stopped", "interrupted"))
        run_path = f"/api/runs/{self.run_id}"
        self.stage = "wait for training"
        run = self.wait(run_path, self.run_id, ready="finished", pending=("queued", "running"),
                        failed=("failed", "paused", "stopped", "interrupted"))
        config = object_response(run.get("config"))
        require(run.get("kind") == "gpt" and config.get("dataset_id") == dataset_id
                and config.get("tokeniser_id") == tokeniser_id
                and all(type(run.get(key)) is int and run[key] == STEPS[-1] for key in ("step", "total_steps")),
                "The finished run does not match this 24-update lesson and its fixed inputs.")
        self.stage = "check saved checkpoints"
        checkpoints = run.get("checkpoints")
        require(isinstance(checkpoints, list) and all(whole_number(step) for step in checkpoints),
                "The lab did not return full checkpoint steps.")
        missing = [step for step in STEPS if step not in checkpoints]
        require(not missing, f"Missing full checkpoint steps {missing}. The lab reported {checkpoints}.")
        print(f"Full checkpoints: {', '.join(map(str, STEPS))}", flush=True)

        self.stage = "compare saved checkpoints"
        comparison = object_response(self.post(f"{run_path}/training-lesson", {
            "earlier_step": STEPS[0], "later_step": STEPS[-1], "text": PROMPT,
        }))
        retained_ids = validate_comparison(comparison, run, dataset_id, tokeniser_id)
        lines = reading_lines(comparison)
        self.stage = "save evidence destination"
        self.evidence.save({
            "dataset_id": dataset_id, "tokeniser_id": tokeniser_id, "run_id": self.run_id,
            "steps": STEPS, "prompt": PROMPT, "retained_ids": retained_ids, "input_identity": comparison["inputs"],
            "dataset": {"ready": dataset, "split_pages": split_pages, "pipeline": pipeline},
            "tokeniser": tokeniser, "tokeniser_lesson": {"request": EDITABLE_TEXT, "result": editable},
            "comparison": comparison,
        }, self.lab.remaining)
        print(f"Comparison: steps {STEPS[0]} and {STEPS[-1]} on {PROMPT!r}, retained IDs {retained_ids}.")
        for line in lines:
            print(line)
        print(f"Evidence: {self.evidence.path}")
        print("The numerical results belong to this run. See One training step in Guides to read the comparison.")


def port_number(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 5 or not 1 <= int(value) <= 65535:
        raise argparse.ArgumentTypeError("use a port number from 1 to 65535")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=port_number, required=True, help="port of the private lab on 127.0.0.1")
    parser.add_argument("--data-dir", type=Path, required=True, help="existing private practice data directory")
    parser.add_argument("--evidence", type=Path, required=True, help="new JSON file inside the practice data directory")
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("this terminal lesson uses a macOS or Linux practice lab")
    lifecycle = Lifecycle(args.port)
    try:
        lifecycle.run(args.data_dir, args.evidence)
    except (LessonError, OSError, ValueError, KeyboardInterrupt) as error:
        known_run = f" (run {lifecycle.run_id})" if lifecycle.run_id else ""
        detail = "Interrupted." if isinstance(error, KeyboardInterrupt) else str(error)
        print(f"Could not {lifecycle.stage}{known_run}. {detail}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
