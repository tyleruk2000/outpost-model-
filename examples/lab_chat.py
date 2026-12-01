#!/usr/bin/env python3
"""Compare two real Chat replies from a saved checkpoint in a local practice lab."""

import argparse
import http.client
import json
import math
import os
import re
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from lab_lifecycle import (
    EvidenceDestination, ID, LessonError, SHA256, deadline_expired, finite_number, lab_error,
    matches, object_response, port_number, require, whole_number,
)

DEADLINE_SECONDS = 120
STREAM_SECONDS = 40
JSON_SECONDS = 10
PUBLICATION_SECONDS = 5
MAX_RESPONSE_BYTES = 1024 * 1024
MESSAGE_LIMIT = 160
TOKEN_BUDGET = 24
MAX_TRACE_IDS = 1024
RECORDED_SETTINGS = ("run_id", "step", "seed", "temperature", "top_k", "max_new_tokens", "use_cache")
COMPARABLE_REVISION = re.compile(r"[a-f0-9]{64}", re.IGNORECASE | re.ASCII)


class RequestRefused(LessonError):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def compact(text, limit=240):
    return "".join(char if char.isprintable() else " " for char in text[:limit]).strip()


def json_number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def json_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON field")
        result[key] = value
    return result


def decode_object(raw, label):
    try:
        value = json.loads(raw.decode("utf-8"), parse_float=json_number, parse_constant=json_number,
                           object_pairs_hook=json_fields)
    except (ValueError, RecursionError) as error:
        raise LessonError(f"{label} returned invalid JSON.") from error
    return object_response(value)


def read_json(response):
    raw = response.read(MAX_RESPONSE_BYTES + 1)
    require(len(raw) <= MAX_RESPONSE_BYTES, "The lab response exceeded 1 MiB.")
    return decode_object(raw, f"HTTP {response.status}")


class LocalChat:
    def __init__(self, port, destination):
        self.port = port
        self.destination = destination
        self.deadline = time.monotonic() + DEADLINE_SECONDS

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        require(seconds > 0, "The experiment deadline elapsed.")
        return seconds

    @contextmanager
    def response(self, path, body=None, *, stream=False, publishing=False):
        reserve = 0 if publishing else PUBLICATION_SECONDS
        seconds = min(self.remaining() - reserve, STREAM_SECONDS if stream else JSON_SECONDS)
        require(seconds > 0, "The experiment reached its deadline for requests.")
        # A direct numeric loopback connection uses neither proxy settings nor redirects.
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=seconds)
        headers = {"Accept": "text/event-stream" if stream else "application/json", "Connection": "close"}
        method = "GET" if body is None else "POST"
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body)
        previous_handler = signal.signal(signal.SIGALRM, deadline_expired)
        try:
            # The alarm also stops a response that trickles bytes within the socket timeout.
            signal.setitimer(signal.ITIMER_REAL, seconds)
            connection.request(method, path, body, headers)
            with connection.getresponse() as response:
                if 300 <= response.status < 400:
                    raise RequestRefused(f"The lab returned HTTP {response.status}. Redirect refused.")
                if response.status != 200:
                    self.raise_refusal(response)
                yield response
        except TimeoutError as error:
            raise LessonError("The lab request reached its deadline.") from error
        except (OSError, http.client.HTTPException) as error:
            raise LessonError(f"Could not read the lab response ({compact(str(error))}).") from error
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            connection.close()

    @staticmethod
    def raise_refusal(response):
        prefix = f"The lab returned HTTP {response.status}."
        try:
            payload = read_json(response)
        except LessonError as error:
            raise RequestRefused(f"{prefix} {error}") from error
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if code == "private_training_data":
            raise RequestRefused("This run was trained on private data. Use the public sample lesson run.", code)
        raise RequestRefused(f"{prefix} {compact(lab_error(payload))}".rstrip(), code)

    def check_practice_lab(self, *, publishing=False):
        self.destination.check()
        with self.response("/api/system", publishing=publishing) as response:
            system = read_json(response)
        require(system.get("network") is False, "Use a practice lab with network mode off.")
        data = system.get("data_dir")
        require(isinstance(data, str) and Path(data).is_absolute()
                and Path(data).resolve() == self.destination.root,
                "The listener's data directory does not match --data-dir.")


def stream_events(response):
    content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
    require(content_type == "text/event-stream", "Chat returned an unexpected response type.")
    # The Chat route emits one UTF-8 JSON object per 'data: ' line, followed by a blank line.
    pending = bytearray()
    received = frames = 0
    while chunk := response.read1(min(8192, MAX_RESPONSE_BYTES + 1 - received)):
        received += len(chunk)
        require(received <= MAX_RESPONSE_BYTES, "The Chat stream exceeded 1 MiB.")
        pending.extend(chunk)
        while (end := pending.find(b"\n\n")) != -1:
            frame, pending = bytes(pending[:end]), pending[end + 2:]
            frames += 1
            require(frames <= TOKEN_BUDGET + 2, "The Chat stream exceeded its frame limit.")
            require(frame.startswith(b"data: ") and b"\n" not in frame, "Chat returned an invalid event frame.")
            yield decode_object(frame[6:], "A Chat event")
    require(not pending, "The reply ended in an incomplete frame.")


def is_token(value):
    return isinstance(value, dict) and whole_number(value.get("id")) and isinstance(value.get("text"), str)


def is_probability(value):
    return finite_number(value) and 0 <= value <= 1


def token_ids(value):
    return isinstance(value, list) and all(whole_number(token_id) for token_id in value)


def validate_step(event, index):
    require(whole_number(event.get("index")) and event["index"] == index < TOKEN_BUDGET and is_token(event.get("token")),
            "Chat returned an invalid decision event.")
    candidates = event.get("candidates")
    require(isinstance(candidates, list) and candidates and all(
        is_token(candidate) and finite_number(candidate.get("logit")) and is_probability(candidate.get("prob"))
        for candidate in candidates
    ), "Chat returned invalid candidates.")


def validate_final(event, pieces):
    require(isinstance(event.get("text"), str) and token_ids(event.get("ids"))
            and event.get("stop_reason") in ("newline", "token_limit"),
            "Chat returned an invalid final event.")
    # The final event excludes the piece containing the newline.
    ended_line = bool(pieces) and "\n" in pieces[-1]["text"]
    require((event["stop_reason"] == "newline") == ended_line,
            "The final event's stop reason does not match the recorded newline.")
    expected_ids = [piece["id"] for piece in (pieces[:-1] if ended_line else pieces)]
    require(event["ids"] == expected_ids and (ended_line or len(pieces) == TOKEN_BUDGET),
            "The final event does not match the recorded pieces.")


def read_reply(lab, request):
    events, pieces = [], []
    prompt, first, final, error = {}, None, None, None
    try:
        with lab.response("/api/chat", request, stream=True) as response:
            for event in stream_events(response):
                events.append(event)
                if "error" in event:
                    raise LessonError(compact(lab_error(event)) or "Chat sent a stream error.")
                if len(events) == 1:
                    require(isinstance(event.get("prompt"), str), "Chat did not start with a prompt event.")
                    prompt = event
                elif event.get("done") is True:
                    validate_final(event, pieces)
                    final = event
                    break
                else:
                    require(not pieces or "\n" not in pieces[-1]["text"], "Chat returned another decision after a newline.")
                    validate_step(event, len(pieces))
                    pieces.append(event["token"])
                    if first is None:
                        first = event
            else:
                raise LessonError("The reply ended before the final event.")
    except RequestRefused:
        raise
    except LessonError as failure:
        error = str(failure)
    return reply_evidence(request, events, pieces, prompt, first, final, error)


def reply_evidence(request, events, pieces, prompt, first, final, error):
    generation = prompt.get("generation")
    window = prompt.get("window")
    ids = prompt.get("ids")
    if not (whole_number(window) and window > 0 and isinstance(prompt.get("segments"), list)
            and whole_number(prompt.get("total")) and whole_number(prompt.get("dropped"))):
        window = None
    retained = None
    if (window and token_ids(ids) and ids and prompt["total"] == len(ids)
            and prompt["dropped"] == max(0, len(ids) - window)):
        # decisionWindow at index 0 uses exactly the end of the recorded prompt.
        retained = ids[-window:]
    decision = None
    if first is not None:
        draw = first.get("sampling_evidence")
        draw = draw if isinstance(draw, dict) else {}
        decision = {"selected": first["token"], "candidates": first["candidates"]}
        for field, key in (("selected_base_prob", "base_prob"), ("selected_adjusted_prob", "prob")):
            probability = draw.get(key)
            decision[field] = probability if is_probability(probability) else None
    final = final or {}
    return {
        "request": request, "status": "incomplete" if error else "complete", "error": error,
        "events": events, "generated_pieces": pieces, "text": final.get("text"), "reply_ids": final.get("ids"),
        "stop_reason": final.get("stop_reason"), "context_window": window, "initial_retained_ids": retained,
        "revision": generation.get("revision") if isinstance(generation, dict) else None, "first_decision": decision,
    }


def same_setting(actual, expected):
    # JSON numbers share a type in the browser. Booleans must still match booleans.
    if type(expected) in (float, int):
        return finite_number(actual) and actual == expected
    return type(actual) is type(expected) and actual == expected


def compare(arms):
    if any(arm["first_decision"] is None for arm in arms):
        return "missing_evidence"

    missing = False
    for arm in arms:
        generation = arm["events"][0].get("generation")
        generation = generation if isinstance(generation, dict) else {}
        for key in RECORDED_SETTINGS:
            if key not in generation:
                missing = True
            elif not same_setting(generation[key], arm["request"][key]):
                return "different_conditions"
        forced = generation.get("forced")
        if isinstance(forced, dict) and forced:
            return "different_conditions"
        if not isinstance(forced, dict):
            missing = True
        draw = arm["events"][1].get("sampling_evidence")
        if isinstance(draw, dict) and draw.get("forced") is True:
            return "different_conditions"

    for field in ("revision", "context_window", "initial_retained_ids"):
        left, right = (arm[field] for arm in arms)
        available = (matches(left, COMPARABLE_REVISION) and matches(right, COMPARABLE_REVISION)
                     if field == "revision" else bool(left and right))
        if not available:
            missing = True
        elif left != right:
            return "different_conditions"
    return "missing_evidence" if missing else "verified"


def reconstruct(lab, arm):
    prompt = arm["events"][0]["generation"]
    ids = arm["initial_retained_ids"]
    # Use the recorded identity and the first decision's input. The inspector
    # checks whether that same checkpoint can still supply the calculation.
    request = {"run_id": prompt["run_id"], "step": prompt["step"], "revision": prompt["revision"], "ids": ids}
    if not matches(request["revision"], SHA256) or len(ids) > MAX_TRACE_IDS:
        return {"status": "unavailable", "error": "The recorded revision or decision window cannot be sent to the inspector."}
    lab.check_practice_lab()
    try:
        with lab.response("/api/chat/inspect-token", request) as response:
            trace = read_json(response)
        tokens, steps, position = trace.get("tokens"), trace.get("steps"), trace.get("position")
        require(isinstance(tokens, list) and all(is_token(token) for token in tokens)
                and [token["id"] for token in tokens] == ids and whole_number(position) and position == len(ids) - 1
                and isinstance(steps, list) and steps and all(isinstance(stage, dict) and isinstance(stage.get("id"), str)
                                                              for stage in steps)
                and trace.get("truncated") is False,
                "The inspector did not return a trace for the recorded decision window.")
    except LessonError as error:
        stale = isinstance(error, RequestRefused) and error.code == "chat_checkpoint_changed"
        return {"status": "stale" if stale else "unavailable", "request": request, "error": str(error)}
    return {"status": "reconstructed", "request": request, "result": trace}


def experiment(lab, args):
    fixed = {"run_id": args.run, "step": args.step, "messages": [{"role": "you", "text": args.message}],
             "seed": 0, "top_k": None, "max_new_tokens": TOKEN_BUDGET, "inspect_reply": True, "use_cache": True}
    arms = []
    for temperature in (0, float(args.temperature)):
        request = {**fixed, "temperature": temperature}
        lab.check_practice_lab()
        try:
            arm = read_reply(lab, request)
        except RequestRefused as error:
            if not any(arm["events"] for arm in arms):
                raise
            arm = reply_evidence(request, [], [], {}, None, None, str(error))
        arms.append(arm)
    comparison = compare(arms)
    streams_complete = all(arm["status"] == "complete" for arm in arms)
    for arm in arms:
        if comparison == "verified" and streams_complete:
            arm["reconstruction"] = reconstruct(lab, arm)
        else:
            reason = "A reply stream is incomplete." if not streams_complete else "The first decisions could not be matched."
            arm["reconstruction"] = {"status": "skipped", "error": reason}
    complete = streams_complete and all(arm["reconstruction"]["status"] == "reconstructed" for arm in arms)
    evidence = {"schema_version": 1, "data_dir": str(lab.destination.root), "arms": arms,
                "status": "complete" if complete else "incomplete", "comparison": comparison}
    lab.check_practice_lab(publishing=True)
    lab.destination.save(evidence, lab.remaining)
    return evidence


def print_receipts(evidence, destination):
    for arm in evidence["arms"]:
        temperature = arm["request"]["temperature"]
        print(f"Temperature {temperature:g} · reply {arm['status']} · {len(arm['generated_pieces'])} recorded pieces")
        if arm["stop_reason"]:
            print(f"  Stop reason {arm['stop_reason']}")
        if arm["error"]:
            print(f"  {compact(arm['error'])}")
        decision = arm["first_decision"]
        if decision:
            token = decision["selected"]
            print(f"  First piece {token['text'][:40]!r} (ID {token['id']})")
            for label, field in (("Before settings", "selected_base_prob"), ("After settings", "selected_adjusted_prob")):
                probability = decision[field]
                if probability is not None:
                    print(f"  {label} {probability:.4g}")
        trace = arm["reconstruction"]
        print(f"  Internal calculation {trace['status']}")
        if trace.get("error"):
            print(f"  {compact(trace['error'])}")
    print(f"First-decision comparison {evidence['comparison']}")
    print(f"Evidence saved to {destination}")


def run_id(value):
    if not matches(value, ID):
        raise argparse.ArgumentTypeError("use the twelve-character ID of the saved run")
    return value


def step_number(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 19 or int(value) >= 2**63:
        raise argparse.ArgumentTypeError("use a non-negative whole saved step number")
    return int(value)


def message_text(value):
    if not value.strip() or len(value) > MESSAGE_LIMIT:
        raise argparse.ArgumentTypeError(f"write a non-blank message of at most {MESSAGE_LIMIT} characters")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=port_number, required=True, help="port of the practice lab on 127.0.0.1")
    parser.add_argument("--data-dir", type=Path, required=True, help="existing practice data directory")
    parser.add_argument("--run", type=run_id, required=True, help="saved public run ID")
    parser.add_argument("--step", type=step_number, required=True, help="explicit saved step number")
    parser.add_argument("--message", type=message_text, required=True, help="message to use in both replies")
    parser.add_argument("--temperature", choices=("0.5", "1", "1.5"), required=True, help="temperature of the second reply")
    parser.add_argument("--evidence", type=Path, required=True, help="new JSON file inside the practice data directory")
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("this terminal lesson uses a macOS or Linux practice lab")

    stage = "check evidence destination"
    try:
        destination = EvidenceDestination(args.data_dir, args.evidence)
        stage = "run the Chat experiment"
        evidence = experiment(LocalChat(args.port, destination), args)
    except (LessonError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as error:
        detail = "Interrupted." if isinstance(error, KeyboardInterrupt) else compact(str(error))
        print(f"Could not {stage}. {detail}", file=sys.stderr)
        return 1
    print_receipts(evidence, destination.path)
    if evidence["status"] == "incomplete":
        print("The Chat experiment is incomplete. Read the recorded evidence for details.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
