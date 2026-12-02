"""Prepare, search and compare document answers through a running local Model lab."""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


API = "/api/knowledge"
MAX_NOTES_BYTES = 512 * 1024
MAX_REPLY_BYTES = 64 * 1024**2


class LessonError(Exception):
    """A failure the learner can act on."""


class NoRedirect(HTTPRedirectHandler):
    """Keep the connection on the chosen loopback address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _local_base(value):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/?", value)
    if not match or int(match[1]) > 65535:
        raise argparse.ArgumentTypeError("use the root http://127.0.0.1:PORT of your local lab")
    return value.rstrip("/")


def _identifier(length):
    def parse(value):
        if not re.fullmatch(rf"[a-f0-9]{{{length}}}", value):
            raise argparse.ArgumentTypeError(f"use the {length}-digit identifier shown by the lab")
        return value
    return parse


def _error_message(error, fallback):
    if not isinstance(error, dict):
        return fallback
    return " ".join(str(error[key]) for key in ("message", "hint") if error.get(key)) or fallback


class LocalLab:
    """Use only the selected local app and save all experiment state through its API."""

    def __init__(self, base):
        self.base = base
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, body=None, *, method=None, timeout=185):
        """Send one JSON request or read one bounded JSON reply."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(self.base + path, data, {"Content-Type": "application/json"}, method=method)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                raw = response.read(MAX_REPLY_BYTES + 1)
        except HTTPError as error:
            with error:
                try:
                    detail = json.loads(error.read(16 * 1024)).get("error")
                except (ValueError, AttributeError):
                    detail = None
            raise LessonError(_error_message(detail, f"{path} returned HTTP {error.code}.")) from None
        except (URLError, TimeoutError):
            raise LessonError(f"Could not complete a request to {self.base}. Check that the local lab is running.") from None
        if len(raw) > MAX_REPLY_BYTES:
            raise LessonError("The lab returned more than 64 MiB of evidence.")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise LessonError("Expected a JSON object from the local lab.")
        return result

    def _wait(self, path, result, field, active):
        deadline = time.monotonic() + 190
        while result[field] in active:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LessonError(f"The wait expired. Check {path} in the running lab.")
            time.sleep(min(0.15, remaining))
            result = self.request(path, timeout=max(0.1, deadline - time.monotonic()))
        return result

    def run_work(self, action, collection, body):
        """Admit work, poll its status, then fetch the saved result."""
        job = self.request(f"{API}/{action}", body)
        path = f"{API}/work/{job['id']}"
        try:
            job = self._wait(path, job, "state", {"running", "stopping"})
        except KeyboardInterrupt:
            try:
                self.request(path, method="DELETE", timeout=2)
            except LessonError:
                print(f"Check work {job['id']} in the lab.", file=sys.stderr)
            raise
        if job["result_id"] and (job["state"] == "complete" or collection == "comparisons"):
            return self.request(f"{API}/{collection}/{job['result_id']}")
        raise LessonError(_error_message(job["error"], f"Work {job['id']} ended in state {job['state']}."))

    def import_notes(self, paths):
        """Copy explicitly named small UTF-8 notes into one private lab dataset."""
        remaining = MAX_NOTES_BYTES
        sources = []
        for path in paths:
            with path.open("rb") as file:
                raw = file.read(remaining + 1)
            if not raw or len(raw) > remaining:
                raise LessonError("Choose non-empty UTF-8 notes totalling at most 512 KiB.")
            remaining -= len(raw)
            sources.append({"type": "text", "title": path.name, "text": raw.decode("utf-8")})
        dataset = self.request("/api/datasets", {"name": " + ".join(path.name for path in paths),
                                                 "sources": sources, "private": True})
        path = f"/api/datasets/{dataset['id']}"
        dataset = self._wait(path, dataset, "status", {"building"})
        if dataset["status"] != "ready":
            raise LessonError(f"Dataset {dataset['id']} could not be prepared. Open it in the lab for details.")
        return dataset["id"]


def _prepare(lab, args):
    dataset = lab.import_notes(args.notes) if args.notes else args.dataset
    body = {"dataset_id": dataset, "recipe": {"size": args.chunk_size, "overlap": args.overlap},
            "confirm_private": args.confirm_private}
    preview = lab.request(f"{API}/preview", body)
    return lab.run_work("prepare", "snapshots", {**body, "expected_digest": preview["digest"]})


def _search(lab, args):
    retrieval = {"kind": "base_minilm" if args.base_minilm else "bm25"}
    if args.encoder_run:
        retrieval = {"kind": "scratch_encoder", "run_id": args.encoder_run, "step": args.encoder_step}
        pin = lab.request(f"{API}/models/pin", {**retrieval, "confirm_private": args.confirm_private})
        retrieval["expected_revision"] = pin["revision"]
    receipt = lab.run_work("search", "searches", {"snapshot_id": args.snapshot, "question": args.question,
                           "retrieval": retrieval, "top_k": args.top_k,
                           "confirm_private": args.confirm_private})
    snapshot = lab.request(f"{API}/snapshots/{args.snapshot}")
    chunks = {item["id"]: item for item in snapshot["chunks"]}
    ranks = {item["chunk_id"]: item for item in receipt["candidates"]}
    # Add the selected text for reading alongside the unchanged API receipt fields.
    return {**receipt, "passages": [
        {**chunks[item], "rank": ranks[item]["rank"], "score": ranks[item]["score"]}
        for item in receipt["selected_chunk_ids"]
    ]}


def _answer(lab, args):
    receipt = lab.request(f"{API}/searches/{args.search}")
    if args.model_only:
        selected = []
    else:
        selected = args.passage or receipt["selected_chunk_ids"]
        if not selected:
            raise LessonError("This search found no matching passages. Review its evidence or use --model-only.")
    if args.native_run:
        model = {"kind": "native", "run_id": args.native_run, "step": args.step}
        pin = lab.request(f"{API}/models/pin", {**model, "confirm_private": args.confirm_private})
        model["expected_revision"] = pin["revision"]
    else:
        model = {"kind": "ollama", "model": args.ollama_tag, "digest": args.ollama_digest}
    body = {"search_id": args.search, "selected_chunk_ids": selected, "model": model,
            "generation": {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
                           "top_k": args.sampling_top_k, "seed": args.seed, "num_ctx": args.num_ctx},
            "window_policy": args.window_policy, "mode": "model_only" if args.model_only else "with_without",
            "confirm_private": args.confirm_private}
    if args.command == "preview":
        return lab.request(f"{API}/prompt-preview", body)
    return lab.run_work("compare", "comparisons", {**body, "expected_prompt_digest": args.expected_prompt_digest})


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8321",
                        type=_local_base, help="loopback address of your lab (default http://127.0.0.1:8321)")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="preview and save a snapshot")
    sources = prepare.add_mutually_exclusive_group(required=True)
    sources.add_argument("--dataset", type=_identifier(12), help="reuse a ready saved dataset ID")
    sources.add_argument("--notes", action="append", type=Path,
                         help="import a local UTF-8 file into a private dataset, repeat for more files")
    prepare.add_argument("--chunk-size", type=int, default=600, help="maximum characters per passage (default 600)")
    prepare.add_argument("--overlap", type=int, default=80, help="characters shared by neighbouring passages (default 80)")
    search = commands.add_parser("search", help="rank passages with words, a saved encoder or local MiniLM")
    search.add_argument("--snapshot", required=True, type=_identifier(32))
    search.add_argument("--question", required=True, help="question to save and reuse for the model")
    search.add_argument("--top-k", type=int, default=3, help="number of ranked passages to select (default 3)")
    method = search.add_mutually_exclusive_group()
    method.add_argument("--encoder-run", type=_identifier(12), help="use a saved scratch encoder instead of BM25")
    method.add_argument("--base-minilm", action="store_true", help="use the verified local base MiniLM files")
    search.add_argument("--encoder-step", type=int, help="exact saved step for --encoder-run")
    preview = commands.add_parser("preview", help="display exact model input without generating")
    compare = commands.add_parser("compare", help="generate using an exact prompt that you reviewed")
    compare.add_argument("--expected-prompt-digest", required=True, type=_identifier(64))
    show = commands.add_parser("show", help="read a saved comparison without regenerating")
    show.add_argument("--comparison", required=True, type=_identifier(32))
    commands.add_parser("connect", help="list eligible models in the operator-configured local Ollama daemon")
    patterns = commands.add_parser("practice", help="open or reproduce the fixed public RAG lesson")
    operation = patterns.add_subparsers(dest="practice_action", required=True)
    operation.add_parser("recorded", help="read the actual verified example")
    operation.add_parser("search", help="find passages for one frozen case").add_argument("case")
    for name in ("preview", "answer", "saved"):
        operation.add_parser(name).add_argument("receipt", type=_identifier(32))
    operation.choices["answer"].add_argument("expected_prompt_digest", type=_identifier(64))
    for command in (prepare, search, preview, compare, show):
        command.add_argument("--confirm-private", action="store_true",
                             help="acknowledge use or terminal display of private copies")
    for command in (preview, compare):
        command.add_argument("--search", required=True, type=_identifier(32))
        models = command.add_mutually_exclusive_group(required=True)
        models.add_argument("--native-run", type=_identifier(12))
        models.add_argument("--ollama-tag")
        command.add_argument("--step", type=int, help="exact saved step for --native-run")
        command.add_argument("--ollama-digest", help="installed digest from the explicit connect command")
        command.add_argument("--passage", action="append", type=_identifier(32),
                             help="passage ID from the saved ranking, repeat in the order to compare")
        command.add_argument("--model-only", action="store_true", help="ask only the arm without passages")
        command.add_argument("--max-new-tokens", type=int, help="answer allowance, otherwise use the lab default")
        command.add_argument("--temperature", type=float, default=0.0)
        command.add_argument("--sampling-top-k", type=int, help="limit output candidates, separate from search top-k")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--num-ctx", type=int, default=4096, help="configured Ollama context (default 4096)")
        command.add_argument("--window-policy", choices=("require_fit", "take_suffix"), default="require_fit",
                             help="native context policy (default require_fit)")
    return parser


def _practice(lab, args):
    root = f"{API}/practice"
    action = args.practice_action
    if action == "recorded":
        return lab.request(f"{root}/example")
    if action == "search":
        return lab.request(f"{root}/search", {"case_id": args.case})
    if action == "saved":
        return lab.request(f"{root}/saved/{args.receipt}")
    body = {"search_id": args.receipt}
    if action == "answer":
        body["expected_prompt_digest"] = args.expected_prompt_digest
    return lab.request(f"{root}/{action}", body)


def main():
    """Run one explicit action and print its JSON evidence."""
    parser = _parser()
    args = parser.parse_args()
    if args.command == "prepare" and args.notes and not args.confirm_private:
        parser.error("--notes imports a private copy. Review the files and pass --confirm-private.")
    if args.command == "show" and not args.confirm_private:
        parser.error("Saved comparisons are private. Pass --confirm-private to print one.")
    if args.command == "search" and bool(args.encoder_run) != (args.encoder_step is not None):
        parser.error("--encoder-run and --encoder-step are used together.")
    if args.command in {"preview", "compare"}:
        if args.native_run and (args.step is None or args.step < 0 or args.ollama_digest):
            parser.error("--native-run requires a non-negative --step.")
        if args.ollama_tag and (not args.ollama_digest or args.step is not None):
            parser.error("--ollama-tag requires --ollama-digest from connect.")
        if args.model_only and args.passage:
            parser.error("--model-only uses no --passage selections.")
    lab = LocalLab(args.base_url)
    try:
        if args.command == "practice":
            result = _practice(lab, args)
        elif args.command == "prepare":
            result = _prepare(lab, args)
        elif args.command == "search":
            result = _search(lab, args)
        elif args.command in {"preview", "compare"}:
            result = _answer(lab, args)
        elif args.command == "show":
            result = lab.request(f"{API}/comparisons/{args.comparison}")
        else:
            result = lab.request(f"{API}/ollama/connect", {})
        print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        print("Stopped waiting for the lab.", file=sys.stderr)
        return 130
    except (LessonError, OSError, ValueError, KeyError) as error:
        print(f"Could not {args.command}. {error}", file=sys.stderr)
        return 1
    return 1 if args.command == "compare" and result["state"] != "complete" else 0


if __name__ == "__main__":
    sys.exit(main())
