"""Opt-in real recorder acceptance. Run from the repository root with the server's Python."""
import argparse
import shutil
import signal
import sys
import tempfile
from pathlib import Path

from modellab.recorder.runtime import IMAGE, REPO
from modellab.recorder.worker import MODEL
from .assets import AcceptanceRuntime, OUTPOST, installed_manifest, inventory, overlay, save
from .journey import Journey, lab, replay
from .parity import need


def run():
    parser = argparse.ArgumentParser(description="Run real offline Outpost and Ollama with existing local assets. "
        "Creates a fresh private lab and preserves its evidence in a new temporary folder. No image or model pulls.")
    parser.add_argument("--ollama-image", required=True, help="Owner-selected, already installed Linux Ollama image.")
    parser.add_argument("--helper-image", required=True, help="Already prepared lab helper image ID.")
    parser.add_argument("--models", required=True, type=Path, help="Local Ollama store directory. Mounted read-only.")
    parser.add_argument("--model", required=True, help="Exact installed model name including tag.")
    args = parser.parse_args()
    need(MODEL.fullmatch(args.model) and not args.model.endswith(":cloud")
         and ".." not in args.model and "//" not in args.model, "Supply an exact installed local model tag.")
    need(IMAGE.fullmatch(args.helper_image), "Supply the prepared helper's immutable image ID.")
    models = args.models.expanduser().resolve()
    parent = Path(tempfile.gettempdir()).resolve()
    need(not any(parent.is_relative_to(p) for p in (models, REPO, REPO.parent / "outpost")),
         "The evidence location must be separate from the project and model store.")
    evidence = Path(tempfile.mkdtemp(prefix="modellab-real-recorder-", dir=parent))
    print("Private acceptance evidence:", evidence, flush=True)
    options = {"models":str(models), "ollama":args.ollama_image, "model":args.model, "helper":args.helper_image,
               "outpost":OUTPOST}
    save(evidence / "selection.json", options)
    rt = AcceptanceRuntime(evidence, options)
    endpoint = before = None
    failure = []
    journey = None
    try:
        endpoint = rt._endpoint()
        before = inventory(rt, endpoint)
        save(evidence / "before.json", before)
        need(shutil.disk_usage(parent).free > 512 * 1024 * 1024, "Need 512 MiB free for the bounded test and reserve.")
        receipt = installed_manifest(models, args.model)
        save(evidence / "installed-model.json", receipt)
        need((REPO / "web/dist/index.html").is_file() and (REPO / "e2e/node_modules/@playwright/test").exists(),
             "Build the local web app and supply the installed e2e dependencies first.")
        backend = rt._inspect(endpoint, "image", args.ollama_image)
        need(backend["Os"] == "linux" and IMAGE.fullmatch(backend["Id"]), "A local Linux Ollama image is required.")
        need("io.modellab.recorder.test" not in (backend["Config"].get("Labels") or {}),
             "A protocol fixture image cannot verify real Ollama inference.")
        rt._inspect(endpoint, "image", OUTPOST)
        base = rt._inspect(endpoint, "image", args.helper_image)
        options["ollama"] = rt.ollama_image = backend["Id"]
        save(evidence / "selection.json", options)
        with overlay(rt, endpoint, base, evidence) as image:
            try:
                rt.prepare_private(image)
                with lab(evidence, "capture") as client:
                    journey = Journey(client, rt, evidence, args.model)
                    entry = journey.conduct(expected_model=receipt["digest"])
                if entry:
                    with lab(evidence, "replay") as client:
                        replay(client, rt, evidence, entry)
            finally:
                if journey is not None:
                    failure.extend(journey.problems)
                if (rt.state / "active.json").exists():
                    rt.recover()
    except (Exception, KeyboardInterrupt) as error:
        failure.append(f"{type(error).__name__}: {error}")
    finally:
        if endpoint and before is not None:
            try:
                after = inventory(rt, endpoint)
                save(evidence / "after.json", after)
                failure.extend(f"Before/after inventory changed: {key}" for key in before if before[key] != after[key])
            except Exception as error:
                failure.append("After-state could not be verified: " + str(error))
        try:
            save(evidence / "outcome.json", {"passed":not failure, "unverified_or_failed":failure})
        except OSError as error:
            failure.append("The verdict could not be written: " + str(error))
    for item in failure:
        print(item, file=sys.stderr)
    return int(bool(failure))


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    signal.alarm(45 * 60)
    sys.exit(run())
