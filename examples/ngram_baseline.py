"""Count transitions, reopen a saved model and repeat the lab's next-token measurements."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from modellab.datasets.input_evidence import capture_evidence
from modellab.datasets.provenance import private_training_warning
from modellab.datasets.sources import TextSource
from modellab.datasets.store import create_dataset, load_split
from modellab.errors import LabError
from modellab.events import EventBus
from modellab.ngram.core import continuation, fit_counts
from modellab.ngram.evaluation import evaluate_baseline, score_targets
from modellab.ngram.store import SavedBaseline, load_artifact, save_artifact
from modellab.tokenisers.store import create_tokeniser, read_ready_tokeniser


def worked_fit(directory, order, alpha):
    """Make a real miniature dataset and use only its training IDs to fill the rows."""
    # 27 alternating training letters, followed by the three held-back letters baa.
    source = TextSource(type="text", title="Alternating letters", text="ab" * 13 + "a" + "baa")
    dataset = create_dataset(directory, name="Alternating letters", sources=[source])
    info = create_tokeniser(directory, EventBus(), dataset.id, "char", None)
    ready = read_ready_tokeniser(directory, info.id)
    train = ready.tokeniser.encode(load_split(directory, dataset.id, "train"))
    held_back = ready.tokeniser.encode(load_split(directory, dataset.id, "val"))

    started = perf_counter()
    model = fit_counts([train], order=order, alpha=alpha, vocab_size=ready.tokeniser.vocab_size)
    duration = perf_counter() - started
    evidence = capture_evidence(directory, {"dataset_id": dataset.id, "tokeniser_id": info.id},
                                ready.raw, train, held_back)
    metadata = {"id": uuid4().hex, "dataset_name": dataset.name, "dataset_private": dataset.private,
                "token_location_id": "local", "fit_seconds": duration}
    path = directory / "worked-model.json"
    save_artifact(path, SavedBaseline(model, ready.raw, metadata, evidence, ready.tokeniser))
    return load_artifact(path), held_back


def run(args, directory):
    if args.model:
        saved = load_artifact(args.model)
        held_back = None
    else:
        saved, held_back = worked_fit(directory, args.order, args.alpha)

    ids = args.prompt_ids if args.prompt_ids is not None else saved.tokeniser.encode("ab")
    candidate = args.candidate if args.candidate is not None else saved.tokeniser.encode("a")[0]
    if args.draws and not args.confirm_private:
        warning = private_training_warning({"trained_on": saved.metadata})
        if warning:
            raise ValueError(f"{warning['message']} Pass --confirm-private to generate, or --draws 0 to inspect.")
    result = {"model_id": saved.metadata["id"], "order": saved.model.order, "alpha": saved.model.alpha,
              "prompt_ids": ids, "inspection": saved.model.inspect(ids, candidate)}
    if held_back is not None:
        # aa never occurred in the worked training sequence. A trigram retains both a tokens.
        result["unseen"] = saved.model.inspect([0] if saved.model.order == 2 else [1, 1], candidate)
        result["evaluation"] = score_targets(saved.model, held_back)
    elif args.lab_data:
        result["evaluation"] = evaluate_baseline(args.lab_data, saved)

    # Individual byte-pair labels can contain partial characters. Decode all exact IDs together.
    draws = list(continuation(saved.model, saved.tokeniser, ids, seed=args.seed, temperature=args.temperature,
                              top_k=args.top_k, max_new_tokens=args.draws))
    joined = ids + [step["token"]["id"] for step in draws]
    return {**result, "draws": draws, "ids": joined, "text": saved.tokeniser.decode(joined)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="checked JSON export from N-gram lab (default: fit a worked example)")
    parser.add_argument("--lab-data", type=Path, help="original lab data directory for verified export re-evaluation")
    parser.add_argument("--order", type=int, choices=(2, 3), help="worked fit only (default: 3)")
    parser.add_argument("--alpha", type=float, help="worked fit only (default: 1)")
    parser.add_argument("--prompt-ids", type=int, nargs="+", help="exact space-separated IDs (default: encode ab)")
    parser.add_argument("--candidate", type=int, help="ID to inspect (default: first ID of encoded a)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=4, help="new tokens to generate (0 for inspection only)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, help="allow only the first k candidates")
    parser.add_argument("--confirm-private", action="store_true", help="allow draws from a private exported model")
    args = parser.parse_args()
    if args.model and (args.order is not None or args.alpha is not None):
        parser.error("--order and --alpha apply only to a new worked fit")
    if args.lab_data and not args.model:
        parser.error("--lab-data requires --model")
    args.order = args.order or 3
    args.alpha = 1.0 if args.alpha is None else args.alpha
    try:
        with TemporaryDirectory() as directory:
            result = run(args, Path(directory))
    except LabError as error:
        parser.exit(1, f"{error.message} {error.hint or ''}\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
