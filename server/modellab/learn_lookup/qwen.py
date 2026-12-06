"""The lesson's Qwen arms: the same questions asked of the float Qwen3-0.6B base.

One sandboxed child (tuning/chat_process.py NativeWorker, role "notes"; its code is
examples/standard_tools/chat_notes) holds the base on the processor for the whole run:

- B, the base alone: the question in the knowledge-base lab's layout, as one user
  message through the model's own chat template, thinking off.
- D, retrieval: the same, with the best BM25 note placed in the input.
- C, an adapter trained on the notes: continued next-token training of a fresh LoRA
  adapter on the notes' text (no questions, no answers); the base stays frozen.
- After the note changes: C as it is, D searching snapshot 2, and a fresh adapter
  trained on snapshot 2.

The same weights serve every arm, and the child confirms at the end that their hash is
the one it opened. Adapters live only in the child; the record keeps their hash and size.
"""

from collections.abc import Callable
import platform
from time import perf_counter

from modellab.errors import LabError
from modellab.tuning import chat_results

from . import arms, lesson

# Records of this kind carry this model name; the small models' records carry none.
MODEL = "qwen3-0.6b"
MAX_NEW_TOKENS = 32
# The adapter recipe the child trains with (examples/standard_tools/chat_notes/notes.py
# RECIPE), stated here so the screen can say it before any run. A child that opens with
# any other recipe is refused.
ADAPTER_RECIPE = {"version": "qwen-notes-lora-v1", "r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
                  "target_modules": ["q_proj", "v_proj"], "updates": 60, "learning_rate": 2e-4, "weight_decay": 0.0,
                  "clip_norm": 1.0, "separator": "\n\n", "cpu_threads": 4}
ARMS = {
    "qwen_base": {"title": "B. Qwen3-0.6B alone", "weights": "the float base, unchanged", "notes_in": "nowhere"},
    "qwen_trained": {"title": "C. Qwen3-0.6B with an adapter trained on the notes",
                     "weights": "the float base, unchanged, with a LoRA adapter trained on snapshot 1", "notes_in": "adapter"},
    "qwen_retrieval": {"title": "D. Qwen3-0.6B with retrieval", "weights": "the float base, unchanged", "notes_in": "input"},
    "qwen_retrained": {"title": "C again, adapter retrained on snapshot 2",
                       "weights": "the float base, unchanged, with a fresh adapter trained on snapshot 2", "notes_in": "adapter"},
}
BEFORE = ("qwen_base", "qwen_trained", "qwen_retrieval")
AFTER = ("qwen_trained", "qwen_retrieval", "qwen_retrained")
STAGES = ("checking", "opening", "asking_base", "learning", "asking_trained", "learning_again", "asking_after", "closing",
          "saving")


def _ask(native, item: dict, arm: str, snapshot: int, recipe: arms.Recipe, *, retrieve: bool, adapter: str | None) -> dict:
    found = arms.search(lesson.snapshot(snapshot), item["text"], recipe) if retrieve else None
    text = arms.prompt(item["text"], found["chosen"] if found else [])
    reply = chat_results.notes_answer(
        native.command("answer", {"text": text, "adapter": adapter is not None, "max_new_tokens": MAX_NEW_TOKENS}),
        adapter=adapter)
    return {"arm": arm, "snapshot": snapshot, "question_id": item["id"], "kind": item["kind"], "prompt": text,
            "search": found, "answer": reply, "check": lesson.check(item, reply["output"], snapshot=snapshot)}


def compare(native, recipe: arms.Recipe, *, check_stop: Callable[[], None], stage: Callable[..., None]) -> dict:
    """Ask every question of every Qwen arm through `native`; returns the record body."""
    started = perf_counter()
    stage("checking")
    notes = {1: lesson.snapshot(1), 2: lesson.snapshot(2)}
    leaks = {"notes_1": lesson.leaks(lesson.notes_text(1)), "notes_2": lesson.leaks(lesson.notes_text(2))}
    if any(leaks.values()):
        raise LabError("learn_lookup_leak", "A fixed question appears in a training text, so the comparison would not be fair.",
                       "This is a fault in the lesson's data. Report it.", 500)
    questions = lesson.questions()

    stage("opening")
    opened = chat_results.notes_opened(native.command("open", {}))
    if opened["recipe"] != ADAPTER_RECIPE:
        raise ValueError("notes child recipe differs from the one the lesson states")
    updates = opened["recipe"]["updates"]

    def ask_all(arm, snapshot, *, retrieve=False, adapter=None, name=None):
        rows = []
        for index, item in enumerate(questions):
            check_stop()
            stage(name or arm, index, len(questions))
            rows.append(_ask(native, item, arm, snapshot, recipe, retrieve=retrieve, adapter=adapter))
        return rows

    base = ask_all("qwen_base", 1, name="asking_base")
    retrieval_1 = ask_all("qwen_retrieval", 1, retrieve=True, name="asking_base")
    retrieval_2 = ask_all("qwen_retrieval", 2, retrieve=True, name="asking_after")

    check_stop()
    stage("learning")
    trained = chat_results.notes_learning(
        native.command("learn", {"notes": [note["text"] for note in notes[1]], "seed": recipe.seed}),
        seed=recipe.seed, updates=updates)
    adapter_1 = trained["adapter"]["digest"]
    trained_1 = ask_all("qwen_trained", 1, adapter=adapter_1, name="asking_trained")
    trained_2 = ask_all("qwen_trained", 2, adapter=adapter_1, name="asking_after")

    check_stop()
    stage("learning_again")
    retrained = chat_results.notes_learning(
        native.command("learn", {"notes": [note["text"] for note in notes[2]], "seed": recipe.seed}),
        seed=recipe.seed, updates=updates)
    retrained_2 = ask_all("qwen_retrained", 2, adapter=retrained["adapter"]["digest"], name="asking_after")

    stage("closing")
    closed = native.close()
    if not isinstance(closed, dict) or set(closed) != {"frozen_parameters_digest"}:
        raise ValueError("notes close record")
    stage("saving")
    before, after = base + trained_1 + retrieval_1, trained_2 + retrieval_2 + retrained_2
    return {
        "model": MODEL,
        "recipe": {"seed": recipe.seed, "passages": recipe.passages, "max_new_tokens": MAX_NEW_TOKENS,
                   "adapter": opened["recipe"], "decoding": "greedy, thinking off, one user message"},
        "machine": {"system": platform.system(), "machine": platform.machine(), "hardware": getattr(native, "hardware", None),
                    "macos": platform.mac_ver()[0], "device": opened["device"],
                    "torch_threads": opened["recipe"].get("cpu_threads")},
        "child": {"source_revision": getattr(native, "source_revision", None),
                  "profile_revision": getattr(native, "profile_revision", None)},
        "base": {"sha256_opened": opened["frozen_parameters_digest"], "sha256_closed": closed["frozen_parameters_digest"],
                 "parameters": opened["parameters"], "template_revision": opened["template_revision"],
                 "open_ms": opened["open_ms"]},
        "base_unchanged": closed["frozen_parameters_digest"] == opened["frozen_parameters_digest"],
        "leaks": leaks,
        "learning": {"trained": {**trained, "snapshot": 1}, "retrained": {**retrained, "snapshot": 2}},
        "before": before, "after": after,
        "timing": {"wall_ms": (perf_counter() - started) * 1000},
    }


def costs(record: dict) -> dict:
    """Per arm: answers, mean input and output tokens and mean time per answer, from the record."""
    out = {}
    for row in record["before"] + record["after"]:
        arm = out.setdefault(row["arm"], {"answers": 0, "input_tokens": 0, "output_tokens": 0, "wall_ms": 0.0})
        arm["answers"] += 1
        arm["input_tokens"] += row["answer"]["input_tokens"]
        arm["output_tokens"] += row["answer"]["output_tokens"]
        arm["wall_ms"] += row["answer"]["wall_ms"]
    return {name: {"answers": v["answers"], "mean_input_tokens": v["input_tokens"] / v["answers"],
                   "mean_output_tokens": v["output_tokens"] / v["answers"], "mean_wall_ms": v["wall_ms"] / v["answers"]}
            for name, v in out.items()}


def summary(record: dict) -> dict:
    """The list row for a saved Qwen record."""
    def tally(rows):
        right = {}
        for row in rows:
            counts = right.setdefault(row["arm"], {"right": 0, "wrong": 0, "unchecked": 0})
            counts[row["check"]["verdict"]] += 1
        return right
    return {"id": record["id"], "created_at": record["created_at"], "seed": record["recipe"]["seed"],
            "right": tally(record["before"]), "right_after": tally(record["after"]),
            "base_unchanged": record["base_unchanged"], "wall_ms": record["timing"]["wall_ms"],
            "learning_ms": record["learning"]["trained"]["wall_ms"]}


def status(data_dir, chat_runs) -> dict:
    """Whether the Qwen arms can run here, from the chat-tuning setup's own gate.

    The bundle must be verified in this lab's data folder (Train, Chat tuning, Set up)
    and the chat-tuning tools ready; reading this never opens the model."""
    from modellab.tuning.chat_assets import COLLECTION
    from modellab.tuning.chat_lesson_contract import ASSET_REVISION

    present = (data_dir / COLLECTION / ASSET_REVISION / "receipt.json").is_file()
    assets, tools, reason = "missing", "unavailable", None
    if chat_runs is None:
        reason = "The chat-tuning service is not running in this lab."
    else:
        try:
            setup = chat_runs.setup()
            assets = setup.assets.status
            tools = setup.training_tools
        except LabError as error:
            reason = error.message
    runnable = present and assets == "ready" and tools == "ready"
    return {"bundle_present": present, "revision": ASSET_REVISION, "assets": assets, "training_tools": tools,
            "runnable": runnable, "reason": reason, "recipe": ADAPTER_RECIPE, "max_new_tokens": MAX_NEW_TOKENS}
