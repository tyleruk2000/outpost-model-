"""`/api/courses`: progress through the courses, and the checks behind do-it steps.

Nothing here contacts anything outside the lab, and a check only reads.
"""

import math
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.chat.routes import GenerateOptions, Message, check_conversation, prepare_chat, reply_of, reply_steps, script_with_system
from modellab.datasets.provenance import require_private_training_confirmation
from modellab.knowledge.dense import rank_dense
from modellab.knowledge.lexical import B, K1, rank_bm25
from modellab.knowledge.retrieval import encoder_source
from modellab.model.encoder import CONTEXT, WIDTH
from modellab.training.embedding_saved import read_embedding_step
from modellab.knowledge.source import private_confirmation
from modellab.tokenisers.store import read_ready_tokeniser
from modellab.training.runs import RunStore

from modellab.errors import LabError

from . import checks, manifest, progress

router = APIRouter(prefix="/api/courses")


@router.get("/progress")
def every_course(request: Request) -> dict:
    """Each course's progress, empty for a course never started."""
    data_dir = request.app.state.data_dir
    return {"courses": {course["id"]: _read_or_damaged(data_dir, course["id"]) for course in manifest.courses()}}


def _read_or_damaged(data_dir, course_id: str) -> dict:
    """One course's progress; a file that cannot be read is reported on that course alone
    (`damaged`, with the way to delete it), so the other courses still open. The file is
    left as it is: only the person's deletion under Storage removes it."""
    try:
        return progress.read(data_dir, course_id)
    except LabError as error:
        if error.code != "course_progress_damaged":
            raise
        return {**progress.empty(course_id), "damaged": {"code": error.code, "message": error.message, "hint": error.hint}}


class StepResult(BaseModel):
    """One answer or visit: which step, and what happened."""

    model_config = ConfigDict(extra="forbid")
    lesson: str = Field(min_length=1, max_length=80)
    step: str = Field(min_length=1, max_length=80)
    result: Literal["seen", "done", "right", "wrong"]
    review: bool = False


def _check(request: Request, course_id: str, lesson_id: str, step_id: str, item: int | None = None) -> dict:
    step = manifest.step(course_id, lesson_id, step_id)
    if item is None:
        ref = step.get("check") if step["kind"] == "doit" else None
    else:
        listed = step.get("checklist") or []
        ref = listed[item] if 0 <= item < len(listed) else None
    if ref is None:
        raise LabError("course_step_not_checked", "This step has nothing for the lab to check there.", "Open the lesson again.", status=422)
    check = checks.CHECKS[ref["name"]]
    since = None
    if item is None and step.get("fresh"):
        # A build's do-it counts only what was made in its lesson (`checks.FRESH_GRACE`).
        data_dir = request.app.state.data_dir
        now = datetime.now(UTC)
        # A lesson opened while the clock ran ahead must not refuse work made once it is put right.
        opened = min(progress.lesson_opened(data_dir, course_id, lesson_id) or now, now)
        # Whole seconds: some items keep their time to the second only (a dataset's created_at).
        since = (opened - checks.FRESH_GRACE).replace(microsecond=0)
    return check.run(request.app.state, check.validate(ref["params"]), since)


@router.post("/{course_id}/steps")
def record_step(course_id: str, body: StepResult, request: Request) -> dict:
    """Record one step. A do-it step is marked done only if its check passes now, with what the check found."""
    step = manifest.step(course_id, body.lesson, body.step)
    found = None
    if step["kind"] == "doit" and body.result == "done":
        result = _check(request, course_id, body.lesson, body.step)
        if not result["passed"]:
            raise LabError("course_check_not_passed", result["says"], "Do the step in the lab, then check again.", status=409)
        found = result.get("found")
    return progress.record(request.app.state.data_dir, course_id, body.lesson, body.step, body.result, review=body.review, found=found)


@router.post("/{course_id}/{lesson_id}/{step_id}/check")
def check_step(course_id: str, lesson_id: str, step_id: str, request: Request, item: int | None = None) -> dict:
    """Run a do-it step's check (or line `item` of its checklist) against what the lab holds now. Records nothing."""
    return _check(request, course_id, lesson_id, step_id, item)


class ScriptRequest(BaseModel):
    """A system line and one message, laid out as the lab's chat lays them out for a run."""

    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(pattern="^[0-9a-f]{12}$")
    system: str = Field(default="", max_length=200)
    message: str = Field(min_length=1, max_length=200)


@router.post("/chat-script")
def chat_script(body: ScriptRequest, request: Request) -> dict:
    """The exact script the lab's chat (and its chat API, for a system message) gives the
    run for a system line and one message, with each token's id and text, which tokens
    are which line, and the tokeniser's unknown token's id (None for byte-pair, which has
    none): `chat.routes.script_with_system`, with the run's own tokeniser.
    Only tokenises: no model is loaded or run, and nothing is saved.
    """
    data_dir = request.app.state.data_dir
    # Only the tokeniser is read, as `POST /api/tokenisers/{id}/encode` reads it for any
    # tokeniser; the model, which could repeat private training text, is not loaded.
    run = RunStore(data_dir).get(body.run_id, measure=False)
    tokeniser_id = run.config.get("tokeniser_id")
    if run.kind != "gpt" or not tokeniser_id:
        raise LabError("course_script_unavailable", "This run has no tokeniser of its own to lay a chat out with.",
                       "Choose a GPT run trained in the lab.", status=422)
    tokeniser = read_ready_tokeniser(data_dir, str(tokeniser_id)).tokeniser
    messages = [Message(role="you", text=body.message)]
    check_conversation(messages)
    prompt, ids, segments = script_with_system(tokeniser, tokeniser.vocab_size, messages, [body.system])
    return {"run_id": run.id, "prompt": prompt, "tokens": [{"id": id_, "text": tokeniser.token_text(id_)} for id_ in ids],
            "segments": segments, "unknown_id": tokeniser.unknown_id}


REPLY_TOKENS = 40  # the most tokens a course's reply may write: a line of a tiny model's reply


class ReplyRequest(ScriptRequest):
    """A system line and one message for the run to answer, as the lab's chat API lays them out."""

    confirm_private: bool = Field(default=False, strict=True)


@router.post("/chat-reply")
def chat_reply(body: ReplyRequest, request: Request) -> dict:
    """The run's reply to one message with a system line before it, written at temperature
    0 (always the likeliest token, so the same input gives the same reply) from its latest
    saved step: the path the lab's chat API takes (`chat.routes.prepare_chat` with the
    system line, `reply_steps`, `reply_of`), ending at the first new line or after
    `REPLY_TOKENS` tokens. A run trained on private data needs `confirm_private`, as its
    chat does. Writes nothing: the model is only read.

    With the reply come `window`, the most tokens the model reads (its context length),
    `total`, the script's tokens, and `system_tokens`, the system line's: the model reads
    only the last `window` tokens (`chat.routes.context`), so a script longer than its
    window loses the line from the front, and every token of the reply pushes one more off.
    """
    if not body.confirm_private:
        run = RunStore(request.app.state.data_dir).get(body.run_id, measure=False)
        require_private_training_confirmation(run.config)
    options = GenerateOptions(run_id=body.run_id, max_new_tokens=REPLY_TOKENS, temperature=0, seed=0, confirm_private=body.confirm_private)
    adapter, prompt, ids, segments = prepare_chat(request, options, [Message(role="you", text=body.message)], [body.system])
    new_ids = [step["token"]["id"] for step in reply_steps(adapter, ids, options)]
    reply, reply_ids = reply_of(adapter.tokeniser, new_ids)
    return {"run_id": body.run_id, "prompt": prompt, "reply": reply, "tokens": len(reply_ids),
            "ended": "line" if len(reply_ids) < len(new_ids) else "limit", "limit": REPLY_TOKENS,
            "window": adapter.describe()["block_size"], "total": len(ids),
            "system_tokens": sum(segment["tokens"] for segment in segments if segment["kind"] == "system")}


class RagRequest(BaseModel):
    """A saved word search, laid out as the knowledge-base lab's model input."""

    model_config = ConfigDict(extra="forbid", strict=True)
    search_id: str = Field(pattern="^[0-9a-f]{32}$")
    confirm_private: bool = False


@router.post("/rag-input")
def rag_input(body: RagRequest, request: Request) -> dict:
    """The input the knowledge-base lab builds for a model from a saved search: its
    instructions, the passages the search kept and its question, laid out by
    `knowledge.prompts.assemble_text`, with the parts it is made of. The text Build model
    input previews for the same search and passages, read here without a model and not
    saved. A private snapshot or search needs `confirm_private`, as there.
    """
    from types import SimpleNamespace

    from modellab.knowledge.prompts import assemble_text
    from modellab.knowledge.workflow import checked_selection

    service = request.app.state.knowledge
    search = service.store.load("searches", body.search_id)
    kept = tuple(search.selected_chunk_ids)[:10]
    _, snapshot, chunks = checked_selection(service, SimpleNamespace(search_id=body.search_id, selected_chunk_ids=kept, confirm_private=body.confirm_private))
    text, segments = assemble_text(search.question, chunks)
    positions = {chunk.id: place for place, chunk in enumerate(snapshot.chunks, 1)}
    return {"search_id": search.id, "question": search.question, "dataset": snapshot.dataset.name,
            "passages": [positions[chunk["id"]] for chunk in chunks], "text": text, "segments": segments}


TOP_PASSAGES = 5  # how many of the best passages a word search shows, word by word


class WordScoresRequest(BaseModel):
    """A question scored against one knowledge-base snapshot by its own word search."""

    # Strict, as the knowledge-base lab's own search: only a real `true` confirms private data.
    model_config = ConfigDict(extra="forbid", strict=True)
    snapshot_id: str = Field(pattern="^[0-9a-f]{32}$")
    query: str = Field(min_length=1, max_length=200)
    confirm_private: bool = False


@router.post("/word-scores")
def word_scores(body: WordScoresRequest, request: Request) -> dict:
    """The knowledge-base lab's own BM25 (`knowledge.lexical.rank_bm25`, its k1, b and
    word normalisation) for `query` against a saved snapshot, word by word: each word of
    the query with how many passages hold it and its IDF, and the best `TOP_PASSAGES`
    passages with each matching word's count and part of the score. It is the arithmetic
    `POST /api/knowledge/search` saves, done in this request and not saved. A private
    snapshot needs `confirm_private`, as a search of it does.
    """
    snapshot = request.app.state.knowledge.store.load("snapshots", body.snapshot_id)
    if snapshot.private and not body.confirm_private:
        raise private_confirmation()
    terms, rows = rank_bm25(snapshot.lexical, snapshot.chunks, body.query, lambda: None, lambda *_: None)
    chunks = {chunk.id: (place, chunk) for place, chunk in enumerate(snapshot.chunks, 1)}
    ranked = [row for row in rows if row.rank is not None]
    top = []
    for row in ranked[:TOP_PASSAGES]:
        place, chunk = chunks[row.chunk_id]
        top.append({
            "chunk_id": row.chunk_id, "rank": row.rank, "score": row.score, "position": place, "text": chunk.text,
            "length": row.bm25.chunk_length, "length_correction": row.bm25.length_correction,
            "words": [{"term": terms[index].term, "count": count, "score": score}
                      for (index, count), score in zip(row.bm25.term_counts, row.bm25.term_scores, strict=True)],
        })
    return {"snapshot_id": snapshot.id, "dataset": snapshot.dataset.name, "private": snapshot.private, "k1": K1, "b": B,
            "passages": snapshot.lexical.chunk_count, "average_length": snapshot.lexical.average_chunk_length,
            "terms": [term.model_dump() for term in terms], "ranked": len(ranked), "top": top}


class MeaningScoresRequest(WordScoresRequest):
    """A question ranked against a saved snapshot by one saved step of a scratch encoder, beside word search."""

    run_id: str = Field(pattern="^[0-9a-f]{12}$")
    step: int = Field(ge=0)


def _ranked(rows, chunks: dict) -> list[dict]:
    return [{"chunk_id": row.chunk_id, "rank": row.rank, "score": row.score, "position": chunks[row.chunk_id][0],
             "text": chunks[row.chunk_id][1].text} for row in rows if row.rank is not None][:TOP_PASSAGES]


@router.post("/meaning-scores")
def meaning_scores(body: MeaningScoresRequest, request: Request) -> dict:
    """The best `TOP_PASSAGES` passages of a saved snapshot for `query` two ways: by the
    knowledge-base lab's search by meaning with a scratch encoder's saved step
    (`knowledge.dense.rank_dense`, cosine similarity of the first 64 characters' vectors)
    and by its word search (`rank_bm25`). The same arithmetic `POST /api/knowledge/search`
    saves, done in this request and not saved; one encoder calculation at a time, as there.
    A private snapshot or encoder needs `confirm_private`.
    """
    data_dir = request.app.state.data_dir
    snapshot = request.app.state.knowledge.store.load("snapshots", body.snapshot_id)
    if snapshot.private and not body.confirm_private:
        raise private_confirmation()
    lock = request.app.state.embedding_inspect_lock
    if not lock.acquire(blocking=False):
        raise LabError("embedding_inspect_busy", "An encoder inspection is already running.",
                       "Wait for that calculation to finish and try again.", 409)
    try:
        store, run, version = encoder_source(data_dir, body.run_id, body.step, body.confirm_private)
        encoder = read_embedding_step(store, run, body.step, expected_version=version)
        _, dense = rank_dense(encoder.state.model, encoder.inputs.data.tokeniser, snapshot.chunks, body.query, lambda: None, lambda *_: None)
    finally:
        lock.release()
    _, lexical = rank_bm25(snapshot.lexical, snapshot.chunks, body.query, lambda: None, lambda *_: None)
    chunks = {chunk.id: (place, chunk) for place, chunk in enumerate(snapshot.chunks, 1)}
    # Every passage's cosine, not only the best: what they add up to shows they are not chances.
    cosines = [row.score for row in dense if row.rank is not None]
    every = {"ranked": len(cosines), "sum": math.fsum(cosines), "lowest": min(cosines, default=None),
             "highest": max(cosines, default=None), "below_zero": sum(1 for score in cosines if score < 0)}
    return {"snapshot_id": snapshot.id, "dataset": snapshot.dataset.name, "passages": len(snapshot.chunks),
            "encoder": {"run_id": run.id, "step": body.step, "context": CONTEXT, "dimensions": WIDTH},
            "meaning": _ranked(dense, chunks), "words": _ranked(lexical, chunks), "every_cosine": every}
